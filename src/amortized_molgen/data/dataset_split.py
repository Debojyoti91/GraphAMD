from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

MODULE_VERSION = "1.0.0"
SPLIT_NAMES: Tuple[str, ...] = ("train", "validation", "test")
MOTIF_NAMES: Tuple[str, ...] = (
    "aromatic_n",
    "pyridine",
    "pyrimidine",
    "diazine",
    "triazine",
    "azole",
    "n_rich",
    "strict_n_rich",
    "n_rich_diazine",
    "fused_aza",
)
MOTIF_COLUMNS: Tuple[str, ...] = tuple(f"motif_{x}" for x in MOTIF_NAMES)


@dataclass(frozen=True)
class DatasetSplitConfig:
    preprocessing_dir: str
    output_dir: str
    expected_dataset_sha256: str
    seed: int = 42
    train_fraction: float = 0.75
    validation_fraction: float = 0.125
    test_fraction: float = 0.125
    size_weight: float = 1.0
    motif_weight: float = 2.0
    overshoot_weight: float = 4.0
    refinement_passes: int = 5
    max_fraction_deviation: float = 0.03
    motif_drift_warning_pp: float = 3.0
    overwrite_output: bool = True

    @property
    def ratios(self) -> np.ndarray:
        out = np.asarray(
            [self.train_fraction, self.validation_fraction, self.test_fraction],
            dtype=np.float64,
        )
        if not np.isclose(out.sum(), 1.0):
            raise ValueError(f"Split fractions must sum to 1.0; got {out.sum()}.")
        if np.any(out <= 0):
            raise ValueError("All split fractions must be positive.")
        return out


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    return x


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, indent=2, sort_keys=True)


def stable_seed_rank(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}|{text}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def dataset_content_hash(graph: pd.DataFrame, motif_matrix: np.ndarray) -> str:
    h = hashlib.sha256()
    for smi in graph.sort_values("graph_index", kind="mergesort")[
        "graph_key_smiles"
    ].astype(str):
        h.update(smi.encode())
        h.update(b"\n")
    h.update(np.ascontiguousarray(motif_matrix.astype(np.uint8)).tobytes())
    return h.hexdigest()


def split_assignment_hash(frame: pd.DataFrame) -> str:
    h = hashlib.sha256()
    cols = ["graph_index", "graph_key_smiles", "split_group_key", "split"]
    for row in frame.sort_values("graph_index", kind="mergesort")[cols].itertuples(
        index=False, name=None
    ):
        h.update("\t".join(map(str, row)).encode())
        h.update(b"\n")
    return h.hexdigest()


def _integer_targets(total: int, ratios: np.ndarray) -> np.ndarray:
    exact = ratios * int(total)
    out = np.floor(exact).astype(np.int64)
    order = sorted(range(len(ratios)), key=lambda i: (-(exact[i] - out[i]), i))
    for i in order[: int(total) - int(out.sum())]:
        out[i] += 1
    if int(out.sum()) != int(total):
        raise AssertionError("Integer target allocation failed.")
    return out


def _overlap(
    frame: pd.DataFrame, column: str, mask: pd.Series | None = None
) -> Dict[str, int]:
    work = frame if mask is None else frame.loc[mask]
    values = {}
    for split in SPLIT_NAMES:
        s = work.loc[work["split"] == split, column].dropna().astype(str)
        values[split] = set(s[s.str.len() > 0])
    return {
        "train__validation": len(values["train"] & values["validation"]),
        "train__test": len(values["train"] & values["test"]),
        "validation__test": len(values["validation"] & values["test"]),
    }


def load_frozen_preprocessing(
    config: DatasetSplitConfig,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any], str]:
    root = Path(config.preprocessing_dir)
    csv_path = root / "PREPROCESSING_graph_dataset.csv"
    npz_path = root / "PREPROCESSING_graph_arrays.npz"
    manifest_path = root / "PREPROCESSING_manifest.json"
    for path in (csv_path, npz_path, manifest_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing preprocessing artifact: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        raise RuntimeError("Preprocessing manifest is not PASS.")
    if manifest.get("dataset_content_sha256") != config.expected_dataset_sha256:
        raise RuntimeError("Preprocessing manifest SHA256 mismatch.")

    graph = (
        pd.read_csv(csv_path)
        .sort_values("graph_index", kind="mergesort")
        .reset_index(drop=True)
    )
    required = {
        "graph_index",
        "source_index",
        "graph_key_smiles",
        "motif_positive",
        *MOTIF_COLUMNS,
    }
    missing = sorted(required - set(graph.columns))
    if missing:
        raise ValueError(f"Missing preprocessing columns: {missing}")

    graph["graph_index"] = graph["graph_index"].astype(np.int64)
    if not np.array_equal(
        graph["graph_index"].to_numpy(), np.arange(len(graph), dtype=np.int64)
    ):
        raise ValueError("graph_index is not contiguous and NPZ-aligned.")
    if not graph["graph_key_smiles"].is_unique:
        raise ValueError("graph_key_smiles is not unique.")

    with np.load(npz_path, allow_pickle=False) as z:
        motif_matrix = z["motif_matrix"].astype(np.uint8).copy()
        npz_smiles = z["graph_key_smiles"].astype(str).copy()
        motif_names = tuple(z["motif_names"].astype(str).tolist())

    if motif_matrix.shape != (len(graph), len(MOTIF_NAMES)):
        raise ValueError(f"Unexpected motif matrix shape: {motif_matrix.shape}.")
    if motif_names != MOTIF_NAMES:
        raise ValueError(f"Motif order mismatch: {motif_names}.")
    if not np.array_equal(npz_smiles, graph["graph_key_smiles"].astype(str).to_numpy()):
        raise ValueError("CSV/NPZ SMILES ordering mismatch.")
    if not np.array_equal(
        graph[list(MOTIF_COLUMNS)].astype(np.uint8).to_numpy(), motif_matrix
    ):
        raise ValueError("CSV/NPZ motif matrix mismatch.")

    sha = dataset_content_hash(graph, motif_matrix)
    if sha != config.expected_dataset_sha256:
        raise RuntimeError(f"Dataset SHA256 mismatch: {sha}.")
    return graph, motif_matrix, manifest, sha


def scaffold_record(smiles: str) -> Dict[str, Any]:
    smiles = str(smiles)
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        return {
            "typed_scaffold_smiles": "",
            "generic_scaffold_smiles": "",
            "is_acyclic": False,
            "scaffold_method": "parse_failure",
            "split_group_key": f"PARSE_FAILURE::{smiles}",
            "scaffold_status": "failed_parse",
        }
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception as exc:
        return {
            "typed_scaffold_smiles": "",
            "generic_scaffold_smiles": "",
            "is_acyclic": False,
            "scaffold_method": "murcko_failure",
            "split_group_key": f"MURCKO_FAILURE::{smiles}",
            "scaffold_status": f"failed_murcko:{type(exc).__name__}",
        }

    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return {
            "typed_scaffold_smiles": "",
            "generic_scaffold_smiles": "",
            "is_acyclic": True,
            "scaffold_method": "acyclic_unique_molecule",
            "split_group_key": f"ACYCLIC_UNIQUE::{smiles}",
            "scaffold_status": "ok_acyclic_unique",
        }

    try:
        typed = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    except Exception as exc:
        return {
            "typed_scaffold_smiles": "",
            "generic_scaffold_smiles": "",
            "is_acyclic": False,
            "scaffold_method": "exact_molecule_fallback",
            "split_group_key": f"EXACT_MOLECULE_FALLBACK::{smiles}",
            "scaffold_status": (
                "ok_exact_molecule_fallback_typed_serialization_failed:"
                f"{type(exc).__name__}"
            ),
        }

    if not typed:
        return {
            "typed_scaffold_smiles": "",
            "generic_scaffold_smiles": "",
            "is_acyclic": False,
            "scaffold_method": "exact_molecule_fallback",
            "split_group_key": f"EXACT_MOLECULE_FALLBACK::{smiles}",
            "scaffold_status": "ok_exact_molecule_fallback_empty_typed_scaffold",
        }

    try:
        generic_mol = MurckoScaffold.MakeScaffoldGeneric(Chem.Mol(scaffold))
        generic = Chem.MolToSmiles(generic_mol, canonical=True, isomericSmiles=False)
        if not generic:
            raise ValueError("empty_generic_scaffold")
        return {
            "typed_scaffold_smiles": typed,
            "generic_scaffold_smiles": generic,
            "is_acyclic": False,
            "scaffold_method": "generic_murcko",
            "split_group_key": f"GENERIC_MURCKO::{generic}",
            "scaffold_status": "ok_generic_murcko",
        }
    except Exception as exc:
        return {
            "typed_scaffold_smiles": typed,
            "generic_scaffold_smiles": "",
            "is_acyclic": False,
            "scaffold_method": "typed_murcko_fallback",
            "split_group_key": f"TYPED_MURCKO_FALLBACK::{typed}",
            "scaffold_status": (
                f"ok_typed_murcko_fallback_genericization_failed:{type(exc).__name__}"
            ),
        }


def add_scaffold_groups(
    graph: pd.DataFrame, progress_every: int = 5000
) -> pd.DataFrame:
    records = []
    smiles = graph["graph_key_smiles"].astype(str).tolist()
    print("\nComputing deterministic Bemis-Murcko scaffolds...")
    for i, smi in enumerate(smiles, 1):
        records.append(scaffold_record(smi))
        if progress_every > 0 and (i % progress_every == 0 or i == len(smiles)):
            print(f"  scaffolded {i}/{len(smiles)}")
    out = pd.concat([graph.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    failed = ~out["scaffold_status"].astype(str).str.startswith("ok_")
    if failed.any():
        cols = ["graph_index", "graph_key_smiles", "scaffold_status"]
        raise RuntimeError(
            "Unrecoverable scaffold failures:\n"
            + out.loc[failed, cols].head(20).to_string(index=False)
        )
    return out


def _objective(
    sizes: np.ndarray,
    motifs: np.ndarray,
    target_sizes: np.ndarray,
    target_motifs: np.ndarray,
    config: DatasetSplitConfig,
) -> float:
    se = (sizes - target_sizes) / np.maximum(target_sizes, 1.0)
    me = (motifs - target_motifs) / np.maximum(target_motifs, 1.0)
    over = np.maximum(sizes - target_sizes, 0.0) / np.maximum(target_sizes, 1.0)
    return float(
        config.size_weight * np.mean(se**2)
        + config.motif_weight * np.mean(me**2)
        + config.overshoot_weight * np.mean(over**2)
    )


def _group_table(frame: pd.DataFrame, config: DatasetSplitConfig) -> pd.DataFrame:
    grouped = frame.groupby("split_group_key", sort=True, observed=True)
    table = pd.concat(
        [
            grouped.size().rename("group_size"),
            grouped[list(MOTIF_COLUMNS)].sum().astype(np.int64),
        ],
        axis=1,
    ).reset_index()
    totals = frame[list(MOTIF_COLUMNS)].sum().to_numpy(dtype=np.float64)
    rarity = 1.0 / np.sqrt(np.maximum(totals, 1.0))
    table["priority"] = (
        table["group_size"].to_numpy(dtype=np.float64) / math.sqrt(max(len(frame), 1))
        + table[list(MOTIF_COLUMNS)].to_numpy(dtype=np.float64) @ rarity
    )
    table["seed_rank"] = (
        table["split_group_key"]
        .astype(str)
        .map(lambda key: stable_seed_rank(key, config.seed))
    )
    return table.sort_values(
        ["priority", "group_size", "seed_rank", "split_group_key"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)


def create_scaffold_split(
    frame: pd.DataFrame,
    config: DatasetSplitConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    ratios = config.ratios
    groups = _group_table(frame, config)
    keys = groups["split_group_key"].astype(str).tolist()
    sizes = groups["group_size"].to_numpy(dtype=np.int64)
    motifs = groups[list(MOTIF_COLUMNS)].to_numpy(dtype=np.int64)
    row_for_key = {key: i for i, key in enumerate(keys)}

    target_sizes = _integer_targets(len(frame), ratios).astype(np.float64)
    totals = frame[list(MOTIF_COLUMNS)].sum().to_numpy(dtype=np.float64)
    target_motifs = ratios[:, None] * totals[None, :]
    current_sizes = np.zeros(3, dtype=np.float64)
    current_motifs = np.zeros((3, len(MOTIF_NAMES)), dtype=np.float64)
    assignment: Dict[str, int] = {}

    print("\nAssigning complete scaffold groups...")
    for number, (key, size, motif_counts) in enumerate(zip(keys, sizes, motifs), 1):
        candidates = []
        for split_i in range(3):
            proposed_sizes = current_sizes.copy()
            proposed_motifs = current_motifs.copy()
            proposed_sizes[split_i] += size
            proposed_motifs[split_i] += motif_counts
            score = _objective(
                proposed_sizes, proposed_motifs, target_sizes, target_motifs, config
            )
            fill = proposed_sizes[split_i] / max(target_sizes[split_i], 1.0)
            candidates.append((score, max(fill - 1.0, 0.0), fill, split_i))
        chosen = min(candidates)[3]
        assignment[key] = chosen
        current_sizes[chosen] += size
        current_motifs[chosen] += motif_counts
        if number % 5000 == 0 or number == len(keys):
            print(f"  assigned {number}/{len(keys)} scaffold groups")

    cost = _objective(
        current_sizes, current_motifs, target_sizes, target_motifs, config
    )
    history = []
    refine_keys = (
        groups.sort_values(
            ["group_size", "seed_rank", "split_group_key"],
            ascending=[True, True, True],
            kind="mergesort",
        )["split_group_key"]
        .astype(str)
        .tolist()
    )

    for pass_no in range(1, config.refinement_passes + 1):
        before = cost
        moves = 0
        for key in refine_keys:
            row = row_for_key[key]
            source = assignment[key]
            size, motif_counts = sizes[row], motifs[row]
            if current_sizes[source] - size <= 0:
                continue
            best = None
            for dest in range(3):
                if dest == source:
                    continue
                ps = current_sizes.copy()
                pm = current_motifs.copy()
                ps[source] -= size
                ps[dest] += size
                pm[source] -= motif_counts
                pm[dest] += motif_counts
                if np.any((current_motifs[source] > 0) & (pm[source] <= 0)):
                    continue
                candidate = (
                    _objective(ps, pm, target_sizes, target_motifs, config),
                    dest,
                )
                if best is None or candidate < best:
                    best = candidate
            if best is not None and best[0] < cost - 1e-14:
                dest = best[1]
                current_sizes[source] -= size
                current_sizes[dest] += size
                current_motifs[source] -= motif_counts
                current_motifs[dest] += motif_counts
                assignment[key] = dest
                cost = float(best[0])
                moves += 1
        history.append(
            {"pass": pass_no, "moves": moves, "cost_before": before, "cost_after": cost}
        )
        print(f"  refinement pass {pass_no}: moves={moves}, objective={cost:.12g}")
        if moves == 0:
            break

    out = frame.copy()
    out["split"] = out["split_group_key"].map(
        lambda key: SPLIT_NAMES[assignment[str(key)]]
    )
    if out["split"].isna().any():
        raise RuntimeError("One or more molecules were not assigned.")
    diagnostics = {
        "target_sizes": _integer_targets(len(frame), ratios),
        "achieved_sizes": current_sizes.astype(np.int64),
        "target_motif_counts_float": target_motifs,
        "achieved_motif_counts": current_motifs.astype(np.int64),
        "refinement_history": history,
        "final_objective": cost,
    }
    return out, groups, diagnostics


def _reports(
    frame: pd.DataFrame,
    groups: pd.DataFrame,
    diagnostics: Dict[str, Any],
    motif_matrix: np.ndarray,
    content_hash: str,
    config: DatasetSplitConfig,
    first_hash: str,
    second_hash: str,
    reproducible: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    summary = []
    for split, target in zip(SPLIT_NAMES, config.ratios):
        part = frame[frame["split"] == split]
        cyclic = part[~part["is_acyclic"].astype(bool)]
        generic = part[part["scaffold_method"] == "generic_murcko"]
        summary.append(
            {
                "split": split,
                "rows": len(part),
                "fraction": len(part) / len(frame),
                "target_fraction": float(target),
                "fraction_deviation": len(part) / len(frame) - float(target),
                "motif_positive_rows": int(part["motif_positive"].astype(bool).sum()),
                "motif_positive_percent": 100.0
                * part["motif_positive"].astype(bool).mean(),
                "acyclic_rows": int(part["is_acyclic"].astype(bool).sum()),
                "cyclic_rows": int((~part["is_acyclic"].astype(bool)).sum()),
                "unique_typed_cyclic_scaffolds": int(
                    cyclic["typed_scaffold_smiles"]
                    .replace("", np.nan)
                    .nunique(dropna=True)
                ),
                "unique_generic_cyclic_scaffolds": int(
                    generic["generic_scaffold_smiles"].nunique()
                ),
                "typed_fallback_rows": int(
                    (part["scaffold_method"] == "typed_murcko_fallback").sum()
                ),
                "exact_fallback_rows": int(
                    (part["scaffold_method"] == "exact_molecule_fallback").sum()
                ),
            }
        )
    summary_df = pd.DataFrame(summary)

    global_counts = frame[list(MOTIF_COLUMNS)].sum()
    global_pct = 100.0 * global_counts / len(frame)
    motif_rows = []
    for split in SPLIT_NAMES:
        part = frame[frame["split"] == split]
        for motif, col in zip(MOTIF_NAMES, MOTIF_COLUMNS):
            count = int(part[col].astype(bool).sum())
            pct = 100.0 * count / max(len(part), 1)
            motif_rows.append(
                {
                    "split": split,
                    "motif": motif,
                    "count": count,
                    "split_rows": len(part),
                    "percent_within_split": pct,
                    "global_count": int(global_counts[col]),
                    "global_percent": float(global_pct[col]),
                    "deviation_from_global_pp": float(pct - global_pct[col]),
                }
            )
    motif_df = pd.DataFrame(motif_rows)
    fallback_df = frame[
        frame["scaffold_method"].isin(
            ["typed_murcko_fallback", "exact_molecule_fallback"]
        )
    ][
        [
            "graph_index",
            "graph_key_smiles",
            "typed_scaffold_smiles",
            "generic_scaffold_smiles",
            "scaffold_method",
            "scaffold_status",
            "split_group_key",
            "split",
        ]
    ].copy()

    molecule_overlap = _overlap(frame, "graph_key_smiles")
    typed_overlap = _overlap(
        frame,
        "typed_scaffold_smiles",
        (~frame["is_acyclic"].astype(bool))
        & frame["typed_scaffold_smiles"].astype(str).str.len().gt(0),
    )
    generic_overlap = _overlap(
        frame,
        "generic_scaffold_smiles",
        frame["scaffold_method"] == "generic_murcko",
    )
    group_overlap = _overlap(frame, "split_group_key")
    idx_sets = {
        s: set(frame.loc[frame["split"] == s, "graph_index"].astype(int))
        for s in SPLIT_NAMES
    }
    disjoint = all(
        not (idx_sets[SPLIT_NAMES[i]] & idx_sets[SPLIT_NAMES[j]])
        for i in range(3)
        for j in range(i + 1, 3)
    )
    motif_pivot = motif_df.pivot(
        index="motif", columns="split", values="count"
    ).reindex(index=MOTIF_NAMES, columns=SPLIT_NAMES)

    checks = {
        "input_hash_matches_frozen_preprocessing": content_hash
        == config.expected_dataset_sha256,
        "row_count_matches_motif_matrix": len(frame) == motif_matrix.shape[0],
        "graph_indices_unique": bool(frame["graph_index"].is_unique),
        "graph_indices_cover_exact_dataset": set().union(*idx_sets.values())
        == set(range(len(frame))),
        "split_indices_pairwise_disjoint": disjoint,
        "all_split_labels_valid": set(frame["split"]) == set(SPLIT_NAMES),
        "all_splits_nonempty": all((frame["split"] == s).any() for s in SPLIT_NAMES),
        "motif_matrix_matches_csv": np.array_equal(
            frame[list(MOTIF_COLUMNS)].astype(np.uint8).to_numpy(), motif_matrix
        ),
        "no_unrecoverable_scaffold_failures": bool(
            frame["scaffold_status"].astype(str).str.startswith("ok_").all()
        ),
        "molecule_overlap_zero": max(molecule_overlap.values()) == 0,
        "typed_cyclic_scaffold_overlap_zero": max(typed_overlap.values()) == 0,
        "generic_cyclic_scaffold_overlap_zero": max(generic_overlap.values()) == 0,
        "split_group_overlap_zero": max(group_overlap.values()) == 0,
        "all_motifs_present_in_all_splits": bool((motif_pivot > 0).all().all()),
        "split_fraction_within_fixed_tolerance": (
            float(summary_df["fraction_deviation"].abs().max())
            <= config.max_fraction_deviation
        ),
        "assignment_reproducible_in_same_run": reproducible,
    }
    status = "PASS" if all(checks.values()) else "FAIL"

    warnings = []
    worst = motif_df.loc[motif_df["deviation_from_global_pp"].abs().idxmax()]
    if abs(float(worst["deviation_from_global_pp"])) > config.motif_drift_warning_pp:
        warnings.append(
            f"Largest motif drift: {worst['split']} / {worst['motif']} = "
            f"{float(worst['deviation_from_global_pp']):+.3f} percentage points."
        )
    typed_n = int((frame["scaffold_method"] == "typed_murcko_fallback").sum())
    exact_n = int((frame["scaffold_method"] == "exact_molecule_fallback").sum())
    if typed_n:
        warnings.append(
            f"{typed_n} molecule(s) used typed-Murcko fallback because genericization failed."
        )
    if exact_n:
        warnings.append(f"{exact_n} molecule(s) used exact-molecule fallback.")

    manifest = {
        "status": status,
        "module": "dataset_split_v1",
        "module_version": MODULE_VERSION,
        "input": {
            "rows": len(frame),
            "preprocessing_dir": config.preprocessing_dir,
            "dataset_content_sha256": content_hash,
            "expected_dataset_content_sha256": config.expected_dataset_sha256,
        },
        "policy": {
            "split_unit": "unique frozen graph identity",
            "cyclic_grouping_primary": "generic Bemis-Murcko scaffold",
            "cyclic_grouping_fallback": "typed Bemis-Murcko scaffold",
            "acyclic_grouping": "unique molecule-level key",
            "condition_expansion": False,
            "balancing": False,
            "oversampling": False,
            "loss_weighting": False,
            "ratios": dict(zip(SPLIT_NAMES, config.ratios.tolist())),
            "seed": config.seed,
        },
        "scaffolds": {
            "cyclic_rows": int((~frame["is_acyclic"].astype(bool)).sum()),
            "acyclic_rows": int(frame["is_acyclic"].astype(bool).sum()),
            "unique_generic_cyclic_scaffolds": int(
                frame.loc[
                    frame["scaffold_method"] == "generic_murcko",
                    "generic_scaffold_smiles",
                ].nunique()
            ),
            "total_split_groups": int(frame["split_group_key"].nunique()),
            "largest_group_size": int(groups["group_size"].max()),
            "typed_murcko_fallback_rows": typed_n,
            "exact_molecule_fallback_rows": exact_n,
            "method_counts": frame["scaffold_method"]
            .value_counts(dropna=False)
            .to_dict(),
            "status_counts": frame["scaffold_status"]
            .value_counts(dropna=False)
            .to_dict(),
        },
        "hashes": {
            "assignment_sha256": first_hash,
            "same_run_reproduction_sha256": second_hash,
        },
        "leakage": {
            "molecule_identity": molecule_overlap,
            "typed_cyclic_scaffold": typed_overlap,
            "generic_cyclic_scaffold": generic_overlap,
            "split_group_key": group_overlap,
        },
        "split_diagnostics": diagnostics,
        "validation": {"status": status, "checks": checks, "warnings": warnings},
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "rdkit": rdBase.rdkitVersion,
        },
    }
    return summary_df, motif_df, fallback_df, manifest


def run_dataset_split(
    config: DatasetSplitConfig,
    verify_reproducibility: bool = True,
    progress_every: int = 5000,
) -> Dict[str, Any]:
    out_dir = Path(config.output_dir)
    if config.overwrite_output and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 110)
    print("MULTI-MOTIF DATASET SPLIT — BEFORE CONDITION EXPANSION")
    print("=" * 110)
    print("Input:", config.preprocessing_dir)
    print("Output:", out_dir)
    print("Ratios:", dict(zip(SPLIT_NAMES, config.ratios.tolist())))
    print("Seed:", config.seed)
    print("RDKit:", rdBase.rdkitVersion)

    graph, motif_matrix, _, content_hash = load_frozen_preprocessing(config)
    print("\nFrozen preprocessing verification: PASS")
    print("Rows:", len(graph))
    print("Dataset SHA256:", content_hash)

    scaffolded = add_scaffold_groups(graph, progress_every)
    print("\nScaffold construction: PASS")
    print(scaffolded["scaffold_method"].value_counts(dropna=False).to_string())

    first, groups, diagnostics = create_scaffold_split(scaffolded, config)
    first_hash = split_assignment_hash(first)
    if verify_reproducibility:
        print("\nRepeating complete assignment for reproducibility...")
        second, _, _ = create_scaffold_split(scaffolded, config)
        second_hash = split_assignment_hash(second)
        reproducible = first_hash == second_hash and np.array_equal(
            first["split"].astype(str).to_numpy(),
            second["split"].astype(str).to_numpy(),
        )
    else:
        second_hash, reproducible = first_hash, True

    frame = first.sort_values("graph_index", kind="mergesort").reset_index(drop=True)
    summary, motif_df, fallback_df, manifest = _reports(
        frame,
        groups,
        diagnostics,
        motif_matrix,
        content_hash,
        config,
        first_hash,
        second_hash,
        reproducible,
    )

    paths = {
        "assignments": out_dir / "SPLIT_assignments.csv",
        "indices": out_dir / "SPLIT_graph_indices.npz",
        "summary": out_dir / "SPLIT_summary.csv",
        "motif_distribution": out_dir / "SPLIT_motif_distribution.csv",
        "scaffold_groups": out_dir / "SPLIT_scaffold_groups.csv",
        "scaffold_fallbacks": out_dir / "SPLIT_scaffold_fallbacks.csv",
        "config": out_dir / "SPLIT_config.json",
        "manifest": out_dir / "SPLIT_manifest.json",
    }

    frame[
        [
            "graph_index",
            "source_index",
            "graph_key_smiles",
            "typed_scaffold_smiles",
            "generic_scaffold_smiles",
            "is_acyclic",
            "scaffold_method",
            "scaffold_status",
            "split_group_key",
            "split",
            "motif_positive",
            *MOTIF_COLUMNS,
        ]
    ].to_csv(paths["assignments"], index=False)
    summary.to_csv(paths["summary"], index=False)
    motif_df.to_csv(paths["motif_distribution"], index=False)
    fallback_df.to_csv(paths["scaffold_fallbacks"], index=False)

    reps = frame.sort_values(
        ["split_group_key", "graph_key_smiles"], kind="mergesort"
    ).drop_duplicates("split_group_key")[
        [
            "split_group_key",
            "typed_scaffold_smiles",
            "generic_scaffold_smiles",
            "is_acyclic",
            "scaffold_method",
            "scaffold_status",
            "split",
        ]
    ]
    groups_out = groups.merge(reps, on="split_group_key", how="left").sort_values(
        ["group_size", "seed_rank", "split_group_key"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    groups_out.to_csv(paths["scaffold_groups"], index=False)

    arrays: Dict[str, np.ndarray] = {
        "split_names": np.asarray(SPLIT_NAMES, dtype="U16"),
        "motif_names": np.asarray(MOTIF_NAMES, dtype="U32"),
    }
    for split in SPLIT_NAMES:
        arrays[f"{split}_indices_all"] = np.sort(
            frame.loc[frame["split"] == split, "graph_index"].to_numpy(dtype=np.int64)
        )
        arrays[f"{split}_indices_motif_positive"] = np.sort(
            frame.loc[
                (frame["split"] == split) & frame["motif_positive"].astype(bool),
                "graph_index",
            ].to_numpy(dtype=np.int64)
        )
    np.savez_compressed(paths["indices"], **arrays)

    _write_json(paths["config"], asdict(config))
    manifest["outputs"] = {
        key: str(value) for key, value in paths.items() if key != "manifest"
    }
    _write_json(paths["manifest"], manifest)

    print("\n" + "=" * 110)
    print(f"DATASET SPLIT COMPLETE: {manifest['status']}")
    print("=" * 110)
    print(summary.to_string(index=False))
    print("\nDataset SHA256:", content_hash)
    print("Assignment SHA256:", first_hash)
    print("Reproduction SHA256:", second_hash)
    print("Manifest:", paths["manifest"])

    if manifest["status"] != "PASS":
        failed = [k for k, v in manifest["validation"]["checks"].items() if not v]
        raise RuntimeError(f"Dataset split failed: {failed}")

    return {
        "frame": frame,
        "summary": summary,
        "motif_distribution": motif_df,
        "fallbacks": fallback_df,
        "manifest": manifest,
        "manifest_path": str(paths["manifest"]),
        "assignment_sha256": first_hash,
        "dataset_sha256": content_hash,
    }
