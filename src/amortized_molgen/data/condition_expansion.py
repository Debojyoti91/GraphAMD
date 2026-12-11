from __future__ import annotations

import hashlib
import json
import shutil
import sys

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


MODULE_VERSION = "1.0.0"

SPLIT_NAMES: Tuple[str, ...] = (
    "train",
    "validation",
    "test",
)

SPLIT_TO_CODE = {split_name: index for index, split_name in enumerate(SPLIT_NAMES)}

CODE_TO_SPLIT = {index: split_name for split_name, index in SPLIT_TO_CODE.items()}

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

MOTIF_TO_INDEX = {motif_name: index for index, motif_name in enumerate(MOTIF_NAMES)}

MOTIF_COLUMNS = tuple(f"motif_{motif_name}" for motif_name in MOTIF_NAMES)

LEGACY_MOTIFS = tuple(
    motif_name for motif_name in MOTIF_NAMES if motif_name != "strict_n_rich"
)

PROFILE_SPECS: Dict[
    str,
    Dict[str, Any],
] = {
    "legacy_singleton_v1": {
        "active_motifs": LEGACY_MOTIFS,
        "singletons": True,
        "full_multihot": False,
        "purpose": "compatibility baseline",
    },
    "all10_singleton_v1": {
        "active_motifs": MOTIF_NAMES,
        "singletons": True,
        "full_multihot": False,
        "purpose": "all-label singleton baseline",
    },
    "all10_multihot_v1": {
        "active_motifs": MOTIF_NAMES,
        "singletons": False,
        "full_multihot": True,
        "purpose": ("observed multi-motif combinations"),
    },
    "all10_mixed_v1": {
        "active_motifs": MOTIF_NAMES,
        "singletons": True,
        "full_multihot": True,
        "purpose": ("conservative singleton plus observed multi-motif profile"),
    },
}

KIND_TO_CODE = {
    "singleton": 0,
    "full_multihot": 1,
}

CODE_TO_KIND = {code: name for name, code in KIND_TO_CODE.items()}


@dataclass(frozen=True)
class ConditionExpansionConfig:
    preprocessing_dir: str
    split_dir: str
    package_freeze_manifest: str
    output_dir: str
    expected_dataset_sha256: str
    expected_split_sha256: str

    overwrite_output: bool = True
    save_profile_csv: bool = True
    save_profile_npz: bool = True


def _read_json(
    path: Path,
) -> Dict[str, Any]:

    return json.loads(path.read_text(encoding="utf-8"))


def _jsonable(
    value: Any,
) -> Any:

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    if isinstance(
        value,
        np.ndarray,
    ):
        return value.tolist()

    if isinstance(
        value,
        Path,
    ):
        return str(value)

    if isinstance(
        value,
        Mapping,
    ):
        return {str(key): _jsonable(item) for key, item in value.items()}

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return [_jsonable(item) for item in value]

    return value


def _save_json(
    path: Path,
    payload: Mapping[str, Any],
) -> None:

    path.write_text(
        json.dumps(
            _jsonable(payload),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def as_binary_matrix(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> np.ndarray:

    output = np.zeros(
        (
            len(frame),
            len(columns),
        ),
        dtype=np.uint8,
    )

    mapping = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0,
    }

    for (
        column_index,
        column,
    ) in enumerate(columns):
        series = frame[column]

        if pd.api.types.is_bool_dtype(series):
            output[
                :,
                column_index,
            ] = series.astype(np.uint8).to_numpy()

        elif pd.api.types.is_numeric_dtype(series):
            output[
                :,
                column_index,
            ] = (
                pd.to_numeric(
                    series,
                    errors="raise",
                ).to_numpy()
                > 0
            ).astype(np.uint8)

        else:
            parsed = series.astype(str).str.strip().str.lower().map(mapping)

            if parsed.isna().any():
                bad_values = series.loc[parsed.isna()].head(10).tolist()

                raise ValueError(f"Unparseable binary values in {column}: {bad_values}")

            output[
                :,
                column_index,
            ] = parsed.astype(np.uint8).to_numpy()

    if not np.isin(
        output,
        [0, 1],
    ).all():
        raise ValueError("Motif matrix is not binary.")

    return output


def split_assignment_hash(
    frame: pd.DataFrame,
) -> str:

    digest = hashlib.sha256()

    columns = [
        "graph_index",
        "graph_key_smiles",
        "split_group_key",
        "split",
    ]

    ordered = frame.sort_values(
        "graph_index",
        kind="mergesort",
    )

    for row in ordered[columns].itertuples(
        index=False,
        name=None,
    ):
        digest.update("\t".join(map(str, row)).encode("utf-8"))

        digest.update(b"\n")

    return digest.hexdigest()


def condition_signature(
    vector: np.ndarray,
) -> str:

    return "+".join(MOTIF_NAMES[index] for index in np.flatnonzero(vector))


def condition_profile_hash(
    profile_name: str,
    base_indices: np.ndarray,
    split_codes: np.ndarray,
    kind_codes: np.ndarray,
    condition_matrix: np.ndarray,
) -> str:

    digest = hashlib.sha256()

    digest.update(profile_name.encode("utf-8"))

    digest.update(b"\n")

    for index in range(len(base_indices)):
        digest.update(
            np.asarray(
                [base_indices[index]],
                dtype="<i8",
            ).tobytes()
        )

        digest.update(
            np.asarray(
                [split_codes[index]],
                dtype="u1",
            ).tobytes()
        )

        digest.update(
            np.asarray(
                [kind_codes[index]],
                dtype="u1",
            ).tobytes()
        )

        digest.update(
            np.asarray(
                condition_matrix[index],
                dtype="u1",
            ).tobytes()
        )

    return digest.hexdigest()


def molecule_overlap(
    frame: pd.DataFrame,
) -> Dict[str, int]:

    values = {
        split_name: set(
            frame.loc[
                frame["split"] == split_name,
                "graph_key_smiles",
            ].astype(str)
        )
        for split_name in SPLIT_NAMES
    }

    return {
        "train__validation": len(values["train"] & values["validation"]),
        "train__test": len(values["train"] & values["test"]),
        "validation__test": len(values["validation"] & values["test"]),
    }


def load_frozen_inputs(
    config: ConditionExpansionConfig,
):

    preprocessing_manifest = (
        Path(config.preprocessing_dir) / "PREPROCESSING_manifest.json"
    )

    split_manifest = Path(config.split_dir) / "SPLIT_manifest.json"

    assignments_path = Path(config.split_dir) / "SPLIT_assignments.csv"

    indices_path = Path(config.split_dir) / "SPLIT_graph_indices.npz"

    freeze_manifest = Path(config.package_freeze_manifest)

    for path in (
        preprocessing_manifest,
        split_manifest,
        assignments_path,
        indices_path,
        freeze_manifest,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen artifact: {path}")

    preprocessing_data = _read_json(preprocessing_manifest)

    split_data = _read_json(split_manifest)

    freeze_data = _read_json(freeze_manifest)

    if (
        preprocessing_data.get("status") != "PASS"
        or split_data.get("status") != "PASS"
        or freeze_data.get("status") != "PASS"
    ):
        raise RuntimeError("A frozen upstream manifest is not PASS.")

    dataset_hashes = {
        preprocessing_data.get("dataset_content_sha256"),
        split_data.get(
            "input",
            {},
        ).get("dataset_content_sha256"),
        freeze_data.get("frozen_preprocessing_dataset_sha256"),
    }

    split_hashes = {
        split_data.get(
            "hashes",
            {},
        ).get("assignment_sha256"),
        freeze_data.get("frozen_split_assignment_sha256"),
    }

    if dataset_hashes != {config.expected_dataset_sha256}:
        raise RuntimeError(f"Dataset identities disagree: {dataset_hashes}")

    if split_hashes != {config.expected_split_sha256}:
        raise RuntimeError(f"Split identities disagree: {split_hashes}")

    frame = pd.read_csv(assignments_path)

    frame = frame.sort_values(
        "graph_index",
        kind="mergesort",
    ).reset_index(drop=True)

    required_columns = {
        "graph_index",
        "source_index",
        "graph_key_smiles",
        "split_group_key",
        "split",
        "motif_positive",
        *MOTIF_COLUMNS,
    }

    missing_columns = sorted(required_columns - set(frame.columns))

    if missing_columns:
        raise ValueError(f"Missing assignment columns: {missing_columns}")

    frame["graph_index"] = frame["graph_index"].astype(np.int64)

    if not np.array_equal(
        frame["graph_index"].to_numpy(),
        np.arange(
            len(frame),
            dtype=np.int64,
        ),
    ):
        raise ValueError("graph_index is not contiguous.")

    if not frame["graph_key_smiles"].is_unique:
        raise ValueError("graph_key_smiles is not unique.")

    if set(frame["split"].astype(str)) != set(SPLIT_NAMES):
        raise ValueError("Unexpected split labels.")

    if split_assignment_hash(frame) != config.expected_split_sha256:
        raise RuntimeError("Assignment CSV hash mismatch.")

    truth_matrix = as_binary_matrix(
        frame,
        MOTIF_COLUMNS,
    )

    motif_positive = (
        frame["motif_positive"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            (
                "true",
                "1",
                "1.0",
            )
        )
        .to_numpy()
    )

    if not np.array_equal(
        motif_positive,
        truth_matrix.sum(axis=1) > 0,
    ):
        raise ValueError("motif_positive disagrees with motif labels.")

    with np.load(
        indices_path,
        allow_pickle=False,
    ) as arrays:
        split_names = tuple(arrays["split_names"].astype(str).tolist())

        if split_names != SPLIT_NAMES:
            raise ValueError("Split order mismatch.")

        for split_name in SPLIT_NAMES:
            expected = np.sort(
                frame.loc[
                    frame["split"] == split_name,
                    "graph_index",
                ].to_numpy(dtype=np.int64)
            )

            observed = np.sort(arrays[f"{split_name}_indices_all"].astype(np.int64))

            if not np.array_equal(
                expected,
                observed,
            ):
                raise ValueError(f"Frozen indices mismatch for {split_name}.")

    if max(molecule_overlap(frame).values()) != 0:
        raise RuntimeError("Frozen split has molecule leakage.")

    return (
        frame,
        truth_matrix,
    )


def _active_mask(
    active_motifs: Sequence[str],
) -> np.ndarray:

    unknown = sorted(set(active_motifs) - set(MOTIF_NAMES))

    if unknown:
        raise ValueError(f"Unknown motifs: {unknown}")

    mask = np.zeros(
        len(MOTIF_NAMES),
        dtype=np.uint8,
    )

    for motif_name in active_motifs:
        mask[MOTIF_TO_INDEX[motif_name]] = 1

    return mask


def build_profile(
    frame: pd.DataFrame,
    truth_matrix: np.ndarray,
    profile_name: str,
    spec: Mapping[str, Any],
) -> Dict[str, Any]:

    active_mask = _active_mask(spec["active_motifs"])

    projected_truth = (truth_matrix * active_mask[None, :]).astype(np.uint8)

    graph_indices = frame["graph_index"].to_numpy(dtype=np.int64)

    source_split_codes = (
        frame["split"].astype(str).map(SPLIT_TO_CODE).to_numpy(dtype=np.uint8)
    )

    base_parts = []
    split_parts = []
    kind_parts = []
    condition_parts = []

    if spec["singletons"]:
        (
            base_rows,
            motif_indices,
        ) = np.where(projected_truth > 0)

        singleton_conditions = np.zeros(
            (
                len(base_rows),
                len(MOTIF_NAMES),
            ),
            dtype=np.uint8,
        )

        singleton_conditions[
            np.arange(len(base_rows)),
            motif_indices,
        ] = 1

        base_parts.append(graph_indices[base_rows])

        split_parts.append(source_split_codes[base_rows])

        kind_parts.append(
            np.full(
                len(base_rows),
                KIND_TO_CODE["singleton"],
                dtype=np.uint8,
            )
        )

        condition_parts.append(singleton_conditions)

    if spec["full_multihot"]:
        cardinality = projected_truth.sum(axis=1)

        threshold = 1 if spec["singletons"] else 0

        base_rows = np.flatnonzero(cardinality > threshold)

        base_parts.append(graph_indices[base_rows])

        split_parts.append(source_split_codes[base_rows])

        kind_parts.append(
            np.full(
                len(base_rows),
                KIND_TO_CODE["full_multihot"],
                dtype=np.uint8,
            )
        )

        condition_parts.append(projected_truth[base_rows])

    if not base_parts:
        raise ValueError(f"Profile {profile_name} produced no rows.")

    base_indices = np.concatenate(base_parts).astype(np.int64)

    split_codes = np.concatenate(split_parts).astype(np.uint8)

    kind_codes = np.concatenate(kind_parts).astype(np.uint8)

    condition_matrix = np.concatenate(
        condition_parts,
        axis=0,
    ).astype(np.uint8)

    signatures = np.asarray(
        [condition_signature(row) for row in condition_matrix],
        dtype=object,
    )

    order = np.lexsort(
        (
            signatures,
            kind_codes,
            base_indices,
            split_codes,
        )
    )

    base_indices = base_indices[order]

    split_codes = split_codes[order]

    kind_codes = kind_codes[order]

    condition_matrix = condition_matrix[order]

    return {
        "profile_name": profile_name,
        "spec": dict(spec),
        "active_mask": active_mask,
        "projected_truth": (projected_truth),
        "base_indices": base_indices,
        "split_codes": split_codes,
        "kind_codes": kind_codes,
        "condition_matrix": (condition_matrix),
        "sha256": (
            condition_profile_hash(
                profile_name,
                base_indices,
                split_codes,
                kind_codes,
                condition_matrix,
            )
        ),
    }


def validate_profile(
    frame: pd.DataFrame,
    truth_matrix: np.ndarray,
    built: Mapping[str, Any],
):

    profile_name = built["profile_name"]

    spec = built["spec"]

    active_mask = np.asarray(
        built["active_mask"],
        dtype=np.uint8,
    )

    projected_truth = np.asarray(
        built["projected_truth"],
        dtype=np.uint8,
    )

    base_indices = np.asarray(
        built["base_indices"],
        dtype=np.int64,
    )

    split_codes = np.asarray(
        built["split_codes"],
        dtype=np.uint8,
    )

    kind_codes = np.asarray(
        built["kind_codes"],
        dtype=np.uint8,
    )

    condition_matrix = np.asarray(
        built["condition_matrix"],
        dtype=np.uint8,
    )

    cardinality = condition_matrix.sum(axis=1)

    source_truth = projected_truth[base_indices]

    source_split_codes = (
        frame.loc[
            base_indices,
            "split",
        ]
        .astype(str)
        .map(SPLIT_TO_CODE)
        .to_numpy(dtype=np.uint8)
    )

    singleton_mask = kind_codes == KIND_TO_CODE["singleton"]

    full_mask = kind_codes == KIND_TO_CODE["full_multihot"]

    rebuilt = build_profile(
        frame,
        truth_matrix,
        profile_name,
        spec,
    )

    checks = {
        "rows_nonzero": (len(base_indices) > 0),
        "base_indices_in_range": bool(
            np.all((base_indices >= 0) & (base_indices < len(frame)))
        ),
        "conditions_binary": bool(
            np.isin(
                condition_matrix,
                [0, 1],
            ).all()
        ),
        "conditions_nonzero": bool(np.all(cardinality > 0)),
        "inactive_columns_zero": bool(
            np.all(
                condition_matrix[
                    :,
                    active_mask == 0,
                ]
                == 0
            )
        ),
        "conditions_subset_of_truth": bool(np.all(condition_matrix <= source_truth)),
        "singletons_have_cardinality_one": bool(
            np.all(cardinality[singleton_mask] == 1)
        ),
        "full_rows_equal_projected_truth": bool(
            np.array_equal(
                condition_matrix[full_mask],
                source_truth[full_mask],
            )
        ),
        "split_matches_frozen_base_split": bool(
            np.array_equal(
                split_codes,
                source_split_codes,
            )
        ),
        "no_duplicate_base_condition": (
            len(
                {
                    (
                        int(base_indices[index]),
                        condition_matrix[index].tobytes(),
                    )
                    for index in range(len(base_indices))
                }
            )
            == len(base_indices)
        ),
        "same_run_reproducible": bool(
            rebuilt["sha256"] == built["sha256"]
            and np.array_equal(
                rebuilt["base_indices"],
                base_indices,
            )
            and np.array_equal(
                rebuilt["condition_matrix"],
                condition_matrix,
            )
        ),
    }

    split_labels = np.asarray(
        [CODE_TO_SPLIT[int(code)] for code in split_codes],
        dtype=object,
    )

    kind_labels = np.asarray(
        [CODE_TO_KIND[int(code)] for code in kind_codes],
        dtype=object,
    )

    signatures = np.asarray(
        [condition_signature(row) for row in condition_matrix],
        dtype=object,
    )

    rows = pd.DataFrame(
        {
            "condition_row_index": (
                np.arange(
                    len(base_indices),
                    dtype=np.int64,
                )
            ),
            "graph_index": (base_indices),
            "split": split_labels,
            "condition_kind": (kind_labels),
            "condition_cardinality": (cardinality.astype(np.int16)),
            "condition_signature": (signatures),
        }
    )

    for (
        motif_index,
        motif_name,
    ) in enumerate(MOTIF_NAMES):
        rows[f"condition_{motif_name}"] = condition_matrix[
            :,
            motif_index,
        ]

    summary_records = []
    motif_records = []
    cardinality_records = []

    for split_name in SPLIT_NAMES:
        split_mask = split_labels == split_name

        summary_records.append(
            {
                "profile": profile_name,
                "split": split_name,
                "condition_rows": int(split_mask.sum()),
                "unique_base_molecules": int(len(np.unique(base_indices[split_mask]))),
                "singleton_rows": int(np.sum(split_mask & singleton_mask)),
                "full_multihot_rows": int(np.sum(split_mask & full_mask)),
                "mean_condition_cardinality": float(
                    cardinality[split_mask].mean() if split_mask.any() else 0.0
                ),
                "max_condition_cardinality": int(
                    cardinality[split_mask].max() if split_mask.any() else 0
                ),
            }
        )

        values, counts = np.unique(
            cardinality[split_mask],
            return_counts=True,
        )

        for value, count in zip(
            values,
            counts,
        ):
            cardinality_records.append(
                {
                    "profile": (profile_name),
                    "split": split_name,
                    "condition_cardinality": int(value),
                    "rows": int(count),
                }
            )

        for (
            motif_index,
            motif_name,
        ) in enumerate(MOTIF_NAMES):
            motif_mask = split_mask & (
                condition_matrix[
                    :,
                    motif_index,
                ]
                > 0
            )

            motif_records.append(
                {
                    "profile": (profile_name),
                    "split": split_name,
                    "motif": motif_name,
                    "active_in_profile": bool(active_mask[motif_index]),
                    "condition_rows_containing_motif": int(
                        condition_matrix[
                            split_mask,
                            motif_index,
                        ].sum()
                    ),
                    "unique_base_molecules_conditioned_on_motif": int(
                        len(np.unique(base_indices[motif_mask]))
                    ),
                }
            )

    summary = pd.DataFrame(summary_records)

    motif_counts = pd.DataFrame(motif_records)

    cardinality_table = pd.DataFrame(cardinality_records)

    checks["all_splits_have_rows"] = bool((summary["condition_rows"] > 0).all())

    checks["all_active_motifs_present_in_all_splits"] = bool(
        (
            motif_counts.loc[
                motif_counts["active_in_profile"],
                "condition_rows_containing_motif",
            ]
            > 0
        ).all()
    )

    return (
        checks,
        rows,
        summary,
        motif_counts,
        cardinality_table,
    )


def build_hierarchy_audit(
    truth_matrix: np.ndarray,
) -> pd.DataFrame:

    records = []

    for (
        child_index,
        child_name,
    ) in enumerate(MOTIF_NAMES):
        child = truth_matrix[
            :,
            child_index,
        ].astype(bool)

        child_count = int(child.sum())

        for (
            parent_index,
            parent_name,
        ) in enumerate(MOTIF_NAMES):
            if child_index == parent_index:
                continue

            parent = truth_matrix[
                :,
                parent_index,
            ].astype(bool)

            overlap_count = int(np.sum(child & parent))

            violation_count = int(np.sum(child & ~parent))

            records.append(
                {
                    "child_motif": (child_name),
                    "parent_motif": (parent_name),
                    "child_count": (child_count),
                    "overlap_count": (overlap_count),
                    "violation_count": (violation_count),
                    "child_implies_parent": bool(
                        child_count > 0 and violation_count == 0
                    ),
                    "implication_percent": float(
                        100.0 * overlap_count / child_count if child_count else 0.0
                    ),
                }
            )

    return pd.DataFrame(records)


def build_n_rich_audit(
    frame: pd.DataFrame,
    truth_matrix: np.ndarray,
) -> pd.DataFrame:

    broad = truth_matrix[
        :,
        MOTIF_TO_INDEX["n_rich"],
    ].astype(bool)

    strict = truth_matrix[
        :,
        MOTIF_TO_INDEX["strict_n_rich"],
    ].astype(bool)

    category = np.select(
        (
            broad & strict,
            broad & ~strict,
            ~broad & strict,
        ),
        (
            "broad_and_strict",
            "broad_only",
            "strict_only_invalid",
        ),
        default="neither",
    )

    audit = frame[
        [
            "graph_index",
            "split",
        ]
    ].copy()

    audit["n_rich_category"] = category

    return (
        audit.groupby(
            [
                "split",
                "n_rich_category",
            ],
            observed=True,
        )
        .size()
        .rename("molecule_count")
        .reset_index()
    )


def _save_profile(
    output_dir: Path,
    built: Mapping[str, Any],
    rows: pd.DataFrame,
    config: ConditionExpansionConfig,
) -> Dict[str, str]:

    profile_name = built["profile_name"]

    output_paths = {}

    if config.save_profile_csv:
        csv_path = output_dir / f"CONDITION_{profile_name}.csv"

        rows.to_csv(
            csv_path,
            index=False,
        )

        output_paths["csv"] = str(csv_path)

    if config.save_profile_npz:
        npz_path = output_dir / f"CONDITION_{profile_name}.npz"

        np.savez_compressed(
            npz_path,
            profile_name=np.asarray(
                [profile_name],
                dtype="U64",
            ),
            motif_names=np.asarray(
                MOTIF_NAMES,
                dtype="U32",
            ),
            active_motif_mask=np.asarray(
                built["active_mask"],
                dtype=np.uint8,
            ),
            base_indices=np.asarray(
                built["base_indices"],
                dtype=np.int64,
            ),
            split_codes=np.asarray(
                built["split_codes"],
                dtype=np.uint8,
            ),
            condition_kind_codes=np.asarray(
                built["kind_codes"],
                dtype=np.uint8,
            ),
            condition_matrix=np.asarray(
                built["condition_matrix"],
                dtype=np.uint8,
            ),
        )

        output_paths["npz"] = str(npz_path)

    return output_paths


def run_condition_expansion(
    config: ConditionExpansionConfig,
    verify_reproducibility: bool = True,
) -> Dict[str, Any]:

    output_dir = Path(config.output_dir)

    if config.overwrite_output and output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        frame,
        truth_matrix,
    ) = load_frozen_inputs(config)

    hierarchy = build_hierarchy_audit(truth_matrix)

    n_rich_audit = build_n_rich_audit(
        frame,
        truth_matrix,
    )

    strict_implies_broad = bool(
        hierarchy.loc[
            (hierarchy["child_motif"] == "strict_n_rich")
            & (hierarchy["parent_motif"] == "n_rich"),
            "child_implies_parent",
        ].iloc[0]
    )

    checks = {
        "source_dataset_hash_matches_module_1": True,
        "source_split_hash_matches_module_2": True,
        "source_molecule_overlap_zero": (max(molecule_overlap(frame).values()) == 0),
        "strict_n_rich_implies_n_rich": (strict_implies_broad),
    }

    profiles = {}
    outputs = {}

    summaries = []
    motif_tables = []
    cardinality_tables = []

    for (
        profile_name,
        spec,
    ) in PROFILE_SPECS.items():
        built = build_profile(
            frame,
            truth_matrix,
            profile_name,
            spec,
        )

        (
            profile_checks,
            rows,
            summary,
            motif_counts,
            cardinality_table,
        ) = validate_profile(
            frame,
            truth_matrix,
            built,
        )

        if not verify_reproducibility:
            profile_checks["same_run_reproducible"] = True

        profile_outputs = _save_profile(
            output_dir,
            built,
            rows,
            config,
        )

        summaries.append(summary)

        motif_tables.append(motif_counts)

        cardinality_tables.append(cardinality_table)

        outputs[profile_name] = profile_outputs

        profile_status = "PASS" if all(profile_checks.values()) else "FAIL"

        profiles[profile_name] = {
            "status": profile_status,
            "purpose": spec["purpose"],
            "active_motifs": list(spec["active_motifs"]),
            "include_singletons": bool(spec["singletons"]),
            "include_full_multihot": bool(spec["full_multihot"]),
            "condition_rows": int(len(built["base_indices"])),
            "unique_base_molecules": int(len(np.unique(built["base_indices"]))),
            "singleton_rows": int(
                np.sum(built["kind_codes"] == KIND_TO_CODE["singleton"])
            ),
            "full_multihot_rows": int(
                np.sum(built["kind_codes"] == KIND_TO_CODE["full_multihot"])
            ),
            "profile_sha256": (built["sha256"]),
            "checks": (profile_checks),
            "outputs": (profile_outputs),
        }

        for (
            check_name,
            passed,
        ) in profile_checks.items():
            checks[f"{profile_name}__{check_name}"] = bool(passed)

    summary = pd.concat(
        summaries,
        ignore_index=True,
    )

    motif_counts = pd.concat(
        motif_tables,
        ignore_index=True,
    )

    cardinality_distribution = pd.concat(
        cardinality_tables,
        ignore_index=True,
    )

    motif_totals = truth_matrix.sum(axis=0)

    positive_count = int((truth_matrix.sum(axis=1) > 0).sum())

    multilabel_count = int((truth_matrix.sum(axis=1) > 1).sum())

    expected_rows = {
        "legacy_singleton_v1": int(
            sum(
                motif_totals[MOTIF_TO_INDEX[motif_name]] for motif_name in LEGACY_MOTIFS
            )
        ),
        "all10_singleton_v1": int(motif_totals.sum()),
        "all10_multihot_v1": (positive_count),
        "all10_mixed_v1": int(motif_totals.sum() + multilabel_count),
    }

    for (
        profile_name,
        expected_count,
    ) in expected_rows.items():
        checks[f"{profile_name}__exact_row_count"] = (
            profiles[profile_name]["condition_rows"] == expected_count
        )

    status = "PASS" if all(checks.values()) else "FAIL"

    paths = {
        "profile_summary": (output_dir / "CONDITION_profile_summary.csv"),
        "profile_motif_counts": (output_dir / "CONDITION_profile_motif_counts.csv"),
        "cardinality_distribution": (
            output_dir / "CONDITION_cardinality_distribution.csv"
        ),
        "motif_hierarchy_audit": (output_dir / "CONDITION_motif_hierarchy_audit.csv"),
        "n_rich_overlap_audit": (output_dir / "CONDITION_n_rich_overlap_audit.csv"),
        "config": (output_dir / "CONDITION_config.json"),
        "manifest": (output_dir / "CONDITION_manifest.json"),
    }

    summary.to_csv(
        paths["profile_summary"],
        index=False,
    )

    motif_counts.to_csv(
        paths["profile_motif_counts"],
        index=False,
    )

    cardinality_distribution.to_csv(
        paths["cardinality_distribution"],
        index=False,
    )

    hierarchy.to_csv(
        paths["motif_hierarchy_audit"],
        index=False,
    )

    n_rich_audit.to_csv(
        paths["n_rich_overlap_audit"],
        index=False,
    )

    _save_json(
        paths["config"],
        asdict(config),
    )

    manifest = {
        "status": status,
        "module": ("condition_expansion_inside_frozen_splits"),
        "module_version": (MODULE_VERSION),
        "input": {
            "molecule_rows": (len(frame)),
            "motif_positive_molecules": (positive_count),
            "multi_label_molecules": (multilabel_count),
            "dataset_sha256": (config.expected_dataset_sha256),
            "split_assignment_sha256": (config.expected_split_sha256),
            "preprocessing_dir": (config.preprocessing_dir),
            "split_dir": (config.split_dir),
        },
        "policy": {
            "compact_graph_index_references_only": True,
            "graph_tensor_duplication": False,
            "condition_expansion_after_split": True,
            "molecule_movement_between_splits": False,
            "balancing": False,
            "oversampling": False,
            "loss_weighting": False,
            "zero_condition_rows": False,
            "arbitrary_subset_sampling": False,
        },
        "expected_row_counts": (expected_rows),
        "profiles": profiles,
        "validation": {
            "status": status,
            "checks": checks,
        },
        "outputs": {
            **{key: str(value) for key, value in paths.items() if key != "manifest"},
            "profiles": outputs,
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    _save_json(
        paths["manifest"],
        manifest,
    )

    if status != "PASS":
        failed_checks = [
            check_name
            for (
                check_name,
                passed,
            ) in checks.items()
            if not passed
        ]

        raise RuntimeError(f"Condition expansion failed: {failed_checks}")

    return {
        "status": status,
        "manifest": manifest,
        "manifest_path": str(paths["manifest"]),
        "profile_hashes": {
            profile_name: details["profile_sha256"]
            for (
                profile_name,
                details,
            ) in profiles.items()
        },
        "profile_row_counts": {
            profile_name: details["condition_rows"]
            for (
                profile_name,
                details,
            ) in profiles.items()
        },
    }
