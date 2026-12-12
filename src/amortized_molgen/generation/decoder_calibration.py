from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from amortized_molgen.generation import patched_decoder as decoder

BUDGET_MODES: Tuple[str, ...] = ("none", "prob_sum", "atom_count", "true_bond_count")


@dataclass(frozen=True)
class CalibrationSetting:
    threshold: float
    decode_mode: str
    budget_mode: str
    budget_multiplier: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "threshold": float(self.threshold),
            "decode_mode": str(self.decode_mode),
            "budget_mode": str(self.budget_mode),
            "budget_multiplier": float(self.budget_multiplier),
        }


def predicted_atom_indices(
    feature_probability: np.ndarray,
    *,
    pad_index: int = 0,
    unknown_index: Optional[int] = None,
) -> List[int]:
    labels = np.argmax(feature_probability, axis=-1)
    excluded = {int(pad_index)}
    if unknown_index is not None:
        excluded.add(int(unknown_index))
    return [int(i) for i, label in enumerate(labels) if int(label) not in excluded]


def estimate_bond_budget(
    *,
    mode: str,
    multiplier: float,
    adjacency_probability: np.ndarray,
    feature_probability: np.ndarray,
    threshold: float,
    require_real_prob_beats_no_bond: bool = True,
    true_adjacency: Optional[np.ndarray] = None,
    true_features: Optional[np.ndarray] = None,
    pad_index: int = 0,
    unknown_index: Optional[int] = None,
) -> Optional[int]:
    mode = str(mode)
    if mode not in BUDGET_MODES:
        raise ValueError(f"Unknown budget mode: {mode}")
    if mode == "none":
        return None

    atoms = predicted_atom_indices(
        feature_probability,
        pad_index=pad_index,
        unknown_index=unknown_index,
    )
    atom_count = len(atoms)
    if atom_count < 2:
        return 0

    if mode == "true_bond_count":
        if true_adjacency is None or true_features is None:
            raise ValueError("true_bond_count requires true adjacency and features.")
        base = len(
            decoder.true_typed_edges(true_adjacency, true_features, pad_index=pad_index)
        )
        return int(max(0, round(float(multiplier) * float(base))))

    if mode == "prob_sum":
        total = 0.0
        for position, i in enumerate(atoms):
            for j in atoms[position + 1 :]:
                best_real_probability = float(np.max(adjacency_probability[i, j, 1:]))
                no_bond_probability = float(adjacency_probability[i, j, 0])
                if (
                    require_real_prob_beats_no_bond
                    and best_real_probability <= no_bond_probability
                ):
                    continue
                if best_real_probability >= min(0.25, float(threshold)):
                    total += best_real_probability
        return int(max(0, round(float(multiplier) * total)))

    if mode == "atom_count":
        # Preserve the original pipeline heuristic exactly: base=max(n-1,n)=n.
        base = max(atom_count - 1, atom_count)
        return int(max(0, round(float(multiplier) * float(base))))

    raise AssertionError("Unreachable budget mode.")


def decode_graph_probabilities_with_budget(
    adjacency_probability: np.ndarray,
    feature_probability: np.ndarray,
    *,
    mode: str,
    atom_types: Sequence[str],
    bond_budget_k: Optional[int],
    pad_index: int = 0,
    unknown_index: Optional[int] = None,
    true_edges: Optional[Set[Tuple[int, int, int]]] = None,
    config: Optional[decoder.PatchedDecoderConfig] = None,
):
    if bond_budget_k is None:
        molecule, reason, selected, stats = decoder.decode_graph_probabilities(
            adjacency_probability,
            feature_probability,
            mode=mode,
            atom_types=atom_types,
            pad_index=pad_index,
            unknown_index=unknown_index,
            true_edges=true_edges,
            config=config,
        )
        stats["budget_k"] = -1
        return molecule, reason, selected, stats

    if mode not in decoder.DECODE_MODES:
        raise ValueError(f"Unknown decode mode: {mode}")
    config = config or decoder.PatchedDecoderConfig()
    if unknown_index is None:
        unknown_index = (
            atom_types.index("UNK") if "UNK" in atom_types else len(atom_types) - 1
        )
    budget = max(0, int(bond_budget_k))
    stats: Counter = Counter()
    stats["budget_k"] = budget
    true_edges = true_edges or set()
    true_pairs = {(i, j) for i, j, _ in true_edges}
    true_aromatic_pairs = {(i, j) for i, j, channel in true_edges if channel == 4}

    rw, old_to_new, old_symbols, reason = decoder._build_atom_skeleton(
        feature_probability,
        atom_types=atom_types,
        pad_index=pad_index,
        unknown_index=unknown_index,
        min_atoms=config.min_atoms,
    )
    if rw is None:
        stats["skeleton_failed"] += 1
        return None, reason, set(), stats

    new_symbols = {new: old_symbols[old] for old, new in old_to_new.items()}
    candidates = decoder.extract_candidates(
        adjacency_probability,
        feature_probability,
        pad_index=pad_index,
        unknown_index=unknown_index,
        config=config,
    )
    stats["candidate_count"] = len(candidates)
    stats["true_bond_count"] = len(true_pairs)
    stats["true_aromatic_bond_count"] = len(true_aromatic_pairs)
    bond_orders = (
        decoder.BOND_ORDER_OLD
        if mode == "old_strict_arom15"
        else decoder.BOND_ORDER_PATCHED
    )
    candidates = sorted(
        candidates,
        key=lambda item: decoder.candidate_sort_key(item, mode),
        reverse=True,
    )

    used_valence: Dict[int, float] = defaultdict(float)
    added_per_atom: Dict[int, int] = defaultdict(int)
    aromatic_degree: Dict[int, int] = defaultdict(int)
    selected: Set[Tuple[int, int, int]] = set()
    rejected_candidates: List[Tuple[Dict[str, Any], str]] = []

    def attempt(candidate: Dict[str, Any], *, repair: bool, relaxed: bool) -> bool:
        i, j, channel = int(candidate["i"]), int(candidate["j"]), int(candidate["ch"])
        first_old, second_old = min(i, j), max(i, j)
        if i not in old_to_new or j not in old_to_new:
            stats["reject_missing_atom_map"] += 1
            return False
        ni, nj = old_to_new[i], old_to_new[j]
        if rw.GetBondBetweenAtoms(ni, nj) is not None:
            stats["reject_duplicate"] += 1
            return False
        true_pair = (first_old, second_old) in true_pairs
        true_aromatic = (first_old, second_old) in true_aromatic_pairs
        if true_pair:
            stats["candidate_true_bond"] += 1
        if true_aromatic:
            stats["candidate_true_aromatic_bond"] += 1
        if not relaxed:
            accepted, reject_reason = decoder._can_add_bond_prefilter(
                ni,
                nj,
                channel,
                new_symbols,
                used_valence,
                added_per_atom,
                aromatic_degree,
                bond_orders,
                mode,
                stats,
                config,
            )
            if not accepted:
                rejected_candidates.append((candidate, reject_reason))
                stats[f"rejected_reason_{reject_reason}"] += 1
                stats[f"rejected_ch_{channel}"] += 1
                if true_pair:
                    stats["rejected_true_bond"] += 1
                    stats[f"rejected_true_bond_reason_{reject_reason}"] += 1
                    stats[f"rejected_true_bond_ch_{channel}"] += 1
                if true_aromatic:
                    stats["rejected_true_aromatic_bond"] += 1
                    stats[f"rejected_true_aromatic_bond_reason_{reject_reason}"] += 1
                return False
        try:
            decoder._add_bond(rw, ni, nj, channel)
            selected.add((first_old, second_old, channel))
            order = float(bond_orders.get(channel, 1.0))
            used_valence[ni] += order
            used_valence[nj] += order
            added_per_atom[ni] += 1
            added_per_atom[nj] += 1
            if channel == 4:
                aromatic_degree[ni] += 1
                aromatic_degree[nj] += 1
            if repair:
                stats["repair_added"] += 1
                if true_pair:
                    stats["repair_added_true_bond"] += 1
                if true_aromatic:
                    stats["repair_added_true_aromatic_bond"] += 1
            else:
                stats["added_first_pass"] += 1
            return True
        except Exception:
            stats["add_bond_exception"] += 1
            return False

    for candidate in candidates:
        if len(selected) >= budget:
            stats["budget_stop_first_pass"] += 1
            break
        attempt(candidate, repair=False, relaxed=False)

    if mode == "patched_arom1_ringfirst_repair":
        repair_pool: List[Dict[str, Any]] = []
        for candidate, _ in rejected_candidates:
            i, j, channel = (
                int(candidate["i"]),
                int(candidate["j"]),
                int(candidate["ch"]),
            )
            if i not in old_to_new or j not in old_to_new:
                continue
            closes_ring = decoder.candidate_would_close_small_ring(selected, i, j)
            if channel == 4 or closes_ring:
                retry = dict(candidate)
                retry["closes_ring"] = bool(closes_ring)
                repair_pool.append(retry)
        repair_pool.sort(
            key=lambda item: (
                1 if item.get("closes_ring") else 0,
                1 if int(item["ch"]) == 4 else 0,
                float(item["prob"]),
            ),
            reverse=True,
        )
        stats["repair_pool_count"] = len(repair_pool)
        for candidate in repair_pool:
            if len(selected) >= budget:
                stats["budget_stop_repair_pass"] += 1
                break
            attempt(candidate, repair=True, relaxed=bool(config.relaxed_repair))

    stats["selected_bond_count"] = len(selected)
    molecule, final_reason = decoder._sanitize_largest_fragment(
        rw, config.min_atoms, config.standardization_policy
    )
    stats["sanitize_ok_final" if molecule is not None else "sanitize_failed_final"] += 1
    return molecule, final_reason, selected, stats


def summarize_threshold_budget_sweep(
    per_molecule: pd.DataFrame,
    *,
    hard_motifs: Sequence[str],
    minimum_valid_pct: float = 95.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if per_molecule.empty:
        raise ValueError("Cannot summarize an empty sweep.")
    group_columns = ["threshold", "decode_mode", "budget_mode", "budget_multiplier"]
    target_group_columns = group_columns + ["target"]

    target_rows: List[Dict[str, Any]] = []
    for keys, subset in per_molecule.groupby(target_group_columns, sort=False):
        threshold, decode_mode, budget_mode, budget_multiplier, target = keys
        valid_n = int(subset["valid"].sum())
        survived_n = int(subset["motif_survived"].sum())
        target_rows.append(
            {
                "threshold": float(threshold),
                "decode_mode": str(decode_mode),
                "budget_mode": str(budget_mode),
                "budget_multiplier": float(budget_multiplier),
                "target": str(target),
                "n_examples": int(len(subset)),
                "valid_n": valid_n,
                "valid_pct": 100.0 * valid_n / len(subset),
                "motif_survived_n": survived_n,
                "motif_survived_pct_of_valid": 100.0 * survived_n / valid_n
                if valid_n
                else 0.0,
                "motif_survived_pct_of_examples": 100.0 * survived_n / len(subset),
                "edge_precision_mean": float(subset["edge_precision"].mean()),
                "edge_recall_mean": float(subset["edge_recall"].mean()),
                "edge_f1_mean": float(subset["edge_f1"].mean()),
                "extra_bonds_mean": float(subset["extra_bonds"].mean()),
                "missing_bonds_mean": float(subset["missing_bonds"].mean()),
                "exact_edge_pair_match_pct": 100.0
                * float(subset["exact_edge_pair_match"].mean()),
                "budget_k_median": float(subset["budget_k"].median()),
                "rejected_true_bond_mean": float(subset["rejected_true_bond"].mean()),
                "rejected_true_aromatic_bond_mean": float(
                    subset["rejected_true_aromatic_bond"].mean()
                ),
            }
        )
    target_summary = pd.DataFrame(target_rows)

    global_rows: List[Dict[str, Any]] = []
    hard_set = set(str(value) for value in hard_motifs)
    for keys, subset in per_molecule.groupby(group_columns, sort=False):
        threshold, decode_mode, budget_mode, budget_multiplier = keys
        valid_n = int(subset["valid"].sum())
        survived_n = int(subset["motif_survived"].sum())
        hard = subset[subset["target"].isin(hard_set)]
        hard_valid = int(hard["valid"].sum()) if len(hard) else 0
        hard_survived = int(hard["motif_survived"].sum()) if len(hard) else 0
        global_rows.append(
            {
                "threshold": float(threshold),
                "decode_mode": str(decode_mode),
                "budget_mode": str(budget_mode),
                "budget_multiplier": float(budget_multiplier),
                "n_examples": int(len(subset)),
                "valid_pct": 100.0 * valid_n / len(subset),
                "motif_survived_pct_of_valid": 100.0 * survived_n / valid_n
                if valid_n
                else 0.0,
                "motif_survived_pct_of_examples": 100.0 * survived_n / len(subset),
                "hard_motif_survived_pct_of_valid": 100.0 * hard_survived / hard_valid
                if hard_valid
                else 0.0,
                "hard_motif_survived_pct_of_examples": 100.0 * hard_survived / len(hard)
                if len(hard)
                else 0.0,
                "edge_precision_mean": float(subset["edge_precision"].mean()),
                "edge_recall_mean": float(subset["edge_recall"].mean()),
                "edge_f1_mean": float(subset["edge_f1"].mean()),
                "extra_bonds_mean": float(subset["extra_bonds"].mean()),
                "missing_bonds_mean": float(subset["missing_bonds"].mean()),
                "exact_edge_pair_match_pct": 100.0
                * float(subset["exact_edge_pair_match"].mean()),
                "budget_k_median": float(subset["budget_k"].median()),
                "rejected_true_bond_mean": float(subset["rejected_true_bond"].mean()),
                "rejected_true_aromatic_bond_mean": float(
                    subset["rejected_true_aromatic_bond"].mean()
                ),
            }
        )
    global_summary = pd.DataFrame(global_rows)
    # Preserve the original pipeline ranking for auditability.
    global_summary["original_rank_score"] = (
        global_summary["motif_survived_pct_of_valid"]
        + 0.50 * global_summary["hard_motif_survived_pct_of_valid"]
        + 20.0 * global_summary["edge_f1_mean"]
        - global_summary["extra_bonds_mean"]
        - 1.5 * global_summary["missing_bonds_mean"]
    )
    global_summary["eligible_for_production"] = (
        global_summary["budget_mode"] != "true_bond_count"
    ) & (global_summary["valid_pct"] >= float(minimum_valid_pct))
    global_summary = global_summary.sort_values(
        [
            "eligible_for_production",
            "original_rank_score",
            "motif_survived_pct_of_examples",
            "edge_f1_mean",
        ],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    eligible = global_summary[global_summary["eligible_for_production"]].copy()
    if eligible.empty:
        raise RuntimeError(
            "No practical decoder setting passed the production validity constraint."
        )
    selected = eligible.iloc[[0]].copy()

    best_target_rows: List[Dict[str, Any]] = []
    for target, subset in target_summary.groupby("target", sort=False):
        practical = subset[subset["budget_mode"] != "true_bond_count"].copy()
        ranked = practical.sort_values(
            [
                "motif_survived_pct_of_examples",
                "edge_f1_mean",
                "edge_recall_mean",
                "extra_bonds_mean",
            ],
            ascending=[False, False, False, True],
        )
        best_target_rows.append(ranked.iloc[0].to_dict())
    best_by_target = pd.DataFrame(best_target_rows)
    return target_summary, global_summary, selected, best_by_target
