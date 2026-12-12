from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdmolops

from amortized_molgen.chemistry.preprocessing import (
    canonical_smiles,
    motif_labels_from_summary,
    motif_summary_from_mol,
    standardize_mol,
)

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

VALENCE_LIMITS: Dict[str, float] = {
    "C": 4.0,
    "N": 3.0,
    "O": 2.0,
    "S": 6.0,
    "F": 1.0,
    "Cl": 1.0,
    "Br": 1.0,
    "I": 1.0,
    "P": 5.0,
    "B": 3.0,
    "Si": 4.0,
}
BOND_ORDER_OLD: Dict[int, float] = {1: 1.0, 2: 2.0, 3: 3.0, 4: 1.5}
BOND_ORDER_PATCHED: Dict[int, float] = {1: 1.0, 2: 2.0, 3: 3.0, 4: 1.0}
DECODE_MODES: Tuple[str, ...] = (
    "old_strict_arom15",
    "patched_arom1",
    "patched_arom1_ringfirst",
    "patched_arom1_ringfirst_repair",
)


@dataclass(frozen=True)
class PatchedDecoderConfig:
    threshold: float = 0.35
    require_real_prob_beats_no_bond: bool = True
    max_bonds_considered_per_atom: int = 6
    relaxed_repair: bool = False
    min_atoms: int = 3
    standardization_policy: str = "cleanup_parent_uncharge"
    extra_valence_limits: Optional[Mapping[str, float]] = None


def _standardize_decoded(
    mol: Chem.Mol, policy: str = "cleanup_parent_uncharge"
) -> Optional[Chem.Mol]:
    standardized, reason, _ = standardize_mol(mol, policy)
    return standardized if reason == "ok" else None


def canonical_decoded_smiles(mol: Optional[Chem.Mol]) -> Optional[str]:
    if mol is None:
        return None
    standardized = _standardize_decoded(mol)
    if standardized is None:
        return None
    return canonical_smiles(standardized, isomeric=False)


def target_hit(mol: Optional[Chem.Mol], target: str) -> bool:
    if mol is None:
        return False
    standardized = _standardize_decoded(mol)
    if standardized is None:
        return False
    labels = motif_labels_from_summary(motif_summary_from_mol(standardized))
    if target not in labels:
        raise KeyError(f"Unknown motif target: {target}")
    return bool(labels[target])


def true_atom_indices(features: np.ndarray, pad_index: int = 0) -> List[int]:
    atom_idx = np.argmax(features, axis=-1)
    return [i for i, value in enumerate(atom_idx) if int(value) != int(pad_index)]


def true_typed_edges(
    adjacency: np.ndarray,
    features: np.ndarray,
    pad_index: int = 0,
) -> Set[Tuple[int, int, int]]:
    atoms = true_atom_indices(features, pad_index=pad_index)
    edges: Set[Tuple[int, int, int]] = set()
    for position, i in enumerate(atoms):
        for j in atoms[position + 1 :]:
            channel = int(np.argmax(adjacency[i, j, :]))
            if channel != 0:
                edges.add((int(i), int(j), channel))
    return edges


def selected_pair_edges(
    selected_edges: Set[Tuple[int, int, int]],
) -> Set[Tuple[int, int]]:
    return {(min(i, j), max(i, j)) for i, j, _ in selected_edges}


def edge_metrics(
    selected_edges: Set[Tuple[int, int, int]],
    adjacency: np.ndarray,
    features: np.ndarray,
    pad_index: int = 0,
) -> Dict[str, float | bool]:
    true_pairs = {
        (i, j) for i, j, _ in true_typed_edges(adjacency, features, pad_index)
    }
    predicted_pairs = selected_pair_edges(selected_edges)
    true_positive = len(true_pairs & predicted_pairs)
    false_positive = len(predicted_pairs - true_pairs)
    false_negative = len(true_pairs - predicted_pairs)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "edge_tp": float(true_positive),
        "edge_fp": float(false_positive),
        "edge_fn": float(false_negative),
        "edge_precision": float(precision),
        "edge_recall": float(recall),
        "edge_f1": float(f1),
        "extra_bonds": float(false_positive),
        "missing_bonds": float(false_negative),
        "true_bond_count": float(len(true_pairs)),
        "pred_bond_count": float(len(predicted_pairs)),
        "exact_edge_pair_match": bool(false_positive == 0 and false_negative == 0),
    }


def max_valence_for_symbol(symbol: str) -> float:
    return VALENCE_LIMITS.get(symbol, 4.0)


def _sanitize_flag_name(value: Any) -> str:
    try:
        return str(value)
    except Exception:
        return f"sanitize_flag_{value}"


def _demote_aromatic_and_sanitize(mol: Chem.Mol) -> Tuple[Optional[Chem.Mol], str]:
    try:
        rw = Chem.RWMol(mol)
        for bond in rw.GetBonds():
            if bond.GetBondType() == Chem.BondType.AROMATIC:
                bond.SetBondType(Chem.BondType.SINGLE)
                bond.SetIsAromatic(False)
        for atom in rw.GetAtoms():
            atom.SetIsAromatic(False)
        candidate = rw.GetMol()
        error = rdmolops.SanitizeMol(candidate, catchErrors=True)
        if int(error) != 0:
            return (
                None,
                f"sanitize_failed_after_aromatic_demote:{_sanitize_flag_name(int(error))}",
            )
        candidate = _standardize_decoded(candidate)
        if candidate is None:
            return None, "standardize_failed_after_aromatic_demote"
        return candidate, "ok_after_aromatic_demote"
    except Exception:
        return None, "aromatic_demote_exception"


def channel_to_bond_type(channel: int):
    return {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }.get(int(channel), Chem.BondType.SINGLE)


def _shortest_path_len(
    selected_pairs: Set[Tuple[int, int]],
    start: int,
    goal: int,
    max_depth: int = 7,
) -> Optional[int]:
    if start == goal:
        return 0
    graph: Dict[int, List[int]] = defaultdict(list)
    for first, second in selected_pairs:
        graph[first].append(second)
        graph[second].append(first)
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for neighbor in graph[node]:
            if neighbor == goal:
                return depth + 1
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, depth + 1))
    return None


def candidate_would_close_small_ring(
    selected_edges: Set[Tuple[int, int, int]],
    i: int,
    j: int,
) -> bool:
    distance = _shortest_path_len(
        selected_pair_edges(selected_edges), i, j, max_depth=7
    )
    return distance is not None and 2 <= distance <= 7


def extract_candidates(
    adjacency_probability: np.ndarray,
    feature_probability: np.ndarray,
    *,
    pad_index: int,
    unknown_index: int,
    config: PatchedDecoderConfig,
) -> List[Dict[str, Any]]:
    atom_idx = np.argmax(feature_probability, axis=-1)
    used = [
        i
        for i, value in enumerate(atom_idx)
        if int(value) not in (int(pad_index), int(unknown_index))
    ]
    candidates: List[Dict[str, Any]] = []
    for position, i in enumerate(used):
        for j in used[position + 1 :]:
            probabilities = adjacency_probability[i, j, :]
            no_bond_probability = float(probabilities[0])
            best_real = int(np.argmax(probabilities[1:])) + 1
            best_real_probability = float(probabilities[best_real])
            if (
                config.require_real_prob_beats_no_bond
                and best_real_probability <= no_bond_probability
            ):
                continue
            if best_real_probability < float(config.threshold):
                continue
            candidates.append(
                {
                    "prob": best_real_probability,
                    "no_bond_prob": no_bond_probability,
                    "i": int(i),
                    "j": int(j),
                    "ch": int(best_real),
                }
            )
    return candidates


def candidate_sort_key(candidate: Mapping[str, Any], mode: str) -> Tuple[int, float]:
    if mode in ("patched_arom1_ringfirst", "patched_arom1_ringfirst_repair"):
        return (1 if int(candidate["ch"]) == 4 else 0, float(candidate["prob"]))
    return (0, float(candidate["prob"]))


def _build_atom_skeleton(
    feature_probability: np.ndarray,
    *,
    atom_types: Sequence[str],
    pad_index: int,
    unknown_index: int,
    min_atoms: int = 3,
):
    atom_idx = np.argmax(feature_probability, axis=-1)
    used = [i for i, value in enumerate(atom_idx) if int(value) != int(pad_index)]
    if len(used) < min_atoms:
        return None, {}, {}, "too_few_atoms"
    rw = Chem.RWMol()
    old_to_new: Dict[int, int] = {}
    old_symbols: Dict[int, str] = {}
    for old_idx in used:
        atom_type_idx = int(atom_idx[old_idx])
        symbol = atom_types[atom_type_idx] if atom_type_idx < len(atom_types) else "UNK"
        if symbol in ("PAD", "UNK") or atom_type_idx == int(unknown_index):
            continue
        try:
            new_idx = rw.AddAtom(Chem.Atom(symbol))
            old_to_new[int(old_idx)] = int(new_idx)
            old_symbols[int(old_idx)] = str(symbol)
        except Exception:
            continue
    if len(old_to_new) < min_atoms:
        return None, {}, {}, "too_few_valid_atoms"
    return rw, old_to_new, old_symbols, "ok"


def _can_add_bond_prefilter(
    ni: int,
    nj: int,
    channel: int,
    new_symbols: Mapping[int, str],
    used_valence: Mapping[int, float],
    added_per_atom: Mapping[int, int],
    aromatic_degree: Mapping[int, int],
    bond_orders: Mapping[int, float],
    mode: str,
    stats: Counter,
    config: PatchedDecoderConfig,
) -> Tuple[bool, str]:
    order = float(bond_orders.get(channel, 1.0))
    first_symbol = new_symbols.get(ni, "C")
    second_symbol = new_symbols.get(nj, "C")
    if int(added_per_atom[ni]) >= int(config.max_bonds_considered_per_atom):
        stats["reject_degree_cap"] += 1
        return False, "degree_cap"
    if int(added_per_atom[nj]) >= int(config.max_bonds_considered_per_atom):
        stats["reject_degree_cap"] += 1
        return False, "degree_cap"
    if mode.startswith("patched") and channel == 4:
        if int(aromatic_degree[ni]) >= 3 or int(aromatic_degree[nj]) >= 3:
            stats["reject_aromatic_degree_cap"] += 1
            return False, "aromatic_degree_cap"
    extra_limits = config.extra_valence_limits or {}
    first_limit = extra_limits.get(first_symbol, max_valence_for_symbol(first_symbol))
    second_limit = extra_limits.get(second_symbol, max_valence_for_symbol(second_symbol))
    if float(used_valence[ni]) + order > first_limit + 1.0e-6:
        stats["reject_valence"] += 1
        return False, "valence"
    if float(used_valence[nj]) + order > second_limit + 1.0e-6:
        stats["reject_valence"] += 1
        return False, "valence"
    return True, "ok"


def _add_bond(rw: Chem.RWMol, ni: int, nj: int, channel: int) -> None:
    rw.AddBond(ni, nj, channel_to_bond_type(channel))
    if channel == 4:
        rw.GetAtomWithIdx(ni).SetIsAromatic(True)
        rw.GetAtomWithIdx(nj).SetIsAromatic(True)
        bond = rw.GetBondBetweenAtoms(ni, nj)
        if bond is not None:
            bond.SetIsAromatic(True)


def _sanitize_largest_fragment(
    rw: Chem.RWMol, min_atoms: int = 3, policy: str = "cleanup_parent_uncharge"
) -> Tuple[Optional[Chem.Mol], str]:
    try:
        mol = rw.GetMol()
        error = rdmolops.SanitizeMol(mol, catchErrors=True)
        if int(error) != 0:
            problem_names: List[str] = []
            try:
                problem_names = [
                    type(problem).__name__
                    for problem in rdmolops.DetectChemistryProblems(mol)
                ]
            except Exception:
                pass
            fixed, fallback_reason = _demote_aromatic_and_sanitize(mol)
            if fixed is None:
                reason = f"sanitize_failed:{_sanitize_flag_name(int(error))}"
                if problem_names:
                    reason += ":" + "|".join(problem_names)
                reason += ":" + fallback_reason
                return None, reason
            mol = fixed
        mol = _standardize_decoded(mol, policy)
        if mol is None:
            return None, "standardize_failed"
        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not fragments:
            return None, "no_fragment"
        mol = max(fragments, key=lambda item: item.GetNumAtoms())
        mol = _standardize_decoded(mol, policy)
        if mol is None:
            return None, "largest_fragment_standardize_failed"
        if mol.GetNumAtoms() < min_atoms:
            return None, "too_small_after_fragment"
        return mol, "ok"
    except Exception as exc:
        return None, f"sanitize_exception:{type(exc).__name__}"


def decode_graph_probabilities(
    adjacency_probability: np.ndarray,
    feature_probability: np.ndarray,
    *,
    mode: str,
    atom_types: Sequence[str],
    pad_index: int = 0,
    unknown_index: Optional[int] = None,
    true_edges: Optional[Set[Tuple[int, int, int]]] = None,
    config: Optional[PatchedDecoderConfig] = None,
) -> Tuple[Optional[Chem.Mol], str, Set[Tuple[int, int, int]], Counter]:
    if mode not in DECODE_MODES:
        raise ValueError(f"Unknown decode mode: {mode}")
    config = config or PatchedDecoderConfig()
    if unknown_index is None:
        unknown_index = (
            atom_types.index("UNK") if "UNK" in atom_types else len(atom_types) - 1
        )
    stats: Counter = Counter()
    true_edges = true_edges or set()
    true_pairs = {(i, j) for i, j, _ in true_edges}
    true_aromatic_pairs = {(i, j) for i, j, channel in true_edges if channel == 4}

    rw, old_to_new, old_symbols, reason = _build_atom_skeleton(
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
    candidates = extract_candidates(
        adjacency_probability,
        feature_probability,
        pad_index=pad_index,
        unknown_index=unknown_index,
        config=config,
    )
    stats["candidate_count"] = len(candidates)
    stats["true_bond_count"] = len(true_pairs)
    stats["true_aromatic_bond_count"] = len(true_aromatic_pairs)
    bond_orders = BOND_ORDER_OLD if mode == "old_strict_arom15" else BOND_ORDER_PATCHED
    candidates = sorted(
        candidates, key=lambda item: candidate_sort_key(item, mode), reverse=True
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
            accepted, reject_reason = _can_add_bond_prefilter(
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
            _add_bond(rw, ni, nj, channel)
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
            closes_ring = candidate_would_close_small_ring(selected, i, j)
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
            attempt(candidate, repair=True, relaxed=bool(config.relaxed_repair))

    stats["selected_bond_count"] = len(selected)
    molecule, final_reason = _sanitize_largest_fragment(
        rw, config.min_atoms, config.standardization_policy
    )
    stats["sanitize_ok_final" if molecule is not None else "sanitize_failed_final"] += 1
    return molecule, final_reason, selected, stats


def summarize_decoder_audit(
    per_molecule: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if per_molecule.empty:
        raise ValueError("Cannot summarize an empty decoder audit.")
    summary_rows: List[Dict[str, Any]] = []
    for (threshold, mode, target), subset in per_molecule.groupby(
        ["threshold", "decode_mode", "target"], sort=False
    ):
        valid_n = int(subset["valid"].sum())
        survived_n = int(subset["motif_survived"].sum())
        summary_rows.append(
            {
                "threshold": float(threshold),
                "decode_mode": str(mode),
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
                "rejected_true_bond_mean": float(subset["rejected_true_bond"].mean()),
                "rejected_true_aromatic_bond_mean": float(
                    subset["rejected_true_aromatic_bond"].mean()
                ),
                "candidate_true_bond_mean": float(subset["candidate_true_bond"].mean()),
                "candidate_true_aromatic_bond_mean": float(
                    subset["candidate_true_aromatic_bond"].mean()
                ),
                "repair_added_true_bond_mean": float(
                    subset["repair_added_true_bond"].mean()
                ),
                "repair_added_true_aromatic_bond_mean": float(
                    subset["repair_added_true_aromatic_bond"].mean()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)

    global_rows: List[Dict[str, Any]] = []
    for (threshold, mode), subset in per_molecule.groupby(
        ["threshold", "decode_mode"], sort=False
    ):
        valid_n = int(subset["valid"].sum())
        survived_n = int(subset["motif_survived"].sum())
        global_rows.append(
            {
                "threshold": float(threshold),
                "decode_mode": str(mode),
                "n_examples": int(len(subset)),
                "valid_pct": 100.0 * valid_n / len(subset),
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
                "rejected_true_bond_mean": float(subset["rejected_true_bond"].mean()),
                "rejected_true_aromatic_bond_mean": float(
                    subset["rejected_true_aromatic_bond"].mean()
                ),
                "repair_added_true_bond_mean": float(
                    subset["repair_added_true_bond"].mean()
                ),
                "repair_added_true_aromatic_bond_mean": float(
                    subset["repair_added_true_aromatic_bond"].mean()
                ),
            }
        )
    global_summary = (
        pd.DataFrame(global_rows)
        .sort_values(
            ["motif_survived_pct_of_valid", "edge_recall_mean", "edge_f1_mean"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )

    diagnostic_columns = [
        column
        for column in per_molecule.columns
        if column.startswith("rejected_")
        or column.startswith("reject_")
        or column.startswith("repair_")
        or column.startswith("candidate_true")
    ]
    rejection_rows: List[Dict[str, Any]] = []
    for (threshold, mode, target), subset in per_molecule.groupby(
        ["threshold", "decode_mode", "target"], sort=False
    ):
        for column in diagnostic_columns:
            rejection_rows.append(
                {
                    "threshold": float(threshold),
                    "decode_mode": str(mode),
                    "target": str(target),
                    "stat": str(column),
                    "mean_per_molecule": float(subset[column].mean()),
                    "sum": float(subset[column].sum()),
                }
            )
    return summary, global_summary, pd.DataFrame(rejection_rows)
