"""Module 25 evaluation, adaptation reward, and benchmark statistics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

from amortized_molgen.chemistry import preprocessing
from amortized_molgen.evaluation.qualification import MIN_QED, scaffold_smiles
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES


def descriptor_dict(molecule) -> Dict[str, float]:
    try:
        return {
            "MW": float(Descriptors.MolWt(molecule)),
            "LogP": float(Descriptors.MolLogP(molecule)),
            "TPSA": float(rdMolDescriptors.CalcTPSA(molecule)),
            "HBD": float(rdMolDescriptors.CalcNumHBD(molecule)),
            "HBA": float(rdMolDescriptors.CalcNumHBA(molecule)),
            "RotB": float(rdMolDescriptors.CalcNumRotatableBonds(molecule)),
            "RingCount": float(rdMolDescriptors.CalcNumRings(molecule)),
            "HeavyAtomCount": float(molecule.GetNumHeavyAtoms()),
            "qed": float(QED.qed(molecule)),
        }
    except Exception:
        return {}


def motif_progress_from_labels(labels: Mapping[str, Any], target: str) -> float:
    """Uniform exact-target reward component used only during REINVENT4 adaptation."""
    return float(bool(labels[target]))


def evaluate_smiles(
    raw_smiles: Any,
    *,
    source_smiles: set[str],
    target: str,
    method: str,
    attempt_index: int,
) -> Dict[str, Any]:
    raw = (
        ""
        if raw_smiles is None
        or (isinstance(raw_smiles, float) and math.isnan(raw_smiles))
        else str(raw_smiles).strip()
    )
    base: Dict[str, Any] = {
        "method": method,
        "attempt_index": int(attempt_index),
        "target": target,
        "raw_smiles": raw,
        "standardized_smiles": "",
        "scaffold": "",
        "valid": False,
        "graph_eligible": False,
        "target_motif_hit": False,
        "exact_smiles_novel_vs_source": False,
        "ro5_ok": False,
        "quality_ok": False,
        "tier3_final_passing_exact_novel": False,
        "motif_progress": 0.0,
        "shaped_reward": 0.0,
        "failure_reason": "",
    }
    for motif in MOTIF_NAMES:
        base[f"has_{motif}"] = False
    for key in (
        "MW",
        "LogP",
        "TPSA",
        "HBD",
        "HBA",
        "RotB",
        "RingCount",
        "HeavyAtomCount",
        "qed",
    ):
        base[key] = 0.0

    if not raw:
        base["failure_reason"] = "empty_smiles"
        return base
    molecule = Chem.MolFromSmiles(raw, sanitize=True)
    if molecule is None:
        base["failure_reason"] = "parse_failed"
        return base
    standardized, status, _ = preprocessing.standardize_mol(
        molecule, "cleanup_parent_uncharge"
    )
    if standardized is None or status != "ok":
        base["failure_reason"] = f"standardization_{status}"
        return base
    canonical = Chem.MolToSmiles(
        standardized, canonical=True, isomericSmiles=False, kekuleSmiles=False
    )
    if not canonical:
        base["failure_reason"] = "canonicalization_failed"
        return base

    eligible, reason, unsupported_atoms, unsupported_bonds = (
        preprocessing.graph_eligibility(
            standardized, preprocessing.PreprocessingConfig()
        )
    )
    if not eligible:
        base["standardized_smiles"] = canonical
        base["failure_reason"] = (
            f"graph_ineligible:{reason}:atoms={unsupported_atoms}:bonds={unsupported_bonds}"
        )
        return base

    descriptors = descriptor_dict(standardized)
    if not descriptors:
        base["standardized_smiles"] = canonical
        base["failure_reason"] = "descriptor_failed"
        return base
    labels = preprocessing.motif_labels_from_summary(
        preprocessing.motif_summary_from_mol(standardized)
    )
    target_hit = bool(labels[target])
    exact_novel = canonical not in source_smiles
    ro5_ok = bool(
        descriptors["MW"] <= 500.0
        and descriptors["LogP"] <= 5.0
        and descriptors["HBD"] <= 5.0
        and descriptors["HBA"] <= 10.0
    )
    quality_ok = bool(ro5_ok and descriptors["qed"] >= MIN_QED)
    tier3 = bool(target_hit and exact_novel and quality_ok)

    # Dense target-specific curriculum reward is used only for REINVENT4 adaptation.
    # Strict Tier-3 remains unchanged and is used only for final evaluation.
    motif_progress = motif_progress_from_labels(labels, target)
    shaped_reward = float(
        0.65 * motif_progress
        + 0.10 * float(exact_novel)
        + 0.10 * float(ro5_ok)
        + 0.15 * float(descriptors["qed"])
    )
    shaped_reward = min(1.0, max(0.0, shaped_reward))

    base.update(
        {
            "standardized_smiles": canonical,
            "scaffold": scaffold_smiles(standardized) or "",
            "valid": True,
            "graph_eligible": True,
            "target_motif_hit": target_hit,
            "exact_smiles_novel_vs_source": exact_novel,
            "ro5_ok": ro5_ok,
            "quality_ok": quality_ok,
            "tier3_final_passing_exact_novel": tier3,
            "motif_progress": float(motif_progress),
            "shaped_reward": shaped_reward,
            "failure_reason": "ok",
        }
    )
    for motif in MOTIF_NAMES:
        base[f"has_{motif}"] = bool(labels[motif])
    base.update(descriptors)
    return base


def exact_two_sided_sign_test_pvalue(
    values: Sequence[float], tolerance: float = 1.0e-12
) -> float:
    positives = sum(float(value) > tolerance for value in values)
    negatives = sum(float(value) < -tolerance for value in values)
    n = positives + negatives
    if n == 0:
        return 1.0
    k = min(positives, negatives)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return float(min(1.0, 2.0 * tail))


def hierarchical_bootstrap_mean_ci(
    frame,
    *,
    value_column: str,
    n_bootstrap: int = 20_000,
    random_seed: int = 20260724,
) -> Tuple[float, float]:
    """Resample benchmark seeds, then motif tasks within each sampled seed."""
    if frame.empty:
        return (float("nan"), float("nan"))
    grouped = {
        int(seed): subset[value_column].dropna().to_numpy(dtype=float)
        for seed, subset in frame.groupby("seed", sort=True)
    }
    if not grouped or any(len(values) == 0 for values in grouped.values()):
        return (float("nan"), float("nan"))
    seed_values = np.asarray(sorted(grouped), dtype=int)
    rng = np.random.default_rng(random_seed)
    estimates = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sampled_seeds = rng.choice(seed_values, size=len(seed_values), replace=True)
        sampled_values: List[float] = []
        for seed in sampled_seeds:
            values = grouped[int(seed)]
            sampled_values.extend(
                rng.choice(values, size=len(values), replace=True)
                .astype(float)
                .tolist()
            )
        estimates[index] = float(np.mean(sampled_values))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)
