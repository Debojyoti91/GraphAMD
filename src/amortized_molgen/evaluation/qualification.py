"""Module 21 chemical acceptance and request-wise deduplication."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from amortized_molgen.chemistry import preprocessing
from amortized_molgen.generation import patched_decoder

MIN_QED = 0.25


def scaffold_smiles(molecule: Chem.Mol) -> Optional[str]:
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def descriptor_dict(molecule: Chem.Mol) -> Dict[str, float]:
    try:
        return {
            "MW": float(Descriptors.MolWt(molecule)),
            "LogP": float(Descriptors.MolLogP(molecule)),
            "HBD": float(rdMolDescriptors.CalcNumHBD(molecule)),
            "HBA": float(rdMolDescriptors.CalcNumHBA(molecule)),
            "qed": float(QED.qed(molecule)),
        }
    except Exception:
        return {}


def empty_score(reason: str) -> Dict[str, Any]:
    return {
        "decode_reason": reason,
        "smiles": "",
        "scaffold": "",
        "valid": 0.0,
        "tier1": 0.0,
        "novel": 0.0,
        "quality": 0.0,
        "scaffold_novel": 0.0,
        "tier3": 0.0,
        "qed": 0.0,
        "MW": np.nan,
        "LogP": np.nan,
        "HBD": np.nan,
        "HBA": np.nan,
    }


def score_decoded_molecule(
    molecule: Optional[Chem.Mol],
    reason: str,
    target: str,
    reference: Mapping[str, Any],
    decoder_module: Any = patched_decoder,
    preprocessing_module: Any = preprocessing,
) -> Dict[str, Any]:
    if molecule is None:
        return empty_score(str(reason))
    smiles = decoder_module.canonical_decoded_smiles(molecule)
    if smiles is None:
        return empty_score("canonicalization_failed")
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None:
        return empty_score("canonical_parse_failed")
    standardized, standardize_reason, _ = preprocessing_module.standardize_mol(
        parsed, "cleanup_parent_uncharge"
    )
    if standardized is None or standardize_reason != "ok":
        return empty_score(f"standardization_{standardize_reason}")
    descriptors = descriptor_dict(standardized)
    if not descriptors:
        return empty_score("descriptor_failure")
    labels = preprocessing_module.motif_labels_from_summary(
        preprocessing_module.motif_summary_from_mol(standardized)
    )
    target_hit = bool(labels[target])
    exact_novel = smiles not in reference["source_smiles"]
    scaffold = scaffold_smiles(standardized)
    scaffold_novel = bool(
        scaffold is not None and scaffold not in reference["source_scaffolds"]
    )
    ro5 = bool(
        descriptors["MW"] <= 500.0
        and descriptors["LogP"] <= 5.0
        and descriptors["HBD"] <= 5.0
        and descriptors["HBA"] <= 10.0
    )
    quality = bool(ro5 and descriptors["qed"] >= MIN_QED)
    tier3 = bool(target_hit and exact_novel and quality)
    return {
        "decode_reason": str(reason),
        "smiles": smiles,
        "scaffold": scaffold or "",
        "valid": 1.0,
        "tier1": float(target_hit),
        "novel": float(exact_novel),
        "quality": float(quality),
        "scaffold_novel": float(scaffold_novel),
        "tier3": float(tier3),
        **descriptors,
    }


def mark_unique_tiers(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    for column in (
        "is_unique_within_method_target",
        "unique_tier1",
        "unique_tier2",
        "unique_tier3",
    ):
        if column in result.columns:
            result = result.drop(columns=column)
    result["is_unique_within_method_target"] = False
    valid = result[result["valid"] > 0.5]
    unique_indices = valid.drop_duplicates(["method", "target", "smiles"]).index
    result.loc[unique_indices, "is_unique_within_method_target"] = True
    result["unique_tier1"] = (
        (result["tier1"] > 0.5) & result["is_unique_within_method_target"]
    ).astype(float)
    result["unique_tier2"] = (
        (result["tier1"] > 0.5)
        & (result["novel"] > 0.5)
        & result["is_unique_within_method_target"]
    ).astype(float)
    result["unique_tier3"] = (
        (result["tier3"] > 0.5) & result["is_unique_within_method_target"]
    ).astype(float)
    return result
