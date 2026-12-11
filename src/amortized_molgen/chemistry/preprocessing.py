# -*- coding: utf-8 -*-
"""
Deterministic preprocessing and motif-label audit for the ZINC multi-motif CVAE.

Scope of this step
------------------
This script performs only:
  1. SMILES parsing and explicit molecular standardization.
  2. Canonical identity construction and deterministic deduplication.
  3. Chemically explicit motif annotation.
  4. Fixed-vocabulary graph featurization.
  5. Audit/manifest output and round-trip validation.

It intentionally does NOT perform:
  - class balancing or oversampling,
  - rare-class weighting,
  - train/validation/test splitting,
  - threshold selection,
  - model training or generation.

Those operations belong to later modules and must not alter the base dataset.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, QED, rdMolDescriptors, rdmolops
from rdkit.Chem.MolStandardize import rdMolStandardize


# =============================================================================
# 1. User-editable configuration
# =============================================================================


@dataclass(frozen=True)
class PreprocessingConfig:
    # Input and output locations for preprocessing.
    data_csv: str = "zinc_ring_descriptors.csv"
    smiles_col: str = "smiles"
    out_dir: str = "preprocessing-output"

    # Debugging only. None means use the complete CSV.
    max_rows: Optional[int] = None
    progress_every: int = 5000

    # The default reproduces the intended old standardization sequence, but it is
    # now explicit, versioned, audited, and never silently skipped.
    # Allowed values:
    #   "preserve"                  : sanitize only
    #   "cleanup"                   : RDKit Cleanup
    #   "cleanup_parent"            : Cleanup + FragmentParent
    #   "cleanup_parent_uncharge"   : Cleanup + FragmentParent + Uncharger
    standardization_policy: str = "cleanup_parent_uncharge"

    # The graph model does not encode stereochemistry. Therefore graph identity
    # deliberately uses non-isomeric canonical SMILES, while isomeric SMILES are
    # retained in the audit table for provenance.
    graph_identity_ignores_stereo: bool = True

    # Fixed graph vocabulary. Molecules outside it are retained in the audit table
    # but excluded from graph arrays; they are never silently mapped to UNK.
    min_atoms: int = 3
    max_atoms: int = 37
    atom_types: Tuple[str, ...] = (
        "PAD",
        "C",
        "N",
        "O",
        "S",
        "F",
        "Cl",
        "Br",
        "I",
        "P",
        "B",
        "Si",
        "UNK",
    )
    bond_channels: Tuple[str, ...] = (
        "NO_BOND",
        "SINGLE",
        "DOUBLE",
        "TRIPLE",
        "AROMATIC",
    )
    reject_unsupported_atoms: bool = True
    reject_unsupported_bonds: bool = True

    # Save all graph-eligible unique molecules. Motif-positive selection is stored
    # as a Boolean/index and is applied later, not during preprocessing.
    save_graph_arrays: bool = True


_DEFAULT_CONFIG = PreprocessingConfig()


def validate_config(cfg: PreprocessingConfig) -> None:
    """Reject interface-changing vocabulary edits in preprocessing schema v1."""
    if tuple(cfg.atom_types) != ATOM_TYPES:
        raise ValueError(
            "atom_types is frozen for preprocessing schema v1. "
            f"Expected {ATOM_TYPES}, received {tuple(cfg.atom_types)}"
        )
    if tuple(cfg.bond_channels) != BOND_CHANNELS:
        raise ValueError(
            "bond_channels is frozen for preprocessing schema v1. "
            f"Expected {BOND_CHANNELS}, received {tuple(cfg.bond_channels)}"
        )
    if cfg.min_atoms < 1:
        raise ValueError("min_atoms must be >= 1")
    if cfg.max_atoms < cfg.min_atoms:
        raise ValueError("max_atoms must be >= min_atoms")


# =============================================================================
# 2. Stable vocabulary and motif definitions
# =============================================================================

# The ordering is part of the package/model interface. Do not reorder it silently.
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
MOTIF_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(MOTIF_NAMES)}

# Project definitions. Broad n_rich is retained so the dataset is not made
# unnecessarily restrictive. strict_n_rich is a separate target.
N_RICH_MIN_TOTAL_N = 2
STRICT_N_RICH_MIN_TOTAL_N = 2
STRICT_N_RICH_MIN_AROMATIC_N = 1

ATOM_TYPES: Tuple[str, ...] = _DEFAULT_CONFIG.atom_types
ATOM_TO_IDX: Dict[str, int] = {symbol: i for i, symbol in enumerate(ATOM_TYPES)}
PAD_IDX = ATOM_TO_IDX["PAD"]
UNK_IDX = ATOM_TO_IDX["UNK"]

BOND_CHANNELS: Tuple[str, ...] = _DEFAULT_CONFIG.bond_channels
BOND_TYPE_TO_CHANNEL: Mapping[Chem.BondType, int] = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}


# =============================================================================
# 3. General utilities
# =============================================================================


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_hash(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def count_fragments(mol: Chem.Mol) -> int:
    return len(Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False))


def total_formal_charge(mol: Chem.Mol) -> int:
    return int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms()))


# =============================================================================
# 4. Parsing and explicit standardization
# =============================================================================


def parse_smiles(value: Any) -> Tuple[Optional[Chem.Mol], str, Optional[str]]:
    """Parse one SMILES without converting missing values into the string 'nan'."""
    if value is None or pd.isna(value):
        return None, "missing_smiles", None

    smiles = str(value).strip()
    if not smiles:
        return None, "empty_smiles", None

    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=True)
    except Exception as exc:
        return None, f"parse_exception:{type(exc).__name__}", smiles

    if mol is None:
        return None, "parse_failed", smiles

    return mol, "ok", smiles


def standardize_mol(
    mol: Chem.Mol,
    policy: str,
) -> Tuple[Optional[Chem.Mol], str, List[str]]:
    """Apply one explicit policy; requested steps are never silently skipped."""
    allowed = {"preserve", "cleanup", "cleanup_parent", "cleanup_parent_uncharge"}
    if policy not in allowed:
        raise ValueError(
            f"Unknown standardization_policy={policy!r}; allowed={sorted(allowed)}"
        )

    current = Chem.Mol(mol)
    applied: List[str] = []
    current_step = "sanitize_only"
    try:
        if policy in {"cleanup", "cleanup_parent", "cleanup_parent_uncharge"}:
            current_step = "cleanup"
            current = rdMolStandardize.Cleanup(current)
            if current is None:
                return None, "cleanup_returned_none", applied
            applied.append("cleanup")

        if policy in {"cleanup_parent", "cleanup_parent_uncharge"}:
            current_step = "fragment_parent"
            current = rdMolStandardize.FragmentParent(current, skipStandardize=True)
            if current is None or current.GetNumAtoms() == 0:
                return None, "fragment_parent_returned_empty", applied
            applied.append("fragment_parent")

        if policy == "cleanup_parent_uncharge":
            current_step = "uncharge"
            current = rdMolStandardize.Uncharger(canonicalOrder=True).uncharge(current)
            if current is None:
                return None, "uncharge_returned_none", applied
            applied.append("uncharge")

        current_step = "final_sanitize"
        sanitize_result = rdmolops.SanitizeMol(current, catchErrors=True)
        if int(sanitize_result) != 0:
            return None, f"final_sanitize_failed:{int(sanitize_result)}", applied

        Chem.AssignStereochemistry(current, cleanIt=True, force=True)
        return current, "ok", applied
    except Exception as exc:
        return None, f"{current_step}_exception:{type(exc).__name__}", applied


def canonical_smiles(mol: Chem.Mol, *, isomeric: bool) -> Optional[str]:
    try:
        return Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=isomeric,
            kekuleSmiles=False,
        )
    except Exception:
        return None


# =============================================================================
# 5. Chemically explicit motif annotation
# =============================================================================


def is_aromatic_n(atom: Chem.Atom) -> bool:
    return atom.GetAtomicNum() == 7 and atom.GetIsAromatic()


def order_ring_cycle(mol: Chem.Mol, ring: Sequence[int]) -> Tuple[int, ...]:
    """Return ring atoms in cyclic order using only bonds internal to that ring."""
    ring_set = set(int(i) for i in ring)
    neighbors: Dict[int, List[int]] = {}

    for idx in ring_set:
        internal = sorted(
            neighbor.GetIdx()
            for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors()
            if neighbor.GetIdx() in ring_set
        )
        neighbors[idx] = internal

    # Ordinary simple rings have exactly two within-ring neighbors per atom.
    if not neighbors or not all(len(values) == 2 for values in neighbors.values()):
        return tuple(int(i) for i in ring)

    start = min(ring_set)
    candidates: List[Tuple[int, ...]] = []

    for second in neighbors[start]:
        order = [start, second]
        previous, current = start, second

        while len(order) < len(ring_set):
            next_nodes = [node for node in neighbors[current] if node != previous]
            if not next_nodes:
                break
            nxt = next_nodes[0]
            if nxt == start:
                break
            if nxt in order:
                break
            order.append(nxt)
            previous, current = current, nxt

        if len(order) == len(ring_set) and start in neighbors[order[-1]]:
            candidates.append(tuple(order))

    if not candidates:
        return tuple(int(i) for i in ring)

    # Lexicographic choice makes orientation deterministic.
    return min(candidates)


def shortest_cyclic_distance(pos_a: int, pos_b: int, ring_size: int) -> int:
    direct = abs(pos_a - pos_b)
    return min(direct, ring_size - direct)


def aromatic_ring_records(mol: Chem.Mol) -> List[Dict[str, Any]]:
    """Build deterministic records for the RDKit symmetric ring set."""
    # Explicitly initialize a symmetric ring set; this is more stable for fused systems.
    Chem.GetSymmSSSR(mol)
    records: List[Dict[str, Any]] = []

    for raw_ring in mol.GetRingInfo().AtomRings():
        order = order_ring_cycle(mol, raw_ring)
        atoms = [mol.GetAtomWithIdx(idx) for idx in order]
        aromatic = bool(atoms) and all(atom.GetIsAromatic() for atom in atoms)
        n_positions = [
            position
            for position, atom in enumerate(atoms)
            if atom.GetAtomicNum() == 7 and atom.GetIsAromatic()
        ]
        hetero_positions = [
            position
            for position, atom in enumerate(atoms)
            if atom.GetAtomicNum() not in (1, 6)
        ]
        records.append(
            {
                "order": order,
                "atom_set": frozenset(order),
                "size": len(order),
                "aromatic": aromatic,
                "cn_only": all(atom.GetAtomicNum() in (6, 7) for atom in atoms),
                "aromatic_n_positions": tuple(n_positions),
                "aromatic_n_count": len(n_positions),
                "hetero_count": len(hetero_positions),
            }
        )

    return records


def motif_summary_from_mol(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Annotate the standardized molecule.

    Key corrections relative to the notebook:
      - triazine requires exactly three aromatic N atoms in a six-membered C/N ring;
        tetrazines and higher azines are not called triazines.
      - azole requires a five-membered aromatic ring containing N plus at least one
        additional heteroatom; pyrrole alone is not called an azole.
      - strict_n_rich is separate from broad n_rich.
      - n_rich_diazine requires a diazine ring plus at least one additional molecular N
        (total N >= 3); the legacy total-N>=2 definition was identical to diazine.
    """
    records = aromatic_ring_records(mol)

    total_n_count = sum(atom.GetAtomicNum() == 7 for atom in mol.GetAtoms())
    aromatic_n_count = sum(is_aromatic_n(atom) for atom in mol.GetAtoms())
    total_o_count = sum(atom.GetAtomicNum() == 8 for atom in mol.GetAtoms())
    total_s_count = sum(atom.GetAtomicNum() == 16 for atom in mol.GetAtoms())
    total_p_count = sum(atom.GetAtomicNum() == 15 for atom in mol.GetAtoms())
    halogen_count = sum(
        atom.GetAtomicNum() in (9, 17, 35, 53) for atom in mol.GetAtoms()
    )
    total_heteroatom_count = sum(
        atom.GetAtomicNum() not in (1, 6) for atom in mol.GetAtoms()
    )

    has_pyridine = False
    has_diazine = False
    has_pyridazine = False
    has_pyrimidine = False
    has_pyrazine = False
    has_triazine = False
    has_azole = False

    # Legacy audit flags reproduce the earlier over-broad definitions.
    legacy_has_triazine = False
    legacy_has_azole = False

    for record in records:
        if not record["aromatic"]:
            continue

        size = record["size"]
        n_count = record["aromatic_n_count"]

        if size == 6 and record["cn_only"]:
            if n_count == 1:
                has_pyridine = True
            elif n_count == 2:
                has_diazine = True
                positions = record["aromatic_n_positions"]
                distance = shortest_cyclic_distance(positions[0], positions[1], 6)
                if distance == 1:
                    has_pyridazine = True
                elif distance == 2:
                    has_pyrimidine = True
                elif distance == 3:
                    has_pyrazine = True
            elif n_count == 3:
                has_triazine = True

            if n_count >= 3:
                legacy_has_triazine = True

        if size == 5 and n_count >= 1:
            legacy_has_azole = True
            if record["hetero_count"] >= 2:
                has_azole = True

    has_fused_aza = False
    aromatic_records = [record for record in records if record["aromatic"]]
    for i, first in enumerate(aromatic_records):
        for second in aromatic_records[i + 1 :]:
            if len(first["atom_set"].intersection(second["atom_set"])) < 2:
                continue
            fused_union = first["atom_set"].union(second["atom_set"])
            if any(is_aromatic_n(mol.GetAtomWithIdx(idx)) for idx in fused_union):
                has_fused_aza = True
                break
        if has_fused_aza:
            break

    n_rich = total_n_count >= N_RICH_MIN_TOTAL_N
    strict_n_rich = (
        total_n_count >= STRICT_N_RICH_MIN_TOTAL_N
        and aromatic_n_count >= STRICT_N_RICH_MIN_AROMATIC_N
    )

    # Corrected composite: a diazine ring plus at least one extra N elsewhere.
    n_rich_diazine = has_diazine and total_n_count >= 3

    # Previous implementation; retained only for audit/comparison.
    legacy_n_rich_diazine = has_diazine and total_n_count >= 2

    return {
        "total_n_count": int(total_n_count),
        "aromatic_n_count": int(aromatic_n_count),
        "total_o_count": int(total_o_count),
        "total_s_count": int(total_s_count),
        "total_p_count": int(total_p_count),
        "halogen_count": int(halogen_count),
        "total_heteroatom_count": int(total_heteroatom_count),
        "has_pyridine": bool(has_pyridine),
        "has_pyridazine": bool(has_pyridazine),
        "has_pyrimidine": bool(has_pyrimidine),
        "has_pyrazine": bool(has_pyrazine),
        "has_diazine": bool(has_diazine),
        "has_triazine": bool(has_triazine),
        "has_azole": bool(has_azole),
        "has_fused_aza": bool(has_fused_aza),
        "has_aromatic_n": bool(aromatic_n_count >= 1),
        "has_n_rich": bool(n_rich),
        "has_strict_n_rich": bool(strict_n_rich),
        "has_n_rich_diazine": bool(n_rich_diazine),
        "legacy_has_triazine": bool(legacy_has_triazine),
        "legacy_has_azole": bool(legacy_has_azole),
        "legacy_has_n_rich_diazine": bool(legacy_n_rich_diazine),
    }


def motif_labels_from_summary(summary: Mapping[str, Any]) -> Dict[str, bool]:
    return {
        "aromatic_n": bool(summary["has_aromatic_n"]),
        "pyridine": bool(summary["has_pyridine"]),
        "pyrimidine": bool(summary["has_pyrimidine"]),
        "diazine": bool(summary["has_diazine"]),
        "triazine": bool(summary["has_triazine"]),
        "azole": bool(summary["has_azole"]),
        "n_rich": bool(summary["has_n_rich"]),
        "strict_n_rich": bool(summary["has_strict_n_rich"]),
        "n_rich_diazine": bool(summary["has_n_rich_diazine"]),
        "fused_aza": bool(summary["has_fused_aza"]),
    }


def motif_vector_from_summary(summary: Mapping[str, Any]) -> np.ndarray:
    labels = motif_labels_from_summary(summary)
    return np.asarray([labels[name] for name in MOTIF_NAMES], dtype=np.uint8)


# =============================================================================
# 6. Fixed graph eligibility and featurization
# =============================================================================


def graph_eligibility(
    mol: Chem.Mol, cfg: PreprocessingConfig
) -> Tuple[bool, str, str, str]:
    n_atoms = mol.GetNumAtoms()
    if n_atoms < cfg.min_atoms:
        return False, "too_few_atoms", "", ""
    if n_atoms > cfg.max_atoms:
        return False, "too_many_atoms", "", ""

    unsupported_atoms = sorted(
        {
            atom.GetSymbol()
            for atom in mol.GetAtoms()
            if atom.GetSymbol() not in ATOM_TO_IDX or atom.GetSymbol() in {"PAD", "UNK"}
        }
    )
    if unsupported_atoms and cfg.reject_unsupported_atoms:
        return False, "unsupported_atom", "|".join(unsupported_atoms), ""

    unsupported_bonds = sorted(
        {
            str(bond.GetBondType())
            for bond in mol.GetBonds()
            if bond.GetBondType() not in BOND_TYPE_TO_CHANNEL
        }
    )
    if unsupported_bonds and cfg.reject_unsupported_bonds:
        return (
            False,
            "unsupported_bond",
            "|".join(unsupported_atoms),
            "|".join(unsupported_bonds),
        )

    return True, "ok", "|".join(unsupported_atoms), "|".join(unsupported_bonds)


def mol_to_graph(
    mol: Chem.Mol, cfg: PreprocessingConfig
) -> Tuple[np.ndarray, np.ndarray]:
    eligible, reason, unsupported_atoms, unsupported_bonds = graph_eligibility(mol, cfg)
    if not eligible:
        raise ValueError(
            f"Molecule is not graph eligible: reason={reason}, "
            f"atoms={unsupported_atoms}, bonds={unsupported_bonds}"
        )

    max_atoms = cfg.max_atoms
    n_atom_types = len(ATOM_TYPES)
    n_bond_types = len(BOND_CHANNELS)

    adjacency = np.zeros((max_atoms, max_atoms, n_bond_types), dtype=np.uint8)
    adjacency[:, :, 0] = 1

    features = np.zeros((max_atoms, n_atom_types), dtype=np.uint8)
    features[:, PAD_IDX] = 1

    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        symbol = atom.GetSymbol()
        feature_idx = ATOM_TO_IDX.get(symbol, UNK_IDX)
        if feature_idx == UNK_IDX and cfg.reject_unsupported_atoms:
            raise ValueError(
                f"Unexpected unsupported atom during graph build: {symbol}"
            )
        features[atom_idx, :] = 0
        features[atom_idx, feature_idx] = 1

    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        channel = BOND_TYPE_TO_CHANNEL.get(bond.GetBondType())
        if channel is None:
            if cfg.reject_unsupported_bonds:
                raise ValueError(
                    f"Unexpected unsupported bond during graph build: {bond.GetBondType()}"
                )
            channel = 1

        adjacency[begin, end, :] = 0
        adjacency[end, begin, :] = 0
        adjacency[begin, end, channel] = 1
        adjacency[end, begin, channel] = 1

    # Diagonal is explicitly NO_BOND.
    diagonal = np.arange(max_atoms)
    adjacency[diagonal, diagonal, :] = 0
    adjacency[diagonal, diagonal, 0] = 1

    return adjacency, features


# =============================================================================
# 7. Smoke tests for the corrected definitions
# =============================================================================


def annotate_smiles_for_test(smiles: str) -> Dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise AssertionError(f"Invalid test SMILES: {smiles}")
    return motif_summary_from_mol(mol)


def run_motif_smoke_tests() -> None:
    pyridine = annotate_smiles_for_test("n1ccccc1")
    pyridazine = annotate_smiles_for_test("n1ncccc1")
    pyrimidine = annotate_smiles_for_test("n1cnccc1")
    pyrazine = annotate_smiles_for_test("n1ccncc1")
    triazine = annotate_smiles_for_test("n1cncnc1")
    tetrazine = annotate_smiles_for_test("n1ncnnc1")
    pyrrole = annotate_smiles_for_test("[nH]1cccc1")
    imidazole = annotate_smiles_for_test("c1ncc[nH]1")
    diamine = annotate_smiles_for_test("NCCN")
    aminopyridine = annotate_smiles_for_test("Nc1ncccc1")
    aminopyrimidine = annotate_smiles_for_test("Nc1ncncc1")
    quinoline = annotate_smiles_for_test("c1ccc2ncccc2c1")

    assert pyridine["has_pyridine"] and not pyridine["has_diazine"]
    assert pyridazine["has_diazine"] and pyridazine["has_pyridazine"]
    assert not pyridazine["has_pyrimidine"] and not pyridazine["has_pyrazine"]
    assert pyrimidine["has_diazine"] and pyrimidine["has_pyrimidine"]
    assert pyrazine["has_diazine"] and pyrazine["has_pyrazine"]
    assert triazine["has_triazine"]
    assert not tetrazine["has_triazine"] and tetrazine["legacy_has_triazine"]
    assert not pyrrole["has_azole"] and pyrrole["legacy_has_azole"]
    assert imidazole["has_azole"]
    assert diamine["has_n_rich"] and not diamine["has_strict_n_rich"]
    assert aminopyridine["has_n_rich"] and aminopyridine["has_strict_n_rich"]
    assert quinoline["has_fused_aza"] and quinoline["has_pyridine"]
    assert pyrimidine["legacy_has_n_rich_diazine"]
    assert not pyrimidine["has_n_rich_diazine"]
    assert aminopyridine["has_n_rich_diazine"] is False
    assert aminopyrimidine["has_diazine"] and aminopyrimidine["has_n_rich_diazine"]

    print("Motif smoke tests: PASS")


# =============================================================================
# 8. Per-row preprocessing
# =============================================================================


def descriptor_fields(mol: Chem.Mol) -> Dict[str, Any]:
    try:
        return {
            "num_atoms": int(mol.GetNumAtoms()),
            "num_heavy_atoms": int(mol.GetNumHeavyAtoms()),
            "mw": float(Descriptors.MolWt(mol)),
            "logp": float(Descriptors.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "qed": float(QED.qed(mol)),
            "num_rings": int(rdMolDescriptors.CalcNumRings(mol)),
            "num_aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        }
    except Exception:
        return {
            "num_atoms": int(mol.GetNumAtoms()),
            "num_heavy_atoms": int(mol.GetNumHeavyAtoms()),
            "mw": np.nan,
            "logp": np.nan,
            "tpsa": np.nan,
            "qed": np.nan,
            "num_rings": -1,
            "num_aromatic_rings": -1,
        }


def preprocess_one_row(
    source_index: int,
    raw_value: Any,
    cfg: PreprocessingConfig,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "source_index": int(source_index),
        "smiles_raw": None
        if raw_value is None or pd.isna(raw_value)
        else str(raw_value),
        "row_status": "unprocessed",
        "parse_status": "not_attempted",
        "standardization_status": "not_attempted",
        "standardization_steps": "",
        "canonical_raw_isomeric": None,
        "canonical_standardized_isomeric": None,
        "graph_key_smiles": None,
        "standardization_changed": False,
        "fragment_count_before": np.nan,
        "fragment_count_after": np.nan,
        "formal_charge_before": np.nan,
        "formal_charge_after": np.nan,
        "graph_eligible_pre_dedup": False,
        "graph_eligibility_reason": "not_attempted",
        "unsupported_atoms": "",
        "unsupported_bonds": "",
        "motif_positive": False,
        "num_atoms": np.nan,
        "num_heavy_atoms": np.nan,
        "mw": np.nan,
        "logp": np.nan,
        "tpsa": np.nan,
        "qed": np.nan,
        "num_rings": np.nan,
        "num_aromatic_rings": np.nan,
    }
    for name in MOTIF_NAMES:
        record[f"motif_{name}"] = False
    for name in (
        "has_pyridine",
        "has_pyridazine",
        "has_pyrimidine",
        "has_pyrazine",
        "has_diazine",
        "has_triazine",
        "has_azole",
        "has_fused_aza",
        "has_aromatic_n",
        "has_n_rich",
        "has_strict_n_rich",
        "has_n_rich_diazine",
        "legacy_has_triazine",
        "legacy_has_azole",
        "legacy_has_n_rich_diazine",
    ):
        record[name] = False
    for name in (
        "total_n_count",
        "aromatic_n_count",
        "total_o_count",
        "total_s_count",
        "total_p_count",
        "halogen_count",
        "total_heteroatom_count",
    ):
        record[name] = 0

    mol, parse_status, normalized_input = parse_smiles(raw_value)
    record["parse_status"] = parse_status
    if normalized_input is not None:
        record["smiles_raw"] = normalized_input
    if mol is None:
        record["row_status"] = "parse_rejected"
        return record

    record["canonical_raw_isomeric"] = canonical_smiles(mol, isomeric=True)
    record["fragment_count_before"] = count_fragments(mol)
    record["formal_charge_before"] = total_formal_charge(mol)

    standardized, standardization_status, applied = standardize_mol(
        mol,
        policy=cfg.standardization_policy,
    )
    record["standardization_status"] = standardization_status
    record["standardization_steps"] = "|".join(applied)
    if standardized is None:
        record["row_status"] = "standardization_rejected"
        return record

    standardized_isomeric = canonical_smiles(standardized, isomeric=True)
    graph_key = canonical_smiles(
        standardized,
        isomeric=not cfg.graph_identity_ignores_stereo,
    )
    if standardized_isomeric is None or graph_key is None:
        record["row_status"] = "canonicalization_rejected"
        return record

    # Reparse the canonical graph identity. This fixes graph atom ordering and ensures
    # all graph tensors are based on exactly the saved model representation.
    graph_mol = Chem.MolFromSmiles(graph_key, sanitize=True)
    if graph_mol is None:
        record["row_status"] = "graph_key_reparse_rejected"
        return record

    record["canonical_standardized_isomeric"] = standardized_isomeric
    record["graph_key_smiles"] = graph_key
    record["standardization_changed"] = (
        record["canonical_raw_isomeric"] != standardized_isomeric
    )
    record["fragment_count_after"] = count_fragments(standardized)
    record["formal_charge_after"] = total_formal_charge(standardized)

    motif_summary = motif_summary_from_mol(graph_mol)
    motif_labels = motif_labels_from_summary(motif_summary)
    record.update(motif_summary)
    for name, value in motif_labels.items():
        record[f"motif_{name}"] = bool(value)
    record["motif_positive"] = bool(any(motif_labels.values()))

    record.update(descriptor_fields(graph_mol))

    eligible, reason, unsupported_atoms, unsupported_bonds = graph_eligibility(
        graph_mol, cfg
    )
    record["graph_eligible_pre_dedup"] = bool(eligible)
    record["graph_eligibility_reason"] = reason
    record["unsupported_atoms"] = unsupported_atoms
    record["unsupported_bonds"] = unsupported_bonds
    record["row_status"] = "standardized"
    return record


# =============================================================================
# 9. Deterministic deduplication and graph-array construction
# =============================================================================


def mark_deterministic_representatives(all_rows: pd.DataFrame) -> pd.DataFrame:
    output = all_rows.copy()
    output["duplicate_group_size"] = 0
    output["is_graph_key_representative"] = False
    output["duplicate_of_source_index"] = pd.Series(
        [pd.NA] * len(output), dtype="Int64"
    )

    valid_mask = output["graph_key_smiles"].notna()
    valid = output.loc[valid_mask].copy()
    if valid.empty:
        return output

    # Select representative independently of input ordering whenever possible:
    # graph key -> lexicographically smallest standardized isomeric SMILES -> source index.
    valid = valid.sort_values(
        ["graph_key_smiles", "canonical_standardized_isomeric", "source_index"],
        kind="mergesort",
    )
    representative = valid.drop_duplicates("graph_key_smiles", keep="first")
    rep_map = dict(
        zip(representative["graph_key_smiles"], representative["source_index"])
    )
    group_sizes = valid.groupby("graph_key_smiles").size().to_dict()

    output.loc[valid_mask, "duplicate_group_size"] = (
        output.loc[valid_mask, "graph_key_smiles"].map(group_sizes).astype(int)
    )
    output.loc[valid_mask, "duplicate_of_source_index"] = (
        output.loc[valid_mask, "graph_key_smiles"].map(rep_map).astype("Int64")
    )
    output.loc[valid_mask, "is_graph_key_representative"] = output.loc[
        valid_mask, "source_index"
    ].astype(int) == output.loc[valid_mask, "duplicate_of_source_index"].astype(int)
    return output


def build_graph_dataset(
    all_rows: pd.DataFrame,
    cfg: PreprocessingConfig,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    selected = all_rows[
        all_rows["is_graph_key_representative"] & all_rows["graph_eligible_pre_dedup"]
    ].copy()

    # Stable package ordering is by graph identity, not source CSV order.
    selected = selected.sort_values("graph_key_smiles", kind="mergesort").reset_index(
        drop=True
    )

    adjacency_list: List[np.ndarray] = []
    feature_list: List[np.ndarray] = []
    motif_list: List[np.ndarray] = []
    kept_rows: List[int] = []
    graph_failures: List[str] = []

    for row_idx, row in selected.iterrows():
        mol = Chem.MolFromSmiles(str(row["graph_key_smiles"]), sanitize=True)
        if mol is None:
            graph_failures.append("graph_key_reparse_failed")
            continue
        try:
            adjacency, features = mol_to_graph(mol, cfg)
        except Exception as exc:
            graph_failures.append(f"graph_build_exception:{type(exc).__name__}")
            continue

        summary = motif_summary_from_mol(mol)
        adjacency_list.append(adjacency)
        feature_list.append(features)
        motif_list.append(motif_vector_from_summary(summary))
        kept_rows.append(row_idx)
        graph_failures.append("ok")

    selected["graph_build_status"] = graph_failures
    selected = selected.iloc[kept_rows].copy().reset_index(drop=True)
    selected["graph_index"] = np.arange(len(selected), dtype=np.int64)

    if not selected.empty:
        arrays = {
            "adjacency": np.stack(adjacency_list, axis=0).astype(np.uint8),
            "features": np.stack(feature_list, axis=0).astype(np.uint8),
            "motif_matrix": np.stack(motif_list, axis=0).astype(np.uint8),
            "qed": selected["qed"].to_numpy(dtype=np.float32).reshape(-1, 1),
            "source_index": selected["source_index"].to_numpy(dtype=np.int64),
            "graph_key_smiles": selected["graph_key_smiles"]
            .astype(str)
            .to_numpy(dtype="U"),
            "motif_positive": selected["motif_positive"].to_numpy(dtype=np.uint8),
            "motif_names": np.asarray(MOTIF_NAMES, dtype="U32"),
            "atom_types": np.asarray(ATOM_TYPES, dtype="U16"),
            "bond_channels": np.asarray(BOND_CHANNELS, dtype="U16"),
        }
    else:
        arrays = {
            "adjacency": np.empty(
                (0, cfg.max_atoms, cfg.max_atoms, len(BOND_CHANNELS)), dtype=np.uint8
            ),
            "features": np.empty((0, cfg.max_atoms, len(ATOM_TYPES)), dtype=np.uint8),
            "motif_matrix": np.empty((0, len(MOTIF_NAMES)), dtype=np.uint8),
            "qed": np.empty((0, 1), dtype=np.float32),
            "source_index": np.empty((0,), dtype=np.int64),
            "graph_key_smiles": np.empty((0,), dtype="U1"),
            "motif_positive": np.empty((0,), dtype=np.uint8),
            "motif_names": np.asarray(MOTIF_NAMES, dtype="U32"),
            "atom_types": np.asarray(ATOM_TYPES, dtype="U16"),
            "bond_channels": np.asarray(BOND_CHANNELS, dtype="U16"),
        }

    return selected, arrays


# =============================================================================
# 10. Audits, validation, and saved artifacts
# =============================================================================


def make_motif_frequency_table(
    unique_rows: pd.DataFrame,
    graph_rows: pd.DataFrame,
) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    populations = {
        "unique_standardized": unique_rows,
        "graph_dataset_all": graph_rows,
        "graph_dataset_motif_positive": graph_rows[graph_rows["motif_positive"]],
    }

    for population_name, frame in populations.items():
        denominator = len(frame)
        for motif in MOTIF_NAMES:
            column = f"motif_{motif}"
            count = safe_int(frame[column].sum()) if column in frame else 0
            records.append(
                {
                    "population": population_name,
                    "motif": motif,
                    "count": count,
                    "percent": 100.0 * count / denominator if denominator else 0.0,
                    "denominator": denominator,
                }
            )
    return pd.DataFrame(records)


def make_overlap_matrix(graph_rows: pd.DataFrame) -> pd.DataFrame:
    if graph_rows.empty:
        return pd.DataFrame(0, index=MOTIF_NAMES, columns=MOTIF_NAMES, dtype=int)
    matrix = (
        graph_rows[[f"motif_{name}" for name in MOTIF_NAMES]]
        .astype(np.uint8)
        .to_numpy()
    )
    overlap = matrix.T @ matrix
    return pd.DataFrame(overlap, index=MOTIF_NAMES, columns=MOTIF_NAMES)


def validate_graph_arrays(
    graph_rows: pd.DataFrame,
    arrays: Mapping[str, np.ndarray],
    cfg: PreprocessingConfig,
) -> Dict[str, Any]:
    adjacency = arrays["adjacency"]
    features = arrays["features"]
    motif_matrix = arrays["motif_matrix"]
    n = len(graph_rows)

    checks: Dict[str, bool] = {
        "row_count_matches": adjacency.shape[0]
        == features.shape[0]
        == motif_matrix.shape[0]
        == n,
        "adjacency_shape": adjacency.shape[1:]
        == (
            cfg.max_atoms,
            cfg.max_atoms,
            len(BOND_CHANNELS),
        ),
        "feature_shape": features.shape[1:] == (cfg.max_atoms, len(ATOM_TYPES)),
        "motif_shape": motif_matrix.shape[1:] == (len(MOTIF_NAMES),),
        "unique_graph_keys": graph_rows["graph_key_smiles"].is_unique,
        "strict_n_rich_implies_n_rich": bool(
            (
                ~graph_rows["motif_strict_n_rich"].astype(bool)
                | graph_rows["motif_n_rich"].astype(bool)
            ).all()
        )
        if n
        else True,
        "pyrimidine_implies_diazine": bool(
            (
                ~graph_rows["motif_pyrimidine"].astype(bool)
                | graph_rows["motif_diazine"].astype(bool)
            ).all()
        )
        if n
        else True,
        "n_rich_diazine_implications": bool(
            (
                ~graph_rows["motif_n_rich_diazine"].astype(bool)
                | (
                    graph_rows["motif_diazine"].astype(bool)
                    & graph_rows["motif_n_rich"].astype(bool)
                    & graph_rows["motif_strict_n_rich"].astype(bool)
                )
            ).all()
        )
        if n
        else True,
    }

    # Chunked checks avoid creating huge temporary arrays.
    symmetric = True
    adjacency_one_hot = True
    feature_one_hot = True
    diagonal_no_bond = True
    chunk_size = 512

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        adj_chunk = adjacency[start:stop]
        feat_chunk = features[start:stop]
        if not np.array_equal(adj_chunk, np.transpose(adj_chunk, (0, 2, 1, 3))):
            symmetric = False
        if not np.all(adj_chunk.sum(axis=-1) == 1):
            adjacency_one_hot = False
        if not np.all(feat_chunk.sum(axis=-1) == 1):
            feature_one_hot = False
        diag = adj_chunk[:, np.arange(cfg.max_atoms), np.arange(cfg.max_atoms), :]
        expected = np.zeros_like(diag)
        expected[..., 0] = 1
        if not np.array_equal(diag, expected):
            diagonal_no_bond = False

    checks.update(
        {
            "adjacency_symmetric": symmetric,
            "adjacency_one_hot": adjacency_one_hot,
            "features_one_hot": feature_one_hot,
            "diagonal_is_no_bond": diagonal_no_bond,
        }
    )

    csv_motif = (
        graph_rows[[f"motif_{name}" for name in MOTIF_NAMES]]
        .astype(np.uint8)
        .to_numpy()
        if n
        else np.empty((0, len(MOTIF_NAMES)), dtype=np.uint8)
    )
    checks["motif_matrix_matches_csv"] = np.array_equal(csv_motif, motif_matrix)

    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise AssertionError(f"Preprocessing validation failed: {failed}")

    return {"status": "PASS", "checks": checks}


def dataset_content_hash(graph_rows: pd.DataFrame, motif_matrix: np.ndarray) -> str:
    digest = hashlib.sha256()
    for smiles in graph_rows["graph_key_smiles"].astype(str):
        digest.update(smiles.encode("utf-8"))
        digest.update(b"\n")
    digest.update(np.ascontiguousarray(motif_matrix).tobytes())
    return digest.hexdigest()


def run_preprocessing(cfg: PreprocessingConfig) -> Dict[str, Any]:
    validate_config(cfg)
    run_motif_smoke_tests()

    input_path = Path(cfg.data_csv)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(input_path)
    if cfg.smiles_col not in raw_df.columns:
        raise ValueError(
            f"Missing SMILES column {cfg.smiles_col!r}. Available columns: {list(raw_df.columns)}"
        )
    if cfg.max_rows is not None:
        if cfg.max_rows <= 0:
            raise ValueError("max_rows must be positive or None")
        raw_df = raw_df.head(cfg.max_rows).copy()
    if raw_df.empty:
        raise ValueError("Input CSV contains no rows after max_rows selection")

    print("=" * 100)
    print("DETERMINISTIC MULTI-MOTIF PREPROCESSING")
    print("=" * 100)
    print("Input:", input_path)
    print("Rows:", len(raw_df))
    print("SMILES column:", cfg.smiles_col)
    print("Standardization policy:", cfg.standardization_policy)
    print("RDKit version:", rdBase.rdkitVersion)
    print("Output:", out_dir)

    records: List[Dict[str, Any]] = []
    values = raw_df[cfg.smiles_col].tolist()
    for source_index, value in enumerate(values):
        if (
            cfg.progress_every > 0
            and source_index > 0
            and source_index % cfg.progress_every == 0
        ):
            print(f"  processed {source_index}/{len(values)}")
        records.append(preprocess_one_row(source_index, value, cfg))

    all_rows = pd.DataFrame(records)
    all_rows = mark_deterministic_representatives(all_rows)

    unique_standardized = (
        all_rows[all_rows["is_graph_key_representative"]]
        .copy()
        .sort_values("graph_key_smiles", kind="mergesort")
        .reset_index(drop=True)
    )

    graph_rows, arrays = build_graph_dataset(all_rows, cfg)

    validation = validate_graph_arrays(graph_rows, arrays, cfg)
    content_hash = dataset_content_hash(graph_rows, arrays["motif_matrix"])

    # Main tables.
    all_rows_path = out_dir / "PREPROCESSING_all_input_rows.csv"
    unique_path = out_dir / "PREPROCESSING_unique_standardized_molecules.csv"
    graph_rows_path = out_dir / "PREPROCESSING_graph_dataset.csv"
    failures_path = out_dir / "PREPROCESSING_failures.csv"
    motif_frequency_path = out_dir / "PREPROCESSING_motif_frequency.csv"
    overlap_path = out_dir / "PREPROCESSING_motif_overlap_matrix.csv"
    broad_only_path = out_dir / "PREPROCESSING_n_rich_broad_only_examples.csv"
    definition_changes_path = out_dir / "PREPROCESSING_legacy_definition_changes.csv"
    arrays_path = out_dir / "PREPROCESSING_graph_arrays.npz"
    manifest_path = out_dir / "PREPROCESSING_manifest.json"
    config_path = out_dir / "PREPROCESSING_config.json"

    all_rows.to_csv(all_rows_path, index=False)
    unique_standardized.to_csv(unique_path, index=False)
    graph_rows.to_csv(graph_rows_path, index=False)

    failures = all_rows[all_rows["row_status"] != "standardized"].copy()
    failures.to_csv(failures_path, index=False)

    motif_frequency = make_motif_frequency_table(unique_standardized, graph_rows)
    motif_frequency.to_csv(motif_frequency_path, index=False)

    overlap = make_overlap_matrix(graph_rows)
    overlap.to_csv(overlap_path, index=True)

    broad_only = graph_rows[
        graph_rows["motif_n_rich"] & ~graph_rows["motif_strict_n_rich"]
    ].copy()
    broad_only.to_csv(broad_only_path, index=False)

    definition_changes = graph_rows[
        (graph_rows["legacy_has_azole"] != graph_rows["has_azole"])
        | (graph_rows["legacy_has_triazine"] != graph_rows["has_triazine"])
        | (graph_rows["legacy_has_n_rich_diazine"] != graph_rows["has_n_rich_diazine"])
    ].copy()
    definition_changes.to_csv(definition_changes_path, index=False)

    if cfg.save_graph_arrays:
        np.savez_compressed(arrays_path, **arrays)
        # Round-trip check with pickle disabled.
        reloaded = np.load(arrays_path, allow_pickle=False)
        if reloaded["adjacency"].shape != arrays["adjacency"].shape:
            raise AssertionError("Saved NPZ round-trip shape mismatch")

    config_payload = asdict(cfg)
    input_hash = sha256_file(str(input_path))
    config_payload.update(
        {
            "rdkit_version": rdBase.rdkitVersion,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "motif_names": list(MOTIF_NAMES),
            "motif_definition_version": "1.0.0",
            "input_sha256": input_hash,
        }
    )
    config_payload["config_sha256"] = stable_json_hash(config_payload)
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2, sort_keys=True)

    stage_counts = {
        "raw_rows": int(len(all_rows)),
        "parse_rejected": int((all_rows["row_status"] == "parse_rejected").sum()),
        "standardization_rejected": int(
            (all_rows["row_status"] == "standardization_rejected").sum()
        ),
        "canonicalization_or_reparse_rejected": int(
            all_rows["row_status"]
            .isin(["canonicalization_rejected", "graph_key_reparse_rejected"])
            .sum()
        ),
        "standardized_rows_before_dedup": int(
            (all_rows["row_status"] == "standardized").sum()
        ),
        "unique_standardized_graph_identities": int(len(unique_standardized)),
        "duplicates_removed_for_graph_identity": int(
            (all_rows["row_status"] == "standardized").sum() - len(unique_standardized)
        ),
        "unique_graph_eligible": int(
            unique_standardized["graph_eligible_pre_dedup"].sum()
        ),
        "graph_dataset_rows": int(len(graph_rows)),
        "graph_dataset_motif_positive_rows": int(graph_rows["motif_positive"].sum()),
        "broad_n_rich_rows": int(graph_rows["motif_n_rich"].sum()),
        "strict_n_rich_rows": int(graph_rows["motif_strict_n_rich"].sum()),
        "broad_only_n_rich_rows": int(len(broad_only)),
        "legacy_definition_changed_rows": int(len(definition_changes)),
    }

    manifest = {
        "status": "PASS",
        "scope": "preprocessing_only_no_balancing_no_split_no_training",
        "input_csv": str(input_path),
        "input_sha256": input_hash,
        "config_sha256": config_payload["config_sha256"],
        "dataset_content_sha256": content_hash,
        "rdkit_version": rdBase.rdkitVersion,
        "stage_counts": stage_counts,
        "validation": validation,
        "outputs": {
            "all_input_rows": str(all_rows_path),
            "unique_standardized_molecules": str(unique_path),
            "graph_dataset": str(graph_rows_path),
            "graph_arrays": str(arrays_path) if cfg.save_graph_arrays else None,
            "failures": str(failures_path),
            "motif_frequency": str(motif_frequency_path),
            "motif_overlap_matrix": str(overlap_path),
            "n_rich_broad_only_examples": str(broad_only_path),
            "legacy_definition_changes": str(definition_changes_path),
            "config": str(config_path),
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    print("\n" + "=" * 100)
    print("PREPROCESSING COMPLETE: PASS")
    print("=" * 100)
    for key, value in stage_counts.items():
        print(f"{key:45s}: {value}")
    print("Dataset content SHA256:", content_hash)
    print("Manifest:", manifest_path)
    print("Motif frequencies:")
    print(
        motif_frequency[motif_frequency["population"] == "graph_dataset_all"][
            ["motif", "count", "percent"]
        ].to_string(index=False)
    )

    return {
        "all_rows": all_rows,
        "unique_standardized": unique_standardized,
        "graph_rows": graph_rows,
        "arrays": arrays,
        "manifest": manifest,
    }
