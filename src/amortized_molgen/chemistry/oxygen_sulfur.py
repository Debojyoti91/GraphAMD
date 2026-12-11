"""The aligned Step 4 oxygen/sulfur motif predicates and result gate."""

from __future__ import annotations

from collections.abc import Callable, Container

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from amortized_molgen.evaluation.qualification import (
    MIN_QED,
    descriptor_dict,
    empty_score,
)
from amortized_molgen.generation.patched_decoder import canonical_decoded_smiles

TARGETS = (
    "oxo_any_ring",
    "oxo_aromatic_five",
    "oxo_fused_aromatic",
    "oxo_saturated_five",
    "oxo_saturated_six",
    "oxo_dioxa_five",
    "thio_any_ring",
    "thio_aromatic_five",
    "thio_saturated_five",
    "thio_saturated_six",
)
_ALLOWED = {"C", "O", "S", "F", "Cl", "Br", "I"}


def motif_bits(molecule: Chem.Mol | None) -> np.ndarray | None:
    """Label the ten overlapping oxygen-only or sulfur-only ring requests."""
    if molecule is None or not 3 <= molecule.GetNumHeavyAtoms() <= 37:
        return None
    atoms = list(molecule.GetAtoms())
    symbols = [atom.GetSymbol() for atom in atoms]
    if set(symbols) - _ALLOWED:
        return None
    rings = [frozenset(ring) for ring in molecule.GetRingInfo().AtomRings()]
    ring_symbols = {symbols[i] for ring in rings for i in ring}
    has_o, has_s = "O" in ring_symbols, "S" in ring_symbols
    if has_o == has_s:
        return None

    def saturated(ring: frozenset[int]) -> bool:
        return all(
            bond.GetBondType() == Chem.BondType.SINGLE
            for i in ring
            for j in ring
            if i < j and (bond := molecule.GetBondBetweenAtoms(i, j)) is not None
        )

    def aromatic(ring: frozenset[int]) -> bool:
        return all(atoms[i].GetIsAromatic() for i in ring)

    hetero = "O" if has_o else "S"
    hetero_rings = [ring for ring in rings if any(symbols[i] == hetero for i in ring)]
    aromatic_five = [ring for ring in hetero_rings if len(ring) == 5 and aromatic(ring)]
    saturated_five = any(len(ring) == 5 and saturated(ring) for ring in hetero_rings)
    saturated_six = any(len(ring) == 6 and saturated(ring) for ring in hetero_rings)
    if has_s:
        return np.asarray(
            (0, 0, 0, 0, 0, 0, 1, bool(aromatic_five), saturated_five, saturated_six),
            dtype=np.uint8,
        )
    fused = any(
        len(neighbor) == 6
        and len(neighbor & ring) >= 2
        and all(symbols[i] == "C" and atoms[i].GetIsAromatic() for i in neighbor)
        for ring in aromatic_five
        for neighbor in rings
        if neighbor != ring
    )
    dioxa = any(
        len(ring) == 5 and sum(symbols[i] == "O" for i in ring) >= 2
        for ring in hetero_rings
    )
    return np.asarray(
        (
            1,
            bool(aromatic_five),
            fused,
            saturated_five,
            saturated_six,
            dioxa,
            0,
            0,
            0,
            0,
        ),
        dtype=np.uint8,
    )


def score(
    molecule: Chem.Mol | None,
    reason: str,
    target: int,
    source: Container[str],
    source_scaffolds: Container[str],
    canonical: Callable[[Chem.Mol], str | None] = canonical_decoded_smiles,
) -> dict:
    """Score the decoded product using the original adapted-domain predicates."""
    empty = empty_score(reason)
    if molecule is None:
        return empty
    smiles = canonical(molecule)
    parsed = Chem.MolFromSmiles(smiles) if smiles else None
    if parsed is None:
        return empty
    props = descriptor_dict(parsed)
    if not props:
        return empty
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=parsed)
    labels = motif_bits(parsed)
    hit = labels is not None and bool(labels[target])
    novel = smiles not in source
    quality = (
        props["MW"] <= 500
        and props["LogP"] <= 5
        and props["HBD"] <= 5
        and props["HBA"] <= 10
        and props["qed"] >= MIN_QED
    )
    return {
        "smiles": smiles,
        "scaffold": scaffold,
        "valid": 1,
        "tier1": int(hit),
        "novel": int(novel),
        "quality": int(quality),
        "scaffold_novel": int(bool(scaffold) and scaffold not in source_scaffolds),
        "tier3": int(hit and novel and quality),
        "qed": props["qed"],
        "decode_reason": reason,
    }
