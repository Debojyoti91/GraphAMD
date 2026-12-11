"""Historical decoded identities and the separate Module 30A audit."""

from rdkit import Chem

from amortized_molgen.chemistry.preprocessing import (
    canonical_smiles,
    parse_smiles,
    standardize_mol,
)
from amortized_molgen.generation.patched_decoder import canonical_decoded_smiles


def historical_decoded_identity(smiles: str) -> str | None:
    """Serialize the sanitized decoder molecule using its historical convention."""
    molecule, _, _ = parse_smiles(smiles)
    return canonical_decoded_smiles(molecule)


def audited_identity(smiles: str) -> str | None:
    """Standardize both sides before comparing non-isomeric graph identities."""
    molecule, _, _ = parse_smiles(smiles)
    if molecule is None:
        return None
    standardized, _, _ = standardize_mol(molecule, "cleanup_parent_uncharge")
    return (
        canonical_smiles(standardized, isomeric=False)
        if standardized is not None
        else None
    )


def get_molecule(smiles: str) -> Chem.Mol:
    """Parse and standardize a molecule for graph construction."""
    molecule, reason, _ = parse_smiles(smiles)
    if molecule is None:
        raise ValueError(reason)
    standardized, reason, _ = standardize_mol(molecule, "cleanup_parent_uncharge")
    if standardized is None:
        raise ValueError(reason)
    return standardized
