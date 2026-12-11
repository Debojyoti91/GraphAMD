"""Module 30C classification of returned molecular strings."""

from rdkit import Chem


def raw_output_diagnostic(smiles: str) -> str:
    """Classify returned strings at the parser, sanitizer and component boundaries."""
    if not smiles.strip():
        return "empty_or_none_return"
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        return "parse_failure"
    result = Chem.SanitizeMol(molecule, catchErrors=True)
    if result != Chem.SanitizeFlags.SANITIZE_NONE:
        return f"sanitization_failure:{result}"
    if len(Chem.GetMolFrags(molecule)) > 1:
        return "sanitizable_disconnected"
    return "sanitizable_connected"
