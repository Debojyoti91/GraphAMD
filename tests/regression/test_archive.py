"""Mode A checks against row-level research artifacts."""

import hashlib
import json
import os
from pathlib import Path

import pytest
from rdkit import Chem

from amortized_molgen.chemistry.identity import audited_identity
from amortized_molgen.chemistry.preprocessing import (
    PreprocessingConfig,
    graph_eligibility,
    motif_labels_from_summary,
    motif_summary_from_mol,
)
from amortized_molgen.evaluation.archive import (
    ANALYSES,
    SOURCE,
    canonicalization,
    common_origin,
    csv_rows,
)

pytestmark = pytest.mark.archive
FIXTURES = Path(__file__).parents[1] / "fixtures"
EXPECTED = json.loads((FIXTURES / "expected_results.json").read_text())


@pytest.fixture(scope="module")
def archive_root() -> Path:
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    root = Path(setting)
    if not root.is_dir():
        pytest.fail("AMG_ARCHIVE_ROOT points to an unavailable directory")
    return root


@pytest.mark.parametrize("analysis", tuple(EXPECTED))
def test_archive_reaggregation(archive_root: Path, analysis: str) -> None:
    actual = ANALYSES[analysis](archive_root)
    expected = EXPECTED[analysis]
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, dict) and not any(
            isinstance(child, dict) for child in value.values()
        ):
            assert actual[key] == pytest.approx(value, abs=5e-7)
        else:
            assert actual[key] == value


def test_canonicalization_from_smiles(archive_root: Path) -> None:
    assert (
        canonicalization(archive_root, recompute_identities=True)
        == EXPECTED["canonicalization"]
    )


def test_figure5_identity_fingerprints(archive_root: Path) -> None:
    products = common_origin(archive_root, include_products=True)["products"]
    expected = json.loads((FIXTURES / "figure5_identity_hashes.json").read_text())
    assert {
        key: hashlib.sha256(value.encode()).hexdigest()
        for key, value in products.items()
    } == expected
    for motif, smiles in products.items():
        molecule = Chem.MolFromSmiles(smiles)
        assert molecule is not None
        assert motif_labels_from_summary(motif_summary_from_mol(molecule))[motif]


def test_source_identity_rebuild(archive_root: Path) -> None:
    """Apply the original graph eligibility to the raw ZINC CSV."""
    setting = os.environ.get("AMG_ZINC_CSV")
    if not setting:
        pytest.skip("AMG_ZINC_CSV is unset")
    source_path = Path(setting)
    cfg = PreprocessingConfig()
    rebuilt = set()
    for row in csv_rows(source_path):
        key = audited_identity(row["smiles"])
        if key:
            molecule = Chem.MolFromSmiles(key)
            if molecule is not None and graph_eligibility(molecule, cfg)[0]:
                rebuilt.add(key)
    historical = {row["graph_key_smiles"] for row in csv_rows(archive_root / SOURCE)}
    assert len(rebuilt) == EXPECTED["dataset"]["identities"]
    # Historical and runtime RDKit versions can serialize a few source graphs differently.
    assert len(historical) == len(rebuilt)
