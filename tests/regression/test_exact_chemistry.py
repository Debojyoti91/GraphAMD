"""Recalculate molecular characterization from structures against the full source."""

import os
from pathlib import Path
from statistics import median

import pytest
from rdkit import Chem

from amortized_molgen.chemistry.quality import (
    maximum_source_similarity,
    morgan_fingerprint,
    synthetic_accessibility,
)
from amortized_molgen.evaluation.archive import AUDITED_SOURCE, CHEMISTRY, csv_rows

pytestmark = pytest.mark.archive


def test_exact_fingerprint_and_sa_recalculation():
    root = os.environ.get("AMG_ARCHIVE_ROOT")
    if not root:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    if os.environ.get("AMG_EXACT_CHEMISTRY") != "1":
        pytest.skip(
            "Set AMG_EXACT_CHEMISTRY=1 for full source-by-product Tanimoto calculation"
        )
    archive = Path(root)
    source = [
        morgan_fingerprint(Chem.MolFromSmiles(row["audited_graph_key"]))
        for row in csv_rows(archive / AUDITED_SOURCE)
    ]
    scores = {}
    per_method = {"CVAE_MLP": [], "Graph_DiT": []}
    for row in csv_rows(archive / CHEMISTRY):
        if row["qualification_definition"] != "original":
            continue
        smiles = row["chemistry_smiles"]
        if smiles not in scores:
            mol = Chem.MolFromSmiles(smiles)
            scores[smiles] = (
                maximum_source_similarity(mol, source),
                synthetic_accessibility(mol),
            )
        nearest, sa = scores[smiles]
        assert nearest == pytest.approx(float(row["max_source_tanimoto"]), abs=1e-10)
        assert sa == pytest.approx(float(row["SA_score"]), abs=1e-6)
        per_method[row["method"]].append((nearest, sa))
    assert len(source) == 93814 and len(scores) == 12352
    assert median([value[0] for value in per_method["CVAE_MLP"]]) == pytest.approx(
        0.324324, abs=5e-7
    )
    assert median([value[0] for value in per_method["Graph_DiT"]]) == pytest.approx(
        0.463415, abs=5e-7
    )
    assert median([value[1] for value in per_method["CVAE_MLP"]]) == pytest.approx(
        3.101316, abs=5e-7
    )
    assert median([value[1] for value in per_method["Graph_DiT"]]) == pytest.approx(
        3.665629, abs=5e-7
    )
