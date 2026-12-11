import numpy as np
from rdkit import Chem

from amortized_molgen.chemistry.preprocessing import (
    ATOM_TYPES,
    BOND_CHANNELS,
    MOTIF_NAMES,
    PreprocessingConfig,
    annotate_smiles_for_test,
    mol_to_graph,
    run_motif_smoke_tests,
    validate_config,
)


def test_motif_smoke_suite():
    run_motif_smoke_tests()


def test_n_rich_definitions_are_nested_but_distinct():
    diamine = annotate_smiles_for_test("NCCN")
    aminopyridine = annotate_smiles_for_test("Nc1ncccc1")
    assert diamine["has_n_rich"]
    assert not diamine["has_strict_n_rich"]
    assert aminopyridine["has_n_rich"]
    assert aminopyridine["has_strict_n_rich"]


def test_corrected_n_rich_diazine_is_not_identical_to_diazine():
    pyrimidine = annotate_smiles_for_test("n1cnccc1")
    aminopyrimidine = annotate_smiles_for_test("Nc1ncncc1")
    assert pyrimidine["has_diazine"]
    assert not pyrimidine["has_n_rich_diazine"]
    assert aminopyrimidine["has_diazine"]
    assert aminopyrimidine["has_n_rich_diazine"]


def test_triazine_excludes_tetrazine():
    triazine = annotate_smiles_for_test("n1cncnc1")
    tetrazine = annotate_smiles_for_test("n1ncnnc1")
    assert triazine["has_triazine"]
    assert not tetrazine["has_triazine"]
    assert tetrazine["legacy_has_triazine"]


def test_azole_excludes_pyrrole_but_keeps_imidazole():
    pyrrole = annotate_smiles_for_test("[nH]1cccc1")
    imidazole = annotate_smiles_for_test("c1ncc[nH]1")
    assert not pyrrole["has_azole"]
    assert pyrrole["legacy_has_azole"]
    assert imidazole["has_azole"]


def test_graph_tensor_schema():
    cfg = PreprocessingConfig()
    validate_config(cfg)
    mol = Chem.MolFromSmiles("Nc1ncncc1")
    adjacency, features = mol_to_graph(mol, cfg)
    assert adjacency.shape == (
        cfg.max_atoms,
        cfg.max_atoms,
        len(BOND_CHANNELS),
    )
    assert features.shape == (cfg.max_atoms, len(ATOM_TYPES))
    assert np.all(adjacency.sum(axis=-1) == 1)
    assert np.all(features.sum(axis=-1) == 1)
    assert np.array_equal(adjacency, np.transpose(adjacency, (1, 0, 2)))
    diagonal = adjacency[np.arange(cfg.max_atoms), np.arange(cfg.max_atoms)]
    expected = np.zeros_like(diagonal)
    expected[:, 0] = 1
    assert np.array_equal(diagonal, expected)


def test_frozen_public_motif_order():
    assert MOTIF_NAMES == (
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
