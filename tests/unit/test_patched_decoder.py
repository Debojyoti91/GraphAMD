from __future__ import annotations

import numpy as np
from rdkit import Chem

from amortized_molgen.generation.patched_decoder import (
    BOND_ORDER_OLD,
    BOND_ORDER_PATCHED,
    PatchedDecoderConfig,
    candidate_sort_key,
    decode_graph_probabilities,
    edge_metrics,
    target_hit,
)

ATOM_TYPES = ("PAD", "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "UNK")


def test_aromatic_prefilter_patch_is_exact():
    assert BOND_ORDER_OLD[4] == 1.5
    assert BOND_ORDER_PATCHED[4] == 1.0


def test_ringfirst_prioritizes_aromatic_candidate():
    aromatic = {"ch": 4, "prob": 0.6}
    single = {"ch": 1, "prob": 0.9}
    assert candidate_sort_key(aromatic, "patched_arom1_ringfirst") > candidate_sort_key(
        single, "patched_arom1_ringfirst"
    )
    assert candidate_sort_key(aromatic, "patched_arom1") < candidate_sort_key(
        single, "patched_arom1"
    )


def test_corrected_strict_n_rich_definition():
    diamine = Chem.MolFromSmiles("NCCN")
    aminopyridine = Chem.MolFromSmiles("Nc1ccccn1")
    assert target_hit(diamine, "n_rich")
    assert not target_hit(diamine, "strict_n_rich")
    assert target_hit(aminopyridine, "n_rich")
    assert target_hit(aminopyridine, "strict_n_rich")


def test_edge_metrics_exact_pair_match():
    adjacency = np.zeros((4, 4, 5), dtype=np.float32)
    adjacency[:, :, 0] = 1.0
    features = np.zeros((4, len(ATOM_TYPES)), dtype=np.float32)
    features[:, 0] = 1.0
    for index in range(3):
        features[index, :] = 0.0
        features[index, 1] = 1.0
    for i, j in ((0, 1), (1, 2)):
        adjacency[i, j, :] = 0.0
        adjacency[j, i, :] = 0.0
        adjacency[i, j, 1] = 1.0
        adjacency[j, i, 1] = 1.0
    metrics = edge_metrics({(0, 1, 1), (1, 2, 1)}, adjacency, features)
    assert metrics["exact_edge_pair_match"]
    assert metrics["edge_f1"] == 1.0


def test_simple_three_carbon_decode():
    n_atoms = 37
    adjacency = np.zeros((n_atoms, n_atoms, 5), dtype=np.float32)
    adjacency[:, :, 0] = 0.99
    features = np.zeros((n_atoms, len(ATOM_TYPES)), dtype=np.float32)
    features[:, 0] = 0.99
    for index in range(3):
        features[index, :] = 0.0
        features[index, 1] = 0.99
    for i, j in ((0, 1), (1, 2)):
        adjacency[i, j, 0] = adjacency[j, i, 0] = 0.01
        adjacency[i, j, 1] = adjacency[j, i, 1] = 0.95
    molecule, reason, selected, _ = decode_graph_probabilities(
        adjacency,
        features,
        mode="patched_arom1_ringfirst",
        atom_types=ATOM_TYPES,
        config=PatchedDecoderConfig(threshold=0.35),
    )
    assert molecule is not None, reason
    assert len(selected) == 2
