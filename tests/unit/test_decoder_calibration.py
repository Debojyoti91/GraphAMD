from __future__ import annotations

import numpy as np
import pandas as pd

from amortized_molgen.generation.decoder_calibration import (
    decode_graph_probabilities_with_budget,
    estimate_bond_budget,
    summarize_threshold_budget_sweep,
)
from amortized_molgen.generation.patched_decoder import PatchedDecoderConfig

ATOM_TYPES = ("PAD", "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "UNK")


def simple_probabilities():
    adjacency = np.zeros((37, 37, 5), dtype=np.float32)
    adjacency[:, :, 0] = 0.99
    features = np.zeros((37, len(ATOM_TYPES)), dtype=np.float32)
    features[:, 0] = 0.99
    for index in range(4):
        features[index, :] = 0.0
        features[index, 1] = 0.99
    for i, j, probability in ((0, 1, 0.95), (1, 2, 0.90), (2, 3, 0.85)):
        adjacency[i, j, 0] = adjacency[j, i, 0] = 0.01
        adjacency[i, j, 1] = adjacency[j, i, 1] = probability
    return adjacency, features


def test_budget_estimators():
    adjacency, features = simple_probabilities()
    assert (
        estimate_bond_budget(
            mode="none",
            multiplier=1.0,
            adjacency_probability=adjacency,
            feature_probability=features,
            threshold=0.35,
            unknown_index=12,
        )
        is None
    )
    assert (
        estimate_bond_budget(
            mode="atom_count",
            multiplier=1.0,
            adjacency_probability=adjacency,
            feature_probability=features,
            threshold=0.35,
            unknown_index=12,
        )
        == 4
    )
    assert (
        estimate_bond_budget(
            mode="prob_sum",
            multiplier=1.0,
            adjacency_probability=adjacency,
            feature_probability=features,
            threshold=0.35,
            unknown_index=12,
        )
        == 3
    )


def test_decode_budget_cap_is_enforced():
    adjacency, features = simple_probabilities()
    molecule, reason, selected, stats = decode_graph_probabilities_with_budget(
        adjacency,
        features,
        mode="patched_arom1",
        atom_types=ATOM_TYPES,
        bond_budget_k=2,
        unknown_index=12,
        config=PatchedDecoderConfig(threshold=0.35),
    )
    assert molecule is not None, reason
    assert len(selected) == 2
    assert stats["budget_k"] == 2
    assert stats["budget_stop_first_pass"] >= 1


def test_production_selection_excludes_true_bond_count():
    rows = []
    for mode, survival, budget in (
        ("patched_arom1", 1, "atom_count"),
        ("patched_arom1", 1, "true_bond_count"),
    ):
        for target in ("pyrimidine", "azole"):
            rows.append(
                {
                    "threshold": 0.35,
                    "decode_mode": mode,
                    "budget_mode": budget,
                    "budget_multiplier": 1.0,
                    "target": target,
                    "valid": True,
                    "motif_survived": bool(survival),
                    "edge_precision": 1.0 if budget == "true_bond_count" else 0.8,
                    "edge_recall": 1.0 if budget == "true_bond_count" else 0.8,
                    "edge_f1": 1.0 if budget == "true_bond_count" else 0.8,
                    "extra_bonds": 0.0,
                    "missing_bonds": 0.0,
                    "exact_edge_pair_match": True,
                    "budget_k": 3,
                    "rejected_true_bond": 0,
                    "rejected_true_aromatic_bond": 0,
                }
            )
    _, global_summary, selected, _ = summarize_threshold_budget_sweep(
        pd.DataFrame(rows), hard_motifs=("pyrimidine", "azole")
    )
    assert not bool(
        global_summary.loc[
            global_summary.budget_mode == "true_bond_count", "eligible_for_production"
        ].iloc[0]
    )
    assert selected.iloc[0]["budget_mode"] == "atom_count"
