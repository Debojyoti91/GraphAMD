from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amortized_molgen.chemistry.identity import get_molecule
from amortized_molgen.chemistry.preprocessing import (
    ATOM_TYPES,
    PreprocessingConfig,
    mol_to_graph,
)
from amortized_molgen.generation.patched_decoder import (
    PatchedDecoderConfig,
    candidate_would_close_small_ring,
    canonical_decoded_smiles,
    decode_graph_probabilities,
    edge_metrics,
    summarize_decoder_audit,
    true_typed_edges,
)


def test_ring_first_removes_valence_competition_from_lower_ranked_chord():
    mol = get_molecule("c1ccncc1")
    adjacency, features = mol_to_graph(mol, PreprocessingConfig())
    true_edges = true_typed_edges(adjacency, features)
    nitrogen = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() == "N")
    remote = next(
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetIdx() != nitrogen
        and not mol.GetBondBetweenAtoms(nitrogen, atom.GetIdx())
    )
    a, b = sorted((nitrogen, remote))
    probabilities = adjacency.astype(float) * 0.9
    probabilities[a, b] = probabilities[b, a] = [0.0, 0.0, 0.0, 0.98, 0.0]
    patched, reason, edges, stats = decode_graph_probabilities(
        probabilities,
        features,
        mode="patched_arom1_ringfirst",
        atom_types=ATOM_TYPES,
        true_edges=true_edges,
    )
    assert reason == "ok"
    assert canonical_decoded_smiles(patched) == "c1ccncc1"
    assert stats["rejected_reason_valence"] == 1
    assert edge_metrics(edges, adjacency, features)["exact_edge_pair_match"]
    _, _, ordinary_edges, ordinary_stats = decode_graph_probabilities(
        probabilities,
        features,
        mode="patched_arom1",
        atom_types=ATOM_TYPES,
        true_edges=true_edges,
    )
    assert ordinary_stats["rejected_true_aromatic_bond"] >= 1
    assert not edge_metrics(ordinary_edges, adjacency, features)[
        "exact_edge_pair_match"
    ]
    assert candidate_would_close_small_ring(
        true_edges - {min(true_edges)}, *min(true_edges)[:2]
    )
    assert not candidate_would_close_small_ring(true_edges, 0, 30)


def test_decoder_retains_disconnected_attempts_and_invalid_modes():
    adjacency, features = mol_to_graph(get_molecule("CCO"), PreprocessingConfig())
    disconnected = np.zeros_like(adjacency)
    disconnected[:, :, 0] = 1
    mol, reason, _, stats = decode_graph_probabilities(
        disconnected,
        features,
        mode="patched_arom1_ringfirst_repair",
        atom_types=ATOM_TYPES,
    )
    assert mol is None and reason == "too_small_after_fragment"
    assert stats["sanitize_failed_final"] == 1 and stats["repair_pool_count"] == 0
    with pytest.raises(ValueError, match="Unknown decode mode"):
        decode_graph_probabilities(
            adjacency, features, mode="invalid", atom_types=ATOM_TYPES
        )
    cfg = replace(
        PatchedDecoderConfig(), threshold=0.95, require_real_prob_beats_no_bond=False
    )
    mol, _, _, stats = decode_graph_probabilities(
        adjacency.astype(float) * 0.9,
        features,
        mode="patched_arom1_ringfirst",
        atom_types=ATOM_TYPES,
        config=cfg,
    )
    assert mol is None and stats["candidate_count"] == 0


def test_decoder_audit_reports_both_valid_only_and_attempt_denominators():
    base = dict.fromkeys(
        (
            "edge_precision",
            "edge_recall",
            "edge_f1",
            "extra_bonds",
            "missing_bonds",
            "exact_edge_pair_match",
            "rejected_true_bond",
            "rejected_true_aromatic_bond",
            "candidate_true_bond",
            "candidate_true_aromatic_bond",
            "repair_added_true_bond",
            "repair_added_true_aromatic_bond",
        ),
        0,
    )
    rows = [
        dict(
            base,
            threshold=0.5,
            decode_mode="ringfirst",
            target=target,
            valid=valid,
            motif_survived=hit,
        )
        for target, valid, hit in [
            ("pyridine", True, True),
            ("pyridine", False, False),
            ("azole", False, False),
        ]
    ]
    by_target, overall, diagnostics = summarize_decoder_audit(pd.DataFrame(rows))
    assert by_target["motif_survived_pct_of_valid"].tolist() == [100, 0]
    assert by_target["motif_survived_pct_of_examples"].tolist() == [50, 0]
    assert overall.iloc[0]["valid_pct"] == pytest.approx(100 / 3)
    assert set(diagnostics["target"]) == {"pyridine", "azole"}
    with pytest.raises(ValueError, match="empty decoder audit"):
        summarize_decoder_audit(pd.DataFrame())
