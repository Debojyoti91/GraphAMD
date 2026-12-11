from __future__ import annotations

import numpy as np
import pandas as pd

from amortized_molgen.data.condition_expansion import (
    MOTIF_COLUMNS,
    MOTIF_NAMES,
    PROFILE_SPECS,
    build_hierarchy_audit,
    build_n_rich_audit,
    build_profile,
    condition_profile_hash,
    split_assignment_hash,
    validate_profile,
)


def toy():
    rows = [
        {
            "graph_index": 0,
            "source_index": 0,
            "graph_key_smiles": "n1ccccc1",
            "split_group_key": "g0",
            "split": "train",
            "motif_positive": True,
            "motif_aromatic_n": 1,
            "motif_pyridine": 1,
            "motif_pyrimidine": 0,
            "motif_diazine": 0,
            "motif_triazine": 0,
            "motif_azole": 0,
            "motif_n_rich": 1,
            "motif_strict_n_rich": 1,
            "motif_n_rich_diazine": 0,
            "motif_fused_aza": 0,
        },
        {
            "graph_index": 1,
            "source_index": 1,
            "graph_key_smiles": "n1cnccc1",
            "split_group_key": "g1",
            "split": "validation",
            "motif_positive": True,
            "motif_aromatic_n": 1,
            "motif_pyridine": 0,
            "motif_pyrimidine": 1,
            "motif_diazine": 1,
            "motif_triazine": 0,
            "motif_azole": 0,
            "motif_n_rich": 1,
            "motif_strict_n_rich": 1,
            "motif_n_rich_diazine": 0,
            "motif_fused_aza": 0,
        },
        {
            "graph_index": 2,
            "source_index": 2,
            "graph_key_smiles": "NCCN",
            "split_group_key": "g2",
            "split": "test",
            "motif_positive": True,
            "motif_aromatic_n": 0,
            "motif_pyridine": 0,
            "motif_pyrimidine": 0,
            "motif_diazine": 0,
            "motif_triazine": 0,
            "motif_azole": 0,
            "motif_n_rich": 1,
            "motif_strict_n_rich": 0,
            "motif_n_rich_diazine": 0,
            "motif_fused_aza": 0,
        },
    ]

    frame = pd.DataFrame(rows)

    truth = frame[list(MOTIF_COLUMNS)].astype(np.uint8).to_numpy()

    return (
        frame,
        truth,
    )


def test_hash_deterministic():
    base = np.array(
        [0, 1],
        dtype=np.int64,
    )

    splits = np.array(
        [0, 1],
        dtype=np.uint8,
    )

    kinds = np.array(
        [0, 1],
        dtype=np.uint8,
    )

    conditions = np.zeros(
        (
            2,
            len(MOTIF_NAMES),
        ),
        dtype=np.uint8,
    )

    conditions[0, 0] = 1
    conditions[1, :2] = 1

    assert condition_profile_hash(
        "x",
        base,
        splits,
        kinds,
        conditions,
    ) == condition_profile_hash(
        "x",
        base,
        splits,
        kinds,
        conditions,
    )


def test_split_hash_sensitive():
    frame, _ = toy()

    original_hash = split_assignment_hash(frame)

    changed = frame.copy()

    changed.loc[
        0,
        "split",
    ] = "test"

    assert split_assignment_hash(changed) != original_hash


def test_profiles():
    frame, truth = toy()

    singleton = build_profile(
        frame,
        truth,
        "all10_singleton_v1",
        PROFILE_SPECS["all10_singleton_v1"],
    )

    assert len(singleton["base_indices"]) == int(truth.sum())

    assert np.all(singleton["condition_matrix"].sum(axis=1) == 1)

    (
        checks,
        *_,
    ) = validate_profile(
        frame,
        truth,
        singleton,
    )

    for (
        check_name,
        passed,
    ) in checks.items():
        if check_name == "all_active_motifs_present_in_all_splits":
            continue

        assert passed, check_name

    multihot = build_profile(
        frame,
        truth,
        "all10_multihot_v1",
        PROFILE_SPECS["all10_multihot_v1"],
    )

    assert len(multihot["base_indices"]) == 3

    assert np.array_equal(
        multihot["condition_matrix"],
        truth[multihot["base_indices"]],
    )

    mixed = build_profile(
        frame,
        truth,
        "all10_mixed_v1",
        PROFILE_SPECS["all10_mixed_v1"],
    )

    assert len(mixed["base_indices"]) == int(truth.sum()) + int(
        (truth.sum(axis=1) > 1).sum()
    )


def test_audits():
    frame, truth = toy()

    hierarchy = build_hierarchy_audit(truth)

    row = hierarchy.loc[
        (hierarchy["child_motif"] == "strict_n_rich")
        & (hierarchy["parent_motif"] == "n_rich")
    ].iloc[0]

    assert bool(row["child_implies_parent"])

    categories = set(
        build_n_rich_audit(
            frame,
            truth,
        )["n_rich_category"]
    )

    assert {
        "broad_and_strict",
        "broad_only",
    } <= categories
