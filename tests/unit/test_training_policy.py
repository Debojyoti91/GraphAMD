from __future__ import annotations

import numpy as np

from amortized_molgen.data.training_policy import (
    build_training_policy,
    condition_row_factors,
    effective_sample_fraction,
    epoch_permutation,
    normalize_mean_one,
    training_policy_hash,
)


def toy():
    base = np.asarray(
        [0, 0, 1, 2, 2, 2],
        dtype=np.int64,
    )

    conditions = np.zeros(
        (6, 10),
        dtype=np.uint8,
    )

    conditions[0, 0] = 1
    conditions[1, 1] = 1
    conditions[2, 0] = 1
    conditions[3, 0] = 1
    conditions[4, 1] = 1
    conditions[5, 2] = 1

    active = np.zeros(
        10,
        dtype=np.uint8,
    )
    active[:3] = 1

    return base, conditions, active


def test_normalize_mean_one():
    values = np.asarray(
        [1.0, 2.0, 3.0],
        dtype=np.float64,
    )
    output = normalize_mean_one(values)
    assert np.isclose(output.mean(), 1.0)


def test_uniform_policy():
    base, conditions, active = toy()
    built = build_training_policy(
        "uniform_loss_v1",
        base,
        conditions,
        active,
    )
    assert np.array_equal(
        built["loss_weights"],
        np.ones(len(base), dtype=np.float64),
    )
    assert np.isclose(
        effective_sample_fraction(built["loss_weights"]),
        1.0,
    )


def test_molecule_normalized_policy():
    base, conditions, active = toy()
    built = build_training_policy(
        "molecule_normalized_v1",
        base,
        conditions,
        active,
    )
    assert np.allclose(
        built["molecule_totals"],
        built["molecule_totals"][0],
    )


def test_tempered_policy_bounds():
    base, conditions, active = toy()
    built = build_training_policy(
        "molecule_tempered_motif_v1",
        base,
        conditions,
        active,
        temper_alpha=0.5,
        rarity_min=0.5,
        rarity_max=2.0,
    )
    factors = built["motif_rarity_factors"]
    assert np.all(factors >= 0.5)
    assert np.all(factors <= 2.0)
    assert np.all(built["loss_weights"] > 0)
    assert np.isclose(
        built["loss_weights"].mean(),
        1.0,
    )


def test_geometric_mean_row_factor():
    conditions = np.zeros(
        (2, 10),
        dtype=np.uint8,
    )
    conditions[0, 0] = 1
    conditions[0, 1] = 1
    conditions[1, 2] = 1

    factors = np.ones(
        10,
        dtype=np.float64,
    )
    factors[0] = 1.0
    factors[1] = 4.0
    factors[2] = 2.0

    output = condition_row_factors(
        conditions,
        factors,
    )
    assert np.allclose(
        output,
        np.asarray([2.0, 2.0]),
    )


def test_policy_hash_deterministic():
    rows = np.asarray(
        [0, 1],
        dtype=np.int64,
    )
    base = np.asarray(
        [4, 5],
        dtype=np.int64,
    )
    weights = np.asarray(
        [1.0, 1.0],
        dtype=np.float64,
    )

    first = training_policy_hash(
        "profile",
        "policy",
        rows,
        base,
        weights,
    )
    second = training_policy_hash(
        "profile",
        "policy",
        rows,
        base,
        weights,
    )
    assert first == second


def test_epoch_permutation():
    first = epoch_permutation(
        100,
        seed=42,
        epoch=0,
    )
    repeated = epoch_permutation(
        100,
        seed=42,
        epoch=0,
    )
    next_epoch = epoch_permutation(
        100,
        seed=42,
        epoch=1,
    )

    assert np.array_equal(
        first,
        repeated,
    )
    assert not np.array_equal(
        first,
        next_epoch,
    )
    assert np.array_equal(
        np.sort(first),
        np.arange(100),
    )
