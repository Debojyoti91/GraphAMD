from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amortized_molgen.generation.motif_prior import (
    MotifPriorConfig,
    calibration_rank_score,
    fit_diagonal_gmm,
    rank_mode_summary,
    sample_diagonal_gmm,
    sample_motif_prior,
    sample_posterior_jitter,
    sample_target_gaussian,
    select_target_bank,
    validate_latent_bank,
)


def make_bank():
    return {
        "z_mean": np.arange(48, dtype=np.float32).reshape(8, 6) / 10.0,
        "z_logvar": np.zeros((8, 6), dtype=np.float32),
        "graph_indices": np.array([0, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64),
        "target_indices": np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
    }


def test_validate_bank():
    result = validate_latent_bank(make_bank())
    assert result["z_mean"].shape == (8, 6)
    assert result["z_mean"].dtype == np.float32


def test_select_target_bank_deduplicates_graphs():
    result = select_target_bank(make_bank(), target_index=0, max_rows=None)
    assert result["graph_indices"].tolist() == [0, 1, 2]
    assert result["bank_row_indices"].tolist() == [0, 2, 3]


def test_posterior_jitter_exact_formula():
    bank = make_bank()
    rng1 = np.random.RandomState(17)
    actual = sample_posterior_jitter(
        bank["z_mean"], bank["z_logvar"], count=5, rng=rng1, scale=0.25
    )
    rng2 = np.random.RandomState(17)
    indices = rng2.choice(8, size=5, replace=False)
    epsilon = rng2.normal(size=(5, 6)).astype(np.float32)
    expected = bank["z_mean"][indices] + 0.25 * epsilon
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)


def test_target_gaussian_shape_and_dtype():
    actual = sample_target_gaussian(
        make_bank()["z_mean"], count=13, rng=np.random.RandomState(3)
    )
    assert actual.shape == (13, 6)
    assert actual.dtype == np.float32


def test_fit_and_sample_diagonal_gmm():
    rng = np.random.RandomState(4)
    values = np.concatenate(
        [
            rng.normal(-2, 0.2, size=(80, 3)),
            rng.normal(2, 0.2, size=(80, 3)),
        ]
    ).astype(np.float32)
    model = fit_diagonal_gmm(values, n_components=2, seed=42, target_index=1)
    samples = sample_diagonal_gmm(model, count=50, rng=np.random.RandomState(9))
    assert model.converged_
    assert samples.shape == (50, 3)
    assert np.isfinite(samples).all()


def test_sample_motif_prior_dispatch():
    bank = make_bank()
    values = sample_motif_prior(
        mode="posterior_jitter_bank_std0.25",
        bank=bank,
        count=4,
        rng=np.random.RandomState(1),
        config=MotifPriorConfig(),
    )
    assert values.shape == (4, 6)


def test_calibration_score_contract():
    assert calibration_rank_score(
        tier0_percent_of_attempts=80,
        tier1_percent_of_attempts=20,
        tier3_percent_of_attempts=10,
    ) == pytest.approx(27.0)


def test_rank_mode_summary():
    frame = pd.DataFrame(
        [
            {
                "mode": "a",
                "tier0_percent_of_attempts": 80,
                "tier1_percent_of_attempts": 30,
                "tier1_percent_of_tier0": 37.5,
                "tier2_percent_of_attempts": 28,
                "tier3_percent_of_attempts": 27,
                "mean_qed_tier1": 0.6,
                "scaffold_novel_tier1_pct": 50,
            },
            {
                "mode": "b",
                "tier0_percent_of_attempts": 99,
                "tier1_percent_of_attempts": 10,
                "tier1_percent_of_tier0": 10.1,
                "tier2_percent_of_attempts": 9,
                "tier3_percent_of_attempts": 8,
                "mean_qed_tier1": 0.5,
                "scaffold_novel_tier1_pct": 70,
            },
        ]
    )
    ranking = rank_mode_summary(frame)
    assert ranking.iloc[0]["mode"] == "a"
