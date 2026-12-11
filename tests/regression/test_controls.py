"""Check additional configurations, denominator contracts, and negative controls."""

import os
from pathlib import Path

import pytest

from amortized_molgen.evaluation.archive import (
    guidance,
    initialization,
    oxygen_sulfur,
    reinvent_three_seeds,
    six_methods,
)

pytestmark = pytest.mark.archive


@pytest.fixture(scope="module")
def archive_root():
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    return Path(setting)


def test_six_matched_generators(archive_root):
    result = six_methods(archive_root)
    assert {row["attempts"] for row in result.values()} == {50000}
    assert result["target_mean_residual_control"]["qualified"] == 8909
    assert result["within_target_shuffled_mlp"]["qualified"] == 8892
    assert result["direct_residual_mlp"]["qualified"] == 9331


def test_graphdit_guidance_sensitivity(archive_root):
    result = guidance(archive_root)
    assert set(result) == {"0.0", "1.0", "2.0", "3.0"}
    assert {row["attempts"] for row in result.values()} == {500}
    assert [result[scale]["qualified"] for scale in ("0.0", "1.0", "2.0", "3.0")] == [
        86,
        131,
        132,
        146,
    ]


def test_matched_train_heldout_bank_control(archive_root):
    result = initialization(archive_root)
    assert result["training_bank"]["attempts"] == result["heldout"]["attempts"] == 5000
    assert [result[arm]["qualified"] for arm in ("training_bank", "heldout")] == [
        1437,
        1324,
    ]


def test_oxygen_sulfur_negative_controls(archive_root):
    result = oxygen_sulfur(archive_root)
    zinc, external = result["heldout_zinc"], result["scaffold_disjoint_chembl37"]
    assert zinc["direct_residual_mlp"]["qualified"] == 3837
    assert external["direct_residual_mlp"]["qualified"] == 3724
    assert zinc["random_norm_matched_7101"]["qualified"] == 4016
    assert external["surrogate_optimized_teacher"]["qualified"] == 3777


def test_reinvent_online_protocol(archive_root):
    result = reinvent_three_seeds(archive_root)
    assert result["REINVENT4"]["42"]["qualified"] == 25854
    assert result["Direct MLP"]["42"]["qualified"] == 13053
    assert result["REINVENT4"]["42"]["qualified_per_online_minute"] == pytest.approx(
        1000.61901651
    )
    assert result["Direct MLP"]["42"]["qualified_per_online_minute"] == pytest.approx(
        2488.61080297
    )


def test_equal_total_reinvent_scaling(archive_root):
    from amortized_molgen.evaluation.archive import reinvent_scaling

    result = reinvent_scaling(archive_root)
    assert set(result) == {"1000", "2500", "5000", "10000"}
    point = result["2500"]
    mlp = point["FINAL_CVAE_DIRECT_RESIDUAL_MLP_EQUAL_TOTAL_BUDGET"]
    reinvent = point["REINVENT4_EQUAL_TOTAL_ORACLE_BUDGET"]
    assert mlp["attempts"] == reinvent["attempts"] == 25000
    assert reinvent["adaptation_calls"] == 20000 and reinvent["sampling_calls"] == 5000
    assert mlp["qualified"] == 6972 and reinvent["qualified"] == 9082
    assert mlp["qualified_per_online_minute"] == pytest.approx(2612.278288)
    assert reinvent["qualified_per_online_minute"] == pytest.approx(629.033628)
