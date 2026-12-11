import os
from pathlib import Path

import numpy as np
import pytest

from amortized_molgen.evaluation.archive import csv_rows
from amortized_molgen.evaluation.step2 import HELDOUT, STEP2, replay_shuffled_mlp

pytestmark = pytest.mark.archive


def test_step2_shuffled_checkpoint_reproduces_archived_heldout_predictions():
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting or os.environ.get("AMG_VERIFY_LATENTS") != "1":
        pytest.skip("Set AMG_ARCHIVE_ROOT and AMG_VERIFY_LATENTS=1")
    root = Path(setting)
    latents, metrics = replay_shuffled_mlp(root)
    predicted_fields = ("predicted_residual_standardized", "predicted_z_optimized")
    with np.load(root / HELDOUT, allow_pickle=False) as historical:
        for field in predicted_fields:
            assert latents[field].shape == (50_000, 128)
            np.testing.assert_allclose(
                latents[field], historical[field], atol=1e-6, rtol=0, err_msg=field
            )

    reference = next(
        row
        for row in csv_rows(root / STEP2 / "STEP2_LATENT_RECOVERY_ALL_METHODS.csv")
        if row["method"] == "Shuffled-label MLP"
    )
    for field in metrics.keys() - {"per_target"}:
        assert metrics[field] == pytest.approx(float(reference[field]), abs=1e-6, rel=0)

    reference_by_target = {
        row["target"]: row
        for row in csv_rows(root / STEP2 / "STEP2_CONTROL_LATENT_PER_TARGET.csv")
        if row["method"] == "Shuffled-label MLP"
    }
    assert metrics["per_target"].keys() == reference_by_target.keys()
    for target, target_result in metrics["per_target"].items():
        reference_row = reference_by_target[target]
        assert target_result["n"] == int(reference_row["n_test_pairs"]) == 5000
        for field in target_result.keys() - {"n"}:
            assert target_result[field] == pytest.approx(
                float(reference_row[field]), abs=1e-6, rel=0
            )
