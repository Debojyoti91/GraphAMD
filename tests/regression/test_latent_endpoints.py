"""Recalculate the report's latent fidelity using the archived endpoint arrays."""

import os
from pathlib import Path

import numpy as np
import pytest

from amortized_molgen.evaluation.archive import MODULE21
from amortized_molgen.optimization.residual import latent_recovery_metrics

pytestmark = pytest.mark.archive


def test_heldout_latent_recovery():
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    if os.environ.get("AMG_VERIFY_LATENTS") != "1":
        pytest.skip("Set AMG_VERIFY_LATENTS=1 to stream the matched endpoint arrays")
    folder = Path(setting) / MODULE21
    with np.load(
        folder / "MODULE21_TARGET_NORMALIZATION.npz", allow_pickle=False
    ) as normalization:
        scales = normalization["target_z_base_scales"]
    with np.load(
        folder / "MODULE21_FINAL_HELDOUT_LATENTS.npz", allow_pickle=False
    ) as archive:
        pairs = {
            "z_base": archive["z_base"],
            "z_optimized": archive["z_teacher"],
            "target_idx": archive["target_idx"],
        }
        assert len(pairs["z_base"]) == 50000
        for arm, expected in (
            ("z_base", 0.09614),
            ("z_direct_residual_mlp", 0.03090),
            ("z_residual_cfm", 0.05338),
        ):
            result = latent_recovery_metrics(pairs, archive[arm], scales)
            assert result["mean_endpoint_rmse"] == pytest.approx(expected, abs=5e-6)
        result = latent_recovery_metrics(
            pairs, archive["z_direct_residual_mlp"], scales
        )
        assert result["mean_correction_cosine"] == pytest.approx(0.9468, abs=5e-5)
        assert result["mean_teacher_projection_recovery"] == pytest.approx(
            0.9360, abs=5e-5
        )
