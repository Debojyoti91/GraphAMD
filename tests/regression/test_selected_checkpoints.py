"""Opt-in strict load of archived models on CPU without generating new evidence."""

import os
from pathlib import Path

import pytest

from amortized_molgen.models.checkpoints import selected_cvae, selected_student

pytestmark = [pytest.mark.archive, pytest.mark.hardware]


@pytest.mark.parametrize(
    ("filename", "loader"),
    [
        (
            "MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1/seed_42/model_checkpoints/cvae_only_best_validation_checkpoint.pt",
            selected_cvae,
        ),
        (
            "MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1/seed_42/MODULE21_DIRECT_RESIDUAL_MLP_BEST.pt",
            selected_student,
        ),
    ],
)
def test_archived_model_strict_load(filename, loader):
    if os.environ.get("AMG_VERIFY_CHECKPOINTS") != "1":
        pytest.skip("Set AMG_VERIFY_CHECKPOINTS=1 to stream the original checkpoints")
    root = os.environ.get("AMG_ARCHIVE_ROOT")
    if root is None:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    model = loader(Path(root) / filename)
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
