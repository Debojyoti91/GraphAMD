from pathlib import Path

import torch

from amortized_molgen.models.cvae_model import CVAEConfig, OriginalCVAEOnlyBundle
from amortized_molgen.models.cvae_training import (
    MetricAccumulator,
    load_cvae_checkpoint,
    save_checkpoint,
)


def test_metric_accumulator():
    accumulator = MetricAccumulator()
    losses = {
        "total_loss": torch.tensor(2.0),
        "reconstruction_loss": torch.tensor(1.0),
        "adjacency_loss": torch.tensor(0.6),
        "feature_loss": torch.tensor(0.4),
        "kl_loss": torch.tensor(0.2),
        "motif_loss": torch.tensor(0.3),
        "qed_loss": torch.tensor(0.1),
    }
    accumulator.update(losses, 4)
    assert accumulator.means()["total_loss"] == 2.0


def test_checkpoint_strict_roundtrip(tmp_path: Path):
    torch.manual_seed(9)
    cfg = CVAEConfig()
    source = OriginalCVAEOnlyBundle(cfg)
    checkpoint = tmp_path / "checkpoint.pt"
    payload = {
        "model_family": "CVAE_ONLY",
        "model_state_dict": source.state_dict(),
    }
    save_checkpoint(checkpoint, payload)
    target = OriginalCVAEOnlyBundle(cfg)
    loaded = load_cvae_checkpoint(checkpoint, target, strict=True)
    assert loaded["model_family"] == "CVAE_ONLY"
    for key, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[key])
