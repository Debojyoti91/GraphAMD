"""Checkpoint verification and strict loading for selected archived models."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from amortized_molgen.models.cvae_model import CVAEConfig, OriginalCVAEOnlyBundle
from amortized_molgen.optimization.residual import (
    DirectConditionalResidualMLP,
    ResidualConfig,
)

CVAE_EPOCH3_SHA256 = "9964de394e84b996718c18e7c1105c4c8c0a64de59d8d381715278559075202c"
MLP_SHA256 = "60c41fd7d6fa45f2d5f9198ff61ccbf73d43fb8ede9a6073d23e7e272399d9c5"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_known(path: Path, sha256: str) -> dict[str, Any]:
    actual = sha256_file(path)
    if actual != sha256:
        raise ValueError(f"Checkpoint checksum mismatch for {path.name}: {actual}")
    # These author-owned checkpoints contain historical training RNG metadata.
    return torch.load(path, map_location="cpu", weights_only=False)


def selected_cvae(path: Path) -> OriginalCVAEOnlyBundle:
    """Load and freeze the original epoch-three CVAE after byte verification."""
    payload = _load_known(path, CVAE_EPOCH3_SHA256)
    if payload["completed_epoch"] != 3:
        raise ValueError("Expected the historical epoch-three checkpoint")
    model = OriginalCVAEOnlyBundle(CVAEConfig())
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval().requires_grad_(False)


def selected_student(path: Path) -> DirectConditionalResidualMLP:
    """Load and freeze the selected Module 21 residual student."""
    payload = _load_known(path, MLP_SHA256)
    model = DirectConditionalResidualMLP(ResidualConfig())
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval().requires_grad_(False)
