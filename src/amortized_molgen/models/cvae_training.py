from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from amortized_molgen.models.cvae_model import (
    CVAEConfig,
    OriginalCVAEOnlyBundle,
    compute_cvae_losses,
)


METRIC_NAMES: Tuple[str, ...] = (
    "total_loss",
    "reconstruction_loss",
    "adjacency_loss",
    "feature_loss",
    "kl_loss",
    "motif_loss",
    "qed_loss",
)


class MetricAccumulator:
    def __init__(self) -> None:
        self.weighted_sums = {name: 0.0 for name in METRIC_NAMES}
        self.examples = 0
        self.batches = 0

    def update(self, losses: Mapping[str, torch.Tensor], batch_size: int) -> None:
        for name in METRIC_NAMES:
            self.weighted_sums[name] += float(
                losses[name].detach().float().cpu()
            ) * int(batch_size)
        self.examples += int(batch_size)
        self.batches += 1

    def means(self) -> Dict[str, float]:
        if self.examples == 0:
            raise RuntimeError("Cannot summarize an empty epoch.")
        return {
            name: value / float(self.examples)
            for name, value in self.weighted_sums.items()
        }


def capture_rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def batch_targets(
    batch: Mapping[str, torch.Tensor],
    motif_store: torch.Tensor,
    qed_store: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    graph_indices = batch["graph_index"]
    return motif_store[graph_indices], qed_store[graph_indices]


def run_training_epoch(
    *,
    model: OriginalCVAEOnlyBundle,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    loader: Iterable[Mapping[str, torch.Tensor]],
    device: torch.device,
    transfer_batch,
    motif_store: torch.Tensor,
    qed_store: torch.Tensor,
    kl_weight: float,
    use_amp: bool = False,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    model.train()
    accumulator = MetricAccumulator()
    maximum_unclipped_gradient_norm = 0.0
    start = time.perf_counter()

    for cpu_batch in loader:
        batch = transfer_batch(cpu_batch, device)
        motif_truth, qed_truth = batch_targets(batch, motif_store, qed_store)
        optimizer.zero_grad(set_to_none=True)

        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp and device.type == "cuda"
            else torch.autocast(device_type=device.type, enabled=False)
        )
        with autocast_context:
            losses = compute_cvae_losses(
                model,
                batch["adjacency"],
                batch["features"],
                batch["condition"],
                motif_truth,
                qed_truth,
                batch["loss_weight"],
                kl_weight=kl_weight,
                sample=True,
            )

        if not bool(torch.isfinite(losses["total_loss"]).all().item()):
            raise FloatingPointError("Non-finite training loss encountered.")

        if scaler is not None:
            scaler.scale(losses["total_loss"]).backward()
            scaler.unscale_(optimizer)
        else:
            losses["total_loss"].backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), model.cfg.gradient_clip_norm
        )
        gradient_norm_value = float(gradient_norm.detach().float().cpu())
        if not math.isfinite(gradient_norm_value):
            raise FloatingPointError("Non-finite gradient norm encountered.")
        maximum_unclipped_gradient_norm = max(
            maximum_unclipped_gradient_norm, gradient_norm_value
        )

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        accumulator.update(losses, int(batch["adjacency"].shape[0]))

    elapsed = time.perf_counter() - start
    return accumulator.means(), {
        "batches": accumulator.batches,
        "examples": accumulator.examples,
        "elapsed_seconds": elapsed,
        "examples_per_second": accumulator.examples / max(elapsed, 1.0e-12),
        "maximum_unclipped_gradient_norm": maximum_unclipped_gradient_norm,
    }


def run_evaluation(
    *,
    model: OriginalCVAEOnlyBundle,
    loader: Iterable[Mapping[str, torch.Tensor]],
    device: torch.device,
    transfer_batch,
    motif_store: torch.Tensor,
    qed_store: torch.Tensor,
    kl_weight: float,
    sample: bool = False,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    model.eval()
    accumulator = MetricAccumulator()
    start = time.perf_counter()
    with torch.no_grad():
        for cpu_batch in loader:
            batch = transfer_batch(cpu_batch, device)
            motif_truth, qed_truth = batch_targets(batch, motif_store, qed_store)
            losses = compute_cvae_losses(
                model,
                batch["adjacency"],
                batch["features"],
                batch["condition"],
                motif_truth,
                qed_truth,
                torch.ones_like(batch["loss_weight"]),
                kl_weight=kl_weight,
                sample=sample,
            )
            if not bool(torch.isfinite(losses["total_loss"]).all().item()):
                raise FloatingPointError("Non-finite evaluation loss encountered.")
            accumulator.update(losses, int(batch["adjacency"].shape[0]))
    elapsed = time.perf_counter() - start
    return accumulator.means(), {
        "batches": accumulator.batches,
        "examples": accumulator.examples,
        "elapsed_seconds": elapsed,
        "examples_per_second": accumulator.examples / max(elapsed, 1.0e-12),
        "latent_mode": "sample" if sample else "z_mean",
        "row_weights": "unit",
    }


def checkpoint_payload(
    *,
    model: OriginalCVAEOnlyBundle,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    cfg: CVAEConfig,
    architecture_hash: str,
    completed_epoch: int,
    best_validation_loss: float,
    best_validation_epoch: int,
    history: Sequence[Mapping[str, Any]],
    profile_name: str,
    policy_name: str,
    frozen_identities: Mapping[str, Any],
    target_total_epochs: int,
) -> Dict[str, Any]:
    return {
        "status": "PRODUCTION_CVAE_ONLY",
        "model_family": "CVAE_ONLY",
        "profile_name": profile_name,
        "policy_name": policy_name,
        "model_config": asdict(cfg),
        "architecture_sha256": architecture_hash,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "completed_epoch": int(completed_epoch),
        "target_total_epochs": int(target_total_epochs),
        "best_validation_loss": float(best_validation_loss),
        "best_validation_epoch": int(best_validation_epoch),
        "history": list(history),
        "rng_state": capture_rng_state(),
        "frozen_identities": dict(frozen_identities),
        "loss_contract": {
            "training_row_weight_applies_to": "reconstruction_only",
            "kl_row_weighted": False,
            "motif_aux_row_weighted": False,
            "qed_aux_row_weighted": False,
        },
    }


def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def load_cvae_checkpoint(
    path: Path,
    model: OriginalCVAEOnlyBundle,
    *,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    if payload.get("model_family") != "CVAE_ONLY":
        raise RuntimeError("Refusing to load a non-CVAE checkpoint.")
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    return payload


def export_components(
    model: OriginalCVAEOnlyBundle,
    destination: Path,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    components = {
        "cvae_only_encoder.pt": model.encoder.state_dict(),
        "cvae_only_decoder.pt": model.decoder.state_dict(),
        "cvae_only_latent_motif_probe.pt": model.motif_probe.state_dict(),
        "cvae_only_latent_qed_probe.pt": model.qed_probe.state_dict(),
    }
    for filename, state in components.items():
        torch.save(state, destination / filename)
    if metadata is not None:
        import json

        (destination / "component_export_manifest.json").write_text(
            json.dumps(dict(metadata), indent=2, sort_keys=True),
            encoding="utf-8",
        )
