"""Matched Module 15 and 21 residual estimators and endpoint transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Mapping, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

LATENT_DIM = 128


@dataclass(frozen=True)
class ResidualConfig:
    hidden_dim: int = 512
    residual_blocks: int = 4
    dropout: float = 0.05


class MLPResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.fc2(self.dropout(F.silu(self.fc1(self.norm(x)))))
        return x + update


class DirectConditionalResidualMLP(nn.Module):
    """Directly predicts the standardized optimized residual from base latent + target."""

    def __init__(
        self, cfg: ResidualConfig, *, latent_dim: int = LATENT_DIM,
        n_targets: int = len(MOTIF_NAMES),
    ) -> None:
        super().__init__()
        if latent_dim < 1 or n_targets < 1:
            raise ValueError("Residual latent dimension and condition count must be positive")
        self.config = {
            "latent_dim": latent_dim,
            "n_targets": n_targets,
            "hidden_dim": cfg.hidden_dim,
            "residual_blocks": cfg.residual_blocks,
            "dropout": cfg.dropout,
        }
        self.input = nn.Sequential(
            nn.Linear(latent_dim + n_targets, cfg.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                MLPResidualBlock(cfg.hidden_dim, cfg.dropout)
                for _ in range(cfg.residual_blocks)
            ]
        )
        self.output = nn.Linear(cfg.hidden_dim, latent_dim)

    def forward(
        self, z_base_standardized: torch.Tensor, target_idx: torch.Tensor
    ) -> torch.Tensor:
        target_one_hot = F.one_hot(target_idx.long(), num_classes=self.config["n_targets"]).to(
            dtype=z_base_standardized.dtype
        )
        hidden = self.input(torch.cat([z_base_standardized, target_one_hot], dim=1))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 4 or dim % 2 != 0:
            raise ValueError("time embedding dimension must be an even integer >= 4")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            torch.linspace(
                0.0, -math.log(10000.0), half, device=t.device, dtype=t.dtype
            )
        )
        angles = t[:, None] * frequencies[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResidualConditionalFlow(nn.Module):
    """Exact Module-15 architecture, loaded only for same-device timing."""

    def __init__(self, model_cfg: Mapping[str, Any]) -> None:
        super().__init__()
        hidden_dim = int(model_cfg["hidden_dim"])
        depth = int(model_cfg["depth"])
        dropout = float(model_cfg["dropout"])
        time_embedding_dim = int(model_cfg["time_embedding_dim"])
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        input_dim = LATENT_DIM + LATENT_DIM + len(MOTIF_NAMES) + time_embedding_dim
        layers: List[nn.Module] = []
        current = input_dim
        for _ in range(depth):
            layers.extend(
                [
                    nn.Linear(current, hidden_dim),
                    nn.SiLU(),
                    nn.LayerNorm(hidden_dim),
                    nn.Dropout(dropout),
                ]
            )
            current = hidden_dim
        layers.append(nn.Linear(current, LATENT_DIM))
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        z_base_standardized: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        target_one_hot = F.one_hot(target_idx.long(), num_classes=len(MOTIF_NAMES)).to(
            dtype=x_t.dtype
        )
        features = torch.cat(
            [x_t, z_base_standardized, target_one_hot, self.time_embedding(t)], dim=1
        )
        return self.network(features)


def compute_target_normalization(
    train_pairs: Mapping[str, np.ndarray], minimum_scale: float, *,
    target_names=MOTIF_NAMES, latent_dim: int = LATENT_DIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_base = np.asarray(train_pairs["z_base"], dtype=np.float32)
    z_opt = np.asarray(train_pairs["z_optimized"], dtype=np.float32)
    target = np.asarray(train_pairs["target_idx"], dtype=np.int64)
    means = np.zeros((len(target_names), latent_dim), dtype=np.float32)
    scales = np.zeros_like(means)
    mean_residual_std = np.zeros_like(means)
    for target_index, target_name in enumerate(target_names):
        mask = target == target_index
        rows = z_base[mask]
        if len(rows) < 2:
            raise ValueError(f"Too few TRAIN rows for {target_name}")
        means[target_index] = rows.mean(axis=0)
        scales[target_index] = np.maximum(rows.std(axis=0, ddof=0), minimum_scale)
        mean_residual_std[target_index] = (
            (z_opt[mask] - z_base[mask]) / scales[target_index]
        ).mean(axis=0)
    return means, scales, mean_residual_std


def standardized_arrays(
    pairs: Mapping[str, np.ndarray], means: np.ndarray, scales: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray(pairs["target_idx"], dtype=np.int64)
    z_base = np.asarray(pairs["z_base"], dtype=np.float32)
    z_opt = np.asarray(pairs["z_optimized"], dtype=np.float32)
    base_std = (z_base - means[target]) / scales[target]
    residual_std = (z_opt - z_base) / scales[target]
    return base_std.astype(np.float32), residual_std.astype(np.float32), target


def predict_residual_standardized(
    model: DirectConditionalResidualMLP,
    pairs: Mapping[str, np.ndarray],
    means: np.ndarray,
    scales: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    base_std, _, target_np = standardized_arrays(pairs, means, scales)
    output = np.empty_like(base_std)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(base_std), batch_size):
            end = min(len(base_std), start + batch_size)
            base = torch.as_tensor(
                base_std[start:end], dtype=torch.float32, device=device
            )
            target = torch.as_tensor(
                target_np[start:end], dtype=torch.long, device=device
            )
            output[start:end] = model(base, target).cpu().numpy()
    return output.astype(np.float32)


def endpoint_from_residual(
    pairs: Mapping[str, np.ndarray],
    residual_std: np.ndarray,
    scales: np.ndarray,
    alpha: float,
) -> np.ndarray:
    target = np.asarray(pairs["target_idx"], dtype=np.int64)
    z_base = np.asarray(pairs["z_base"], dtype=np.float32)
    return (z_base + float(alpha) * residual_std * scales[target]).astype(np.float32)


def latent_recovery_metrics(
    pairs: Mapping[str, np.ndarray],
    z_prediction: np.ndarray,
    scales: np.ndarray,
    *,
    target_names=None,
) -> dict[str, Any]:
    z_base = np.asarray(pairs["z_base"], dtype=np.float32)
    z_teacher = np.asarray(pairs["z_optimized"], dtype=np.float32)
    target = np.asarray(pairs["target_idx"], dtype=np.int64)
    teacher_delta = (z_teacher - z_base) / scales[target]
    prediction_delta = (z_prediction - z_base) / scales[target]
    endpoint_error = (z_prediction - z_teacher) / scales[target]
    endpoint_rmse = np.sqrt(np.mean(endpoint_error**2, axis=1))
    teacher_norm = np.linalg.norm(teacher_delta, axis=1)
    prediction_norm = np.linalg.norm(prediction_delta, axis=1)
    cosine = np.sum(teacher_delta * prediction_delta, axis=1) / np.maximum(
        teacher_norm * prediction_norm, 1.0e-12
    )
    projection = np.sum(teacher_delta * prediction_delta, axis=1) / np.maximum(
        np.sum(teacher_delta**2, axis=1), 1.0e-12
    )
    per_target: dict[str, Any] = {}
    names = MOTIF_NAMES if target_names is None else target_names
    for target_index, target_name in enumerate(names):
        mask = target == target_index
        if target_names is not None and not mask.any():
            per_target[target_name] = {"n": 0}
            continue
        per_target[target_name] = {
            "n": int(mask.sum()),
            "mean_endpoint_rmse": float(endpoint_rmse[mask].mean()),
            "mean_correction_cosine": float(cosine[mask].mean()),
            "mean_teacher_projection_recovery": float(projection[mask].mean()),
        }
    return {
        "mean_endpoint_rmse": float(endpoint_rmse.mean()),
        "median_endpoint_rmse": float(np.median(endpoint_rmse)),
        "mean_correction_cosine": float(cosine.mean()),
        "mean_teacher_projection_recovery": float(projection.mean()),
        "per_target": per_target,
    }


def integrate_residual(
    model: ResidualConditionalFlow,
    pairs: Mapping[str, np.ndarray],
    means: np.ndarray,
    scales: np.ndarray,
    ode_steps: int,
    blend_alpha: float,
    device: torch.device,
    *,
    batch_size: int = 4096,
) -> np.ndarray:
    if ode_steps <= 0:
        raise ValueError("ode_steps must be positive")
    target = np.asarray(pairs["target_idx"], dtype=np.int64)
    z_base = np.asarray(pairs["z_base"], dtype=np.float32)
    result = np.empty_like(z_base)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(z_base), batch_size):
            end = min(len(z_base), start + batch_size)
            target_batch_np = target[start:end]
            base_std_np = (z_base[start:end] - means[target_batch_np]) / scales[
                target_batch_np
            ]
            base_std = torch.as_tensor(base_std_np, dtype=torch.float32, device=device)
            target_batch = torch.as_tensor(
                target_batch_np, dtype=torch.long, device=device
            )
            correction = torch.zeros_like(base_std)
            dt = 1.0 / float(ode_steps)
            for step in range(ode_steps):
                t_value = (step + 0.5) * dt
                t = torch.full(
                    (end - start,), t_value, dtype=torch.float32, device=device
                )
                velocity = model(correction, t, base_std, target_batch)
                correction = correction + dt * velocity
            correction_np = correction.cpu().numpy()
            result[start:end] = z_base[start:end] + (
                float(blend_alpha) * correction_np * scales[target_batch_np]
            )
    return result.astype(np.float32)


def shuffled_training_residuals(
    residuals: np.ndarray,
    targets: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Destroy endpoint pairing while preserving each training request distribution."""
    output = residuals.copy()
    for target in np.unique(targets):
        positions = np.flatnonzero(targets == target)
        output[positions] = residuals[rng.permutation(positions)]
    return output
