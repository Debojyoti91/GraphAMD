"""Module 14 surrogate ensemble and bounded teacher search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset
import pandas as pd

from amortized_molgen.optimization.residual import LATENT_DIM, MOTIF_NAMES

CLASSIFICATION_HEADS = ("valid", "tier1", "novel", "quality", "scaffold_novel", "tier3")
EXPECTED_ANCHOR_LABEL = "bank_std_jitter_s0p15"
EXPECTED_ANCHOR_SCALE = 0.15


@dataclass(frozen=True)
class Module14Config:
    seed: int = 42
    max_bank_rows_per_target: int = 12_000
    train_outcomes_per_target: int = 5_000
    validation_outcomes_per_target: int = 1_000
    teacher_pairs_train_per_target: int = 5_000
    teacher_pairs_validation_per_target: int = 2_000
    teacher_pairs_test_per_target: int = 5_000
    outcome_neighborhood_scales: Tuple[float, ...] = (0.0, 0.025, 0.05, 0.075, 0.10)
    candidate_count: int = 16
    candidate_local_scales: Tuple[float, ...] = (0.025, 0.05, 0.075, 0.10)
    minimum_bank_std: float = 1.0e-4
    max_correction_rms: float = 0.10
    gradient_refine: bool = True
    gradient_steps: int = 8
    gradient_step_size: float = 0.025
    ensemble_size: int = 3
    ranker_hidden_dim: int = 384
    ranker_layers: int = 4
    ranker_condition_dim: int = 48
    ranker_dropout: float = 0.10
    ranker_batch_size: int = 512
    ranker_epochs: int = 60
    ranker_patience: int = 10
    ranker_lr: float = 2.0e-4
    ranker_weight_decay: float = 1.0e-5
    ranker_grad_clip: float = 5.0
    uncertainty_penalty: float = 0.15
    correction_penalty_weight: float = 0.25
    utility_valid_weight: float = 0.35
    utility_tier1_weight: float = 0.75
    utility_novel_weight: float = 0.50
    utility_quality_weight: float = 0.75
    utility_scaffold_weight: float = 0.40
    utility_tier3_weight: float = 4.00
    utility_qed_weight: float = 0.75
    min_qed: float = 0.25
    decode_batch_size: int = 256
    require_cuda: bool = True
    resume: bool = True


CFG = Module14Config()


def bank_statistics(bank: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    z = np.asarray(bank["z_mean"], dtype=np.float32)
    return z.mean(axis=0).astype(np.float32), np.maximum(
        z.std(axis=0, ddof=0), CFG.minimum_bank_std
    ).astype(np.float32)


def normalization_arrays(
    train_banks: Mapping[str, Mapping[str, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    means, stds = [], []
    for target in MOTIF_NAMES:
        mean, std = bank_statistics(train_banks[target])
        means.append(mean)
        stds.append(std)
    return np.stack(means).astype(np.float32), np.stack(stds).astype(np.float32)


def normalize_latents(
    z: np.ndarray, target_idx: np.ndarray, means: np.ndarray, stds: np.ndarray
) -> np.ndarray:
    target_idx = np.asarray(target_idx, dtype=np.int64)
    return (
        (np.asarray(z, dtype=np.float32) - means[target_idx]) / stds[target_idx]
    ).astype(np.float32)


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ConditionalLatentRanker(nn.Module):
    def __init__(
        self, *, cfg: Module14Config | None = None, latent_dim: int = LATENT_DIM,
        n_targets: int = len(MOTIF_NAMES), property_dim: int = 0,
    ) -> None:
        super().__init__()
        cfg = CFG if cfg is None else cfg
        self.condition_embedding = nn.Embedding(
            n_targets, cfg.ranker_condition_dim
        )
        modules: List[nn.Module] = [
            nn.Linear(latent_dim + cfg.ranker_condition_dim, cfg.ranker_hidden_dim),
            nn.SiLU(),
        ]
        for _ in range(max(1, cfg.ranker_layers)):
            modules.append(ResidualBlock(cfg.ranker_hidden_dim, cfg.ranker_dropout))
        modules.append(nn.LayerNorm(cfg.ranker_hidden_dim))
        self.trunk = nn.Sequential(*modules)
        self.classification_head = nn.Linear(
            cfg.ranker_hidden_dim, len(CLASSIFICATION_HEADS)
        )
        self.qed_head = nn.Linear(cfg.ranker_hidden_dim, 1)
        self.property_head = nn.Linear(cfg.ranker_hidden_dim, property_dim) if property_dim else None

    def forward(
        self, normalized_z: torch.Tensor, target_idx: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        condition = self.condition_embedding(target_idx.long())
        hidden = self.trunk(torch.cat([normalized_z, condition], dim=-1))
        outputs = {
            "classification_logits": self.classification_head(hidden),
            "qed": torch.sigmoid(self.qed_head(hidden)).squeeze(-1),
        }
        if self.property_head is not None:
            outputs["properties"] = self.property_head(hidden)
        return outputs


def make_ranker_dataset(
    payload: Mapping[str, np.ndarray],
    labels: pd.DataFrame,
    means: np.ndarray,
    stds: np.ndarray,
) -> TensorDataset:
    target_idx = np.asarray(payload["target_idx"], dtype=np.int64)
    normalized = normalize_latents(payload["z"], target_idx, means, stds)
    y_class = labels[list(CLASSIFICATION_HEADS)].to_numpy(np.float32)
    y_qed = labels["qed"].to_numpy(np.float32)
    y_valid = labels["valid"].to_numpy(np.float32)
    return TensorDataset(
        torch.from_numpy(normalized),
        torch.from_numpy(target_idx),
        torch.from_numpy(y_class),
        torch.from_numpy(y_qed),
        torch.from_numpy(y_valid),
    )


def ranker_loss(
    outputs: Mapping[str, torch.Tensor],
    y_class: torch.Tensor,
    y_qed: torch.Tensor,
    y_valid: torch.Tensor,
    positive_weight: torch.Tensor,
    *,
    class_mask: torch.Tensor | None = None,
    property_truth: torch.Tensor | None = None,
    property_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if class_mask is None:
        classification_loss = F.binary_cross_entropy_with_logits(
            outputs["classification_logits"], y_class, pos_weight=positive_weight
        )
    else:
        classification_loss = F.binary_cross_entropy_with_logits(
            outputs["classification_logits"], y_class, pos_weight=positive_weight, reduction="none"
        )
        classification_loss = (classification_loss * class_mask).sum() / class_mask.sum().clamp_min(1)
    mask = y_valid > 0.5
    qed_loss = (
        F.smooth_l1_loss(outputs["qed"][mask], y_qed[mask])
        if mask.any()
        else outputs["qed"].sum() * 0.0
    )
    result = classification_loss + 0.5 * qed_loss
    if property_truth is not None and property_mask is not None:
        property_loss = F.smooth_l1_loss(outputs["properties"], property_truth, reduction="none")
        result = result + 0.5 * (property_loss * property_mask).sum() / property_mask.sum().clamp_min(1)
    return result


def ensemble_predictions(
    models: Sequence[ConditionalLatentRanker],
    normalized_z: torch.Tensor,
    target_idx: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    probability_stack, qed_stack, property_stack = [], [], []
    for model in models:
        outputs = model(normalized_z, target_idx)
        probability_stack.append(torch.sigmoid(outputs["classification_logits"]))
        qed_stack.append(outputs["qed"])
        if "properties" in outputs:
            property_stack.append(outputs["properties"])
    probabilities = torch.stack(probability_stack, dim=0)
    qeds = torch.stack(qed_stack, dim=0)
    result = {
        "prob_mean": probabilities.mean(0),
        "prob_std": probabilities.std(0, unbiased=False),
        "qed_mean": qeds.mean(0),
        "qed_std": qeds.std(0, unbiased=False),
    }
    if property_stack:
        properties = torch.stack(property_stack, dim=0)
        result.update(property_mean=properties.mean(0), property_std=properties.std(0, unbiased=False))
    return result


def utility(
    prediction: Mapping[str, torch.Tensor], correction_rms: torch.Tensor
) -> torch.Tensor:
    weights = torch.tensor(
        [
            CFG.utility_valid_weight,
            CFG.utility_tier1_weight,
            CFG.utility_novel_weight,
            CFG.utility_quality_weight,
            CFG.utility_scaffold_weight,
            CFG.utility_tier3_weight,
        ],
        dtype=prediction["prob_mean"].dtype,
        device=prediction["prob_mean"].device,
    )
    value = (prediction["prob_mean"] * weights[None, :]).sum(-1)
    value = value + CFG.utility_qed_weight * prediction["qed_mean"]
    uncertainty = prediction["prob_std"].mean(-1) + prediction["qed_std"]
    return (
        value
        - CFG.uncertainty_penalty * uncertainty
        - CFG.correction_penalty_weight * correction_rms
    )


def predicted_utility_numpy(
    z: np.ndarray,
    baseline: np.ndarray,
    target_index: int,
    bank_std: np.ndarray,
    models,
    means,
    stds,
    device: torch.device,
    *,
    score_fn=utility,
) -> np.ndarray:
    target_indices = np.full(len(z), target_index, dtype=np.int64)
    normalized = normalize_latents(z, target_indices, means, stds)
    correction = np.sqrt(
        np.mean(((z - baseline) / bank_std[None, :]) ** 2, axis=1)
    ).astype(np.float32)
    with torch.inference_mode():
        prediction = ensemble_predictions(
            models,
            torch.from_numpy(normalized).to(device),
            torch.from_numpy(target_indices).long().to(device),
        )
        values = score_fn(prediction, torch.from_numpy(correction).to(device))
    return values.cpu().numpy().astype(np.float32)


def refine_selected_latents(
    selected: np.ndarray,
    baseline: np.ndarray,
    target_index: int,
    bank_std: np.ndarray,
    models,
    means,
    stds,
    device: torch.device,
    *,
    cfg: Module14Config | None = None,
    score_fn=utility,
) -> np.ndarray:
    cfg = CFG if cfg is None else cfg
    if not cfg.gradient_refine or cfg.gradient_steps <= 0:
        return selected.astype(np.float32)
    base = torch.from_numpy(baseline.astype(np.float32)).to(device)
    bank_std_t = torch.from_numpy(bank_std.astype(np.float32)).to(device)[None, :]
    mean_t = torch.from_numpy(means[target_index].astype(np.float32)).to(device)[
        None, :
    ]
    std_t = torch.from_numpy(stds[target_index].astype(np.float32)).to(device)[None, :]
    target_t = torch.full(
        (len(selected),), target_index, dtype=torch.long, device=device
    )
    delta = torch.from_numpy(
        ((selected - baseline) / bank_std[None, :]).astype(np.float32)
    ).to(device)
    delta.requires_grad_(True)
    for _ in range(cfg.gradient_steps):
        z = base + delta * bank_std_t
        normalized = (z - mean_t) / std_t
        correction_rms = torch.sqrt(torch.mean(delta.square(), dim=1) + 1.0e-12)
        prediction = ensemble_predictions(models, normalized, target_t)
        score = score_fn(prediction, correction_rms)
        gradient = torch.autograd.grad(score.sum(), delta, create_graph=False)[0]
        gradient_rms = torch.sqrt(
            torch.mean(gradient.square(), dim=1, keepdim=True) + 1.0e-12
        )
        with torch.no_grad():
            delta.add_(cfg.gradient_step_size * gradient / gradient_rms)
            rms = torch.sqrt(torch.mean(delta.square(), dim=1, keepdim=True) + 1.0e-12)
            factor = torch.clamp(cfg.max_correction_rms / rms, max=1.0)
            delta.mul_(factor)
        delta.requires_grad_(True)
    refined = (base + delta.detach() * bank_std_t).cpu().numpy().astype(np.float32)
    original_score = predicted_utility_numpy(
        selected, baseline, target_index, bank_std, models, means, stds, device, score_fn=score_fn
    )
    refined_score = predicted_utility_numpy(
        refined, baseline, target_index, bank_std, models, means, stds, device, score_fn=score_fn
    )
    use_refined = refined_score > original_score
    output = selected.copy()
    output[use_refined] = refined[use_refined]
    return output.astype(np.float32)


def optimize_latents(
    baseline: np.ndarray,
    target_index: int,
    bank_std: np.ndarray,
    models,
    means: np.ndarray,
    stds: np.ndarray,
    seed: int,
    device: torch.device,
    *,
    cfg: Module14Config | None = None,
    score_fn=utility,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    cfg = CFG if cfg is None else cfg
    baseline = np.asarray(baseline, dtype=np.float32)
    n, latent_dim = baseline.shape
    rng = np.random.RandomState(seed)
    candidates = np.repeat(baseline[:, None, :], cfg.candidate_count, axis=1)
    for candidate_index in range(1, cfg.candidate_count):
        scale = cfg.candidate_local_scales[
            (candidate_index - 1) % len(cfg.candidate_local_scales)
        ]
        epsilon = rng.normal(size=(n, latent_dim)).astype(np.float32)
        candidates[:, candidate_index, :] += float(scale) * epsilon * bank_std[None, :]
    delta_std = (candidates - baseline[:, None, :]) / bank_std[None, None, :]
    rms = np.sqrt(np.mean(delta_std**2, axis=-1) + 1.0e-12)
    factor = np.minimum(1.0, cfg.max_correction_rms / np.maximum(rms, 1.0e-12))
    candidates = (
        baseline[:, None, :] + delta_std * factor[:, :, None] * bank_std[None, None, :]
    )
    flattened = candidates.reshape(-1, latent_dim)
    repeated_baseline = np.repeat(baseline, cfg.candidate_count, axis=0)
    scores = predicted_utility_numpy(
        flattened,
        repeated_baseline,
        target_index,
        bank_std,
        models,
        means,
        stds,
        device,
        score_fn=score_fn,
    ).reshape(n, cfg.candidate_count)
    best_index = scores.argmax(axis=1)
    selected = candidates[np.arange(n), best_index].astype(np.float32)
    selected = refine_selected_latents(
        selected, baseline, target_index, bank_std, models, means, stds, device, cfg=cfg, score_fn=score_fn
    )
    base_utility = predicted_utility_numpy(
        baseline, baseline, target_index, bank_std, models, means, stds, device, score_fn=score_fn
    )
    optimized_utility = predicted_utility_numpy(
        selected, baseline, target_index, bank_std, models, means, stds, device, score_fn=score_fn
    )
    correction_rms = np.sqrt(
        np.mean(((selected - baseline) / bank_std[None, :]) ** 2, axis=1)
    )
    return selected, {
        "selected_candidate_index": best_index.astype(np.int64),
        "ranker_utility_base": base_utility.astype(np.float32),
        "ranker_utility_optimized": optimized_utility.astype(np.float32),
        "correction_rms": correction_rms.astype(np.float32),
    }


def generate_teacher_pairs(
    *,
    split: str,
    banks,
    n_per_target: int,
    models,
    means,
    stds,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    pieces: Dict[str, List[np.ndarray]] = {
        key: []
        for key in (
            "z_base",
            "z_optimized",
            "target_idx",
            "anchor_graph_index",
            "anchor_molecule_id",
            "anchor_smiles",
            "selected_candidate_index",
            "ranker_utility_base",
            "ranker_utility_optimized",
            "correction_rms",
        )
    }
    split_offset = {"train": 3_000_000, "validation": 4_000_000, "test": 5_000_000}[
        split
    ]
    for target_index, target in enumerate(MOTIF_NAMES):
        bank = banks[target]
        rng = np.random.RandomState(CFG.seed + split_offset + 1009 * (target_index + 1))
        z_mean = np.asarray(bank["z_mean"], dtype=np.float32)
        _, bank_std = bank_statistics(bank)
        anchor_index = rng.choice(
            len(z_mean), size=n_per_target, replace=len(z_mean) < n_per_target
        )
        epsilon = rng.normal(size=(n_per_target, LATENT_DIM)).astype(np.float32)
        z_base = (
            z_mean[anchor_index] + EXPECTED_ANCHOR_SCALE * epsilon * bank_std[None, :]
        )
        z_optimized, metadata = optimize_latents(
            z_base,
            target_index,
            bank_std,
            models,
            means,
            stds,
            seed=CFG.seed
            + 6_000_000
            + 100_003 * ({"train": 1, "validation": 2, "test": 3}[split])
            + target_index,
            device=device,
        )
        pieces["z_base"].append(z_base.astype(np.float32))
        pieces["z_optimized"].append(z_optimized.astype(np.float32))
        pieces["target_idx"].append(np.full(n_per_target, target_index, dtype=np.int64))
        pieces["anchor_graph_index"].append(
            bank["graph_indices"][anchor_index].astype(np.int64)
        )
        pieces["anchor_molecule_id"].append(
            bank["anchor_molecule_id"][anchor_index].astype(str)
        )
        pieces["anchor_smiles"].append(bank["anchor_smiles"][anchor_index].astype(str))
        for key in (
            "selected_candidate_index",
            "ranker_utility_base",
            "ranker_utility_optimized",
            "correction_rms",
        ):
            pieces[key].append(metadata[key])
        print(
            f"Generated {split:10s} teacher pairs {target:18s}: {n_per_target:6d} | "
            f"mean correction RMS={metadata['correction_rms'].mean():.5f}"
        )
    payload = {key: np.concatenate(values, axis=0) for key, values in pieces.items()}
    payload["motif_names"] = np.asarray(MOTIF_NAMES, dtype="U32")
    payload["split"] = np.asarray(split)
    payload["baseline_anchor_label"] = np.asarray(EXPECTED_ANCHOR_LABEL)
    return payload
