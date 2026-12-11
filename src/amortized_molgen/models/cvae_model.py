from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CVAEConfig:
    max_atoms: int = 37
    atom_dim: int = 13
    bond_dim: int = 5
    condition_dim: int = 10
    latent_dim: int = 128
    encoder_hidden: int = 512
    decoder_hidden: int = 512
    condition_embed_dim: int = 96
    auxiliary_hidden: int = 256

    learning_rate: float = 1.0e-3
    min_kl_weight: float = 0.0
    max_kl_weight: float = 0.015
    kl_warmup_epochs: int = 30
    motif_loss_weight: float = 0.75
    qed_loss_weight: float = 0.10
    reconstruction_loss_weight: float = 1.0
    gradient_clip_norm: float = 5.0

    no_bond_weight: float = 0.12
    real_bond_weight: float = 1.0
    pad_atom_weight: float = 0.20
    real_atom_weight: float = 1.0


class OriginalConditionedEncoder(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.condition_embedding = nn.Linear(cfg.condition_dim, cfg.condition_embed_dim)
        input_dim = (
            cfg.max_atoms * cfg.max_atoms * cfg.bond_dim
            + cfg.max_atoms * cfg.atom_dim
            + cfg.condition_embed_dim
        )
        self.dense1 = nn.Linear(input_dim, cfg.encoder_hidden)
        self.bn1 = nn.BatchNorm1d(cfg.encoder_hidden)
        self.dense2 = nn.Linear(cfg.encoder_hidden, cfg.encoder_hidden)
        self.bn2 = nn.BatchNorm1d(cfg.encoder_hidden)
        self.dense3 = nn.Linear(cfg.encoder_hidden, cfg.encoder_hidden // 2)
        self.z_mean = nn.Linear(cfg.encoder_hidden // 2, cfg.latent_dim)
        self.z_logvar = nn.Linear(cfg.encoder_hidden // 2, cfg.latent_dim)

    def forward(
        self,
        adjacency: torch.Tensor,
        features: torch.Tensor,
        condition: torch.Tensor,
        *,
        sample: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = F.relu(self.condition_embedding(condition))
        x = torch.cat((adjacency.flatten(1), features.flatten(1), c), dim=1)
        x = self.bn1(F.relu(self.dense1(x)))
        x = self.bn2(F.relu(self.dense2(x)))
        x = F.relu(self.dense3(x))
        mean = self.z_mean(x)
        logvar = self.z_logvar(x)
        if sample:
            z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        else:
            z = mean
        return mean, logvar, z


class OriginalConditionedDecoder(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.condition_embedding = nn.Linear(cfg.condition_dim, cfg.condition_embed_dim)
        self.dense1 = nn.Linear(
            cfg.latent_dim + cfg.condition_embed_dim, cfg.decoder_hidden
        )
        self.bn1 = nn.BatchNorm1d(cfg.decoder_hidden)
        self.dense2 = nn.Linear(cfg.decoder_hidden, cfg.decoder_hidden)
        self.bn2 = nn.BatchNorm1d(cfg.decoder_hidden)
        self.dense3 = nn.Linear(cfg.decoder_hidden, cfg.decoder_hidden)
        self.adjacency_output = nn.Linear(
            cfg.decoder_hidden,
            cfg.max_atoms * cfg.max_atoms * cfg.bond_dim,
        )
        self.feature_output = nn.Linear(
            cfg.decoder_hidden,
            cfg.max_atoms * cfg.atom_dim,
        )

    def forward(
        self,
        z: torch.Tensor,
        condition: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c = F.relu(self.condition_embedding(condition))
        x = torch.cat((z, c), dim=1)
        x = self.bn1(F.relu(self.dense1(x)))
        x = self.bn2(F.relu(self.dense2(x)))
        x = F.relu(self.dense3(x))
        adjacency_logits = self.adjacency_output(x).view(
            -1,
            self.cfg.max_atoms,
            self.cfg.max_atoms,
            self.cfg.bond_dim,
        )
        adjacency_logits = 0.5 * (adjacency_logits + adjacency_logits.transpose(1, 2))
        feature_logits = self.feature_output(x).view(
            -1,
            self.cfg.max_atoms,
            self.cfg.atom_dim,
        )
        return adjacency_logits, feature_logits


class OriginalLatentMotifProbe(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.dense1 = nn.Linear(cfg.latent_dim, cfg.auxiliary_hidden)
        self.dense2 = nn.Linear(cfg.auxiliary_hidden, cfg.auxiliary_hidden)
        self.output = nn.Linear(cfg.auxiliary_hidden, cfg.condition_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.output(F.relu(self.dense2(F.relu(self.dense1(z)))))


class OriginalLatentQEDProbe(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.dense1 = nn.Linear(cfg.latent_dim, cfg.auxiliary_hidden)
        self.dense2 = nn.Linear(cfg.auxiliary_hidden, cfg.auxiliary_hidden)
        self.output = nn.Linear(cfg.auxiliary_hidden, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        value = self.output(F.relu(self.dense2(F.relu(self.dense1(z)))))
        return torch.sigmoid(value).squeeze(-1)


class OriginalCVAEOnlyBundle(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = OriginalConditionedEncoder(cfg)
        self.decoder = OriginalConditionedDecoder(cfg)
        self.motif_probe = OriginalLatentMotifProbe(cfg)
        self.qed_probe = OriginalLatentQEDProbe(cfg)

    def forward(
        self,
        adjacency: torch.Tensor,
        features: torch.Tensor,
        condition: torch.Tensor,
        *,
        sample: bool,
    ) -> Dict[str, torch.Tensor]:
        mean, logvar, z = self.encoder(
            adjacency,
            features,
            condition,
            sample=sample,
        )
        adjacency_logits, feature_logits = self.decoder(z, condition)
        return {
            "mean": mean,
            "logvar": logvar,
            "z": z,
            "adjacency_logits": adjacency_logits,
            "feature_logits": feature_logits,
            "motif_logits": self.motif_probe(mean),
            "qed_prediction": self.qed_probe(mean),
        }


def architecture_sha256(model: nn.Module, cfg: CVAEConfig) -> str:
    payload = {
        "config": asdict(cfg),
        "components": {
            "encoder": str(model.encoder),
            "decoder": str(model.decoder),
            "motif_probe": str(model.motif_probe),
            "qed_probe": str(model.qed_probe),
        },
        "model_family": "CVAE_ONLY",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def weighted_categorical_per_sample(
    logits: torch.Tensor,
    target_one_hot: torch.Tensor,
    zero_class_weight: float,
    real_class_weight: float,
) -> torch.Tensor:
    target = target_one_hot.argmax(dim=-1)
    class_count = logits.shape[-1]
    ce = F.cross_entropy(
        logits.reshape(-1, class_count),
        target.reshape(-1),
        reduction="none",
    ).view(target.shape)
    element_weights = torch.where(
        target == 0,
        torch.full_like(ce, zero_class_weight),
        torch.full_like(ce, real_class_weight),
    )
    reduction_axes = tuple(range(1, ce.ndim))
    return (ce * element_weights).sum(dim=reduction_axes) / element_weights.sum(
        dim=reduction_axes
    ).clamp_min(1.0e-8)


def kl_weight_for_epoch(cfg: CVAEConfig, epoch_index_zero_based: int) -> float:
    fraction = min(
        1.0,
        float(epoch_index_zero_based + 1) / float(max(1, cfg.kl_warmup_epochs)),
    )
    return cfg.min_kl_weight + fraction * (cfg.max_kl_weight - cfg.min_kl_weight)


def compute_cvae_losses(
    model: OriginalCVAEOnlyBundle,
    adjacency: torch.Tensor,
    features: torch.Tensor,
    condition: torch.Tensor,
    motif_truth: torch.Tensor,
    qed_truth: torch.Tensor,
    reconstruction_row_weight: torch.Tensor,
    *,
    kl_weight: float,
    sample: bool,
) -> Dict[str, torch.Tensor]:
    cfg = model.cfg
    outputs = model(adjacency, features, condition, sample=sample)

    adjacency_per = weighted_categorical_per_sample(
        outputs["adjacency_logits"],
        adjacency,
        cfg.no_bond_weight,
        cfg.real_bond_weight,
    )
    feature_per = weighted_categorical_per_sample(
        outputs["feature_logits"],
        features,
        cfg.pad_atom_weight,
        cfg.real_atom_weight,
    )
    reconstruction_per = adjacency_per + feature_per

    normalized_reconstruction_weight = reconstruction_row_weight.reshape(-1)
    normalized_reconstruction_weight = (
        normalized_reconstruction_weight
        / normalized_reconstruction_weight.mean().clamp_min(1.0e-8)
    )
    adjacency_loss = torch.mean(adjacency_per * normalized_reconstruction_weight)
    feature_loss = torch.mean(feature_per * normalized_reconstruction_weight)
    reconstruction_loss = adjacency_loss + feature_loss

    kl_per = -0.5 * torch.sum(
        1.0 + outputs["logvar"] - outputs["mean"].square() - outputs["logvar"].exp(),
        dim=1,
    )
    kl_loss = torch.mean(kl_per)

    motif_per = F.binary_cross_entropy_with_logits(
        outputs["motif_logits"],
        motif_truth,
        reduction="none",
    ).mean(dim=1)
    motif_loss = torch.mean(motif_per)

    qed_per = (outputs["qed_prediction"] - qed_truth.reshape(-1)).square()
    qed_loss = torch.mean(qed_per)

    total_loss = (
        cfg.reconstruction_loss_weight * reconstruction_loss
        + float(kl_weight) * kl_loss
        + cfg.motif_loss_weight * motif_loss
        + cfg.qed_loss_weight * qed_loss
    )
    return {
        "total_loss": total_loss,
        "reconstruction_loss": reconstruction_loss,
        "adjacency_loss": adjacency_loss,
        "feature_loss": feature_loss,
        "kl_loss": kl_loss,
        "motif_loss": motif_loss,
        "qed_loss": qed_loss,
        "outputs": outputs,
        "reconstruction_per_sample": reconstruction_per,
        "kl_per_sample": kl_per,
        "motif_per_sample": motif_per,
        "qed_per_sample": qed_per,
    }
