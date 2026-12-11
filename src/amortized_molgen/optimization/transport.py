"""Latent coordinate transport and decoder FiLM from Modules 26–28."""

from __future__ import annotations

import copy
from contextvars import ContextVar
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from amortized_molgen.optimization.residual import LATENT_DIM
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

M27_N_MOTIFS = M28_K = len(MOTIF_NAMES)
M27_LATENT_DIM = M28_DIM = LATENT_DIM

M27_CONFIG = {
    "hidden_dim": 512,
    "motif_embedding_dim": 64,
    "residual_blocks": 4,
    "dropout": 0.05,
    "film_scale": 0.3,
    "prototype_anchor_fraction": 0.15,
    "prototype_residual_scale": 0.25,
}
M28_CONFIG = {
    "hidden_dim": 256,
    "motif_embedding_dim": 32,
    "maximum_mean_correction": 0.75,
    "initial_sigma": 0.12,
    "minimum_sigma": 0.04,
    "maximum_sigma": 0.35,
}


@torch.inference_mode()
def diagonal_transport(
    z_raw: torch.Tensor,
    source_idx: torch.Tensor,
    target_idx: torch.Tensor,
    means: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Keep the standardized coordinate and switch class distributions."""

    # Preserve the standardized coordinate in the original bank.
    #
    # u = (z - mu_source) / sigma_source
    #
    # Map into the destination class distribution:
    #
    # z_transport = mu_target + sigma_target * u
    #
    # All means/scales were learned from the original TRAIN data.

    standardized_source = (z_raw - means[source_idx]) / scales[source_idx]

    z_transport = means[target_idx] + scales[target_idx] * standardized_source

    # Preserve exact identity for same-condition requests.

    same = source_idx == target_idx

    return torch.where(
        same[:, None],
        z_raw,
        z_transport,
    )


def retrieve_prototypes(
    source_z: torch.Tensor,
    motif_indices: torch.Tensor,
    donor_banks: Sequence[torch.Tensor],
    normalized_banks: Sequence[torch.Tensor],
    mean: torch.Tensor,
    scale: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retrieve nearest same-request donors in the standardized latent space."""
    motif_indices = motif_indices.to(source_z.device).long()
    normalized_source = (source_z - mean) / scale
    result = torch.empty_like(source_z)

    donor_indices = torch.full(
        (len(source_z),),
        -1,
        device=source_z.device,
        dtype=torch.long,
    )

    for motif_idx in range(M27_N_MOTIFS):
        positions = torch.where(motif_indices == motif_idx)[0]

        if len(positions) == 0:
            continue

        bank = normalized_banks[motif_idx]

        for begin in range(
            0,
            len(positions),
            chunk_size,
        ):
            selected = positions[begin : begin + chunk_size]

            distances = torch.cdist(
                normalized_source[selected],
                bank,
            )

            nearest = distances.argmin(dim=1)

            result[selected] = donor_banks[motif_idx][nearest]

            donor_indices[selected] = nearest

    assert (donor_indices >= 0).all()

    return result, donor_indices


class M27FiLM(nn.Module):
    def __init__(
        self,
        condition_dim,
        feature_dim,
    ):

        super().__init__()

        self.projection = nn.Linear(
            condition_dim,
            2 * feature_dim,
        )

        nn.init.zeros_(self.projection.weight)

        nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        h,
        condition,
    ):

        gamma, beta = self.projection(condition).chunk(2, dim=-1)

        scale = M27_CONFIG["film_scale"]

        gamma = scale * torch.tanh(gamma)

        beta = scale * torch.tanh(beta)

        return h * (1.0 + gamma) + beta


class M27ResidualBlock(nn.Module):
    def __init__(
        self,
        hidden_dim,
        condition_dim,
        dropout,
    ):

        super().__init__()

        self.norm = nn.LayerNorm(hidden_dim)

        self.film = M27FiLM(
            condition_dim,
            hidden_dim,
        )

        self.net = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
        )

    def forward(
        self,
        x,
        condition,
    ):

        h = self.norm(x)

        h = self.film(
            h,
            condition,
        )

        h = self.net(h)

        return x + h


class M27TransportNetwork(nn.Module):
    def __init__(
        self,
        mean: torch.Tensor,
        scale: torch.Tensor,
        prototype_assisted: bool = False,
    ):

        super().__init__()
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

        self.prototype_assisted = prototype_assisted

        latent_dim = M27_LATENT_DIM

        hidden_dim = M27_CONFIG["hidden_dim"]

        condition_dim = M27_CONFIG["motif_embedding_dim"]

        self.embedding = nn.Embedding(
            M27_N_MOTIFS,
            condition_dim,
        )

        input_dim = latent_dim

        if prototype_assisted:
            input_dim += latent_dim

        input_dim += condition_dim

        self.input_layer = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList(
            [
                M27ResidualBlock(
                    hidden_dim,
                    condition_dim,
                    M27_CONFIG["dropout"],
                )
                for _ in range(M27_CONFIG["residual_blocks"])
            ]
        )

        self.shared_head = nn.Linear(
            hidden_dim,
            latent_dim,
        )

        self.motif_heads = nn.ModuleList(
            [
                nn.Linear(
                    hidden_dim,
                    latent_dim,
                )
                for _ in range(M27_N_MOTIFS)
            ]
        )

        nn.init.zeros_(self.shared_head.weight)

        nn.init.zeros_(self.shared_head.bias)

        for head in self.motif_heads:
            nn.init.zeros_(head.weight)

            nn.init.zeros_(head.bias)

    def forward(
        self,
        z_raw,
        motif_indices,
        donor_z=None,
    ):

        z = (z_raw - self.mean) / self.scale

        condition = self.embedding(motif_indices)

        if self.prototype_assisted:
            if donor_z is None:
                raise ValueError(
                    "Prototype-assisted transport requires a donor latent vector."
                )

            donor = (donor_z - self.mean) / self.scale

            model_input = torch.cat(
                [
                    z,
                    donor - z,
                    condition,
                ],
                dim=-1,
            )

        else:
            model_input = torch.cat(
                [
                    z,
                    condition,
                ],
                dim=-1,
            )

        h = self.input_layer(model_input)

        for block in self.blocks:
            h = block(
                h,
                condition,
            )

        shared_delta = self.shared_head(h)

        motif_delta = torch.zeros_like(shared_delta)

        for motif_idx, head in enumerate(self.motif_heads):
            positions = torch.where(motif_indices == motif_idx)[0]

            if len(positions):
                motif_delta[positions] = head(h[positions])

        delta = shared_delta + motif_delta

        if self.prototype_assisted:
            alpha = M27_CONFIG["prototype_anchor_fraction"]

            correction_scale = M27_CONFIG["prototype_residual_scale"]

            endpoint = (
                donor + alpha * (z - donor) + correction_scale * torch.tanh(delta)
            )

        else:
            endpoint = z + delta

        return endpoint * self.scale + self.mean


class M27AdaptedDecoder(nn.Module):
    def __init__(self, original_decoder):

        super().__init__()

        self.base = copy.deepcopy(original_decoder)

        self.base.eval()

        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

        required = [
            "bn1",
            "bn2",
            "dense3",
        ]

        for name in required:
            if not hasattr(
                self.base,
                name,
            ):
                raise RuntimeError(
                    f"Original decoder architecture does not expose {name}."
                )

        self.adapters = nn.ModuleDict(
            {
                "bn1": M27FiLM(
                    M27_N_MOTIFS,
                    self.base.bn1.num_features,
                ),
                "bn2": M27FiLM(
                    M27_N_MOTIFS,
                    self.base.bn2.num_features,
                ),
                "dense3": M27FiLM(
                    M27_N_MOTIFS,
                    self.base.dense3.out_features,
                ),
            }
        )

        self._condition = ContextVar("film_condition", default=None)

        self._handles = []

        for name in required:
            module = getattr(
                self.base,
                name,
            )

            self._handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(
        self,
        name,
    ):

        def hook(
            module,
            inputs,
            output,
        ):

            condition = self._condition.get()
            if condition is None:
                raise RuntimeError("Missing FiLM condition.")

            return self.adapters[name](
                output,
                condition,
            )

        return hook

    def train(
        self,
        mode=True,
    ):

        super().train(mode)

        # Preserve frozen batch normalization statistics.

        self.base.eval()

        return self

    def forward(
        self,
        z,
        condition,
    ):

        condition_token = self._condition.set(condition)

        try:
            return self.base(
                z,
                condition,
            )

        finally:
            self._condition.reset(condition_token)


def m27_graph_distillation_loss(
    student_adj,
    student_atom,
    teacher_adj,
    teacher_atom,
):

    teacher_atom_prob = torch.softmax(
        teacher_atom.float(),
        dim=-1,
    )

    teacher_adj_prob = torch.softmax(
        teacher_adj.float(),
        dim=-1,
    )

    atom_log_prob = F.log_softmax(
        student_atom.float(),
        dim=-1,
    )

    bond_log_prob = F.log_softmax(
        student_adj.float(),
        dim=-1,
    )

    # Give greater weight to real atoms than padding.

    active = (1.0 - teacher_atom_prob[..., 0]).detach()

    atom_weight = 0.20 + 0.80 * active

    atom_kl = F.kl_div(
        atom_log_prob,
        teacher_atom_prob,
        reduction="none",
    ).sum(dim=-1)

    atom_loss = (atom_kl * atom_weight).sum() / atom_weight.sum().clamp_min(1.0)

    # Focus on pairs of active atoms.

    pair_weight = active.unsqueeze(1) * active.unsqueeze(2)

    n_atoms = student_adj.shape[1]

    off_diagonal = 1.0 - torch.eye(
        n_atoms,
        device=student_adj.device,
    )

    pair_weight = (0.05 + 0.95 * pair_weight) * off_diagonal

    bond_kl = F.kl_div(
        bond_log_prob,
        teacher_adj_prob,
        reduction="none",
    ).sum(dim=-1)

    bond_loss = (bond_kl * pair_weight).sum() / pair_weight.sum().clamp_min(1.0)

    return atom_loss, bond_loss


class M28RewardTransport(nn.Module):
    def __init__(self, mean: torch.Tensor, scale: torch.Tensor):

        super().__init__()
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

        hidden = M28_CONFIG["hidden_dim"]

        embedding_dim = M28_CONFIG["motif_embedding_dim"]

        self.embedding = nn.Embedding(
            M28_K,
            embedding_dim,
        )

        self.input_projection = nn.Sequential(
            nn.Linear(
                2 * M28_DIM + embedding_dim,
                hidden,
            ),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.mean_head = nn.Linear(
            hidden,
            M28_DIM,
        )

        self.sigma_head = nn.Linear(
            hidden,
            M28_DIM,
        )

        nn.init.zeros_(self.mean_head.weight)

        nn.init.zeros_(self.mean_head.bias)

        nn.init.zeros_(self.sigma_head.weight)

        # Initialize sigma to the predefined starting value.

        sigma_min = M28_CONFIG["minimum_sigma"]

        sigma_max = M28_CONFIG["maximum_sigma"]

        sigma_initial = M28_CONFIG["initial_sigma"]

        ratio = (sigma_initial - sigma_min) / (sigma_max - sigma_min)

        initial_bias = np.log(ratio / (1.0 - ratio))

        nn.init.constant_(
            self.sigma_head.bias,
            float(initial_bias),
        )

    def forward(self, source_z, baseline_z, motif_indices):

        source = (source_z - self.mean) / self.scale

        baseline = (baseline_z - self.mean) / self.scale

        condition = self.embedding(motif_indices)

        h = self.input_projection(
            torch.cat(
                [
                    source,
                    baseline,
                    condition,
                ],
                dim=-1,
            )
        )

        h = h + self.block1(h)

        h = h + self.block2(h)

        correction = M28_CONFIG["maximum_mean_correction"] * torch.tanh(
            self.mean_head(h)
        )

        mean = baseline + correction

        sigma = M28_CONFIG["minimum_sigma"] + (
            M28_CONFIG["maximum_sigma"] - M28_CONFIG["minimum_sigma"]
        ) * torch.sigmoid(self.sigma_head(h))

        return mean, sigma, correction
