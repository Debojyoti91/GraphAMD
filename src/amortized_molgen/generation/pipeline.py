"""Combines the selected residual inference and ring-first reconstruction."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem
from torch.nn.functional import one_hot

from amortized_molgen.chemistry.identity import get_molecule
from amortized_molgen.chemistry.preprocessing import (
    ATOM_TYPES,
    PreprocessingConfig,
    mol_to_graph,
)
from amortized_molgen.evaluation.qualification import score_decoded_molecule
from amortized_molgen.generation.decoder_calibration import (
    decode_graph_probabilities_with_budget,
    estimate_bond_budget,
)
from amortized_molgen.generation.patched_decoder import PatchedDecoderConfig
from amortized_molgen.models.cvae_model import OriginalCVAEOnlyBundle
from amortized_molgen.optimization.residual import DirectConditionalResidualMLP
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES


@dataclass(frozen=True)
class ReconstructionSettings:
    """Module 9 selected inference-only settings."""

    threshold: float = 0.5
    mode: str = "patched_arom1_ringfirst"
    budget_mode: str = "atom_count"
    budget_multiplier: float = 1.0


def reconstruct(
    adjacency: np.ndarray,
    features: np.ndarray,
    settings: ReconstructionSettings = ReconstructionSettings(),
) -> tuple[Chem.Mol | None, str, int]:
    """Apply selected molecular reconstruction to probabilities."""
    budget = estimate_bond_budget(
        mode=settings.budget_mode,
        multiplier=settings.budget_multiplier,
        adjacency_probability=adjacency,
        feature_probability=features,
        threshold=settings.threshold,
        unknown_index=ATOM_TYPES.index("UNK"),
    )
    molecule, reason, _, stats = decode_graph_probabilities_with_budget(
        adjacency,
        features,
        mode=settings.mode,
        atom_types=ATOM_TYPES,
        bond_budget_k=budget,
        config=PatchedDecoderConfig(threshold=settings.threshold),
    )
    return molecule, reason, stats["selected_bond_count"]


@torch.inference_mode()
def encode_anchor(
    model: OriginalCVAEOnlyBundle, smiles: str, request: str
) -> np.ndarray:
    """Encode a standardized anchor using the posterior mean under a request."""
    device = next(model.parameters()).device
    target = torch.tensor([MOTIF_NAMES.index(request)], device=device)
    condition = one_hot(target, len(MOTIF_NAMES)).float()
    adjacency, features = mol_to_graph(get_molecule(smiles), PreprocessingConfig())
    model.eval()
    mean, _, _ = model.encoder(
        torch.as_tensor(adjacency[None], device=device).float(),
        torch.as_tensor(features[None], device=device).float(),
        condition,
        sample=False,
    )
    return mean.cpu().numpy()


@torch.inference_mode()
def generate(
    model: OriginalCVAEOnlyBundle,
    student: DirectConditionalResidualMLP,
    starts: np.ndarray,
    request: str,
    means: np.ndarray,
    scales: np.ndarray,
    source_smiles: Collection[str],
    *,
    source_scaffolds: Collection[str] = (),
    alpha: float = 1.0,
    settings: ReconstructionSettings = ReconstructionSettings(),
) -> list[dict]:
    """Refine one batch of coordinates, decode, and qualify every attempted product."""
    if not len(starts):
        return []
    device = next(model.parameters()).device
    index = MOTIF_NAMES.index(request)
    target = torch.full((len(starts),), index, device=device, dtype=torch.long)
    condition = one_hot(target, len(MOTIF_NAMES)).float()
    model.eval()
    student.eval()
    standardized = torch.as_tensor(
        (starts - means[index]) / scales[index], device=device
    ).float()
    residual = student(standardized, target).cpu().numpy()
    endpoints = starts + alpha * residual * scales[index]
    adjacency, features = model.decoder(
        torch.as_tensor(endpoints, device=device).float(),
        condition,
    )
    reference = {"source_smiles": source_smiles, "source_scaffolds": source_scaffolds}
    rows = []
    for bonds, atoms in zip(
        adjacency.softmax(-1).cpu().numpy(), features.softmax(-1).cpu().numpy()
    ):
        molecule, reason, _ = reconstruct(bonds, atoms, settings)
        rows.append(score_decoded_molecule(molecule, reason, request, reference))
    return rows
