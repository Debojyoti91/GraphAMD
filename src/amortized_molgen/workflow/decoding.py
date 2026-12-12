"""Bridge configurable graph tensors to the shared ring-first reconstruction."""

import numpy as np
import torch
from rdkit import Chem
from torch.nn.functional import one_hot

from amortized_molgen.chemistry.preprocessing import BOND_CHANNELS, canonical_smiles
from amortized_molgen.generation.decoder_calibration import (
    decode_graph_probabilities_with_budget,
    estimate_bond_budget,
)
from amortized_molgen.generation.patched_decoder import (
    PatchedDecoderConfig,
    VALENCE_LIMITS,
)


@torch.inference_mode()
def encode_latents(model, adjacency, features, target_indices, batch_size):
    device = next(model.parameters()).device
    parts = []
    for start in range(0, len(adjacency), batch_size):
        sl = slice(start, start + batch_size)
        bonds = one_hot(
            torch.as_tensor(adjacency[sl], device=device).long(), model.cfg.bond_dim
        ).float()
        atoms = one_hot(
            torch.as_tensor(features[sl], device=device).long(), model.cfg.atom_dim
        ).float()
        condition = one_hot(
            torch.as_tensor(target_indices[sl], device=device).long(),
            model.cfg.condition_dim,
        ).float()
        mean, _, _ = model.encoder(bonds, atoms, condition, sample=False)
        parts.append(mean.cpu().numpy())
    return (
        np.concatenate(parts)
        if parts
        else np.empty((0, model.cfg.latent_dim), dtype=np.float32)
    )


def reconstruct(bonds, atoms, graph, settings):
    if not (np.isfinite(bonds).all() and np.isfinite(atoms).all()):
        return None, "nonfinite_decoder_output", 0
    expanded = np.zeros(bonds.shape[:-1] + (len(BOND_CHANNELS),), dtype=bonds.dtype)
    expanded[..., [BOND_CHANNELS.index(name) for name in graph.bond_channels]] = bonds
    unknown = graph.atom_types.index("UNK") if "UNK" in graph.atom_types else -1
    budget = estimate_bond_budget(
        mode=settings.budget_mode,
        multiplier=settings.budget_multiplier,
        adjacency_probability=expanded,
        feature_probability=atoms,
        threshold=settings.threshold,
        unknown_index=unknown,
    )
    table = Chem.GetPeriodicTable()
    extra_limits = {
        symbol: max(valence for valence in table.GetValenceList(symbol) if valence >= 0)
        for symbol in graph.atom_types
        if symbol not in {"PAD", "UNK"} and symbol not in VALENCE_LIMITS
    }
    molecule, reason, _, stats = decode_graph_probabilities_with_budget(
        expanded,
        atoms,
        mode=settings.decode_mode,
        atom_types=graph.atom_types,
        bond_budget_k=budget,
        unknown_index=unknown,
        config=PatchedDecoderConfig(
            threshold=settings.threshold,
            min_atoms=graph.min_atoms,
            standardization_policy=graph.standardization,
            extra_valence_limits=extra_limits,
        ),
    )
    if molecule is not None:
        from amortized_molgen.workflow.dataset import graph_issue

        reason_for_rejection = graph_issue(molecule, graph)
        if reason_for_rejection:
            return None, reason_for_rejection, stats["selected_bond_count"]
    return molecule, reason, stats["selected_bond_count"]


@torch.inference_mode()
def decode_latents(model, latents, target_indices, graph, settings):
    device = next(model.parameters()).device
    for start in range(0, len(latents), settings.batch_size):
        sl = slice(start, start + settings.batch_size)
        condition = one_hot(
            torch.as_tensor(target_indices[sl], device=device).long(),
            model.cfg.condition_dim,
        ).float()
        bonds, atoms = model.decoder(
            torch.as_tensor(latents[sl], device=device, dtype=torch.float32), condition
        )
        for bond, atom in zip(
            bonds.softmax(-1).cpu().numpy(), atoms.softmax(-1).cpu().numpy()
        ):
            molecule, reason, count = reconstruct(bond, atom, graph, settings)
            smiles = (
                canonical_smiles(molecule, isomeric=False)
                if molecule is not None
                else None
            )
            yield (
                smiles,
                reason if smiles or molecule is None else "canonicalization_failed",
                count,
            )
