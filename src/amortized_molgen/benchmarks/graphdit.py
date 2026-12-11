"""The Module 29G Graph DiT sampling-time integration contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GraphDiTProtocol:
    epoch: int = 60
    diffusion_steps: int = 500
    guidance: float = 2.0
    batch_size: int = 100


def integer_timestep_hook(timesteps: int) -> Callable:
    """Restore the training timestep scale on a copy of sampler inputs."""
    if timesteps <= 0:
        raise ValueError("The number of diffusion steps must be positive")

    def hook(module: Any, args: tuple[Mapping, ...]) -> tuple[Mapping, ...]:
        noisy_data = dict(args[0])
        noisy_data["t"] = noisy_data["t"] * timesteps
        return (noisy_data, *args[1:])

    return hook


def generate_graphdit(model: Any, target_index: int, attempts: int) -> list[str]:
    """Run the archived node-count sampling path on an already configured Graph DiT."""
    import numpy as np
    import torch

    from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

    if attempts <= 0 or not 0 <= target_index < len(MOTIF_NAMES):
        raise ValueError("Invalid request or attempt count")
    labels = np.repeat(
        np.eye(len(MOTIF_NAMES), dtype=np.float32)[target_index : target_index + 1],
        attempts,
        axis=0,
    )
    counts = (
        model.dataset_info["num_nodes_dist"]
        .sample_n(attempts, model.device)
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(np.int64)
    )
    if len(counts) != attempts or counts.min() <= 0 or counts.max() > model.max_node:
        raise ValueError("Invalid sampled node-count inventory")
    correction = model.model.register_forward_pre_hook(
        integer_timestep_hook(model.timesteps)
    )
    try:
        with torch.inference_mode():
            generated = list(
                model.generate(labels=labels, num_nodes=counts, batch_size=attempts)
            )
    finally:
        correction.remove()
    if len(generated) != attempts:
        raise ValueError("Graph DiT did not return one output per attempt")
    return [raw if isinstance(raw, str) else "" for raw in generated]
