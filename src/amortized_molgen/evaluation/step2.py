"""Reconstruct the Step 2 held-out inference using the saved shuffled-label MLP."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from amortized_molgen.evaluation.archive import MODULE21
from amortized_molgen.models.checkpoints import sha256_file
from amortized_molgen.optimization.residual import (
    DirectConditionalResidualMLP,
    ResidualConfig,
    endpoint_from_residual,
    latent_recovery_metrics,
    predict_residual_standardized,
)
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

STEP2 = Path("MULTIMOTIF_STEP2_OPTIMIZER_DISTILLATION_ABLATION_V1")
CHECKPOINT = STEP2 / "STEP2_SHUFFLED_MLP_BEST.pt"
HELDOUT = STEP2 / "STEP2_SHUFFLED_CONTROL_TEST_LATENTS.npz"
NORMALIZATION = MODULE21 / "MODULE21_TARGET_NORMALIZATION.npz"
CHECKSUMS = {
    CHECKPOINT: "27a9255fc2d27429e941b7990ff47094b521cf2b2b6e187b305540cf1078dcc1",
    HELDOUT: "efa25d8b31a65ba07bea14721cfe68121f919af6637a91ed98115d610236ba74",
    NORMALIZATION: "d91745d080f3f2aad21c86d2d5445dc5e5a87f4459c17790d96eebdceda0574b",
}


def replay_shuffled_mlp(archive: Path) -> tuple[dict, dict]:
    """Run the saved student on the locked anchors and measure latent recovery."""
    for relative_path, expected in CHECKSUMS.items():
        if sha256_file(archive / relative_path) != expected:
            raise ValueError(f"Step 2 input checksum mismatch for {relative_path}")

    with np.load(archive / NORMALIZATION, allow_pickle=False) as normalization:
        means = normalization["target_z_base_means"]
        scales = normalization["target_z_base_scales"]
        if tuple(normalization["motif_names"]) != MOTIF_NAMES:
            raise ValueError(
                "Step 2 normalization motif order differs from model order"
            )

    with np.load(archive / HELDOUT, allow_pickle=False) as heldout:
        if tuple(heldout["motif_names"]) != MOTIF_NAMES:
            raise ValueError("Step 2 held-out motif order differs from model order")
        z_base = heldout["z_base"]
        z_teacher = heldout["z_teacher"]
        targets = heldout["target_idx"]
        anchor_indices = heldout["anchor_graph_index"]

    device = torch.device("cpu")
    checkpoint = torch.load(
        archive / CHECKPOINT, map_location=device, weights_only=True
    )
    model = DirectConditionalResidualMLP(ResidualConfig())
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    pairs = {"z_base": z_base, "z_optimized": z_teacher, "target_idx": targets}
    residual = predict_residual_standardized(model, pairs, means, scales, device, 1024)
    endpoint = endpoint_from_residual(pairs, residual, scales, alpha=1)
    return {
        "z_base": z_base,
        "z_teacher": z_teacher,
        "target_idx": targets,
        "anchor_graph_index": anchor_indices,
        "motif_names": np.asarray(MOTIF_NAMES),
        "predicted_residual_standardized": residual,
        "predicted_z_optimized": endpoint,
    }, latent_recovery_metrics(pairs, endpoint, scales)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    latents, metrics = replay_shuffled_mlp(args.archive)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_directory / "STEP2_SHUFFLED_CONTROL_TEST_LATENTS.npz", **latents
    )
    (args.output_directory / "STEP2_SHUFFLED_CONTROL_METRICS.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
