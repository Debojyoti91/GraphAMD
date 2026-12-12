"""Distill matched teacher coordinates into the residual MLP."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss
from torch.utils.data import TensorDataset

from amortized_molgen.optimization.residual import (
    compute_target_normalization,
    endpoint_from_residual,
    latent_recovery_metrics,
    predict_residual_standardized,
    standardized_arrays,
)
from amortized_molgen.workflow.checkpoints import (
    load_checkpoint,
    make_model,
    metadata_for,
    runtime,
    save_checkpoint,
    seed_torch,
)
from amortized_molgen.workflow.dataset import check_dataset, load_dataset
from amortized_molgen.workflow.fitting import fit
from amortized_molgen.workflow.registry import ConditionRegistry
from amortized_molgen.workflow.storage import json_text, write_json
from amortized_molgen.workflow.teacher import load_pairs


def student_endpoints(student, starts, target, *, alpha=None, batch_size=256):
    """Apply one amortized residual correction using checkpoint normalization."""
    if student.kind != "student":
        raise ValueError("Residual generation requires a generic student checkpoint")
    starts = np.asarray(starts, dtype=np.float32)
    if (
        starts.ndim != 2
        or starts.shape[1] != student.contract["latent_dim"]
        or not np.isfinite(starts).all()
    ):
        raise ValueError("Student starts must be a finite (N, latent_dim) array")
    if not 0 <= target < len(student.contract["condition_names"]):
        raise ValueError("Student target is outside the ordered condition registry")
    if alpha is None:
        alpha = student.metadata["provenance"]["training_options"][
            "correction_strength"
        ]
    if not np.isfinite(alpha) or alpha < 0 or batch_size < 1:
        raise ValueError(
            "Student correction strength must be finite and nonnegative, and batch size positive"
        )
    pairs = {
        "z_base": starts,
        "z_optimized": starts,
        "target_idx": np.full(len(starts), target, dtype=np.int64),
    }
    means, scales = (student.normalization[key] for key in ("means", "scales"))
    device = next(student.model.parameters()).device
    residual = predict_residual_standardized(
        student.model, pairs, means, scales, device, batch_size
    )
    endpoint = endpoint_from_residual(pairs, residual, scales, alpha)
    if not np.isfinite(endpoint).all():
        raise FloatingPointError("Student generated non-finite coordinates")
    return endpoint


def train_student(config, *, dataset=None, pairs=None, functions=None):
    """Fit residual corrections from partitioned teacher pairs and save a standalone student."""
    workdir = Path(config.workdir)
    registry = ConditionRegistry.from_config(config, functions=functions)
    dataset = dataset if dataset is not None else load_dataset(workdir / "dataset.npz")
    check_dataset(config, registry, dataset)
    pairs = pairs if pairs is not None else load_pairs(workdir / "teacher-pairs.npz")
    source = pairs.metadata
    if (
        json_text(source["contract"]) != json_text(dataset.contract)
        or source["dataset_sha256"] != dataset.sha256
    ):
        raise ValueError(
            "Teacher pairs require the prepared dataset and registry used to generate them"
        )
    for split, values in pairs.splits.items():
        rows = values["anchor_row"]
        if (
            rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(rows >= len(dataset.smiles))
            or not np.isin(rows, dataset.rows(split)).all()
            or not np.array_equal(values["anchor_smiles"], dataset.smiles[rows])
            or not np.all(dataset.labels[rows, values["target_idx"]])
        ):
            raise ValueError(f"Teacher pairs have invalid {split} anchor assignments")
    settings = config.student
    means, scales, mean_residual = compute_target_normalization(
        pairs.splits["train"],
        settings.minimum_scale,
        target_names=registry.names,
        latent_dim=config.cvae.latent_dim,
    )
    datasets = {
        split: TensorDataset(
            *map(torch.from_numpy, standardized_arrays(values, means, scales))
        )
        for split, values in pairs.splits.items()
    }
    device = runtime(config)
    seed_torch(config.seed + 631)
    architecture = {
        key: getattr(settings, key)
        for key in ("hidden_dim", "residual_blocks", "dropout")
    }
    model = make_model("student", architecture, dataset.contract).to(device)

    def loss(model, base, residual, target):
        return mse_loss(model(base, target), residual)

    report = fit(model, datasets, settings, device, config.seed + 632, loss)
    metrics = {}
    for split in ("validation", "test"):
        values = pairs.splits[split]
        prediction = predict_residual_standardized(
            model, values, means, scales, device, settings.batch_size
        )
        endpoint = endpoint_from_residual(
            values, prediction, scales, settings.correction_strength
        )
        metrics[split] = latent_recovery_metrics(
            values, endpoint, scales, target_names=registry.names
        )
    metadata = metadata_for(
        "student",
        architecture,
        dataset,
        device,
        provenance={
            "cvae_sha256": source["cvae_sha256"],
            "surrogates_sha256": source["surrogates_sha256"],
            "pairs_sha256": pairs.sha256,
            "seed": config.seed,
            "training_options": asdict(settings),
            "teacher": source["teacher"],
            "objectives": source["objectives"],
            "selected_epoch": report["selected_epoch"],
        },
    )
    path = workdir / "student.npz"
    save_checkpoint(
        path,
        model,
        metadata,
        normalization={
            "means": means,
            "scales": scales,
            "mean_residual_std": mean_residual,
        },
    )
    result = load_checkpoint(path, kind="student", device=device)
    write_json(
        workdir / "student-metrics.json",
        {
            **report,
            "endpoint_recovery": metrics,
            "checkpoint_sha256": result.sha256,
        },
    )
    return result
