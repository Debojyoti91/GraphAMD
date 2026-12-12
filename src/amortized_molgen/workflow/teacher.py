"""Run bounded candidate selection and gradient refinement using trained rankers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from amortized_molgen.optimization.teacher import (
    CLASSIFICATION_HEADS,
    Module14Config,
    optimize_latents,
)
from amortized_molgen.workflow.checkpoints import (
    load_checkpoint,
    require_compatible,
    runtime,
)
from amortized_molgen.workflow.dataset import (
    SPLITS,
    check_dataset,
    load_dataset,
    make_contract,
)
from amortized_molgen.workflow.registry import ConditionRegistry
from amortized_molgen.workflow.storage import digest, json_text, write_json, write_npz
from amortized_molgen.workflow.surrogates import load_banks


def _utility(config, surrogates, device):
    settings = config.teacher
    heads = surrogates.metadata["architecture"]["property_heads"]
    known = surrogates.metadata["provenance"]["class_supervision"]
    terms = {
        "valid": settings.validity_weight,
        "tier1": settings.structural_weight,
        "quality": settings.quality_weight,
        "novel": settings.novelty_weight,
    }
    for name, weight in terms.items():
        if weight and not known.get(name):
            raise ValueError(
                f"Surrogates have no supervision for teacher objective {name!r}"
            )
    class_weights = torch.tensor(
        [terms.get(name, 0.0) for name in CLASSIFICATION_HEADS],
        dtype=torch.float32,
        device=device,
    )
    objectives = []
    for objective in config.objectives:
        if objective.name == "qed":
            objectives.append((objective, None, 0.0, 1.0))
        elif objective.name in heads:
            index = heads.index(objective.name)
            objectives.append(
                (
                    objective,
                    index,
                    float(surrogates.normalization["property_means"][index]),
                    float(surrogates.normalization["property_scales"][index]),
                )
            )
        else:
            raise ValueError(
                f"Surrogates have no property head for {objective.name!r}; train surrogates with that objective"
            )

    def utility(prediction, correction_rms):
        score = (prediction["prob_mean"] * class_weights).sum(dim=-1)
        uncertainty = (prediction["prob_std"] * (class_weights > 0)).sum(dim=-1) / (
            class_weights > 0
        ).sum().clamp_min(1)
        for goal, index, center, fitted_scale in objectives:
            normalized = (
                prediction["qed_mean"]
                if index is None
                else prediction["property_mean"][:, index]
            )
            std = (
                prediction["qed_std"]
                if index is None
                else prediction["property_std"][:, index]
            )
            denominator = goal.scale if goal.scale is not None else fitted_scale
            value = normalized * fitted_scale + center
            if goal.goal == "maximize":
                gain = value - center
            elif goal.goal == "minimize":
                gain = center - value
            elif goal.goal == "target":
                gain = -(value - goal.target).abs()
            else:
                gain = torch.zeros_like(value)
                if goal.minimum is not None:
                    gain -= torch.relu(goal.minimum - value)
                if goal.maximum is not None:
                    gain -= torch.relu(value - goal.maximum)
            score = score + goal.weight * gain / denominator
            uncertainty = uncertainty + goal.weight * std * (fitted_scale / denominator)
        return (
            score
            - settings.uncertainty_penalty * uncertainty
            - settings.displacement_penalty * correction_rms
        )

    return utility


def teacher_endpoints(config, surrogates, starts, target, *, seed=None):
    """Optimize one request under the bank-standardized RMS displacement bound."""
    if surrogates.kind != "surrogates":
        raise ValueError("Teacher optimization requires a generic surrogate checkpoint")
    starts = np.asarray(starts, dtype=np.float32)
    if (
        starts.ndim != 2
        or starts.shape[1] != surrogates.contract["latent_dim"]
        or len(starts) == 0
        or not np.isfinite(starts).all()
    ):
        raise ValueError(
            "Teacher starts must be a nonempty finite (N, latent_dim) array"
        )
    if not 0 <= target < len(surrogates.contract["condition_names"]):
        raise ValueError("Teacher target is outside the ordered condition registry")
    device = next(surrogates.model.parameters()).device
    surrogates.model.eval()
    means, scales = (surrogates.normalization[name] for name in ("means", "scales"))
    settings = config.teacher
    options = Module14Config(
        candidate_count=settings.candidate_count,
        candidate_local_scales=settings.candidate_local_scales,
        max_correction_rms=settings.max_correction_rms,
        gradient_steps=settings.gradient_steps,
        gradient_step_size=settings.gradient_step_size,
    )
    score = _utility(config, surrogates, device)
    chunks, audits = [], []
    rng = np.random.default_rng(config.seed if seed is None else seed)
    for start in range(0, len(starts), settings.batch_size):
        endpoint, audit = optimize_latents(
            starts[start : start + settings.batch_size],
            target,
            scales[target],
            surrogates.model,
            means,
            scales,
            int(rng.integers(0, 2**32)),
            device,
            cfg=options,
            score_fn=score,
        )
        if not np.isfinite(endpoint).all() or not all(
            np.isfinite(values).all() for values in audit.values()
        ):
            raise FloatingPointError(
                "Teacher optimization produced non-finite coordinates or utility"
            )
        chunks.append(endpoint)
        audits.append(audit)
    return np.concatenate(chunks), {
        key: np.concatenate([row[key] for row in audits]) for key in audits[0]
    }


@dataclass
class TeacherPairs:
    metadata: dict
    splits: dict[str, dict[str, np.ndarray]]
    sha256: str


_PAIR_FIELDS = (
    "z_base",
    "z_optimized",
    "target_idx",
    "anchor_row",
    "anchor_smiles",
    "selected_candidate_index",
    "ranker_utility_base",
    "ranker_utility_optimized",
    "correction_rms",
)


def load_pairs(path):
    """Read generated coordinate pairs and verify their split array contracts."""
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata.get("format") != 1:
            raise ValueError("Unsupported teacher pair format")
        contract = metadata["contract"]
        for split in SPLITS:
            arrays = {key: archive[f"{split}_{key}"] for key in _PAIR_FIELDS}
            n = len(arrays["target_idx"])
            for key, values in arrays.items():
                expected = (
                    (n, contract["latent_dim"])
                    if key in ("z_base", "z_optimized")
                    else (n,)
                )
                if values.shape != expected or (
                    key != "anchor_smiles" and not np.isfinite(values).all()
                ):
                    raise ValueError(f"Invalid teacher pair array: {split}.{key}")
            targets = arrays["target_idx"]
            if (
                not n
                or targets.dtype.kind not in "iu"
                or targets.min() < 0
                or targets.max() >= len(contract["condition_names"])
            ):
                raise ValueError(f"Missing or invalid teacher target indices: {split}")
            result[split] = arrays
    if any(
        set(result[split]["anchor_smiles"]) & set(result[other]["anchor_smiles"])
        for i, split in enumerate(SPLITS)
        for other in SPLITS[:i]
    ):
        raise ValueError("Teacher pair splits contain overlapping anchor identities")
    return TeacherPairs(metadata, result, digest(path))


def optimize(
    config, *, dataset=None, cvae=None, surrogates=None, banks=None, functions=None
):
    """Write reproducible, matched base and optimized latent coordinates per partition."""
    workdir = Path(config.workdir)
    device = runtime(config)
    registry = ConditionRegistry.from_config(config, functions=functions)
    dataset = dataset if dataset is not None else load_dataset(workdir / "dataset.npz")
    check_dataset(config, registry, dataset)
    cvae = (
        cvae
        if cvae is not None
        else load_checkpoint(workdir / "cvae.npz", kind="cvae", device=device)
    )
    surrogates = (
        surrogates
        if surrogates is not None
        else load_checkpoint(
            workdir / "surrogates.npz", kind="surrogates", device=device
        )
    )
    banks = banks if banks is not None else load_banks(workdir / "latent-banks.npz")
    if cvae.kind != "cvae" or surrogates.kind != "surrogates":
        raise ValueError("Teacher pairs require a generic CVAE and surrogate ensemble")
    require_compatible(cvae, make_contract(config, registry), dataset=dataset)
    require_compatible(surrogates, cvae.contract, dataset=dataset, cvae=cvae)
    banks.check(cvae, dataset=dataset, surrogates=surrogates)
    surrogates.model.to(device).eval()

    arrays, report = {}, {}
    counts = (
        config.teacher.pairs_per_condition,
        config.teacher.validation_pairs_per_condition,
        config.teacher.test_pairs_per_condition,
    )
    for split_index, (split, count) in enumerate(zip(SPLITS, counts)):
        pieces = []
        for target in range(len(registry.names)):
            key = split, target
            z = banks.latents[key]
            if not len(z):
                continue
            rng = np.random.default_rng(
                np.random.SeedSequence([config.seed, split_index, target, 1337])
            )
            selected = rng.choice(len(z), count, replace=len(z) < count)
            noise = rng.normal(size=(count, z.shape[1])).astype(np.float32)
            scale = surrogates.normalization["scales"][target]
            base = z[selected] + config.teacher.jitter_scale * noise * scale
            endpoints, metadata = teacher_endpoints(
                config, surrogates, base, target, seed=int(rng.integers(0, 2**32))
            )
            pieces.append(
                {
                    "z_base": base,
                    "z_optimized": endpoints,
                    "target_idx": np.full(count, target, dtype=np.int64),
                    "anchor_row": banks.rows[key][selected],
                    "anchor_smiles": banks.smiles[key][selected],
                    **metadata,
                }
            )
        if not pieces:
            raise ValueError(f"No condition-associated latent anchors in {split}")
        combined = {
            key: np.concatenate([piece[key] for piece in pieces])
            for key in _PAIR_FIELDS
        }
        arrays.update({f"{split}_{key}": value for key, value in combined.items()})
        report[split] = {
            "pairs": len(combined["z_base"]),
            "max_correction_rms": float(combined["correction_rms"].max()),
            "conditions": {
                name: int((combined["target_idx"] == i).sum())
                for i, name in enumerate(registry.names)
            },
        }
    path = workdir / "teacher-pairs.npz"
    metadata = {
        "format": 1,
        "contract": cvae.contract,
        "dataset_sha256": dataset.sha256,
        "cvae_sha256": cvae.sha256,
        "surrogates_sha256": surrogates.sha256,
        "banks_sha256": banks.sha256,
        "seed": config.seed,
        "teacher": asdict(config.teacher),
        "objectives": [asdict(item) for item in config.objectives],
    }
    write_npz(path, metadata=np.asarray(json_text(metadata)), **arrays)
    result = load_pairs(path)
    write_json(
        workdir / "teacher-metrics.json",
        {"splits": report, "pairs_sha256": result.sha256},
    )
    return result
