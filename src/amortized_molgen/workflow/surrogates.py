"""Build condition-associated latent banks and fit the shared ranker ensemble."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from amortized_molgen.optimization.teacher import (
    CLASSIFICATION_HEADS,
    normalize_latents,
    ranker_loss,
)
from amortized_molgen.workflow.checkpoints import (
    load_checkpoint,
    make_model,
    metadata_for,
    require_compatible,
    runtime,
    save_checkpoint,
    seed_torch,
)
from amortized_molgen.workflow.dataset import SPLITS, check_dataset, load_dataset
from amortized_molgen.workflow.decoding import decode_latents, encode_latents
from amortized_molgen.workflow.evaluation import load_reference, qualify
from amortized_molgen.workflow.fitting import fit
from amortized_molgen.workflow.registry import ConditionRegistry
from amortized_molgen.workflow.storage import digest, json_text, write_json, write_npz


@dataclass
class LatentBanks:
    metadata: dict
    latents: dict
    rows: dict
    smiles: dict
    sha256: str

    def check(self, cvae, *, dataset=None, surrogates=None):
        if self.metadata["cvae_sha256"] != cvae.sha256 or json_text(
            self.metadata["contract"]
        ) != json_text(cvae.contract):
            raise ValueError("Latent banks require the CVAE used to encode them")
        if dataset is not None and self.metadata["dataset_sha256"] != dataset.sha256:
            raise ValueError("Latent banks were encoded from a different dataset")
        if (
            surrogates is not None
            and surrogates.metadata["provenance"]["banks_sha256"] != self.sha256
        ):
            raise ValueError(
                "Surrogate checkpoint requires the latent banks used during its training"
            )


def _bank_keys(split, index):
    return tuple(f"{split}_{index}_{name}" for name in ("z", "rows", "smiles"))


def load_banks(path):
    latents, rows, smiles = {}, {}, {}
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata.get("format") != 1:
            raise ValueError("Unsupported latent bank format")
        contract = metadata["contract"]
        for split in SPLITS:
            for index in range(len(contract["condition_names"])):
                key = (split, index)
                z_key, rows_key, smiles_key = _bank_keys(split, index)
                latents[key], rows[key], smiles[key] = (
                    archive[z_key],
                    archive[rows_key],
                    archive[smiles_key],
                )
                n = len(rows[key])
                if (
                    latents[key].shape != (n, contract["latent_dim"])
                    or smiles[key].shape != (n,)
                    or rows[key].shape != (n,)
                    or rows[key].dtype.kind not in "iu"
                    or np.any(rows[key] < 0)
                    or not np.isfinite(latents[key]).all()
                ):
                    raise ValueError(
                        f"Invalid latent bank dimensions or values for {key}"
                    )
    return LatentBanks(metadata, latents, rows, smiles, digest(path))


def _encode_banks(path, config, dataset, registry, cvae):
    arrays = {}
    for split_index, split in enumerate(SPLITS):
        partition = dataset.rows(split)
        for target, name in enumerate(registry.names):
            rows = partition[dataset.labels[partition, target].astype(bool)]
            if split == "train" and len(rows) < 2:
                raise ValueError(
                    f"Condition {name!r} needs at least two distinct training molecules; found {len(rows)}"
                )
            if len(rows) > config.surrogates.bank_limit:
                rng = np.random.default_rng(
                    np.random.SeedSequence([config.seed, split_index, target])
                )
                rows = np.sort(
                    rng.choice(rows, config.surrogates.bank_limit, replace=False)
                )
            latents = encode_latents(
                cvae.model,
                dataset.adjacency[rows],
                dataset.features[rows],
                np.full(len(rows), target),
                config.generation.batch_size,
            )
            for key, value in zip(
                _bank_keys(split, target), (latents, rows, dataset.smiles[rows])
            ):
                arrays[key] = value
    metadata = {
        "format": 1,
        "contract": cvae.contract,
        "dataset_sha256": dataset.sha256,
        "cvae_sha256": cvae.sha256,
        "seed": config.seed,
    }
    write_npz(path, metadata=np.asarray(json_text(metadata)), **arrays)
    return load_banks(path)


def _outcomes(
    config, dataset, registry, cvae, banks, split, count, property_heads, reference
):
    records, coordinates, targets = [], [], []
    stats = []
    measured_indexes = [
        dataset.metadata["property_names"].index(name) for name in property_heads
    ]
    for target, request in enumerate(registry.names):
        key = split, target
        z, original_rows = banks.latents[key], banks.rows[key]
        if not len(z):
            continue
        rng = np.random.default_rng(
            np.random.SeedSequence([config.seed, SPLITS.index(split), target, 503])
        )
        selected = rng.choice(len(z), size=min(count, len(z)), replace=False)
        for index in selected:
            row = int(original_rows[index])
            source_smiles = str(dataset.smiles[row])
            record = qualify(
                source_smiles,
                "encoded_source",
                request,
                config.graph,
                registry,
                config.qualification,
                reference,
            )
            measured = dataset.properties[row, measured_indexes]
            records.append((record, measured))
            coordinates.append(z[index])
            targets.append(target)
        if config.surrogates.include_decoded_outcomes:
            selected = rng.choice(len(z), size=count, replace=len(z) < count)
            scale = np.maximum(
                banks.latents["train", target].std(axis=0),
                config.surrogates.minimum_scale,
            )
            local = rng.choice(config.surrogates.neighborhood_scales, size=(count, 1))
            candidates = z[selected] + (
                rng.normal(size=(count, z.shape[1])) * local * scale
            ).astype(np.float32)
            decoded = decode_latents(
                cvae.model,
                candidates,
                np.full(count, target),
                config.graph,
                config.generation,
            )
            for coordinate, (smiles, reason, _) in zip(candidates, decoded):
                record = qualify(
                    smiles,
                    reason,
                    request,
                    config.graph,
                    registry,
                    config.qualification,
                    reference,
                )
                values = [record["properties"][name] for name in property_heads]
                records.append((record, values))
                coordinates.append(coordinate)
                targets.append(target)
        stats.append(
            {
                "condition": request,
                "bank_size": len(z),
                "encoded_outcomes": min(count, len(z)),
                "decoded_outcomes": count
                if config.surrogates.include_decoded_outcomes
                else 0,
            }
        )

    if not records:
        raise ValueError(
            f"No condition-associated molecules in {split}; adjust conditions or the split"
        )
    binary, regression, qed = [], [], []
    for record, values in records:
        valid, conform, novel, quality = (
            record[key]
            for key in ("valid", "structural_compliance", "novel", "quality")
        )
        tier3 = (
            bool(conform and novel and quality)
            if novel is not None and quality is not None
            else None
        )
        binary.append((valid, conform, novel, quality, record["scaffold_novel"], tier3))
        regression.append(values)
        qed.append(record["properties"]["qed"])
    return {
        "z": np.asarray(coordinates, dtype=np.float32),
        "target": np.asarray(targets, dtype=np.int64),
        "class": np.asarray(binary, dtype=np.float32),
        "properties": np.asarray(regression, dtype=np.float64),
        "qed": np.asarray(qed, dtype=np.float32),
        "counts": stats,
    }


def _tensors(outcomes, stats):
    binary = outcomes["class"]
    properties = (
        (outcomes["properties"] - stats["property_means"]) / stats["property_scales"]
    ).astype(np.float32)
    qed = outcomes["qed"]
    known = np.isfinite(binary)
    known_properties = np.isfinite(properties)
    return TensorDataset(
        torch.from_numpy(
            normalize_latents(
                outcomes["z"], outcomes["target"], stats["means"], stats["scales"]
            )
        ),
        torch.from_numpy(outcomes["target"]),
        torch.from_numpy(np.where(known, binary, 0)),
        torch.from_numpy(np.where(np.isfinite(qed), qed, 0)),
        torch.from_numpy(np.isfinite(qed)),
        torch.from_numpy(known),
        torch.from_numpy(np.where(known_properties, properties, 0)),
        torch.from_numpy(known_properties),
    )


def train_surrogates(config, *, dataset=None, cvae=None, functions=None):
    """Encode partitioned banks; train the ranker ensemble on labeled latent outcomes."""
    workdir = Path(config.workdir)
    registry = ConditionRegistry.from_config(config, functions=functions)
    dataset = dataset if dataset is not None else load_dataset(workdir / "dataset.npz")
    check_dataset(config, registry, dataset)
    device = runtime(config)
    cvae = (
        cvae
        if cvae is not None
        else load_checkpoint(workdir / "cvae.npz", kind="cvae", device=device)
    )
    if cvae.kind != "cvae":
        raise ValueError("Surrogate training requires a generic CVAE checkpoint")
    cvae.model.to(device).eval()
    require_compatible(cvae, dataset.contract, dataset=dataset)
    settings = config.surrogates
    banks = _encode_banks(workdir / "latent-banks.npz", config, dataset, registry, cvae)
    train_banks = [banks.latents["train", i] for i in range(len(registry.names))]
    property_heads = [item.name for item in config.objectives if item.name != "qed"]
    reference = None
    if config.teacher.novelty_weight:
        holdouts = dataset.smiles[dataset.splits != 0]
        reference = load_reference(
            config.qualification.reference_csv,
            config.graph,
            smiles_column=config.qualification.reference_smiles_column,
            exclude=holdouts,
            scaffold_mode=config.qualification.scaffold_mode,
        )
    counts = (
        settings.outcomes_per_condition,
        settings.validation_outcomes_per_condition,
        settings.test_outcomes_per_condition,
    )
    outcomes = {
        split: _outcomes(
            config,
            dataset,
            registry,
            cvae,
            banks,
            split,
            count,
            property_heads,
            reference,
        )
        for split, count in zip(SPLITS, counts)
    }
    train_properties = outcomes["train"]["properties"]
    if property_heads:
        for name, values in zip(property_heads, train_properties.T):
            if not np.isfinite(values).any():
                raise ValueError(
                    f"No training measurements available for objective {name!r}"
                )
    stats = {
        "means": np.stack([z.mean(axis=0) for z in train_banks]),
        "scales": np.stack(
            [
                np.maximum(z.std(axis=0, ddof=0), settings.minimum_scale)
                for z in train_banks
            ]
        ),
        "property_means": np.nanmean(train_properties, axis=0).astype(np.float32),
        "property_scales": np.maximum(
            np.nanstd(train_properties, axis=0), settings.minimum_scale
        ).astype(np.float32),
    }
    datasets = {split: _tensors(part, stats) for split, part in outcomes.items()}
    class_values = outcomes["train"]["class"]
    positive = np.nansum(class_values, axis=0)
    known = np.isfinite(class_values).sum(axis=0)
    weights = torch.as_tensor(
        np.clip((known - positive) / np.maximum(positive, 1), 1, 20),
        device=device,
        dtype=torch.float32,
    )
    supervised_counts = dict(zip(CLASSIFICATION_HEADS, known.tolist()))
    if config.teacher.novelty_weight and not supervised_counts["novel"]:
        raise ValueError("No usable novelty labels in the surrogate training partition")

    def loss(model, z, target, classes, qed, valid, class_mask, values, property_mask):
        return ranker_loss(
            model(z, target),
            classes,
            qed,
            valid,
            weights,
            class_mask=class_mask,
            property_truth=values if property_heads else None,
            property_mask=property_mask if property_heads else None,
        )

    architecture = {
        "ensemble_size": settings.ensemble_size,
        "property_heads": property_heads,
        "ranker": {
            "ranker_hidden_dim": settings.hidden_dim,
            "ranker_layers": settings.layers,
            "ranker_condition_dim": settings.condition_embed_dim,
            "ranker_dropout": settings.dropout,
        },
    }
    metadata = metadata_for(
        "surrogates",
        architecture,
        dataset,
        device,
        provenance={
            "cvae_sha256": cvae.sha256,
            "banks_sha256": banks.sha256,
            "seed": config.seed,
            "training_options": asdict(settings),
            "qualification": [asdict(item) for item in config.qualification.limits],
            "reference": reference.report() if reference is not None else None,
            "class_supervision": supervised_counts,
            "decoding": asdict(config.generation),
        },
    )
    seed_torch(config.seed + 901)
    models = make_model("surrogates", architecture, dataset.contract).to(device)
    reports = [
        fit(
            model,
            datasets,
            settings,
            device,
            config.seed + 1009 * (index + 1),
            loss,
            clip=settings.gradient_clip_norm,
        )
        for index, model in enumerate(models)
    ]
    path = workdir / "surrogates.npz"
    save_checkpoint(path, models, metadata, normalization=stats)
    result = load_checkpoint(path, kind="surrogates", device=device)
    write_json(
        workdir / "surrogate-metrics.json",
        {
            "members": reports,
            "class_supervision": supervised_counts,
            "outcomes": {split: part["counts"] for split, part in outcomes.items()},
            "checkpoint_sha256": result.sha256,
        },
    )
    return result
