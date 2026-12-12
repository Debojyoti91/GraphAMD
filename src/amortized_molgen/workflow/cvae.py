"""Train and restore the original conditional graph VAE with user dimensions."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot
from torch.utils.data import DataLoader, Dataset

from amortized_molgen.models.cvae_model import (
    CVAEConfig,
    OriginalCVAEOnlyBundle,
    kl_weight_for_epoch,
)
from amortized_molgen.models.cvae_training import run_evaluation, run_training_epoch
from amortized_molgen.workflow.checkpoints import (
    load_checkpoint,
    metadata_for,
    require_compatible,
    runtime,
    save_checkpoint,
    seed_torch,
)
from amortized_molgen.workflow.dataset import check_dataset, load_dataset
from amortized_molgen.workflow.registry import ConditionRegistry
from amortized_molgen.workflow.storage import digest, json_text, write_json


class _ConditionRows(Dataset):
    def __init__(self, prepared, split, n_targets):
        indices = prepared.rows(split)
        positive_counts = prepared.labels[indices].sum(axis=1)
        rows, conditions = np.nonzero(prepared.labels[indices])
        self.indices = np.concatenate((indices[rows], indices[positive_counts == 0]))
        self.targets = np.concatenate(
            (conditions, np.full(np.sum(positive_counts == 0), -1))
        )
        self.prepared = prepared
        self.n_targets = n_targets
        self.atom_dim = len(prepared.contract["graph"]["atom_types"])
        self.bond_dim = len(prepared.contract["graph"]["bond_channels"])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        condition = torch.zeros(self.n_targets)
        if self.targets[item] >= 0:
            condition[self.targets[item]] = 1.0
        return {
            "graph_index": index,
            "condition": condition,
            "adjacency": self.prepared.adjacency[index],
            "features": self.prepared.features[index],
            "loss_weight": np.float32(
                1.0 / max(1, int(self.prepared.labels[index].sum()))
            ),
        }

    def batches(self, batch_size, *, generator=None):
        if generator is None:
            return DataLoader(self, batch_size=batch_size)
        if len(self) < 2:
            raise ValueError(
                "CVAE training needs at least two training rows for BatchNorm"
            )
        order = torch.randperm(len(self), generator=generator).tolist()
        batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        if len(batches[-1]) == 1:
            # Merge a singleton into the previous training batch; never drop a molecule.
            batches[-2].extend(batches.pop())
        return DataLoader(self, batch_sampler=batches)

    def transfer(self, batch, device):
        result = {name: value.to(device) for name, value in batch.items()}
        result["adjacency"] = one_hot(result["adjacency"].long(), self.bond_dim).float()
        result["features"] = one_hot(result["features"].long(), self.atom_dim).float()
        result["loss_weight"] = result["loss_weight"].float()
        return result


def _rng_state(device):
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])


def train_cvae(config, *, dataset=None, functions=None, resume=False):
    """Train the CVAE, select by validation loss and return the best checkpoint."""
    workdir = Path(config.workdir)
    registry = ConditionRegistry.from_config(config, functions=functions)
    dataset = dataset if dataset is not None else load_dataset(workdir / "dataset.npz")
    check_dataset(config, registry, dataset)
    device = runtime(config)
    seed_torch(config.seed)
    settings = config.cvae
    architecture = settings.architecture(config.graph, len(registry.names))
    metadata = metadata_for(
        "cvae",
        architecture,
        dataset,
        device,
        provenance={
            "seed": config.seed,
            "training_options": asdict(settings),
            "cpu_threads": config.cpu_threads,
        },
    )
    model = OriginalCVAEOnlyBundle(CVAEConfig(**architecture)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    best_path, latest_path = workdir / "cvae.npz", workdir / "cvae-latest.npz"
    best_loss, best_epoch, history = float("inf"), 0, []
    best_state, best_metadata, best_digest = None, None, None
    first_epoch = 0
    if resume:
        latest = load_checkpoint(latest_path, kind="cvae", device=device)
        require_compatible(latest, dataset.contract, dataset=dataset)
        old = latest.metadata["provenance"]
        new = metadata["provenance"]
        old_settings = {
            key: value
            for key, value in old["training_options"].items()
            if key != "epochs"
        }
        new_settings = {
            key: value
            for key, value in new["training_options"].items()
            if key != "epochs"
        }
        if (
            json_text(old_settings) != json_text(new_settings)
            or old["device"] != new["device"]
            or old["torch"] != new["torch"]
            or old["cpu_threads"] != new["cpu_threads"]
        ):
            raise ValueError(
                "CVAE resume requires the original training settings, device and Torch version"
            )
        state = latest.training
        if state is None:
            raise ValueError("CVAE resume requires a training-state checkpoint")
        model = latest.model
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, history = state["epoch"], state["history"]
        best_loss, best_epoch = state["best_loss"], state["best_epoch"]
        if first_epoch > settings.epochs:
            raise ValueError("Configured epoch count precedes the saved CVAE epoch")
        best_metadata = state["best_metadata"]
        best_state = (
            state["best_state"]
            if best_epoch != first_epoch
            else {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        )
        if not best_path.is_file() or digest(best_path) != state["best_sha256"]:
            recovered = OriginalCVAEOnlyBundle(model.cfg).to(device)
            recovered.load_state_dict(best_state, strict=True)
            save_checkpoint(best_path, recovered, best_metadata)
        best_digest = digest(best_path)
        _restore_rng(state["rng"], device)

    rows = {
        split: _ConditionRows(dataset, split, len(registry.names))
        for split in ("train", "validation", "test")
    }
    motif = torch.as_tensor(dataset.labels, device=device, dtype=torch.float32)
    qed = torch.as_tensor(
        dataset.properties[:, dataset.metadata["property_names"].index("qed")],
        device=device,
        dtype=torch.float32,
    )
    if not bool(qed.isfinite().all()):
        raise ValueError(
            "CVAE training requires finite RDKit QED for all prepared molecules"
        )

    evaluation_weight = settings.max_kl_weight
    for epoch in range(first_epoch, settings.epochs):
        if epoch - best_epoch >= settings.patience:
            break
        kl_weight = kl_weight_for_epoch(model.cfg, epoch)
        train, _ = run_training_epoch(
            model=model,
            optimizer=optimizer,
            scaler=None,
            loader=rows["train"].batches(
                settings.batch_size,
                generator=torch.Generator().manual_seed(config.seed + epoch),
            ),
            device=device,
            transfer_batch=rows["train"].transfer,
            motif_store=motif,
            qed_store=qed,
            kl_weight=kl_weight,
        )
        validation, _ = run_evaluation(
            model=model,
            loader=rows["validation"].batches(settings.batch_size),
            device=device,
            transfer_batch=rows["validation"].transfer,
            motif_store=motif,
            qed_store=qed,
            kl_weight=evaluation_weight,
        )
        history.append(
            {
                "epoch": epoch + 1,
                "training_kl_weight": kl_weight,
                "train": train,
                "validation": validation,
            }
        )
        epoch_metadata = {
            **metadata,
            "provenance": {**metadata["provenance"], "epoch": epoch + 1},
        }
        if validation["total_loss"] < best_loss - settings.min_delta:
            best_loss, best_epoch = validation["total_loss"], epoch + 1
            best_metadata = epoch_metadata
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            save_checkpoint(best_path, model, best_metadata)
            best_digest = digest(best_path)
        save_checkpoint(
            latest_path,
            model,
            epoch_metadata,
            training={
                "epoch": epoch + 1,
                "best_loss": best_loss,
                "best_epoch": best_epoch,
                "history": history,
                "optimizer": optimizer.state_dict(),
                "rng": _rng_state(device),
                "best_metadata": best_metadata,
                "best_sha256": best_digest,
                "best_state": best_state if best_epoch != epoch + 1 else None,
            },
        )
    best = load_checkpoint(best_path, kind="cvae", device=device)
    test, _ = run_evaluation(
        model=best.model,
        loader=rows["test"].batches(settings.batch_size),
        device=device,
        transfer_batch=rows["test"].transfer,
        motif_store=motif,
        qed_store=qed,
        kl_weight=evaluation_weight,
    )
    write_json(
        workdir / "cvae-metrics.json",
        {
            "selected_epoch": best_epoch,
            "validation_kl_weight": evaluation_weight,
            "history": history,
            "test": test,
            "checkpoint_sha256": best.sha256,
        },
    )
    return best
