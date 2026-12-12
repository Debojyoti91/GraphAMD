"""Validation-based selection for the surrogate and residual trainers."""

import torch
from torch.utils.data import DataLoader

from amortized_molgen.workflow.checkpoints import finite_loss, seed_torch


def fit(model, datasets, settings, device, seed, loss_function, *, clip=None):
    generator = seed_torch(seed)
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=settings.batch_size,
            shuffle=(split == "train"),
            generator=generator if split == "train" else None,
        )
        for split, dataset in datasets.items()
    }
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )

    def epoch(split, training=False):
        model.train(training)
        total, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for batch in loaders[split]:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                loss = loss_function(model, *(tensor.to(device) for tensor in batch))
                finite_loss(loss)
                if training:
                    loss.backward()
                    if clip is not None:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), clip, error_if_nonfinite=True
                        )
                    optimizer.step()
                count += len(batch[0])
                total += float(loss.detach().cpu()) * len(batch[0])
        return total / count

    best_loss, best_epoch, history = float("inf"), 0, []
    best_state = None
    for number in range(1, settings.epochs + 1):
        train, validation = epoch("train", training=True), epoch("validation")
        history.append({"epoch": number, "train": train, "validation": validation})
        if validation < best_loss - settings.min_delta:
            best_loss, best_epoch = validation, number
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
        if number - best_epoch >= settings.patience:
            break
    model.load_state_dict(best_state)
    return {"history": history, "selected_epoch": best_epoch, "test": epoch("test")}
