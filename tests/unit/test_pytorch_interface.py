from __future__ import annotations

import numpy as np
import torch

from amortized_molgen.data.pytorch_interface import (
    ConditionProfile,
    GraphArrays,
    GraphConditionDataset,
    MOTIF_NAMES,
    epoch_permutation,
    explicit_runtime_device,
    interface_contract_hash,
    make_dataloader,
    transfer_batch,
)


def toy_objects():
    adjacency = np.zeros((3, 4, 4, 2), dtype=np.uint8)
    adjacency[..., 0] = 1
    features = np.zeros((3, 4, 3), dtype=np.uint8)
    features[..., 0] = 1
    features[:, :2, 0] = 0
    features[:, :2, 1] = 1
    motif_matrix = np.zeros((3, len(MOTIF_NAMES)), dtype=np.uint8)
    for index in range(3):
        motif_matrix[index, index] = 1

    graphs = GraphArrays(
        adjacency=adjacency,
        features=features,
        motif_matrix=motif_matrix,
        graph_key_smiles=np.array(["a", "b", "c"]),
        motif_names=MOTIF_NAMES,
        atom_vocabulary=("PAD", "C", "N"),
        bond_channels=("NO_BOND", "SINGLE"),
        adjacency_key="adjacency",
        feature_key="features",
        vocabulary_key="atom_types",
    )

    conditions = np.zeros((3, len(MOTIF_NAMES)), dtype=np.uint8)
    for index in range(3):
        conditions[index, index] = 1

    profile = ConditionProfile(
        name="toy",
        active_motif_mask=np.ones(len(MOTIF_NAMES), dtype=np.uint8),
        base_indices=np.array([0, 1, 2], dtype=np.int64),
        split_codes=np.array([0, 1, 2], dtype=np.uint8),
        kind_codes=np.array([0, 0, 0], dtype=np.uint8),
        condition_matrix=conditions,
        sha256="toy",
    )
    return graphs, profile


def test_dataset_alignment():
    graphs, profile = toy_objects()
    dataset = GraphConditionDataset(
        graph_arrays=graphs,
        profile=profile,
        condition_row_indices=np.array([0], dtype=np.int64),
        loss_weights=np.array([2.0], dtype=np.float64),
        expected_split_code=0,
    )
    item = dataset[0]
    assert int(item["graph_index"]) == 0
    assert int(item["condition_row_index"]) == 0
    assert torch.equal(
        item["condition"],
        torch.as_tensor(profile.condition_matrix[0], dtype=torch.float32),
    )
    assert torch.equal(item["atom_mask"], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert float(item["loss_weight"]) == 2.0


def test_loader_contract():
    graphs, profile = toy_objects()
    dataset = GraphConditionDataset(
        graph_arrays=graphs,
        profile=profile,
        condition_row_indices=np.array([0], dtype=np.int64),
        loss_weights=None,
        expected_split_code=0,
    )
    loader = make_dataloader(
        dataset,
        split_name="train",
        batch_size=1,
        seed=42,
        epoch=0,
        num_workers=0,
        pin_memory=False,
    )
    batch = next(iter(loader))
    assert tuple(batch["adjacency"].shape) == (1, 4, 4, 2)
    assert tuple(batch["features"].shape) == (1, 4, 3)


def test_epoch_permutation_reproducible():
    first = epoch_permutation(20, 7, 0)
    repeat = epoch_permutation(20, 7, 0)
    second = epoch_permutation(20, 7, 1)
    assert np.array_equal(first, repeat)
    assert not np.array_equal(first, second)
    assert np.array_equal(np.sort(first), np.arange(20))


def test_transfer_batch_explicit_device():
    batch = {
        "x": torch.tensor([1.0]),
        "index": torch.tensor([1], dtype=torch.int64),
    }
    device = explicit_runtime_device()
    moved = transfer_batch(batch, device)
    assert all(tensor.device == device for tensor in moved.values())
    assert all(torch.equal(moved[key].cpu(), batch[key]) for key in batch)


def test_interface_hash_deterministic():
    kwargs = dict(
        profile_name="p",
        policy_name="w",
        graph_shape=(3, 4, 4, 2),
        feature_shape=(3, 4, 3),
        graph_dtype="uint8",
        feature_dtype="uint8",
        profile_hash="a",
        policy_hash="b",
        train_rows=10,
        validation_rows=2,
        test_rows=2,
        batch_size=4,
        seed=7,
    )
    assert interface_contract_hash(**kwargs) == interface_contract_hash(**kwargs)
