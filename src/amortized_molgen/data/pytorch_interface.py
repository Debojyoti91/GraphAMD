from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

MODULE_VERSION = "1.0.0"
SPLIT_NAMES: Tuple[str, ...] = ("train", "validation", "test")
SPLIT_TO_CODE = {name: index for index, name in enumerate(SPLIT_NAMES)}
MOTIF_NAMES: Tuple[str, ...] = (
    "aromatic_n",
    "pyridine",
    "pyrimidine",
    "diazine",
    "triazine",
    "azole",
    "n_rich",
    "strict_n_rich",
    "n_rich_diazine",
    "fused_aza",
)


@dataclass
class GraphArrays:
    adjacency: np.ndarray
    features: np.ndarray
    motif_matrix: np.ndarray
    graph_key_smiles: np.ndarray
    motif_names: Tuple[str, ...]
    atom_vocabulary: Tuple[str, ...]
    bond_channels: Tuple[str, ...]
    adjacency_key: str
    feature_key: str
    vocabulary_key: Optional[str]


@dataclass
class ConditionProfile:
    name: str
    active_motif_mask: np.ndarray
    base_indices: np.ndarray
    split_codes: np.ndarray
    kind_codes: np.ndarray
    condition_matrix: np.ndarray
    sha256: str


@dataclass
class TrainingPolicy:
    profile_name: str
    policy_name: str
    condition_row_indices: np.ndarray
    base_indices: np.ndarray
    loss_weights: np.ndarray
    sha256: str


def first_existing_key(
    available: Sequence[str],
    candidates: Sequence[str],
    description: str,
    *,
    required: bool = True,
) -> Optional[str]:
    available_set = set(available)
    for key in candidates:
        if key in available_set:
            return key
    if required:
        raise KeyError(
            f"Could not locate {description}. Available keys: {sorted(available_set)}"
        )
    return None


def condition_profile_hash(
    profile_name: str,
    base_indices: np.ndarray,
    split_codes: np.ndarray,
    kind_codes: np.ndarray,
    condition_matrix: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(profile_name.encode("utf-8"))
    digest.update(b"\n")
    for index in range(len(base_indices)):
        digest.update(np.asarray([base_indices[index]], dtype="<i8").tobytes())
        digest.update(np.asarray([split_codes[index]], dtype="u1").tobytes())
        digest.update(np.asarray([kind_codes[index]], dtype="u1").tobytes())
        digest.update(np.asarray(condition_matrix[index], dtype="u1").tobytes())
    return digest.hexdigest()


def training_policy_hash(
    profile_name: str,
    policy_name: str,
    condition_row_indices: np.ndarray,
    base_indices: np.ndarray,
    loss_weights: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(profile_name.encode("utf-8"))
    digest.update(b"\n")
    digest.update(policy_name.encode("utf-8"))
    digest.update(b"\n")
    digest.update(np.ascontiguousarray(condition_row_indices.astype("<i8")).tobytes())
    digest.update(np.ascontiguousarray(base_indices.astype("<i8")).tobytes())
    digest.update(np.ascontiguousarray(loss_weights.astype("<f8")).tobytes())
    return digest.hexdigest()


def interface_contract_hash(
    *,
    profile_name: str,
    policy_name: str,
    graph_shape: Tuple[int, ...],
    feature_shape: Tuple[int, ...],
    graph_dtype: str,
    feature_dtype: str,
    profile_hash: str,
    policy_hash: str,
    train_rows: int,
    validation_rows: int,
    test_rows: int,
    batch_size: int,
    seed: int,
) -> str:
    payload = {
        "profile": profile_name,
        "policy": policy_name,
        "graph_shape": graph_shape,
        "feature_shape": feature_shape,
        "graph_dtype": graph_dtype,
        "feature_dtype": feature_dtype,
        "profile_hash": profile_hash,
        "policy_hash": policy_hash,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "test_rows": test_rows,
        "batch_size": batch_size,
        "seed": seed,
        "sampler": (
            "shuffle_without_replacement_for_train;sequential_for_validation_and_test"
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_graph_arrays(path: str | Path) -> GraphArrays:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Graph NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        files = tuple(arrays.files)
        adjacency_key = first_existing_key(
            files,
            ("adjacency", "adjacency_tensor", "adjacency_tensors", "A"),
            "adjacency tensor",
        )
        feature_key = first_existing_key(
            files,
            ("features", "feature_tensor", "node_features", "X"),
            "node-feature tensor",
        )
        motif_key = first_existing_key(
            files, ("motif_matrix", "motifs", "motif_labels"), "motif matrix"
        )
        smiles_key = first_existing_key(
            files,
            ("graph_key_smiles", "smiles", "canonical_smiles"),
            "graph-key SMILES",
        )
        motif_names_key = first_existing_key(
            files, ("motif_names", "motifs_names"), "motif names"
        )
        vocabulary_key = first_existing_key(
            files,
            ("atom_vocab", "atom_types", "feature_names"),
            "atom vocabulary",
            required=False,
        )
        bond_key = first_existing_key(
            files,
            ("bond_channels", "bond_types"),
            "bond channels",
            required=False,
        )
        adjacency = arrays[adjacency_key].copy()
        features = arrays[feature_key].copy()
        motif_matrix = arrays[motif_key].astype(np.uint8).copy()
        graph_key_smiles = arrays[smiles_key].astype(str).copy()
        motif_names = tuple(arrays[motif_names_key].astype(str).tolist())
        atom_vocabulary = (
            tuple(arrays[vocabulary_key].astype(str).tolist())
            if vocabulary_key is not None
            else ()
        )
        bond_channels = (
            tuple(arrays[bond_key].astype(str).tolist()) if bond_key is not None else ()
        )
    if adjacency.ndim != 4 or features.ndim != 3 or motif_matrix.ndim != 2:
        raise ValueError("Unexpected graph-array dimensionality.")
    if adjacency.shape[1] != adjacency.shape[2]:
        raise ValueError("Adjacency atom dimensions must be square.")
    if features.shape[1] != adjacency.shape[1]:
        raise ValueError("Feature and adjacency atom dimensions disagree.")
    if not (
        adjacency.shape[0]
        == features.shape[0]
        == motif_matrix.shape[0]
        == len(graph_key_smiles)
    ):
        raise ValueError("Graph-array row counts disagree.")
    if motif_names != MOTIF_NAMES:
        raise ValueError(f"Motif order mismatch: {motif_names}")
    if atom_vocabulary:
        if len(atom_vocabulary) != features.shape[-1]:
            raise ValueError("Atom-vocabulary length mismatch.")
        if atom_vocabulary[0] != "PAD":
            raise ValueError("Atom-vocabulary index 0 must be PAD.")
    if bond_channels and len(bond_channels) != adjacency.shape[-1]:
        raise ValueError("Bond-channel metadata length mismatch.")
    return GraphArrays(
        adjacency=adjacency,
        features=features,
        motif_matrix=motif_matrix,
        graph_key_smiles=graph_key_smiles,
        motif_names=motif_names,
        atom_vocabulary=atom_vocabulary,
        bond_channels=bond_channels,
        adjacency_key=str(adjacency_key),
        feature_key=str(feature_key),
        vocabulary_key=vocabulary_key,
    )


def load_condition_profile(
    condition_dir: str | Path,
    profile_name: str,
    expected_hash: str,
    expected_rows: int,
) -> ConditionProfile:
    path = Path(condition_dir) / f"CONDITION_{profile_name}.npz"
    with np.load(path, allow_pickle=False) as arrays:
        stored_name = str(arrays["profile_name"].astype(str).tolist()[0])
        motif_names = tuple(arrays["motif_names"].astype(str).tolist())
        active = arrays["active_motif_mask"].astype(np.uint8).copy()
        base = arrays["base_indices"].astype(np.int64).copy()
        splits = arrays["split_codes"].astype(np.uint8).copy()
        kinds = arrays["condition_kind_codes"].astype(np.uint8).copy()
        conditions = arrays["condition_matrix"].astype(np.uint8).copy()
    if stored_name != profile_name or motif_names != MOTIF_NAMES:
        raise ValueError(f"Condition profile metadata mismatch: {profile_name}")
    if len(base) != int(expected_rows):
        raise ValueError(f"Condition row-count mismatch for {profile_name}.")
    if not (len(base) == len(splits) == len(kinds) == len(conditions)):
        raise ValueError(f"Condition array lengths disagree for {profile_name}.")
    observed_hash = condition_profile_hash(
        profile_name, base, splits, kinds, conditions
    )
    if observed_hash != expected_hash:
        raise RuntimeError(f"Condition profile hash mismatch for {profile_name}.")
    return ConditionProfile(
        name=profile_name,
        active_motif_mask=active,
        base_indices=base,
        split_codes=splits,
        kind_codes=kinds,
        condition_matrix=conditions,
        sha256=observed_hash,
    )


def load_training_policy(
    training_policy_dir: str | Path,
    profile_name: str,
    policy_name: str,
    expected_hash: str,
    expected_rows: int,
) -> TrainingPolicy:
    path = Path(training_policy_dir) / (
        f"TRAINING_POLICY_{profile_name}__{policy_name}.npz"
    )
    with np.load(path, allow_pickle=False) as arrays:
        stored_profile = str(arrays["profile_name"].astype(str).tolist()[0])
        stored_policy = str(arrays["policy_name"].astype(str).tolist()[0])
        rows = arrays["condition_row_indices"].astype(np.int64).copy()
        base = arrays["base_indices"].astype(np.int64).copy()
        weights = arrays["loss_weights"].astype(np.float64).copy()
        stored_hash = str(arrays["policy_sha256"].astype(str).tolist()[0])
        sampler = str(arrays["epoch_sampler_policy"].astype(str).tolist()[0])
    if stored_profile != profile_name or stored_policy != policy_name:
        raise ValueError(
            f"Training-policy metadata mismatch: {profile_name}/{policy_name}"
        )
    if sampler != "shuffle_all_training_rows_without_replacement":
        raise ValueError(f"Unexpected sampler policy: {sampler}")
    if not (len(rows) == len(base) == len(weights) == int(expected_rows)):
        raise ValueError(
            f"Training-policy row-count mismatch: {profile_name}/{policy_name}"
        )
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Training weights must be finite and positive.")
    observed_hash = training_policy_hash(profile_name, policy_name, rows, base, weights)
    if stored_hash != observed_hash or observed_hash != expected_hash:
        raise RuntimeError(
            f"Training-policy hash mismatch: {profile_name}/{policy_name}"
        )
    return TrainingPolicy(
        profile_name=profile_name,
        policy_name=policy_name,
        condition_row_indices=rows,
        base_indices=base,
        loss_weights=weights,
        sha256=observed_hash,
    )


class GraphConditionDataset(Dataset):
    """Index-based graph-condition dataset with one persistent graph store."""

    def __init__(
        self,
        *,
        graph_arrays: GraphArrays,
        profile: ConditionProfile,
        condition_row_indices: np.ndarray,
        loss_weights: Optional[np.ndarray],
        expected_split_code: int,
        pad_feature_index: int = 0,
    ) -> None:
        rows = np.asarray(condition_row_indices, dtype=np.int64)
        if rows.ndim != 1 or len(rows) == 0:
            raise ValueError(
                "condition_row_indices must be nonempty and one-dimensional."
            )
        if np.any(rows < 0) or np.any(rows >= len(profile.base_indices)):
            raise IndexError("Condition-row index is out of range.")
        if not np.all(profile.split_codes[rows] == int(expected_split_code)):
            raise ValueError("Condition rows contain an unexpected split.")
        weights = (
            np.ones(len(rows), dtype=np.float64)
            if loss_weights is None
            else np.asarray(loss_weights, dtype=np.float64)
        )
        if weights.shape != (len(rows),):
            raise ValueError("Loss-weight length mismatch.")
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Loss weights must be finite and positive.")
        self.graph_arrays = graph_arrays
        self.profile = profile
        self.condition_row_indices = rows
        self.loss_weights = weights
        self.expected_split_code = int(expected_split_code)
        self.pad_feature_index = int(pad_feature_index)

    def __len__(self) -> int:
        return len(self.condition_row_indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        condition_row = int(self.condition_row_indices[item])
        graph_index = int(self.profile.base_indices[condition_row])
        adjacency = self.graph_arrays.adjacency[graph_index]
        features = self.graph_arrays.features[graph_index]
        atom_mask = 1.0 - features[:, self.pad_feature_index].astype(np.float32)
        return {
            "adjacency": torch.as_tensor(adjacency, dtype=torch.float32),
            "features": torch.as_tensor(features, dtype=torch.float32),
            "atom_mask": torch.as_tensor(atom_mask, dtype=torch.float32),
            "condition": torch.as_tensor(
                self.profile.condition_matrix[condition_row], dtype=torch.float32
            ),
            "loss_weight": torch.tensor(
                float(self.loss_weights[item]), dtype=torch.float32
            ),
            "graph_index": torch.tensor(graph_index, dtype=torch.int64),
            "condition_row_index": torch.tensor(condition_row, dtype=torch.int64),
            "split_code": torch.tensor(
                int(self.profile.split_codes[condition_row]), dtype=torch.int64
            ),
            "condition_kind_code": torch.tensor(
                int(self.profile.kind_codes[condition_row]), dtype=torch.int64
            ),
        }


def make_dataloader(
    dataset: GraphConditionDataset,
    *,
    split_name: str,
    batch_size: int,
    seed: int,
    epoch: int = 0,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split: {split_name}")
    if pin_memory is None:
        pin_memory = bool(torch.cuda.is_available())
    common = dict(
        dataset=dataset,
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=False,
        persistent_workers=bool(num_workers > 0),
    )
    if split_name == "train":
        generator = torch.Generator()
        generator.manual_seed(int(seed) + int(epoch))
        return DataLoader(shuffle=True, generator=generator, **common)
    return DataLoader(shuffle=False, **common)


def epoch_permutation(length: int, seed: int, epoch: int) -> np.ndarray:
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch))
    return torch.randperm(length, generator=generator).cpu().numpy().astype(np.int64)


def explicit_runtime_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{int(torch.cuda.current_device())}")
    return torch.device("cpu")


def transfer_batch(
    batch: Mapping[str, torch.Tensor],
    device: Optional[str | torch.device] = None,
) -> Dict[str, torch.Tensor]:
    target = explicit_runtime_device() if device is None else torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device(f"cuda:{int(torch.cuda.current_device())}")
    return {
        key: tensor.to(target, non_blocking=bool(target.type == "cuda"))
        for key, tensor in batch.items()
    }
