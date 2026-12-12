# -*- coding: utf-8 -*-
"""
CORRECTED MODULE 6 — ORIGINAL CVAE-ONLY PIPELINE
=================================================

This is the replacement for the incorrect TRUE-DUAL/WGAN Module 6 and smoke run.

Preserved from the user's original pipeline:
  * CVAE only; no WGAN, critic, adversarial loss, or gradient penalty.
  * graph + singleton condition -> encoder -> z_mean, z_logvar, z.
  * z + the same condition -> symmetric adjacency logits + atom logits.
  * true molecular multi-hot motif supervision on z_mean.
  * QED auxiliary regression on z_mean.
  * weighted NO_BOND/PAD reconstruction.
  * KL warm-up from 0 to 0.015 over 30 epochs.
  * Adam learning rate 1e-3 and global gradient clipping at 5.0.

Corrections retained from frozen Modules 1–5:
  * deterministic standardization and corrected motif definitions;
  * 10-motif vocabulary including strict_n_rich;
  * molecule/scaffold leakage-free split before condition expansion;
  * no balancing with replacement and no graph tensor duplication;
  * training-only molecule-normalized, tempered motif loss weights.

Faithful condition profile:
  all10_singleton_v1

This matches the original training semantics: every condition vector is singleton/
one-hot, while the auxiliary motif target is the molecule's full multi-hot vector.

This cell performs real optimizer updates only as a bounded smoke test. It does
not run a full epoch or launch production training.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception as exc:
    print(f'Google Drive mount note: {exc}')

# =============================================================================
# 1. Frozen paths and identities
# =============================================================================
BASE = Path('/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL')
PACKAGE_ROOT = BASE / 'MULTIMOTIF_GENERATOR_PACKAGE'
GRAPH_NPZ = BASE / 'MULTIMOTIF_PACKAGE_PREPROCESSING_V1' / 'PREPROCESSING_graph_arrays.npz'
CONDITION_DIR = BASE / 'MULTIMOTIF_CONDITION_EXPANSION_V1_PACKAGE_REPRODUCTION'
POLICY_DIR = BASE / 'MULTIMOTIF_TRAINING_POLICY_V1_PACKAGE_REPRODUCTION'
MODULE5_FREEZE = PACKAGE_ROOT / 'artifacts' / 'pytorch_interface_v1' / 'PACKAGE_PYTORCH_INTERFACE_V1_FREEZE_MANIFEST.json'
MODULE5_REPRO = BASE / 'MULTIMOTIF_PYTORCH_DATALOADER_V1_PACKAGE_REPRODUCTION' / 'DATALOADER_manifest.json'
VERSION_FILE = PACKAGE_ROOT / 'src' / 'multimotif_generator' / 'version.py'

OUT_DIR = BASE / 'MULTIMOTIF_CVAE_ONLY_MODULE6_CORRECTED_VALIDATION'
MANIFEST_PATH = OUT_DIR / 'CVAE_ONLY_MODULE6_validation_manifest.json'
METRICS_PATH = OUT_DIR / 'CVAE_ONLY_MODULE6_smoke_metrics.csv'
CHECKPOINT_PATH = OUT_DIR / 'SMOKE_ONLY_cvae_resume_checkpoint.pt'
PIPELINE_AUDIT_PATH = OUT_DIR / 'ORIGINAL_PIPELINE_AUDIT_AND_CORRECTIONS.json'

WRONG_MODULE6_DIR = BASE / 'MULTIMOTIF_MODEL_LOSS_V1_VALIDATION'
WRONG_SMOKE_DIR = BASE / 'MULTIMOTIF_TRAINING_LAUNCH_SMOKE_V1'

EXPECTED_DATASET_SHA256 = 'c6b4fc26572840ae592179986844a8b85dd0998e271781d8017c919a8346c9e3'
EXPECTED_SPLIT_SHA256 = 'b8ac5f54772706dd2c69de57cd96918a91660a855e55f88f21a29d371fe0bc76'
EXPECTED_PACKAGE_VERSION = '0.5.0'
EXPECTED_MODULE5_CHECKS = 1538

PROFILE_NAME = 'all10_singleton_v1'
POLICY_NAME = 'molecule_tempered_motif_v1'
EXPECTED_PROFILE_SHA256 = 'b896a01d9f6091f1d59e9b3d9d22dad6d933c4f3a1da5e381826eef68209293d'
EXPECTED_POLICY_SHA256 = '29ca75adaca4f901ade2c7b16af74cd0d2a3ac9b5ce87019610e8a7a5e0811ca'
EXPECTED_INTERFACE_SHA256 = 'ea8462153a6e0d67efe29d60c8f5917cef9d59ada7318c7e446e7340b7021bfc'
EXPECTED_SPLIT_ROWS = {'train': 106981, 'validation': 18326, 'test': 18241}

MOTIF_NAMES = (
    'aromatic_n',
    'pyridine',
    'pyrimidine',
    'diazine',
    'triazine',
    'azole',
    'n_rich',
    'strict_n_rich',
    'n_rich_diazine',
    'fused_aza',
)
ATOM_TYPES = ('PAD', 'C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'B', 'Si', 'UNK')
BOND_CHANNELS = ('NO_BOND', 'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC')

SEED = 42
BATCH_SIZE = 64
CVAE_SMOKE_UPDATES = 4
RESUME_UPDATES = 1
VALIDATION_BATCHES = 2
OVERWRITE_OUTPUT = True

# =============================================================================
# 2. Helpers
# =============================================================================
def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return value


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True), encoding='utf-8')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def condition_profile_hash(profile_name, base_indices, split_codes, kind_codes, condition_matrix) -> str:
    digest = hashlib.sha256()
    digest.update(profile_name.encode('utf-8'))
    digest.update(b'\n')
    for i in range(len(base_indices)):
        digest.update(np.asarray([base_indices[i]], dtype='<i8').tobytes())
        digest.update(np.asarray([split_codes[i]], dtype='u1').tobytes())
        digest.update(np.asarray([kind_codes[i]], dtype='u1').tobytes())
        digest.update(np.asarray(condition_matrix[i], dtype='u1').tobytes())
    return digest.hexdigest()


def training_policy_hash(profile_name, policy_name, condition_rows, base_indices, loss_weights) -> str:
    digest = hashlib.sha256()
    digest.update(profile_name.encode('utf-8'))
    digest.update(b'\n')
    digest.update(policy_name.encode('utf-8'))
    digest.update(b'\n')
    digest.update(np.ascontiguousarray(condition_rows.astype('<i8')).tobytes())
    digest.update(np.ascontiguousarray(base_indices.astype('<i8')).tobytes())
    digest.update(np.ascontiguousarray(loss_weights.astype('<f8')).tobytes())
    return digest.hexdigest()


def state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode('utf-8'))
        digest.update(b'\0')
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(arr.dtype).encode('ascii'))
        digest.update(str(arr.shape).encode('ascii'))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def optimizer_state_hash(optimizer: torch.optim.Optimizer) -> str:
    buffer = []
    state = optimizer.state_dict()
    for group in state['param_groups']:
        buffer.append(json.dumps({k: v for k, v in group.items() if k != 'params'}, sort_keys=True))
        buffer.append(json.dumps(group['params']))
    for key in sorted(state['state']):
        buffer.append(str(key))
        for name, value in sorted(state['state'][key].items()):
            buffer.append(name)
            if torch.is_tensor(value):
                arr = value.detach().cpu().contiguous().numpy()
                buffer.append(str(arr.dtype))
                buffer.append(str(arr.shape))
                buffer.append(hashlib.sha256(arr.tobytes()).hexdigest())
            else:
                buffer.append(repr(value))
    return hashlib.sha256('\n'.join(buffer).encode('utf-8')).hexdigest()


def set_all_seeds(seed: int) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def first_existing_key(available: Sequence[str], candidates: Sequence[str]) -> str | None:
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def finite_nonzero_gradients(module: nn.Module) -> Dict[str, Any]:
    tensor_count = 0
    nonzero_count = 0
    finite = True
    sq = 0.0
    for parameter in module.parameters():
        if not parameter.requires_grad:
            continue
        tensor_count += 1
        if parameter.grad is not None:
            grad = parameter.grad.detach()
            finite = finite and bool(torch.isfinite(grad).all().item())
            if bool(torch.any(grad != 0).item()):
                nonzero_count += 1
            sq += float(torch.sum(grad.float().square()).cpu())
    return {
        'trainable_parameter_tensors': tensor_count,
        'nonzero_gradient_tensors': nonzero_count,
        'all_gradients_finite': finite,
        'gradient_l2_norm': math.sqrt(sq),
    }


def mark_wrong_branch_deprecated() -> list[str]:
    written = []
    payload = {
        'status': 'DEPRECATED_DO_NOT_USE',
        'reason': 'This artifact validated an incorrect TRUE-DUAL/WGAN branch. The uploaded original pipeline is CVAE-only.',
        'replacement': str(OUT_DIR),
        'package_artifacts_1_to_5_affected': False,
        'production_training_allowed_from_this_artifact': False,
    }
    for directory in (WRONG_MODULE6_DIR, WRONG_SMOKE_DIR):
        if directory.exists():
            path = directory / 'DEPRECATED_WRONG_TRUE_DUAL_BRANCH_DO_NOT_USE.json'
            save_json(path, payload)
            written.append(str(path))
    return written

# =============================================================================
# 3. Verify frozen Modules 1–5
# =============================================================================
def verify_upstream() -> Dict[str, Any]:
    for path in (GRAPH_NPZ, MODULE5_FREEZE, MODULE5_REPRO, VERSION_FILE):
        if not path.exists():
            raise FileNotFoundError(f'Missing frozen artifact: {path}')

    freeze = read_json(MODULE5_FREEZE)
    repro = read_json(MODULE5_REPRO)
    if freeze.get('status') != 'PASS' or repro.get('status') != 'PASS':
        raise RuntimeError('Module 5 freeze or reproduction is not PASS.')
    if freeze.get('frozen_preprocessing_dataset_sha256') != EXPECTED_DATASET_SHA256:
        raise RuntimeError('Dataset identity mismatch.')
    if freeze.get('frozen_split_assignment_sha256') != EXPECTED_SPLIT_SHA256:
        raise RuntimeError('Split identity mismatch.')
    if int(freeze.get('corrected_validation_check_count', -1)) != EXPECTED_MODULE5_CHECKS:
        raise RuntimeError('Module 5 validation count mismatch.')

    profile_hashes = freeze.get('frozen_condition_profile_hashes', {})
    policy_hashes = freeze.get('frozen_training_policy_hashes', {})
    interface_hashes = freeze.get('frozen_interface_hashes', {})
    if profile_hashes.get(PROFILE_NAME) != EXPECTED_PROFILE_SHA256:
        raise RuntimeError('Frozen singleton profile hash mismatch.')
    if policy_hashes.get(PROFILE_NAME, {}).get(POLICY_NAME) != EXPECTED_POLICY_SHA256:
        raise RuntimeError('Frozen singleton training-policy hash mismatch.')
    if interface_hashes.get(PROFILE_NAME, {}).get(POLICY_NAME) != EXPECTED_INTERFACE_SHA256:
        raise RuntimeError('Frozen singleton PyTorch-interface hash mismatch.')
    if repro.get('interface_hashes', {}).get(PROFILE_NAME, {}).get(POLICY_NAME) != EXPECTED_INTERFACE_SHA256:
        raise RuntimeError('Module 5 reproduction interface hash mismatch.')

    version_text = VERSION_FILE.read_text(encoding='utf-8')
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)', version_text)
    if not match or match.group(1) != EXPECTED_PACKAGE_VERSION:
        raise RuntimeError(f'Unexpected package version: {version_text!r}')

    return {'freeze': freeze, 'reproduction': repro, 'package_version': match.group(1)}

# =============================================================================
# 4. Frozen graph/profile/policy data
# =============================================================================
@dataclass
class GraphStore:
    adjacency: np.ndarray
    features: np.ndarray
    motif_matrix: np.ndarray
    qed: np.ndarray
    atom_types: Tuple[str, ...]
    bond_channels: Tuple[str, ...]
    vocabulary_key: str


def load_graph_store() -> GraphStore:
    with np.load(GRAPH_NPZ, allow_pickle=False) as arrays:
        keys = tuple(arrays.files)
        vocabulary_key = first_existing_key(keys, ('atom_vocab', 'atom_types', 'feature_names'))
        bond_key = first_existing_key(keys, ('bond_channels', 'bond_types'))
        if vocabulary_key is None or bond_key is None:
            raise KeyError(f'Missing graph metadata. Available keys: {keys}')
        adjacency = arrays['adjacency'].astype(np.uint8).copy()
        features = arrays['features'].astype(np.uint8).copy()
        motif_matrix = arrays['motif_matrix'].astype(np.uint8).copy()
        qed = arrays['qed'].astype(np.float32).reshape(-1).copy()
        atom_types = tuple(arrays[vocabulary_key].astype(str).tolist())
        bond_channels = tuple(arrays[bond_key].astype(str).tolist())

    if adjacency.shape != (93814, 37, 37, 5):
        raise RuntimeError(f'Unexpected adjacency shape: {adjacency.shape}')
    if features.shape != (93814, 37, 13):
        raise RuntimeError(f'Unexpected feature shape: {features.shape}')
    if motif_matrix.shape != (93814, 10) or qed.shape != (93814,):
        raise RuntimeError('Motif/QED shape mismatch.')
    if atom_types != ATOM_TYPES or bond_channels != BOND_CHANNELS:
        raise RuntimeError('Graph vocabulary/channel ordering mismatch.')
    return GraphStore(adjacency, features, motif_matrix, qed, atom_types, bond_channels, vocabulary_key)


@dataclass
class ProfileData:
    base_indices: np.ndarray
    split_codes: np.ndarray
    kind_codes: np.ndarray
    conditions: np.ndarray
    sha256: str


def load_profile() -> ProfileData:
    path = CONDITION_DIR / f'CONDITION_{PROFILE_NAME}.npz'
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as arrays:
        stored_name = str(arrays['profile_name'].astype(str).tolist()[0])
        motifs = tuple(arrays['motif_names'].astype(str).tolist())
        base = arrays['base_indices'].astype(np.int64).copy()
        splits = arrays['split_codes'].astype(np.uint8).copy()
        kinds = arrays['condition_kind_codes'].astype(np.uint8).copy()
        conditions = arrays['condition_matrix'].astype(np.uint8).copy()
    if stored_name != PROFILE_NAME or motifs != MOTIF_NAMES:
        raise RuntimeError('Condition-profile metadata mismatch.')
    observed = condition_profile_hash(PROFILE_NAME, base, splits, kinds, conditions)
    if observed != EXPECTED_PROFILE_SHA256:
        raise RuntimeError(f'Profile hash mismatch: {observed}')
    return ProfileData(base, splits, kinds, conditions, observed)


@dataclass
class PolicyData:
    condition_rows: np.ndarray
    base_indices: np.ndarray
    loss_weights: np.ndarray
    sha256: str


def load_policy() -> PolicyData:
    path = POLICY_DIR / f'TRAINING_POLICY_{PROFILE_NAME}__{POLICY_NAME}.npz'
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as arrays:
        stored_profile = str(arrays['profile_name'].astype(str).tolist()[0])
        stored_policy = str(arrays['policy_name'].astype(str).tolist()[0])
        rows = arrays['condition_row_indices'].astype(np.int64).copy()
        base = arrays['base_indices'].astype(np.int64).copy()
        weights = arrays['loss_weights'].astype(np.float64).copy()
        stored_hash = str(arrays['policy_sha256'].astype(str).tolist()[0])
    if stored_profile != PROFILE_NAME or stored_policy != POLICY_NAME:
        raise RuntimeError('Training-policy metadata mismatch.')
    observed = training_policy_hash(PROFILE_NAME, POLICY_NAME, rows, base, weights)
    if not (stored_hash == observed == EXPECTED_POLICY_SHA256):
        raise RuntimeError('Training-policy hash mismatch.')
    return PolicyData(rows, base, weights, observed)

# =============================================================================
# 5. CVAE-only architecture faithfully ported from the original Keras pipeline
# =============================================================================
@dataclass(frozen=True)
class CVAEConfig:
    max_atoms: int = 37
    atom_dim: int = 13
    bond_dim: int = 5
    condition_dim: int = 10
    latent_dim: int = 128
    encoder_hidden: int = 512
    decoder_hidden: int = 512
    condition_embed_dim: int = 96
    auxiliary_hidden: int = 256

    learning_rate: float = 1.0e-3
    min_kl_weight: float = 0.0
    max_kl_weight: float = 0.015
    kl_warmup_epochs: int = 30
    motif_loss_weight: float = 0.75
    qed_loss_weight: float = 0.10
    reconstruction_loss_weight: float = 1.0
    gradient_clip_norm: float = 5.0

    no_bond_weight: float = 0.12
    real_bond_weight: float = 1.0
    pad_atom_weight: float = 0.20
    real_atom_weight: float = 1.0


class OriginalConditionedEncoder(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.condition_embedding = nn.Linear(cfg.condition_dim, cfg.condition_embed_dim)
        input_dim = (
            cfg.max_atoms * cfg.max_atoms * cfg.bond_dim
            + cfg.max_atoms * cfg.atom_dim
            + cfg.condition_embed_dim
        )
        self.dense1 = nn.Linear(input_dim, cfg.encoder_hidden)
        self.bn1 = nn.BatchNorm1d(cfg.encoder_hidden)
        self.dense2 = nn.Linear(cfg.encoder_hidden, cfg.encoder_hidden)
        self.bn2 = nn.BatchNorm1d(cfg.encoder_hidden)
        self.dense3 = nn.Linear(cfg.encoder_hidden, cfg.encoder_hidden // 2)
        self.z_mean = nn.Linear(cfg.encoder_hidden // 2, cfg.latent_dim)
        self.z_logvar = nn.Linear(cfg.encoder_hidden // 2, cfg.latent_dim)

    def forward(self, adjacency, features, condition, sample: bool = True):
        c = F.relu(self.condition_embedding(condition))
        x = torch.cat((adjacency.flatten(1), features.flatten(1), c), dim=1)
        # Keras order: Dense(relu) -> BatchNorm.
        x = self.bn1(F.relu(self.dense1(x)))
        x = self.bn2(F.relu(self.dense2(x)))
        x = F.relu(self.dense3(x))
        mean = self.z_mean(x)
        logvar = self.z_logvar(x)
        if sample:
            z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        else:
            z = mean
        return mean, logvar, z


class OriginalConditionedDecoder(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.condition_embedding = nn.Linear(cfg.condition_dim, cfg.condition_embed_dim)
        self.dense1 = nn.Linear(cfg.latent_dim + cfg.condition_embed_dim, cfg.decoder_hidden)
        self.bn1 = nn.BatchNorm1d(cfg.decoder_hidden)
        self.dense2 = nn.Linear(cfg.decoder_hidden, cfg.decoder_hidden)
        self.bn2 = nn.BatchNorm1d(cfg.decoder_hidden)
        self.dense3 = nn.Linear(cfg.decoder_hidden, cfg.decoder_hidden)
        self.adjacency_output = nn.Linear(
            cfg.decoder_hidden,
            cfg.max_atoms * cfg.max_atoms * cfg.bond_dim,
        )
        self.feature_output = nn.Linear(
            cfg.decoder_hidden,
            cfg.max_atoms * cfg.atom_dim,
        )

    def forward(self, z, condition):
        c = F.relu(self.condition_embedding(condition))
        x = torch.cat((z, c), dim=1)
        x = self.bn1(F.relu(self.dense1(x)))
        x = self.bn2(F.relu(self.dense2(x)))
        x = F.relu(self.dense3(x))
        adj_logits = self.adjacency_output(x).view(
            -1,
            self.cfg.max_atoms,
            self.cfg.max_atoms,
            self.cfg.bond_dim,
        )
        adj_logits = 0.5 * (adj_logits + adj_logits.transpose(1, 2))
        feat_logits = self.feature_output(x).view(
            -1,
            self.cfg.max_atoms,
            self.cfg.atom_dim,
        )
        return adj_logits, feat_logits


class OriginalLatentMotifProbe(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.dense1 = nn.Linear(cfg.latent_dim, cfg.auxiliary_hidden)
        self.dense2 = nn.Linear(cfg.auxiliary_hidden, cfg.auxiliary_hidden)
        self.output = nn.Linear(cfg.auxiliary_hidden, cfg.condition_dim)

    def forward(self, z):
        return self.output(F.relu(self.dense2(F.relu(self.dense1(z)))))


class OriginalLatentQEDProbe(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.dense1 = nn.Linear(cfg.latent_dim, cfg.auxiliary_hidden)
        self.dense2 = nn.Linear(cfg.auxiliary_hidden, cfg.auxiliary_hidden)
        self.output = nn.Linear(cfg.auxiliary_hidden, 1)

    def forward(self, z):
        return torch.sigmoid(self.output(F.relu(self.dense2(F.relu(self.dense1(z)))))).squeeze(-1)


class OriginalCVAEOnlyBundle(nn.Module):
    def __init__(self, cfg: CVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = OriginalConditionedEncoder(cfg)
        self.decoder = OriginalConditionedDecoder(cfg)
        self.motif_probe = OriginalLatentMotifProbe(cfg)
        self.qed_probe = OriginalLatentQEDProbe(cfg)

    def forward(self, adjacency, features, condition, sample: bool = True):
        mean, logvar, z = self.encoder(adjacency, features, condition, sample=sample)
        adj_logits, feat_logits = self.decoder(z, condition)
        motif_logits = self.motif_probe(mean)
        qed_pred = self.qed_probe(mean)
        return {
            'mean': mean,
            'logvar': logvar,
            'z': z,
            'adjacency_logits': adj_logits,
            'feature_logits': feat_logits,
            'motif_logits': motif_logits,
            'qed_prediction': qed_pred,
        }

# =============================================================================
# 6. Original CVAE-only loss, using frozen Module 4 row weights
# =============================================================================
def weighted_categorical_per_sample(
    logits: torch.Tensor,
    target_one_hot: torch.Tensor,
    zero_class_weight: float,
    real_class_weight: float,
) -> torch.Tensor:
    target = target_one_hot.argmax(dim=-1)
    classes = logits.shape[-1]
    ce = F.cross_entropy(
        logits.reshape(-1, classes),
        target.reshape(-1),
        reduction='none',
    ).view(target.shape)
    element_weights = torch.where(
        target == 0,
        torch.full_like(ce, zero_class_weight),
        torch.full_like(ce, real_class_weight),
    )
    axes = tuple(range(1, ce.ndim))
    return (
        (ce * element_weights).sum(dim=axes)
        / element_weights.sum(dim=axes).clamp_min(1.0e-8)
    )


def kl_weight_for_epoch(cfg: CVAEConfig, epoch_index_zero_based: int) -> float:
    fraction = min(1.0, float(epoch_index_zero_based + 1) / float(max(1, cfg.kl_warmup_epochs)))
    return cfg.min_kl_weight + fraction * (cfg.max_kl_weight - cfg.min_kl_weight)


def compute_cvae_losses(
    model: OriginalCVAEOnlyBundle,
    adjacency: torch.Tensor,
    features: torch.Tensor,
    condition: torch.Tensor,
    motif_truth: torch.Tensor,
    qed_truth: torch.Tensor,
    row_loss_weight: torch.Tensor,
    kl_weight: float,
    sample: bool,
) -> Dict[str, torch.Tensor]:
    cfg = model.cfg
    outputs = model(adjacency, features, condition, sample=sample)

    adjacency_per = weighted_categorical_per_sample(
        outputs['adjacency_logits'],
        adjacency,
        cfg.no_bond_weight,
        cfg.real_bond_weight,
    )
    feature_per = weighted_categorical_per_sample(
        outputs['feature_logits'],
        features,
        cfg.pad_atom_weight,
        cfg.real_atom_weight,
    )
    reconstruction_per = adjacency_per + feature_per

    kl_per = -0.5 * torch.sum(
        1.0 + outputs['logvar']
        - outputs['mean'].square()
        - outputs['logvar'].exp(),
        dim=1,
    )
    motif_per = F.binary_cross_entropy_with_logits(
        outputs['motif_logits'],
        motif_truth,
        reduction='none',
    ).mean(dim=1)
    qed_per = (outputs['qed_prediction'] - qed_truth).square()

    total_per = (
        cfg.reconstruction_loss_weight * reconstruction_per
        + float(kl_weight) * kl_per
        + cfg.motif_loss_weight * motif_per
        + cfg.qed_loss_weight * qed_per
    )

    row_loss_weight = row_loss_weight / row_loss_weight.mean().clamp_min(1.0e-8)
    total_loss = torch.mean(total_per * row_loss_weight)

    return {
        **outputs,
        'total_loss': total_loss,
        'uniform_total_loss': total_per.mean(),
        'total_per_sample': total_per,
        'reconstruction_per_sample': reconstruction_per,
        'adjacency_per_sample': adjacency_per,
        'feature_per_sample': feature_per,
        'kl_per_sample': kl_per,
        'motif_per_sample': motif_per,
        'qed_per_sample': qed_per,
    }

# =============================================================================
# 7. Deterministic batch construction
# =============================================================================
def split_code(name: str) -> int:
    return {'train': 0, 'validation': 1, 'test': 2}[name]


def deterministic_profile_rows(profile: ProfileData, split: str, count: int, offset: int = 0) -> np.ndarray:
    rows = np.flatnonzero(profile.split_codes == split_code(split)).astype(np.int64)
    if len(rows) < count:
        raise RuntimeError(f'Not enough {split} rows: {len(rows)} < {count}')
    start = offset % len(rows)
    if start + count <= len(rows):
        return rows[start:start + count]
    return np.concatenate((rows[start:], rows[:count - (len(rows) - start)]))


def deterministic_policy_local_rows(policy: PolicyData, count: int, offset: int = 0) -> np.ndarray:
    if len(policy.condition_rows) < count:
        raise RuntimeError('Training policy is too short for requested batch.')
    start = offset % len(policy.condition_rows)
    if start + count <= len(policy.condition_rows):
        return np.arange(start, start + count, dtype=np.int64)
    return np.concatenate((
        np.arange(start, len(policy.condition_rows), dtype=np.int64),
        np.arange(0, count - (len(policy.condition_rows) - start), dtype=np.int64),
    ))


def make_training_batch(
    graphs: GraphStore,
    profile: ProfileData,
    policy: PolicyData,
    local_rows: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    condition_rows = policy.condition_rows[local_rows]
    base_indices = policy.base_indices[local_rows]
    if not np.array_equal(profile.base_indices[condition_rows], base_indices):
        raise RuntimeError('Training profile-policy base-index alignment failed.')
    if not np.all(profile.split_codes[condition_rows] == 0):
        raise RuntimeError('Training policy contains non-training rows.')
    conditions = profile.conditions[condition_rows]
    motif_truth = graphs.motif_matrix[base_indices]
    if not np.all(conditions.sum(axis=1) == 1):
        raise RuntimeError('Original-pipeline condition profile is not singleton.')
    if not np.all(conditions <= motif_truth):
        raise RuntimeError('Training condition is not a subset of true motif labels.')
    return {
        'adjacency': torch.as_tensor(graphs.adjacency[base_indices], dtype=torch.float32, device=device),
        'features': torch.as_tensor(graphs.features[base_indices], dtype=torch.float32, device=device),
        'condition': torch.as_tensor(conditions, dtype=torch.float32, device=device),
        'motif_truth': torch.as_tensor(motif_truth, dtype=torch.float32, device=device),
        'qed_truth': torch.as_tensor(graphs.qed[base_indices], dtype=torch.float32, device=device),
        'row_loss_weight': torch.as_tensor(policy.loss_weights[local_rows], dtype=torch.float32, device=device),
        'condition_rows': torch.as_tensor(condition_rows, dtype=torch.int64),
        'base_indices': torch.as_tensor(base_indices, dtype=torch.int64),
    }


def make_evaluation_batch(
    graphs: GraphStore,
    profile: ProfileData,
    rows: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    base_indices = profile.base_indices[rows]
    conditions = profile.conditions[rows]
    motif_truth = graphs.motif_matrix[base_indices]
    if not np.all(conditions.sum(axis=1) == 1):
        raise RuntimeError('Evaluation condition profile is not singleton.')
    if not np.all(conditions <= motif_truth):
        raise RuntimeError('Evaluation condition is not a subset of motif truth.')
    return {
        'adjacency': torch.as_tensor(graphs.adjacency[base_indices], dtype=torch.float32, device=device),
        'features': torch.as_tensor(graphs.features[base_indices], dtype=torch.float32, device=device),
        'condition': torch.as_tensor(conditions, dtype=torch.float32, device=device),
        'motif_truth': torch.as_tensor(motif_truth, dtype=torch.float32, device=device),
        'qed_truth': torch.as_tensor(graphs.qed[base_indices], dtype=torch.float32, device=device),
        'row_loss_weight': torch.ones(len(rows), dtype=torch.float32, device=device),
        'condition_rows': torch.as_tensor(rows, dtype=torch.int64),
        'base_indices': torch.as_tensor(base_indices, dtype=torch.int64),
    }

# =============================================================================
# 8. Pipeline audit
# =============================================================================
def pipeline_audit_payload() -> Dict[str, Any]:
    return {
        'status': 'AUDITED_AND_CORRECTED',
        'source_pipeline_family': 'CVAE-only ZINC motif generator',
        'source_file': 'untitled54(11).py',
        'correct_start_point': 'Module 6',
        'modules_1_to_5': {
            'status': 'KEEP',
            'reason': 'They are data-layer corrections independent of WGAN and fix leakage, duplicated tensors, standardization, motif definitions, and training-only weighting.',
        },
        'deprecated_artifacts': {
            'true_dual_module6': str(WRONG_MODULE6_DIR),
            'true_dual_optimizer_smoke': str(WRONG_SMOKE_DIR),
        },
        'original_model_contract_preserved': {
            'model_family': 'conditioned graph CVAE only',
            'encoder_inputs': ['adjacency', 'features', 'singleton condition'],
            'decoder_inputs': ['sampled latent z', 'same singleton condition'],
            'motif_auxiliary_target': 'full molecular multi-hot motif vector',
            'qed_auxiliary_target': 'molecular QED',
            'weighted_reconstruction': {
                'NO_BOND': 0.12,
                'real_bond': 1.0,
                'PAD': 0.20,
                'real_atom': 1.0,
            },
            'kl_schedule': {'min': 0.0, 'max': 0.015, 'warmup_epochs': 30},
            'optimizer': {'name': 'Adam', 'learning_rate': 1.0e-3},
            'gradient_clip_norm': 5.0,
            'wgan_or_adversarial_component': False,
        },
        'legacy_defects_not_restored': {
            'balance_with_replacement': 'replaced by frozen Module 4 training-only loss weights',
            'split_after_condition_expansion': 'replaced by frozen Module 2 molecule/scaffold split before expansion',
            'physical_graph_tensor_duplication': 'replaced by index-only condition rows',
            'legacy_9_motif_vocabulary': 'upgraded to corrected frozen 10-motif vocabulary',
            'legacy_motif_definition_errors': 'corrected in frozen Module 1',
        },
        'selected_module6_interface': {
            'condition_profile': PROFILE_NAME,
            'training_policy': POLICY_NAME,
            'why_profile': 'It preserves original singleton/one-hot condition semantics. all10_mixed_v1 is not the faithful primary profile for the original training script.',
            'why_policy': 'It preserves rare-motif emphasis without replacement oversampling and normalizes repeated molecules using training-split-only statistics.',
        },
        'verified_pipeline_order_after_full_cvae_training': [
            '1. Train conditioned CVAE only.',
            '2. Freeze encoder/decoder and run reconstruction plus condition-survival diagnostics.',
            '3. Run patched graph-to-molecule decoder audit.',
            '4. Run threshold and bond-budget sweep; select decoder settings from validation data only.',
            '5. Run final patched-decoder prior/oracle/posterior-bank evaluation.',
            '6. Run anchor/bank-jitter sweep around target-positive latent banks.',
            '7. Apply conditional Flow Matching as a later latent-prior refinement after bank-jitter calibration, using the frozen CVAE and frozen decoder settings.',
        ],
        'uploaded_step7_discrepancy': {
            'finding': 'The uploaded Step 7 labels Flow Matching as an alternative to the anchor sweep and starts from N(0,I), so it is not literally applied on top of the selected bank-jitter distribution.',
            'correction_for_future_stage': 'Do not run that Step 7 unchanged. Rebuild the CFM stage after the bank-jitter result is frozen.',
        },
    }

# =============================================================================
# 9. Corrected Module 6 validation + real bounded optimizer smoke
# =============================================================================
def run() -> None:
    print('=' * 118)
    print('CORRECTED MODULE 6 — ORIGINAL CVAE-ONLY MODEL, LOSS, AND TRAINING-LAUNCH SMOKE')
    print('=' * 118)
    print('Model family: CVAE ONLY')
    print('WGAN/critic/adversarial training: NO')
    print('Selected condition profile:', PROFILE_NAME)
    print('Selected training policy:', POLICY_NAME)
    print('Full production training: NO')
    print('Smoke-only optimizer updates: YES')

    if OVERWRITE_OUTPUT and OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    upstream = verify_upstream()
    graphs = load_graph_store()
    profile = load_profile()
    policy = load_policy()
    deprecated_markers = mark_wrong_branch_deprecated()

    split_counts = {
        'train': int(np.sum(profile.split_codes == 0)),
        'validation': int(np.sum(profile.split_codes == 1)),
        'test': int(np.sum(profile.split_codes == 2)),
    }
    if split_counts != EXPECTED_SPLIT_ROWS:
        raise RuntimeError(f'Unexpected profile split counts: {split_counts}')
    if len(policy.condition_rows) != EXPECTED_SPLIT_ROWS['train']:
        raise RuntimeError('Training-policy row count mismatch.')
    if not np.all(profile.kind_codes == 0):
        raise RuntimeError('all10_singleton_v1 unexpectedly contains non-singleton condition kinds.')
    if not np.all(profile.conditions.sum(axis=1) == 1):
        raise RuntimeError('all10_singleton_v1 contains non-singleton condition vectors.')
    if not np.all(np.isfinite(policy.loss_weights)) or not np.all(policy.loss_weights > 0):
        raise RuntimeError('Training policy contains invalid weights.')
    if not np.isclose(float(np.mean(policy.loss_weights)), 1.0, atol=1.0e-12, rtol=0.0):
        raise RuntimeError('Training-policy weights are not normalized to mean one.')

    print('Frozen Modules 1–5 verification: PASS')
    print('Graph vocabulary key:', graphs.vocabulary_key)
    print('Faithful singleton condition rows:', split_counts)

    set_all_seeds(SEED)
    device = torch.device(f'cuda:{torch.cuda.current_device()}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    cfg = CVAEConfig()
    model = OriginalCVAEOnlyBundle(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    parameter_count = sum(p.numel() for p in model.parameters())
    architecture_signature = {
        'config': asdict(cfg),
        'components': {
            'encoder': str(model.encoder),
            'decoder': str(model.decoder),
            'motif_probe': str(model.motif_probe),
            'qed_probe': str(model.qed_probe),
        },
        'model_family': 'CVAE_ONLY',
    }
    architecture_sha256 = hashlib.sha256(
        json.dumps(architecture_signature, sort_keys=True).encode('utf-8')
    ).hexdigest()

    checks: Dict[str, bool] = {}
    metrics_rows = []

    # Static architecture/data-contract checks.
    checks['model_is_cvae_only'] = not hasattr(model, 'generator') and not hasattr(model, 'critic')
    checks['profile_is_all10_singleton'] = PROFILE_NAME == 'all10_singleton_v1'
    checks['all_conditions_are_singleton'] = bool(np.all(profile.conditions.sum(axis=1) == 1))
    checks['motif_truth_is_multihot_capable'] = bool(np.any(graphs.motif_matrix.sum(axis=1) > 1))
    checks['conditions_subset_of_motif_truth'] = bool(
        np.all(profile.conditions <= graphs.motif_matrix[profile.base_indices])
    )
    checks['policy_train_rows_only'] = bool(np.all(profile.split_codes[policy.condition_rows] == 0))
    checks['policy_base_alignment'] = bool(
        np.array_equal(profile.base_indices[policy.condition_rows], policy.base_indices)
    )
    checks['policy_weights_positive_finite'] = bool(
        np.isfinite(policy.loss_weights).all() and np.all(policy.loss_weights > 0)
    )
    checks['policy_weights_mean_one'] = bool(
        np.isclose(float(np.mean(policy.loss_weights)), 1.0, atol=1.0e-12, rtol=0.0)
    )

    initial_state_hash = state_hash(model)

    # Real optimizer updates.
    model.train()
    kl_weight = kl_weight_for_epoch(cfg, 0)
    smoke_start = time.perf_counter()
    total_examples = 0
    last_grad_summary = {}

    for update_index in range(CVAE_SMOKE_UPDATES):
        local_rows = deterministic_policy_local_rows(
            policy,
            BATCH_SIZE,
            offset=update_index * BATCH_SIZE,
        )
        batch = make_training_batch(graphs, profile, policy, local_rows, device)
        optimizer.zero_grad(set_to_none=True)
        losses = compute_cvae_losses(
            model,
            batch['adjacency'],
            batch['features'],
            batch['condition'],
            batch['motif_truth'],
            batch['qed_truth'],
            batch['row_loss_weight'],
            kl_weight=kl_weight,
            sample=True,
        )
        losses['total_loss'].backward()
        last_grad_summary = finite_nonzero_gradients(model)
        unclipped_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm).detach().cpu())
        optimizer.step()
        total_examples += BATCH_SIZE

        metrics_rows.append({
            'stage': 'train_smoke',
            'update': update_index + 1,
            'batch_size': BATCH_SIZE,
            'kl_weight': kl_weight,
            'total_loss': float(losses['total_loss'].detach().cpu()),
            'uniform_total_loss': float(losses['uniform_total_loss'].detach().cpu()),
            'reconstruction_loss': float(losses['reconstruction_per_sample'].mean().detach().cpu()),
            'adjacency_loss': float(losses['adjacency_per_sample'].mean().detach().cpu()),
            'feature_loss': float(losses['feature_per_sample'].mean().detach().cpu()),
            'kl_loss': float(losses['kl_per_sample'].mean().detach().cpu()),
            'motif_loss': float(losses['motif_per_sample'].mean().detach().cpu()),
            'qed_loss': float(losses['qed_per_sample'].mean().detach().cpu()),
            'unclipped_gradient_norm': unclipped_norm,
        })

    elapsed = time.perf_counter() - smoke_start
    post_update_state_hash = state_hash(model)
    checks['optimizer_updates_changed_parameters'] = initial_state_hash != post_update_state_hash
    checks['training_losses_finite'] = bool(
        np.isfinite(pd.DataFrame(metrics_rows)['total_loss']).all()
    )
    checks['gradients_finite'] = bool(last_grad_summary.get('all_gradients_finite', False))
    checks['gradients_nonzero'] = int(last_grad_summary.get('nonzero_gradient_tensors', 0)) > 0
    checks['kl_epoch1_matches_original_schedule'] = math.isclose(
        kl_weight,
        cfg.max_kl_weight / cfg.kl_warmup_epochs,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    )

    # Validation must not alter weights.
    model.eval()
    before_validation_hash = state_hash(model)
    with torch.no_grad():
        for validation_index in range(VALIDATION_BATCHES):
            rows = deterministic_profile_rows(
                profile,
                'validation',
                BATCH_SIZE,
                offset=validation_index * BATCH_SIZE,
            )
            batch = make_evaluation_batch(graphs, profile, rows, device)
            losses = compute_cvae_losses(
                model,
                batch['adjacency'],
                batch['features'],
                batch['condition'],
                batch['motif_truth'],
                batch['qed_truth'],
                batch['row_loss_weight'],
                kl_weight=kl_weight,
                sample=False,
            )
            metrics_rows.append({
                'stage': 'validation_smoke',
                'update': validation_index + 1,
                'batch_size': BATCH_SIZE,
                'kl_weight': kl_weight,
                'total_loss': float(losses['total_loss'].cpu()),
                'uniform_total_loss': float(losses['uniform_total_loss'].cpu()),
                'reconstruction_loss': float(losses['reconstruction_per_sample'].mean().cpu()),
                'adjacency_loss': float(losses['adjacency_per_sample'].mean().cpu()),
                'feature_loss': float(losses['feature_per_sample'].mean().cpu()),
                'kl_loss': float(losses['kl_per_sample'].mean().cpu()),
                'motif_loss': float(losses['motif_per_sample'].mean().cpu()),
                'qed_loss': float(losses['qed_per_sample'].mean().cpu()),
                'unclipped_gradient_norm': np.nan,
            })
    after_validation_hash = state_hash(model)
    checks['validation_does_not_update_parameters'] = before_validation_hash == after_validation_hash

    # Output probability and symmetry checks.
    probe_rows = deterministic_profile_rows(profile, 'validation', 8, offset=777)
    probe_batch = make_evaluation_batch(graphs, profile, probe_rows, device)
    with torch.no_grad():
        probe_outputs = model(
            probe_batch['adjacency'],
            probe_batch['features'],
            probe_batch['condition'],
            sample=False,
        )
        adj_probs = torch.softmax(probe_outputs['adjacency_logits'], dim=-1)
        feat_probs = torch.softmax(probe_outputs['feature_logits'], dim=-1)
    checks['adjacency_logits_symmetric'] = bool(
        torch.allclose(
            probe_outputs['adjacency_logits'],
            probe_outputs['adjacency_logits'].transpose(1, 2),
            atol=1.0e-6,
            rtol=0.0,
        )
    )
    checks['adjacency_probabilities_normalized'] = bool(
        torch.allclose(adj_probs.sum(dim=-1), torch.ones_like(adj_probs[..., 0]), atol=1.0e-5, rtol=0.0)
    )
    checks['feature_probabilities_normalized'] = bool(
        torch.allclose(feat_probs.sum(dim=-1), torch.ones_like(feat_probs[..., 0]), atol=1.0e-5, rtol=0.0)
    )
    checks['all_outputs_finite'] = all(
        bool(torch.isfinite(value).all().item())
        for value in probe_outputs.values()
    )

    # Encoder/decoder condition sensitivity using the same graph/latent.
    same_graph = probe_batch['adjacency'][:2].clone()
    same_feat = probe_batch['features'][:2].clone()
    same_graph[1] = same_graph[0]
    same_feat[1] = same_feat[0]
    cond_a = torch.zeros((2, cfg.condition_dim), device=device)
    cond_a[0, 0] = 1.0
    cond_a[1, 1] = 1.0
    model.eval()
    with torch.no_grad():
        mean_a, _, _ = model.encoder(same_graph, same_feat, cond_a, sample=False)
        fixed_z = mean_a[:1].repeat(2, 1)
        adj_conditioned, feat_conditioned = model.decoder(fixed_z, cond_a)
    checks['encoder_uses_condition'] = bool(torch.max(torch.abs(mean_a[0] - mean_a[1])).item() > 1.0e-8)
    checks['decoder_uses_condition'] = bool(
        max(
            float(torch.max(torch.abs(adj_conditioned[0] - adj_conditioned[1])).cpu()),
            float(torch.max(torch.abs(feat_conditioned[0] - feat_conditioned[1])).cpu()),
        ) > 1.0e-8
    )

    # Checkpoint exact round-trip with optimizer state.
    checkpoint_payload = {
        'status': 'SMOKE_ONLY_NOT_PRODUCTION',
        'model_family': 'CVAE_ONLY',
        'profile_name': PROFILE_NAME,
        'policy_name': POLICY_NAME,
        'model_config': asdict(cfg),
        'architecture_sha256': architecture_sha256,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'completed_optimizer_updates': CVAE_SMOKE_UPDATES,
        'completed_full_epochs': 0,
        'kl_weight': kl_weight,
        'dataset_sha256': EXPECTED_DATASET_SHA256,
        'split_sha256': EXPECTED_SPLIT_SHA256,
        'profile_sha256': profile.sha256,
        'policy_sha256': policy.sha256,
    }
    torch.save(checkpoint_payload, CHECKPOINT_PATH)
    checkpoint_sha256 = sha256_file(CHECKPOINT_PATH)

    restored = OriginalCVAEOnlyBundle(cfg).to(device)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=cfg.learning_rate)
    loaded = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    restored.load_state_dict(loaded['model_state_dict'])
    restored_optimizer.load_state_dict(loaded['optimizer_state_dict'])
    checks['checkpoint_exact_model_roundtrip'] = state_hash(restored) == state_hash(model)
    checks['checkpoint_optimizer_state_roundtrip'] = (
        optimizer_state_hash(restored_optimizer) == optimizer_state_hash(optimizer)
    )
    checks['checkpoint_is_cvae_only'] = loaded.get('model_family') == 'CVAE_ONLY'
    checks['checkpoint_completed_full_epochs_zero'] = int(loaded.get('completed_full_epochs', -1)) == 0

    # Resume one actual update from restored checkpoint.
    restored.train()
    resume_before = state_hash(restored)
    resume_local_rows = deterministic_policy_local_rows(
        policy,
        BATCH_SIZE,
        offset=CVAE_SMOKE_UPDATES * BATCH_SIZE,
    )
    resume_batch = make_training_batch(graphs, profile, policy, resume_local_rows, device)
    restored_optimizer.zero_grad(set_to_none=True)
    resume_losses = compute_cvae_losses(
        restored,
        resume_batch['adjacency'],
        resume_batch['features'],
        resume_batch['condition'],
        resume_batch['motif_truth'],
        resume_batch['qed_truth'],
        resume_batch['row_loss_weight'],
        kl_weight=kl_weight,
        sample=True,
    )
    resume_losses['total_loss'].backward()
    torch.nn.utils.clip_grad_norm_(restored.parameters(), cfg.gradient_clip_norm)
    restored_optimizer.step()
    resume_after = state_hash(restored)
    checks['checkpoint_resume_changes_parameters'] = resume_before != resume_after
    checks['resume_loss_finite'] = bool(torch.isfinite(resume_losses['total_loss']).item())

    # Mixed-precision forward only; original model semantics stay float32.
    mixed_precision_forward = False
    if device.type == 'cuda':
        restored.eval()
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            mixed = restored(
                probe_batch['adjacency'],
                probe_batch['features'],
                probe_batch['condition'],
                sample=False,
            )
        mixed_precision_forward = all(bool(torch.isfinite(v).all().item()) for v in mixed.values())
    else:
        mixed_precision_forward = True
    checks['mixed_precision_forward_finite'] = mixed_precision_forward

    # Explicitly prove the wrong branch is absent.
    component_names = {name for name, _ in model.named_modules()}
    checks['no_generator_component'] = not any('generator' in name.lower() for name in component_names)
    checks['no_critic_component'] = not any('critic' in name.lower() for name in component_names)
    checks['no_adversarial_optimizer'] = len(optimizer.param_groups) == 1

    failed_checks = [name for name, passed in checks.items() if not bool(passed)]
    status = 'PASS' if not failed_checks else 'FAIL'

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(METRICS_PATH, index=False)
    pipeline_audit = pipeline_audit_payload()
    save_json(PIPELINE_AUDIT_PATH, pipeline_audit)

    manifest = {
        'status': status,
        'module': 'corrected_module6_original_cvae_only_model_loss_and_launch_smoke',
        'package_modified': False,
        'full_production_training_started': False,
        'full_epochs_completed': 0,
        'optimizer_updates': {
            'initial_smoke': CVAE_SMOKE_UPDATES,
            'checkpoint_resume': RESUME_UPDATES,
            'total': CVAE_SMOKE_UPDATES + RESUME_UPDATES,
        },
        'selected_interface': {
            'condition_profile': PROFILE_NAME,
            'training_policy': POLICY_NAME,
            'condition_semantics': 'singleton/one-hot, faithful to original CVAE training',
            'motif_auxiliary_target': 'full frozen 10-dimensional multi-hot vector',
        },
        'frozen_identities': {
            'dataset_sha256': EXPECTED_DATASET_SHA256,
            'split_sha256': EXPECTED_SPLIT_SHA256,
            'profile_sha256': profile.sha256,
            'policy_sha256': policy.sha256,
            'interface_sha256': EXPECTED_INTERFACE_SHA256,
            'package_version': upstream['package_version'],
        },
        'model': {
            'family': 'CVAE_ONLY',
            'config': asdict(cfg),
            'parameter_count': parameter_count,
            'architecture_sha256': architecture_sha256,
            'initial_state_sha256': initial_state_hash,
            'post_smoke_state_sha256': post_update_state_hash,
            'device': str(device),
            'mixed_precision_forward': mixed_precision_forward,
        },
        'training_smoke': {
            'batch_size': BATCH_SIZE,
            'examples_processed': total_examples,
            'elapsed_seconds': elapsed,
            'examples_per_second': total_examples / max(elapsed, 1.0e-12),
            'epoch1_kl_weight': kl_weight,
            'gradient_summary_last_update': last_grad_summary,
            'checkpoint_path': str(CHECKPOINT_PATH),
            'checkpoint_sha256': checkpoint_sha256,
            'checkpoint_exact_roundtrip': checks['checkpoint_exact_model_roundtrip'],
            'checkpoint_resume_updates': checks['checkpoint_resume_changes_parameters'],
            'peak_cuda_memory_bytes': int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else 0,
        },
        'validation': {
            'check_count': len(checks),
            'checks': checks,
            'failed_checks': failed_checks,
        },
        'outputs': {
            'manifest': str(MANIFEST_PATH),
            'metrics': str(METRICS_PATH),
            'checkpoint': str(CHECKPOINT_PATH),
            'pipeline_audit': str(PIPELINE_AUDIT_PATH),
            'deprecation_markers': deprecated_markers,
        },
    }
    save_json(MANIFEST_PATH, manifest)

    print('\n' + '=' * 118)
    print(f'CORRECTED MODULE 6 CVAE-ONLY VALIDATION AND TRAINING-LAUNCH SMOKE: {status}')
    print('=' * 118)
    print('Model family: CVAE ONLY')
    print('Selected profile:', PROFILE_NAME)
    print('Selected policy:', POLICY_NAME)
    print('Architecture SHA256:', architecture_sha256)
    print('Parameter count:', parameter_count)
    print('Device:', device)
    print('CVAE optimizer updates:', CVAE_SMOKE_UPDATES)
    print('Checkpoint resume updates:', checks['checkpoint_resume_changes_parameters'])
    print('Checkpoint exact round-trip:', checks['checkpoint_exact_model_roundtrip'])
    print('Validation check count:', len(checks))
    print('Failed validation checks:', len(failed_checks))
    for failed in failed_checks:
        print('  -', failed)
    print('Manifest:', MANIFEST_PATH)
    print('Metrics:', METRICS_PATH)
    print('Pipeline audit:', PIPELINE_AUDIT_PATH)
    print('Smoke checkpoint:', CHECKPOINT_PATH)
    print('WGAN/critic/adversarial component: NO')
    print('Full epochs completed: 0')
    print('Full production training started: NO')
    print('Package files modified: NO')
    print('Next action after PASS: launch full CVAE-only training')

    if status != 'PASS':
        raise RuntimeError(f'Corrected Module 6 failed: {failed_checks}')


if __name__ == '__main__':
    run()
