#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MODULE 21 — DIRECT CONDITIONAL RESIDUAL-MLP BASELINE (V2 COUNT FIX)
====================================================

Purpose
-------
Provide the compact direct-regression baseline required to test whether
conditional residual flow matching is actually necessary.

The baseline learns the same optimizer-induced residual targets used by Module 15:

    input  : frozen base latent z_base + one-hot requested motif
    target : frozen optimized residual z_optimized - z_base

It deliberately reuses the frozen Module-14 teacher pairs and the frozen CVAE,
decoder, train/validation/test partitions, and existing Module-15 residual-CFM
outputs. It does not retrain or modify any prior component.

Scientific design
-----------------
1. TRAIN: fit a direct conditional MLP on Module-14 TRAIN teacher pairs.
2. VALIDATION: select only a scalar residual blend alpha by teacher-endpoint RMSE.
3. LOCK: hash the MLP checkpoint, selected alpha, training pairs, and validation pairs.
4. TEST: only after the lock, open Module-14 TEST pairs and evaluate once.
5. DECODE: decode only the direct-MLP endpoints; reuse the already locked Module-15
   baseline, optimized-teacher, and residual-CFM decoded attempts.
6. COMPARE: report latent recovery, target success, unique Tier-3 yield, validity,
   target-level paired statistics, teacher-gain recovery, and same-device latent
   inference cost.

A target-mean residual baseline is also computed in latent space at essentially
zero cost. It is not decoded unless --decode-mean-residual is supplied.

Explicit exclusions
-------------------
- No CVAE retraining.
- No decoder calibration or tuning.
- No ranker retraining.
- No teacher optimization rerun.
- No residual-CFM retraining.
- No TEST-dependent checkpoint or alpha selection.
- No external adaptation experiment.
- No FCD or full medicinal-chemistry recomputation.

Recommended Colab command
--------------------------
Fresh complete run:
    %run /content/MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_COLAB_V2.py --stage all

Resume a V1 run that reached the locked-test row-count assertion:
    %run /content/MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_COLAB_V2.py --stage test

The default output directory intentionally remains the V1 directory so the corrected
script reuses the already trained/locked checkpoint and any completed 50,000-row decode.

Faster reduced decode (still paired across all ten targets)
------------------------------------------------------------
    %run /content/MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_COLAB_V2.py \
        --stage all --test-per-target 1000

The default uses all 5,000 locked test pairs per target (50,000 total).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")


# ==================================================================================================
# 0. COLAB-SAFE DEPENDENCIES
# ==================================================================================================


def install_if_missing(package: str, import_name: Optional[str] = None) -> None:
    name = import_name or package
    if importlib.util.find_spec(name) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])


install_if_missing("numpy", "numpy")
install_if_missing("pandas", "pandas")
install_if_missing("scipy", "scipy")
install_if_missing("torch", "torch")
install_if_missing("rdkit", "rdkit")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import wilcoxon

RDLogger.DisableLog("rdApp.*")

try:
    from google.colab import drive  # type: ignore
except Exception:
    drive = None


# ==================================================================================================
# 1. FROZEN SCIENTIFIC INTERFACE
# ==================================================================================================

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
LATENT_DIM = 128
ATOM_TYPES: Tuple[str, ...] = (
    "PAD", "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "UNK"
)
MIN_QED = 0.25


def default_root() -> Path:
    env = os.environ.get("MULTIMOTIF_ROOT", "").strip()
    if env:
        return Path(env).expanduser()
    return Path(
        "/content/drive/MyDrive/gen_CADD_data/"
        "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
    )


@dataclass(frozen=True)
class Config:
    seed: int = 42
    root: str = str(default_root())
    output_name: str = "MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1"

    hidden_dim: int = 512
    residual_blocks: int = 4
    dropout: float = 0.05
    batch_size: int = 1024
    max_steps: int = 30000
    validation_interval: int = 250
    early_stopping_patience: int = 20
    learning_rate: float = 2.0e-4
    weight_decay: float = 1.0e-5
    gradient_clip_norm: float = 5.0
    minimum_scale: float = 1.0e-4
    blend_alpha_candidates: Tuple[float, ...] = (0.50, 0.75, 1.00)
    inference_batch_size: int = 4096
    decode_batch_size: int = 256

    # 0 means all available rows per target. Module 14 normally has 5,000.
    test_per_target: int = 5000
    test_subset_seed: int = 421337
    decode_mean_residual: bool = False

    profile_sizes: Tuple[int, ...] = (100, 1000, 10000, 50000)
    profile_repeats: int = 3
    profile_warmups: int = 1

    require_cuda: bool = True
    force_retrain: bool = False
    force_redecode: bool = False


# ==================================================================================================
# 2. GENERAL UTILITIES
# ==================================================================================================


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def mount_drive() -> None:
    if drive is not None and Path("/content").exists():
        drive.mount("/content/drive", force_remount=False)


def set_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def parameter_count(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters()))


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().numpy())
    return value


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def pair_row_count(pairs: Mapping[str, np.ndarray]) -> int:
    """Return the number of row-aligned teacher pairs, never the number of NPZ keys.

    A loaded NPZ is represented as a dictionary. ``len(pairs)`` therefore counts
    arrays/keys (13 in the production Module-14 files), not molecular pair rows
    (50,000 in the locked test set). All row-count checks must use this helper.
    """
    if "z_base" not in pairs:
        raise KeyError("Teacher-pair payload is missing required key 'z_base'")
    z_base = np.asarray(pairs["z_base"])
    if z_base.ndim != 2:
        raise ValueError(f"Teacher-pair z_base must be rank-2, observed shape={z_base.shape}")
    return int(z_base.shape[0])


def torch_load(path: Path, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} not found: {path}")
    return path


def first_existing(candidates: Sequence[Path], label: str, required: bool = True) -> Optional[Path]:
    for path in candidates:
        if path.exists():
            return path
    if required:
        raise FileNotFoundError(
            f"Could not locate {label}. Tried:\n" + "\n".join(f"  - {path}" for path in candidates)
        )
    return None


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_int_tuple(values: Sequence[str]) -> Tuple[int, ...]:
    parsed = tuple(int(value) for value in values)
    if any(value <= 0 for value in parsed):
        raise ValueError("Profile sizes must be positive")
    return parsed


def exact_sign_flip_pvalue(deltas: np.ndarray) -> float:
    values = np.asarray(deltas, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 1.0
    observed = abs(float(values.mean()))
    extreme = 0
    total = 1 << len(values)
    for mask in range(total):
        signs = np.asarray([1.0 if (mask >> index) & 1 else -1.0 for index in range(len(values))])
        if abs(float((values * signs).mean())) >= observed - 1.0e-15:
            extreme += 1
    return float(extreme / total)


def environment_summary() -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "created_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "rdkit": rdBase.rdkitVersion,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        result["gpu"] = torch.cuda.get_device_name(0)
        result["cuda_runtime"] = torch.version.cuda
    return result


# ==================================================================================================
# 3. PATH DISCOVERY
# ==================================================================================================


@dataclass(frozen=True)
class Paths:
    root: Path
    package_root: Path
    package_src: Path
    graph_npz: Path
    module14_dir: Path
    module15_dir: Path
    module20_dir: Optional[Path]
    train_pairs: Path
    validation_pairs: Path
    test_pairs: Path
    module14_manifest: Path
    module14_summary: Path
    module15_checkpoint: Path
    module15_selected_inference: Path
    module15_summary: Path
    module15_test_attempts: Path
    module15_test_summary: Path
    module15_final_latents: Path
    decoder_config: Path
    output_dir: Path
    checkpoint: Path
    history: Path
    validation_sweep: Path
    selected_inference: Path
    pretest_lock: Path
    heldout_latents: Path
    mlp_attempts: Path
    mean_attempts: Path
    combined_attempts: Path
    target_summary: Path
    overall_summary: Path
    pairwise_statistics: Path
    profiling_raw: Path
    profiling_summary: Path
    final_summary: Path
    manifest: Path
    readme: Path
    failure: Path


def resolve_paths(cfg: Config) -> Paths:
    root = Path(cfg.root).expanduser()
    package_root = first_existing(
        [root / "MULTIMOTIF_GENERATOR_PACKAGE", root / "multimotif_generator"],
        "frozen generator package",
    )
    assert package_root is not None
    package_src = package_root / "src"
    module14_dir = first_existing(
        [
            root / "MULTIMOTIF_MODULE14_OPTIMIZED_BANK_JITTER_TEACHER_V1" / f"seed_{cfg.seed}",
            root / "MULTIMOTIF_MODULE14_OPTIMIZED_BANK_JITTER_TEACHER" / f"seed_{cfg.seed}",
        ],
        "Module-14 teacher directory",
    )
    assert module14_dir is not None
    module15_dir = root / "MULTIMOTIF_MODULE15_INTERNAL_RESIDUAL_CFM_V1" / f"seed_{cfg.seed}"
    module20_dir = first_existing(
        [root / "MULTIMOTIF_MODULE20_NMI_ADDITIONS_V1" / f"seed_{cfg.seed}"],
        "Module-20 NMI additions directory",
        required=False,
    )
    module14_summary = first_existing(
        [
            module14_dir / "MODULE14_OPTIMIZED_BANK_JITTER_FINAL_SUMMARY.json",
            module14_dir / "MODULE14_FINAL_SUMMARY.json",
        ],
        "Module-14 summary",
    )
    assert module14_summary is not None
    output_dir = root / cfg.output_name / f"seed_{cfg.seed}"
    return Paths(
        root=root,
        package_root=package_root,
        package_src=package_src,
        graph_npz=root / "MULTIMOTIF_PACKAGE_PREPROCESSING_V1" / "PREPROCESSING_graph_arrays.npz",
        module14_dir=module14_dir,
        module15_dir=module15_dir,
        module20_dir=module20_dir,
        train_pairs=module14_dir / "MODULE14_TRAIN_RESIDUAL_TEACHER_PAIRS.npz",
        validation_pairs=module14_dir / "MODULE14_VALIDATION_RESIDUAL_TEACHER_PAIRS.npz",
        test_pairs=module14_dir / "MODULE14_TEST_RESIDUAL_TEACHER_PAIRS.npz",
        module14_manifest=module14_dir / "MODULE14_MANIFEST.json",
        module14_summary=module14_summary,
        module15_checkpoint=module15_dir / "MODULE15_RESIDUAL_CFM_BEST.pt",
        module15_selected_inference=module15_dir / "MODULE15_SELECTED_INFERENCE_PRETEST.json",
        module15_summary=module15_dir / "MODULE15_FINAL_SUMMARY.json",
        module15_test_attempts=module15_dir / "MODULE15_TEST_MATCHED_ATTEMPTS.csv.gz",
        module15_test_summary=module15_dir / "MODULE15_TEST_METHOD_TARGET_SUMMARY.csv",
        module15_final_latents=module15_dir / "MODULE15_FINAL_HELDOUT_LATENTS.npz",
        decoder_config=package_root / "artifacts" / "decoder_calibration_v1" / "SELECTED_DECODER_CONFIG.json",
        output_dir=output_dir,
        checkpoint=output_dir / "MODULE21_DIRECT_RESIDUAL_MLP_BEST.pt",
        history=output_dir / "MODULE21_TRAINING_HISTORY.csv",
        validation_sweep=output_dir / "MODULE21_VALIDATION_ALPHA_SWEEP.csv",
        selected_inference=output_dir / "MODULE21_SELECTED_INFERENCE_PRETEST.json",
        pretest_lock=output_dir / "MODULE21_PRETEST_LOCK.json",
        heldout_latents=output_dir / "MODULE21_FINAL_HELDOUT_LATENTS.npz",
        mlp_attempts=output_dir / "MODULE21_TEST_DIRECT_RESIDUAL_MLP_ATTEMPTS.csv.gz",
        mean_attempts=output_dir / "MODULE21_TEST_TARGET_MEAN_RESIDUAL_ATTEMPTS.csv.gz",
        combined_attempts=output_dir / "MODULE21_TEST_ALL_METHODS_MATCHED_ATTEMPTS.csv.gz",
        target_summary=output_dir / "MODULE21_TEST_METHOD_TARGET_SUMMARY.csv",
        overall_summary=output_dir / "MODULE21_TEST_OVERALL_SUMMARY.csv",
        pairwise_statistics=output_dir / "MODULE21_TEST_PAIRWISE_TARGET_STATISTICS.json",
        profiling_raw=output_dir / "MODULE21_LATENT_INFERENCE_PROFILING_RAW.csv",
        profiling_summary=output_dir / "MODULE21_LATENT_INFERENCE_PROFILING_SUMMARY.csv",
        final_summary=output_dir / "MODULE21_FINAL_SUMMARY.json",
        manifest=output_dir / "MODULE21_MANIFEST.json",
        readme=output_dir / "MODULE21_README.md",
        failure=output_dir / "MODULE21_FAILURE.json",
    )


# ==================================================================================================
# 4. FROZEN PACKAGE AND INPUT VALIDATION
# ==================================================================================================


def load_package_modules(paths: Paths) -> Dict[str, Any]:
    source = str(paths.package_src)
    if source not in sys.path:
        sys.path.insert(0, source)
    for name in list(sys.modules):
        if name == "multimotif_generator" or name.startswith("multimotif_generator."):
            del sys.modules[name]
    modules = {
        "interface": importlib.import_module("multimotif_generator.pytorch_interface"),
        "model": importlib.import_module("multimotif_generator.cvae_model"),
        "decoder": importlib.import_module("multimotif_generator.patched_decoder"),
        "calibration": importlib.import_module("multimotif_generator.decoder_calibration"),
        "preprocessing": importlib.import_module("multimotif_generator.preprocessing"),
    }
    observed = tuple(getattr(modules["preprocessing"], "MOTIF_NAMES", ()))
    if observed and observed != MOTIF_NAMES:
        raise AssertionError(f"Frozen package motif order mismatch: {observed}")
    return modules


def normalize_decoder_config(payload: Mapping[str, Any]) -> Dict[str, Any]:
    required = ("threshold", "decode_mode", "budget_mode", "budget_multiplier")
    candidates = [
        payload.get("selected_setting"),
        payload.get("selected_decoder"),
        payload.get("decoder"),
        payload.get("config"),
        payload,
    ]
    for candidate in candidates:
        if isinstance(candidate, Mapping) and all(key in candidate for key in required):
            result = {
                "threshold": float(candidate["threshold"]),
                "decode_mode": str(candidate["decode_mode"]),
                "budget_mode": str(candidate["budget_mode"]),
                "budget_multiplier": float(candidate["budget_multiplier"]),
            }
            if not 0.0 <= result["threshold"] <= 1.0:
                raise ValueError("Frozen decoder threshold is outside [0, 1]")
            if result["budget_multiplier"] <= 0.0:
                raise ValueError("Frozen decoder budget multiplier must be positive")
            return result
    raise KeyError(f"Could not resolve frozen decoder configuration. Top-level keys={sorted(payload)}")


def validate_teacher_pairs(payload: Mapping[str, np.ndarray], split: str) -> None:
    required = {
        "z_base", "z_optimized", "target_idx", "anchor_graph_index",
        "anchor_molecule_id", "anchor_smiles", "motif_names", "split",
    }
    missing = required - set(payload)
    if missing:
        raise KeyError(f"{split} teacher pairs missing keys: {sorted(missing)}")
    z_base = np.asarray(payload["z_base"])
    z_opt = np.asarray(payload["z_optimized"])
    target = np.asarray(payload["target_idx"])
    if z_base.ndim != 2 or z_base.shape[1] != LATENT_DIM:
        raise ValueError(f"Unexpected {split} z_base shape: {z_base.shape}")
    if z_opt.shape != z_base.shape:
        raise ValueError(f"Unexpected {split} z_optimized shape: {z_opt.shape}")
    if not np.isfinite(z_base).all() or not np.isfinite(z_opt).all():
        raise ValueError(f"{split} teacher pairs contain non-finite latents")
    if len(target) != len(z_base) or np.min(target) < 0 or np.max(target) >= len(MOTIF_NAMES):
        raise ValueError(f"Invalid {split} target indices")
    for key in ("anchor_graph_index", "anchor_molecule_id", "anchor_smiles"):
        if len(np.asarray(payload[key])) != len(z_base):
            raise ValueError(f"{split} key {key} is not row-aligned")
    observed_motifs = tuple(np.asarray(payload["motif_names"], dtype=str).tolist())
    if observed_motifs != MOTIF_NAMES:
        raise AssertionError(f"{split} motif order mismatch: {observed_motifs}")
    observed_split = str(np.asarray(payload["split"]).item())
    if observed_split != split:
        raise AssertionError(f"Teacher-pair split marker mismatch: expected={split}, observed={observed_split}")


def validate_inputs(paths: Paths, stage: str) -> Dict[str, Any]:
    required = [
        (paths.train_pairs, "Module-14 TRAIN teacher pairs"),
        (paths.validation_pairs, "Module-14 VALIDATION teacher pairs"),
        (paths.module14_manifest, "Module-14 manifest"),
        (paths.module14_summary, "Module-14 summary"),
        (paths.module15_checkpoint, "Module-15 residual-CFM checkpoint"),
        (paths.module15_selected_inference, "Module-15 selected inference"),
        (paths.module15_summary, "Module-15 summary"),
        (paths.decoder_config, "frozen decoder configuration"),
        (paths.graph_npz, "frozen graph arrays"),
    ]
    if stage in {"all", "test", "report"}:
        required.extend([
            (paths.test_pairs, "Module-14 TEST teacher pairs"),
            (paths.module15_test_attempts, "Module-15 locked TEST attempts"),
            (paths.module15_final_latents, "Module-15 final held-out latents"),
        ])
    for path, label in required:
        require_file(path, label)

    module14_manifest = read_json(paths.module14_manifest)
    expected = "OPTIMIZED_BANK_JITTER_TEACHER_CONFIRMED__PROCEED_TO_RESIDUAL_CFM"
    if module14_manifest.get("recommendation") != expected:
        raise RuntimeError(
            "Module 14 did not authorize residual distillation: "
            f"{module14_manifest.get('recommendation')!r}"
        )
    module15_summary = read_json(paths.module15_summary)
    if module15_summary.get("status") != "PASS":
        raise RuntimeError(f"Module 15 summary is not PASS: {module15_summary.get('status')}")
    return {
        "module14_manifest": module14_manifest,
        "module14_summary": read_json(paths.module14_summary),
        "module15_summary": module15_summary,
        "decoder": normalize_decoder_config(read_json(paths.decoder_config)),
    }


# ==================================================================================================
# 5. DIRECT RESIDUAL REGRESSION MODELS
# ==================================================================================================


class MLPResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.fc2(self.dropout(F.silu(self.fc1(self.norm(x)))))
        return x + update


class DirectConditionalResidualMLP(nn.Module):
    """Directly predicts the standardized optimized residual from base latent + target."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.config = {
            "latent_dim": LATENT_DIM,
            "n_targets": len(MOTIF_NAMES),
            "hidden_dim": cfg.hidden_dim,
            "residual_blocks": cfg.residual_blocks,
            "dropout": cfg.dropout,
        }
        self.input = nn.Sequential(
            nn.Linear(LATENT_DIM + len(MOTIF_NAMES), cfg.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [MLPResidualBlock(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.residual_blocks)]
        )
        self.output = nn.Linear(cfg.hidden_dim, LATENT_DIM)

    def forward(self, z_base_standardized: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
        target_one_hot = F.one_hot(target_idx.long(), num_classes=len(MOTIF_NAMES)).to(
            dtype=z_base_standardized.dtype
        )
        hidden = self.input(torch.cat([z_base_standardized, target_one_hot], dim=1))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 4 or dim % 2 != 0:
            raise ValueError("time embedding dimension must be an even integer >= 4")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(
            torch.linspace(0.0, -math.log(10000.0), half, device=t.device, dtype=t.dtype)
        )
        angles = t[:, None] * frequencies[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResidualConditionalFlow(nn.Module):
    """Exact Module-15 architecture, loaded only for same-device timing."""

    def __init__(self, model_cfg: Mapping[str, Any]) -> None:
        super().__init__()
        hidden_dim = int(model_cfg["hidden_dim"])
        depth = int(model_cfg["depth"])
        dropout = float(model_cfg["dropout"])
        time_embedding_dim = int(model_cfg["time_embedding_dim"])
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        input_dim = LATENT_DIM + LATENT_DIM + len(MOTIF_NAMES) + time_embedding_dim
        layers: List[nn.Module] = []
        current = input_dim
        for _ in range(depth):
            layers.extend([
                nn.Linear(current, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
            ])
            current = hidden_dim
        layers.append(nn.Linear(current, LATENT_DIM))
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        z_base_standardized: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> torch.Tensor:
        target_one_hot = F.one_hot(target_idx.long(), num_classes=len(MOTIF_NAMES)).to(dtype=x_t.dtype)
        features = torch.cat(
            [x_t, z_base_standardized, target_one_hot, self.time_embedding(t)], dim=1
        )
        return self.network(features)


# ==================================================================================================
# 6. NORMALIZATION, TRAINING, AND VALIDATION-ONLY SELECTION
# ==================================================================================================


def compute_target_normalization(
    train_pairs: Mapping[str, np.ndarray], minimum_scale: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_base = np.asarray(train_pairs["z_base"], dtype=np.float32)
    z_opt = np.asarray(train_pairs["z_optimized"], dtype=np.float32)
    target = np.asarray(train_pairs["target_idx"], dtype=np.int64)
    means = np.zeros((len(MOTIF_NAMES), LATENT_DIM), dtype=np.float32)
    scales = np.zeros_like(means)
    mean_residual_std = np.zeros_like(means)
    for target_index, target_name in enumerate(MOTIF_NAMES):
        mask = target == target_index
        rows = z_base[mask]
        if len(rows) < 2:
            raise ValueError(f"Too few TRAIN rows for {target_name}")
        means[target_index] = rows.mean(axis=0)
        scales[target_index] = np.maximum(rows.std(axis=0, ddof=0), minimum_scale)
        mean_residual_std[target_index] = (
            (z_opt[mask] - z_base[mask]) / scales[target_index]
        ).mean(axis=0)
    return means, scales, mean_residual_std


def standardized_arrays(
    pairs: Mapping[str, np.ndarray], means: np.ndarray, scales: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray(pairs["target_idx"], dtype=np.int64)
    z_base = np.asarray(pairs["z_base"], dtype=np.float32)
    z_opt = np.asarray(pairs["z_optimized"], dtype=np.float32)
    base_std = (z_base - means[target]) / scales[target]
    residual_std = (z_opt - z_base) / scales[target]
    return base_std.astype(np.float32), residual_std.astype(np.float32), target


def validation_mse(
    model: DirectConditionalResidualMLP,
    base_std: torch.Tensor,
    residual_std: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
) -> float:
    model.eval()
    total_loss = 0.0
    total_n = 0
    with torch.inference_mode():
        for start in range(0, len(target), batch_size):
            end = min(len(target), start + batch_size)
            prediction = model(base_std[start:end], target[start:end])
            batch_loss = F.mse_loss(prediction, residual_std[start:end], reduction="sum")
            total_loss += float(batch_loss.item())
            total_n += int((end - start) * LATENT_DIM)
    return total_loss / max(1, total_n)


def save_mlp_checkpoint(
    path: Path,
    model: DirectConditionalResidualMLP,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_validation_mse: float,
    means: np.ndarray,
    scales: np.ndarray,
    mean_residual_std: np.ndarray,
    cfg: Config,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": int(step),
            "best_validation_mse": float(best_validation_mse),
            "model_config": model.config,
            "training_config": asdict(cfg),
            "latent_dim": LATENT_DIM,
            "n_targets": len(MOTIF_NAMES),
            "motif_names": list(MOTIF_NAMES),
            "target_z_base_means": means,
            "target_z_base_scales": scales,
            "target_mean_residual_standardized": mean_residual_std,
        },
        temporary,
    )
    temporary.replace(path)


def train_or_load_mlp(
    paths: Paths,
    cfg: Config,
    train_pairs: Mapping[str, np.ndarray],
    validation_pairs: Mapping[str, np.ndarray],
    means: np.ndarray,
    scales: np.ndarray,
    mean_residual_std: np.ndarray,
    device: torch.device,
) -> Tuple[DirectConditionalResidualMLP, pd.DataFrame, Dict[str, Any]]:
    model = DirectConditionalResidualMLP(cfg).to(device)
    if paths.checkpoint.is_file() and not cfg.force_retrain:
        checkpoint = torch_load(paths.checkpoint, map_location=device)
        if tuple(checkpoint.get("motif_names", [])) != MOTIF_NAMES:
            raise AssertionError("Cached MLP checkpoint motif order mismatch")
        expected_model_config = model.config
        observed_model_config = checkpoint.get("model_config", {})
        if observed_model_config != expected_model_config:
            raise RuntimeError(
                "Cached MLP checkpoint architecture differs from the current command. "
                f"Cached={observed_model_config}, requested={expected_model_config}. "
                "Use the original settings or --force-retrain."
            )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        history = pd.read_csv(paths.history) if paths.history.is_file() else pd.DataFrame()
        return model, history, {
            "loaded_from_cache": True,
            "best_step": int(checkpoint["step"]),
            "best_validation_residual_mse": float(checkpoint["best_validation_mse"]),
            "parameter_count": parameter_count(model),
        }

    train_base_np, train_residual_np, train_target_np = standardized_arrays(train_pairs, means, scales)
    val_base_np, val_residual_np, val_target_np = standardized_arrays(validation_pairs, means, scales)

    train_base = torch.as_tensor(train_base_np, dtype=torch.float32, device=device)
    train_residual = torch.as_tensor(train_residual_np, dtype=torch.float32, device=device)
    train_target = torch.as_tensor(train_target_np, dtype=torch.long, device=device)
    val_base = torch.as_tensor(val_base_np, dtype=torch.float32, device=device)
    val_residual = torch.as_tensor(val_residual_np, dtype=torch.float32, device=device)
    val_target = torch.as_tensor(val_target_np, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed + 210001)
    n_train = len(train_target)
    best_loss = float("inf")
    stale_intervals = 0
    rows: List[Dict[str, Any]] = []
    started = time.time()

    print("\nTRAINING DIRECT CONDITIONAL RESIDUAL MLP")
    print(f"TRAIN pairs: {n_train:,} | VALIDATION pairs: {len(val_target):,}")
    print(f"Parameters: {parameter_count(model):,}")

    for step in range(1, cfg.max_steps + 1):
        model.train()
        index_cpu = torch.randint(
            0, n_train, (cfg.batch_size,), generator=generator, device="cpu"
        )
        index = index_cpu.to(device)
        prediction = model(train_base[index], train_target[index])
        loss = F.mse_loss(prediction, train_residual[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
        optimizer.step()

        if step == 1 or step % cfg.validation_interval == 0:
            val_loss = validation_mse(
                model, val_base, val_residual, val_target, cfg.inference_batch_size
            )
            improved = val_loss < best_loss - 1.0e-12
            rows.append({
                "step": int(step),
                "train_residual_mse": float(loss.item()),
                "validation_residual_mse": float(val_loss),
                "best": bool(improved),
                "elapsed_seconds": float(time.time() - started),
            })
            print(
                f"Step {step:6d} | train residual MSE={loss.item():.7f} | "
                f"validation residual MSE={val_loss:.7f} | best={'YES' if improved else 'no'}"
            )
            if improved:
                best_loss = val_loss
                stale_intervals = 0
                save_mlp_checkpoint(
                    paths.checkpoint, model, optimizer, step, best_loss,
                    means, scales, mean_residual_std, cfg,
                )
            else:
                stale_intervals += 1
                if stale_intervals >= cfg.early_stopping_patience:
                    print("Early stopping: validation residual MSE did not improve.")
                    break

    history = pd.DataFrame(rows)
    history.to_csv(paths.history, index=False)
    require_file(paths.checkpoint, "trained direct residual-MLP checkpoint")
    checkpoint = torch_load(paths.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, history, {
        "loaded_from_cache": False,
        "best_step": int(checkpoint["step"]),
        "best_validation_residual_mse": float(checkpoint["best_validation_mse"]),
        "parameter_count": parameter_count(model),
    }


def predict_residual_standardized(
    model: DirectConditionalResidualMLP,
    pairs: Mapping[str, np.ndarray],
    means: np.ndarray,
    scales: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    base_std, _, target_np = standardized_arrays(pairs, means, scales)
    output = np.empty_like(base_std)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(base_std), batch_size):
            end = min(len(base_std), start + batch_size)
            base = torch.as_tensor(base_std[start:end], dtype=torch.float32, device=device)
            target = torch.as_tensor(target_np[start:end], dtype=torch.long, device=device)
            output[start:end] = model(base, target).cpu().numpy()
    return output.astype(np.float32)


def endpoint_from_residual(
    pairs: Mapping[str, np.ndarray],
    residual_std: np.ndarray,
    scales: np.ndarray,
    alpha: float,
) -> np.ndarray:
    target = np.asarray(pairs["target_idx"], dtype=np.int64)
    z_base = np.asarray(pairs["z_base"], dtype=np.float32)
    return (z_base + float(alpha) * residual_std * scales[target]).astype(np.float32)


def latent_recovery_metrics(
    pairs: Mapping[str, np.ndarray],
    z_prediction: np.ndarray,
    scales: np.ndarray,
) -> Dict[str, Any]:
    z_base = np.asarray(pairs["z_base"], dtype=np.float32)
    z_teacher = np.asarray(pairs["z_optimized"], dtype=np.float32)
    target = np.asarray(pairs["target_idx"], dtype=np.int64)
    teacher_delta = (z_teacher - z_base) / scales[target]
    prediction_delta = (z_prediction - z_base) / scales[target]
    endpoint_error = (z_prediction - z_teacher) / scales[target]
    endpoint_rmse = np.sqrt(np.mean(endpoint_error ** 2, axis=1))
    teacher_norm = np.linalg.norm(teacher_delta, axis=1)
    prediction_norm = np.linalg.norm(prediction_delta, axis=1)
    cosine = np.sum(teacher_delta * prediction_delta, axis=1) / np.maximum(
        teacher_norm * prediction_norm, 1.0e-12
    )
    projection = np.sum(teacher_delta * prediction_delta, axis=1) / np.maximum(
        np.sum(teacher_delta ** 2, axis=1), 1.0e-12
    )
    per_target: Dict[str, Any] = {}
    for target_index, target_name in enumerate(MOTIF_NAMES):
        mask = target == target_index
        per_target[target_name] = {
            "n": int(mask.sum()),
            "mean_endpoint_rmse": float(endpoint_rmse[mask].mean()),
            "mean_correction_cosine": float(cosine[mask].mean()),
            "mean_teacher_projection_recovery": float(projection[mask].mean()),
        }
    return {
        "mean_endpoint_rmse": float(endpoint_rmse.mean()),
        "median_endpoint_rmse": float(np.median(endpoint_rmse)),
        "mean_correction_cosine": float(cosine.mean()),
        "mean_teacher_projection_recovery": float(projection.mean()),
        "per_target": per_target,
    }


def select_alpha_validation(
    method_name: str,
    pairs: Mapping[str, np.ndarray],
    residual_std: np.ndarray,
    scales: np.ndarray,
    alpha_candidates: Sequence[float],
) -> Tuple[pd.DataFrame, Dict[str, Any], np.ndarray]:
    rows: List[Dict[str, Any]] = []
    candidates: Dict[float, np.ndarray] = {}
    for alpha in alpha_candidates:
        endpoint = endpoint_from_residual(pairs, residual_std, scales, float(alpha))
        metrics = latent_recovery_metrics(pairs, endpoint, scales)
        rows.append({
            "method": method_name,
            "blend_alpha": float(alpha),
            "mean_endpoint_rmse": metrics["mean_endpoint_rmse"],
            "median_endpoint_rmse": metrics["median_endpoint_rmse"],
            "mean_correction_cosine": metrics["mean_correction_cosine"],
            "mean_teacher_projection_recovery": metrics["mean_teacher_projection_recovery"],
        })
        candidates[float(alpha)] = endpoint
        print(
            f"Validation {method_name}: alpha={alpha:.2f} | "
            f"endpoint RMSE={metrics['mean_endpoint_rmse']:.6f} | "
            f"cosine={metrics['mean_correction_cosine']:.5f}"
        )
    sweep = pd.DataFrame(rows).sort_values(
        ["mean_endpoint_rmse", "mean_correction_cosine", "blend_alpha"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    winner = sweep.iloc[0]
    selected = {
        "method": method_name,
        "selection_split": "validation",
        "test_metrics_used_for_selection": False,
        "selection_primary_metric": (
            "mean teacher-endpoint RMSE in target-specific TRAIN-base standardized coordinates"
        ),
        "selection_tiebreaker": "mean correction cosine, then smaller blend alpha",
        "blend_alpha": float(winner["blend_alpha"]),
        "validation_mean_endpoint_rmse": float(winner["mean_endpoint_rmse"]),
        "validation_mean_correction_cosine": float(winner["mean_correction_cosine"]),
        "validation_mean_teacher_projection_recovery": float(
            winner["mean_teacher_projection_recovery"]
        ),
    }
    return sweep, selected, candidates[selected["blend_alpha"]]


# ==================================================================================================
# 7. TEST SUBSETTING AND EXISTING-CFM ALIGNMENT
# ==================================================================================================


def deterministic_test_subset_indices(
    test_pairs: Mapping[str, np.ndarray], per_target: int, seed: int
) -> np.ndarray:
    target = np.asarray(test_pairs["target_idx"], dtype=np.int64)
    rng = np.random.default_rng(seed)
    pieces: List[np.ndarray] = []
    for target_index in range(len(MOTIF_NAMES)):
        available = np.flatnonzero(target == target_index)
        count = len(available) if per_target <= 0 else min(per_target, len(available))
        chosen = rng.choice(available, size=count, replace=False)
        pieces.append(np.sort(chosen.astype(np.int64)))
    return np.concatenate(pieces)


def subset_pairs(pairs: Mapping[str, np.ndarray], indices: np.ndarray) -> Dict[str, np.ndarray]:
    n = len(np.asarray(pairs["z_base"]))
    result: Dict[str, np.ndarray] = {}
    for key, value in pairs.items():
        array = np.asarray(value)
        if array.ndim >= 1 and len(array) == n:
            result[key] = array[indices]
        else:
            result[key] = array
    return result


def validate_module15_latent_alignment(
    module15_latents: Mapping[str, np.ndarray], test_pairs: Mapping[str, np.ndarray]
) -> None:
    checks = {
        "z_base": np.allclose(
            np.asarray(module15_latents["z_base"], dtype=np.float32),
            np.asarray(test_pairs["z_base"], dtype=np.float32),
            atol=0.0,
            rtol=0.0,
        ),
        "z_teacher": np.allclose(
            np.asarray(module15_latents["z_teacher"], dtype=np.float32),
            np.asarray(test_pairs["z_optimized"], dtype=np.float32),
            atol=0.0,
            rtol=0.0,
        ),
        "target_idx": np.array_equal(
            np.asarray(module15_latents["target_idx"], dtype=np.int64),
            np.asarray(test_pairs["target_idx"], dtype=np.int64),
        ),
        "anchor_graph_index": np.array_equal(
            np.asarray(module15_latents["anchor_graph_index"], dtype=np.int64),
            np.asarray(test_pairs["anchor_graph_index"], dtype=np.int64),
        ),
    }
    if not all(checks.values()):
        raise AssertionError(f"Module-15 held-out latent alignment failed: {checks}")


# ==================================================================================================
# 8. FROZEN CVAE DECODING — EXACTLY MATCHED TO MODULE 15
# ==================================================================================================


def resolve_cvae_checkpoint(
    paths: Paths, module14_summary: Mapping[str, Any]
) -> Path:
    path_text = str(module14_summary.get("best_cvae_checkpoint_path", "")).strip()
    expected_hash = str(module14_summary.get("best_cvae_checkpoint_sha256", "")).strip()
    if path_text:
        path = Path(path_text)
        if path.is_file() and (not expected_hash or sha256_file(path) == expected_hash):
            return path
    candidates = list(
        (paths.root / "MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1").glob("seed_*/model_checkpoints/*")
    )
    valid = [
        path for path in candidates
        if path.is_file() and (not expected_hash or sha256_file(path) == expected_hash)
    ]
    if not valid:
        raise FileNotFoundError(
            f"Could not resolve frozen CVAE checkpoint. Stale path={path_text!r}, "
            f"expected SHA256={expected_hash!r}"
        )
    return sorted(valid)[0]


def load_cvae(
    paths: Paths,
    modules: Mapping[str, Any],
    module14_summary: Mapping[str, Any],
    device: torch.device,
) -> Tuple[nn.Module, Path]:
    checkpoint_path = resolve_cvae_checkpoint(paths, module14_summary)
    checkpoint = torch_load(checkpoint_path, map_location=device)
    config = modules["model"].CVAEConfig()
    model = modules["model"].OriginalCVAEOnlyBundle(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint_path


def scaffold_smiles(molecule: Chem.Mol) -> Optional[str]:
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def descriptor_dict(molecule: Chem.Mol) -> Dict[str, float]:
    try:
        return {
            "MW": float(Descriptors.MolWt(molecule)),
            "LogP": float(Descriptors.MolLogP(molecule)),
            "HBD": float(rdMolDescriptors.CalcNumHBD(molecule)),
            "HBA": float(rdMolDescriptors.CalcNumHBA(molecule)),
            "qed": float(QED.qed(molecule)),
        }
    except Exception:
        return {}


def build_reference(graphs: Any) -> Dict[str, Any]:
    print("Building frozen source-molecule and Murcko-scaffold reference sets...")
    source_smiles = {str(value) for value in graphs.graph_key_smiles}
    source_scaffolds: set[str] = set()
    for index, smiles in enumerate(graphs.graph_key_smiles):
        if index and index % 10000 == 0:
            print(f"  source references {index:,}/{len(graphs.graph_key_smiles):,}")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            continue
        scaffold = scaffold_smiles(molecule)
        if scaffold:
            source_scaffolds.add(scaffold)
    return {"source_smiles": source_smiles, "source_scaffolds": source_scaffolds}


def empty_score(reason: str) -> Dict[str, Any]:
    return {
        "decode_reason": reason,
        "smiles": "",
        "scaffold": "",
        "valid": 0.0,
        "tier1": 0.0,
        "novel": 0.0,
        "quality": 0.0,
        "scaffold_novel": 0.0,
        "tier3": 0.0,
        "qed": 0.0,
        "MW": np.nan,
        "LogP": np.nan,
        "HBD": np.nan,
        "HBA": np.nan,
    }


def score_decoded_molecule(
    molecule: Optional[Chem.Mol],
    reason: str,
    target: str,
    reference: Mapping[str, Any],
    decoder_module: Any,
    preprocessing_module: Any,
) -> Dict[str, Any]:
    if molecule is None:
        return empty_score(str(reason))
    smiles = decoder_module.canonical_decoded_smiles(molecule)
    if smiles is None:
        return empty_score("canonicalization_failed")
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None:
        return empty_score("canonical_parse_failed")
    standardized, standardize_reason, _ = preprocessing_module.standardize_mol(
        parsed, "cleanup_parent_uncharge"
    )
    if standardized is None or standardize_reason != "ok":
        return empty_score(f"standardization_{standardize_reason}")
    descriptors = descriptor_dict(standardized)
    if not descriptors:
        return empty_score("descriptor_failure")
    labels = preprocessing_module.motif_labels_from_summary(
        preprocessing_module.motif_summary_from_mol(standardized)
    )
    target_hit = bool(labels[target])
    exact_novel = smiles not in reference["source_smiles"]
    scaffold = scaffold_smiles(standardized)
    scaffold_novel = bool(scaffold is not None and scaffold not in reference["source_scaffolds"])
    ro5 = bool(
        descriptors["MW"] <= 500.0
        and descriptors["LogP"] <= 5.0
        and descriptors["HBD"] <= 5.0
        and descriptors["HBA"] <= 10.0
    )
    quality = bool(ro5 and descriptors["qed"] >= MIN_QED)
    tier3 = bool(target_hit and exact_novel and quality)
    return {
        "decode_reason": str(reason),
        "smiles": smiles,
        "scaffold": scaffold or "",
        "valid": 1.0,
        "tier1": float(target_hit),
        "novel": float(exact_novel),
        "quality": float(quality),
        "scaffold_novel": float(scaffold_novel),
        "tier3": float(tier3),
        **descriptors,
    }


def decode_latents(
    z: np.ndarray,
    pairs: Mapping[str, np.ndarray],
    original_row_indices: np.ndarray,
    method: str,
    cvae: nn.Module,
    device: torch.device,
    decoder_cfg: Mapping[str, Any],
    reference: Mapping[str, Any],
    modules: Mapping[str, Any],
    batch_size: int,
) -> pd.DataFrame:
    target_idx = np.asarray(pairs["target_idx"], dtype=np.int64)
    anchor_graph_index = np.asarray(pairs["anchor_graph_index"], dtype=np.int64)
    anchor_molecule_id = np.asarray(pairs["anchor_molecule_id"], dtype=str)
    anchor_smiles = np.asarray(pairs["anchor_smiles"], dtype=str)
    decoder_config = modules["decoder"].PatchedDecoderConfig(
        threshold=float(decoder_cfg["threshold"])
    )
    unknown_index = ATOM_TYPES.index("UNK")
    rows: List[Dict[str, Any]] = []
    for start in range(0, len(z), batch_size):
        end = min(start + batch_size, len(z))
        conditions = np.zeros((end - start, len(MOTIF_NAMES)), dtype=np.float32)
        conditions[np.arange(end - start), target_idx[start:end]] = 1.0
        with torch.inference_mode():
            adjacency_logits, feature_logits = cvae.decoder(
                torch.from_numpy(z[start:end].astype(np.float32)).to(device),
                torch.from_numpy(conditions).to(device),
            )
            adjacency_probability = torch.softmax(adjacency_logits, dim=-1).cpu().numpy()
            feature_probability = torch.softmax(feature_logits, dim=-1).cpu().numpy()
        for local in range(end - start):
            local_index = start + local
            budget = modules["calibration"].estimate_bond_budget(
                mode=str(decoder_cfg["budget_mode"]),
                multiplier=float(decoder_cfg["budget_multiplier"]),
                adjacency_probability=adjacency_probability[local],
                feature_probability=feature_probability[local],
                threshold=float(decoder_cfg["threshold"]),
                pad_index=0,
                unknown_index=unknown_index,
            )
            molecule, reason, _, stats = modules["calibration"].decode_graph_probabilities_with_budget(
                adjacency_probability[local],
                feature_probability[local],
                mode=str(decoder_cfg["decode_mode"]),
                atom_types=ATOM_TYPES,
                bond_budget_k=budget,
                pad_index=0,
                unknown_index=unknown_index,
                true_edges=None,
                config=decoder_config,
            )
            target_name = MOTIF_NAMES[int(target_idx[local_index])]
            score = score_decoded_molecule(
                molecule, str(reason), target_name, reference,
                modules["decoder"], modules["preprocessing"],
            )
            rows.append({
                "row_index": int(original_row_indices[local_index]),
                "split": "test",
                "method": method,
                "target": target_name,
                "target_idx": int(target_idx[local_index]),
                "anchor_graph_index": int(anchor_graph_index[local_index]),
                "anchor_molecule_id": str(anchor_molecule_id[local_index]),
                "anchor_smiles": str(anchor_smiles[local_index]),
                "decode_budget_k": int(stats.get("budget_k", -1)),
                "decode_selected_bond_count": int(stats.get("selected_bond_count", 0)),
                **score,
            })
        print(f"  decoded {method:30s}: {end:6d}/{len(z):6d}")
    return pd.DataFrame(rows)


# ==================================================================================================
# 9. SUMMARIES AND PAIRED TARGET STATISTICS
# ==================================================================================================


def mark_unique_tiers(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    for column in ("is_unique_within_method_target", "unique_tier1", "unique_tier2", "unique_tier3"):
        if column in result.columns:
            result = result.drop(columns=column)
    result["is_unique_within_method_target"] = False
    valid = result[result["valid"] > 0.5]
    unique_indices = valid.drop_duplicates(["method", "target", "smiles"]).index
    result.loc[unique_indices, "is_unique_within_method_target"] = True
    result["unique_tier1"] = (
        (result["tier1"] > 0.5) & result["is_unique_within_method_target"]
    ).astype(float)
    result["unique_tier2"] = (
        (result["tier1"] > 0.5)
        & (result["novel"] > 0.5)
        & result["is_unique_within_method_target"]
    ).astype(float)
    result["unique_tier3"] = (
        (result["tier3"] > 0.5) & result["is_unique_within_method_target"]
    ).astype(float)
    return result


def method_target_summary(table: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for method in sorted(table["method"].unique()):
        method_table = table[table["method"] == method]
        for target_name in MOTIF_NAMES:
            subset = method_table[method_table["target"] == target_name]
            attempts = len(subset)
            valid = subset[subset["valid"] > 0.5]
            tier3_unique = subset[subset["unique_tier3"] > 0.5]
            rows.append({
                "method": method,
                "target": target_name,
                "n_attempts": attempts,
                "valid_percent_of_attempts": 100.0 * float((subset["valid"] > 0.5).sum()) / max(1, attempts),
                "requested_hit_percent_of_attempts": 100.0 * float((subset["tier1"] > 0.5).sum()) / max(1, attempts),
                "unique_valid_percent_of_attempts": 100.0 * float(valid["smiles"].nunique()) / max(1, attempts),
                "unique_tier1_n": int(subset["unique_tier1"].sum()),
                "unique_tier1_percent_of_attempts": 100.0 * float(subset["unique_tier1"].sum()) / max(1, attempts),
                "unique_tier3_n": int(subset["unique_tier3"].sum()),
                "unique_tier3_percent_of_attempts": 100.0 * float(subset["unique_tier3"].sum()) / max(1, attempts),
                "mean_qed_valid": float(valid["qed"].mean()) if len(valid) else np.nan,
                "mean_qed_unique_tier3": float(tier3_unique["qed"].mean()) if len(tier3_unique) else np.nan,
                "unique_tier3_scaffolds": int(tier3_unique["scaffold"].replace("", np.nan).nunique()),
            })
    return pd.DataFrame(rows)


def overall_summary(table: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for method in sorted(table["method"].unique()):
        subset = table[table["method"] == method]
        attempts = len(subset)
        valid = subset[subset["valid"] > 0.5]
        rows.append({
            "method": method,
            "attempts": attempts,
            "valid_percent": 100.0 * float((subset["valid"] > 0.5).sum()) / max(1, attempts),
            "requested_hit_percent": 100.0 * float((subset["tier1"] > 0.5).sum()) / max(1, attempts),
            "unique_valid_percent_of_attempts": 100.0 * float(valid["smiles"].nunique()) / max(1, attempts),
            "unique_tier1_percent_of_attempts": 100.0 * float(subset["unique_tier1"].sum()) / max(1, attempts),
            "unique_tier3_percent_of_attempts": 100.0 * float(subset["unique_tier3"].sum()) / max(1, attempts),
            "novel_percent_of_valid": 100.0 * float((valid["novel"] > 0.5).sum()) / max(1, len(valid)),
            "scaffold_novel_percent_of_valid": 100.0 * float((valid["scaffold_novel"] > 0.5).sum()) / max(1, len(valid)),
            "mean_qed_valid": float(valid["qed"].mean()) if len(valid) else np.nan,
        })
    return pd.DataFrame(rows)


def pairwise_target_statistics(
    summary: pd.DataFrame,
    metric: str,
    comparison: str,
    reference: str,
) -> Dict[str, Any]:
    pivot = summary.pivot(index="target", columns="method", values=metric).reindex(MOTIF_NAMES)
    if comparison not in pivot or reference not in pivot:
        raise KeyError(f"Missing methods for pairwise comparison: {comparison}, {reference}")
    deltas = pivot[comparison].to_numpy(float) - pivot[reference].to_numpy(float)
    try:
        p_wilcoxon = float(wilcoxon(deltas, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        p_wilcoxon = 1.0
    return {
        "metric": metric,
        "comparison": comparison,
        "reference": reference,
        "mean_delta_percentage_points": float(np.mean(deltas)),
        "median_delta_percentage_points": float(np.median(deltas)),
        "targets_improved": int(np.sum(deltas > 0)),
        "targets_tied": int(np.sum(deltas == 0)),
        "targets_worse": int(np.sum(deltas < 0)),
        "exact_sign_flip_p_value": exact_sign_flip_pvalue(deltas),
        "wilcoxon_signed_rank_p_value": p_wilcoxon,
        "per_target_delta_percentage_points": {
            target: float(delta) for target, delta in zip(MOTIF_NAMES, deltas)
        },
    }


def all_pairwise_statistics(summary: pd.DataFrame) -> Dict[str, Any]:
    methods = set(summary["method"].unique())
    comparisons = [
        ("optimized_bank_jitter_teacher", "baseline_bank_std_jitter"),
        ("residual_cfm_student", "baseline_bank_std_jitter"),
        ("direct_residual_mlp", "baseline_bank_std_jitter"),
        ("residual_cfm_student", "direct_residual_mlp"),
        ("direct_residual_mlp", "optimized_bank_jitter_teacher"),
    ]
    if "target_mean_residual" in methods:
        comparisons.extend([
            ("target_mean_residual", "baseline_bank_std_jitter"),
            ("direct_residual_mlp", "target_mean_residual"),
        ])
    result: Dict[str, Any] = {}
    for metric in ("requested_hit_percent_of_attempts", "unique_tier3_percent_of_attempts"):
        result[metric] = {}
        for comparison, reference in comparisons:
            if comparison in methods and reference in methods:
                key = f"{comparison}_minus_{reference}"
                result[metric][key] = pairwise_target_statistics(
                    summary, metric, comparison, reference
                )
    return result


# ==================================================================================================
# 10. SAME-DEVICE LATENT INFERENCE PROFILING
# ==================================================================================================


def load_frozen_cfm(
    paths: Paths, device: torch.device
) -> Tuple[ResidualConditionalFlow, np.ndarray, np.ndarray, Dict[str, Any]]:
    checkpoint = torch_load(paths.module15_checkpoint, map_location=device)
    model = ResidualConditionalFlow(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    means = np.asarray(checkpoint["target_z_base_means"], dtype=np.float32)
    scales = np.asarray(checkpoint["target_z_base_scales"], dtype=np.float32)
    selected = read_json(paths.module15_selected_inference)
    return model, means, scales, selected


def profile_mlp_once(
    model: DirectConditionalResidualMLP,
    z_base: np.ndarray,
    target_idx: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> None:
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(z_base), batch_size):
            end = min(len(z_base), start + batch_size)
            target_np = target_idx[start:end]
            base_std_np = (z_base[start:end] - means[target_np]) / scales[target_np]
            base = torch.as_tensor(base_std_np, dtype=torch.float32, device=device)
            target = torch.as_tensor(target_np, dtype=torch.long, device=device)
            _ = model(base, target)


def profile_cfm_once(
    model: ResidualConditionalFlow,
    z_base: np.ndarray,
    target_idx: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    ode_steps: int,
    device: torch.device,
    batch_size: int,
) -> None:
    model.eval()
    dt = 1.0 / float(ode_steps)
    with torch.inference_mode():
        for start in range(0, len(z_base), batch_size):
            end = min(len(z_base), start + batch_size)
            target_np = target_idx[start:end]
            base_std_np = (z_base[start:end] - means[target_np]) / scales[target_np]
            base = torch.as_tensor(base_std_np, dtype=torch.float32, device=device)
            target = torch.as_tensor(target_np, dtype=torch.long, device=device)
            correction = torch.zeros_like(base)
            for step in range(ode_steps):
                t = torch.full(
                    (end - start,), (step + 0.5) * dt,
                    dtype=torch.float32, device=device,
                )
                correction = correction + dt * model(correction, t, base, target)


def profile_latent_methods(
    paths: Paths,
    cfg: Config,
    mlp: DirectConditionalResidualMLP,
    test_pairs: Mapping[str, np.ndarray],
    mlp_means: np.ndarray,
    mlp_scales: np.ndarray,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    cfm, cfm_means, cfm_scales, cfm_selected = load_frozen_cfm(paths, device)
    z_base_full = np.asarray(test_pairs["z_base"], dtype=np.float32)
    target_full = np.asarray(test_pairs["target_idx"], dtype=np.int64)
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(cfg.seed + 219999)

    actual_profile_sizes = sorted({min(int(value), len(z_base_full)) for value in cfg.profile_sizes})
    for n in actual_profile_sizes:
        indices = rng.choice(len(z_base_full), size=n, replace=False)
        z_base = z_base_full[indices]
        target = target_full[indices]
        for _ in range(cfg.profile_warmups):
            profile_mlp_once(mlp, z_base, target, mlp_means, mlp_scales, device, cfg.inference_batch_size)
            profile_cfm_once(
                cfm, z_base, target, cfm_means, cfm_scales,
                int(cfm_selected["ode_steps"]), device, cfg.inference_batch_size,
            )
            synchronize(device)
        for repeat in range(cfg.profile_repeats):
            for method in ("direct_residual_mlp", "residual_cfm_student"):
                synchronize(device)
                started = time.perf_counter()
                if method == "direct_residual_mlp":
                    profile_mlp_once(
                        mlp, z_base, target, mlp_means, mlp_scales,
                        device, cfg.inference_batch_size,
                    )
                    evaluations = 1
                else:
                    profile_cfm_once(
                        cfm, z_base, target, cfm_means, cfm_scales,
                        int(cfm_selected["ode_steps"]), device, cfg.inference_batch_size,
                    )
                    evaluations = int(cfm_selected["ode_steps"])
                synchronize(device)
                elapsed = time.perf_counter() - started
                rows.append({
                    "method": method,
                    "n_molecules": n,
                    "repeat": repeat,
                    "wall_seconds": float(elapsed),
                    "seconds_per_molecule": float(elapsed / n),
                    "molecules_per_second": float(n / elapsed),
                    "network_evaluations_per_molecule": evaluations,
                })
    raw = pd.DataFrame(rows)
    raw.to_csv(paths.profiling_raw, index=False)
    summary = (
        raw.groupby(["method", "n_molecules"], as_index=False)
        .agg(
            median_wall_seconds=("wall_seconds", "median"),
            median_seconds_per_molecule=("seconds_per_molecule", "median"),
            median_molecules_per_second=("molecules_per_second", "median"),
            network_evaluations_per_molecule=("network_evaluations_per_molecule", "first"),
        )
    )
    summary.to_csv(paths.profiling_summary, index=False)
    largest_n = int(summary["n_molecules"].max())
    largest = summary[summary["n_molecules"] == largest_n].set_index("method")
    speedup = float(
        largest.loc["residual_cfm_student", "median_seconds_per_molecule"]
        / largest.loc["direct_residual_mlp", "median_seconds_per_molecule"]
    )
    return raw, summary, {
        "largest_profile_n": largest_n,
        "cfm_ode_steps": int(cfm_selected["ode_steps"]),
        "direct_mlp_vs_cfm_latent_speedup": speedup,
        "direct_mlp_parameter_count": parameter_count(mlp),
        "cfm_parameter_count": parameter_count(cfm),
    }


# ==================================================================================================
# 11. REPORTING AND PACKAGING
# ==================================================================================================


def print_primary_results(final: Mapping[str, Any], target_summary: pd.DataFrame, overall: pd.DataFrame) -> None:
    print("\n" + "=" * 120)
    print("MODULE 21 — PRIMARY RESIDUAL-BASELINE RESULTS")
    print("=" * 120)
    print("\nOVERALL MATCHED TEST PERFORMANCE")
    display_columns = [
        "method", "attempts", "valid_percent", "requested_hit_percent",
        "unique_valid_percent_of_attempts", "unique_tier3_percent_of_attempts",
        "mean_qed_valid",
    ]
    print(overall[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nPER-TARGET REQUESTED-MOTIF SUCCESS (% attempts)")
    requested = target_summary.pivot(
        index="target", columns="method", values="requested_hit_percent_of_attempts"
    ).reindex(MOTIF_NAMES)
    print(requested.to_string(float_format=lambda value: f"{value:.3f}"))

    print("\nPER-TARGET UNIQUE TIER-3 YIELD (% attempts)")
    tier3 = target_summary.pivot(
        index="target", columns="method", values="unique_tier3_percent_of_attempts"
    ).reindex(MOTIF_NAMES)
    print(tier3.to_string(float_format=lambda value: f"{value:.3f}"))

    headline = final.get("headline", {})
    print("\nHEADLINE COMPARISONS")
    for key, value in headline.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")
    print("=" * 120)


def write_readme(paths: Paths, cfg: Config, final: Mapping[str, Any]) -> None:
    headline = final.get("headline", {})
    text = f"""# Module 21 — Direct conditional residual-MLP baseline

## Purpose

This module tests whether a simple direct regressor can replace the residual-CFM
student. It uses the same frozen Module-14 optimizer-derived teacher pairs and the
same locked held-out test anchors.

## Frozen components

- CVAE: unchanged
- decoder: unchanged
- ranker ensemble: unchanged
- teacher optimization: not rerun
- residual CFM: unchanged
- test split: unchanged

## Selection protocol

The MLP checkpoint is selected by validation residual MSE. A scalar blend alpha is
selected by validation teacher-endpoint RMSE. The checkpoint and alpha are hashed
before the test teacher pairs are loaded.

## Primary headline values

```json
{json.dumps(json_safe(headline), indent=2, sort_keys=True)}
```

## Interpretation

- If residual CFM materially exceeds the direct MLP on matched target success or
  unique Tier-3 yield, the flow formulation has empirical support beyond direct
  residual regression.
- If the MLP matches or exceeds residual CFM, the manuscript must frame the main
  contribution as optimizer-residual distillation rather than flow matching itself.
- The target-mean residual result is a zero-parameter latent reference and is not
  decoded by default.

## Main files

- `{paths.checkpoint.name}` — selected direct residual-MLP checkpoint
- `{paths.pretest_lock.name}` — pretest cryptographic lock
- `{paths.heldout_latents.name}` — matched base/teacher/MLP/mean/CFM latents
- `{paths.target_summary.name}` — per-target chemistry comparison
- `{paths.overall_summary.name}` — overall chemistry comparison
- `{paths.pairwise_statistics.name}` — paired target-level statistics
- `{paths.profiling_summary.name}` — same-device MLP versus CFM latent cost
- `{paths.final_summary.name}` — complete scientific summary
- `{paths.manifest.name}` — hashes and provenance

## Test decode budget

Configured test pairs per target: `{cfg.test_per_target}`. A value of zero means all
available pairs.
"""
    paths.readme.write_text(text, encoding="utf-8")


def copy_code_snapshot(paths: Paths) -> Optional[Path]:
    try:
        source = Path(__file__).resolve()
    except Exception:
        return None
    if not source.is_file():
        return None
    destination = paths.output_dir / "MODULE21_CODE_SNAPSHOT.py"
    if source != destination:
        shutil.copy2(source, destination)
    return destination


def build_manifest(paths: Paths, cfg: Config, final: Mapping[str, Any]) -> Dict[str, Any]:
    input_paths = {
        "train_pairs": paths.train_pairs,
        "validation_pairs": paths.validation_pairs,
        "test_pairs": paths.test_pairs,
        "module14_manifest": paths.module14_manifest,
        "module14_summary": paths.module14_summary,
        "module15_checkpoint": paths.module15_checkpoint,
        "module15_selected_inference": paths.module15_selected_inference,
        "module15_summary": paths.module15_summary,
        "module15_test_attempts": paths.module15_test_attempts,
        "module15_final_latents": paths.module15_final_latents,
        "decoder_config": paths.decoder_config,
        "graph_npz": paths.graph_npz,
    }
    outputs = {
        path.name: sha256_file(path)
        for path in sorted(paths.output_dir.iterdir())
        if path.is_file() and path != paths.manifest
    }
    return {
        "status": "PASS",
        "module": "MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1",
        "created_utc": utc_now(),
        "config": asdict(cfg),
        "environment": environment_summary(),
        "scientific_guardrails": {
            "cvae_retrained": False,
            "decoder_tuned": False,
            "ranker_retrained": False,
            "teacher_optimization_rerun": False,
            "residual_cfm_retrained": False,
            "test_used_for_training_or_selection": False,
            "external_adaptation_performed": False,
        },
        "input_files": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in input_paths.items()
        },
        "final_summary": final,
        "outputs": outputs,
    }


# ==================================================================================================
# 12. WORKFLOW
# ==================================================================================================


def prepare_training_and_lock(paths: Paths, cfg: Config, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    set_seeds(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if cfg.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA is required by default. Use --allow-cpu only for a deliberate CPU run.")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

    train_pairs = load_npz(paths.train_pairs)
    validation_pairs = load_npz(paths.validation_pairs)
    validate_teacher_pairs(train_pairs, "train")
    validate_teacher_pairs(validation_pairs, "validation")
    train_graphs = set(np.asarray(train_pairs["anchor_graph_index"], dtype=np.int64))
    validation_graphs = set(np.asarray(validation_pairs["anchor_graph_index"], dtype=np.int64))
    if train_graphs & validation_graphs:
        raise AssertionError("TRAIN/VALIDATION teacher-pair graph overlap detected")

    means, scales, mean_residual_std = compute_target_normalization(
        train_pairs, cfg.minimum_scale
    )
    np.savez_compressed(
        paths.output_dir / "MODULE21_TARGET_NORMALIZATION.npz",
        target_z_base_means=means,
        target_z_base_scales=scales,
        target_mean_residual_standardized=mean_residual_std,
        motif_names=np.asarray(MOTIF_NAMES, dtype="U32"),
    )

    mlp, history, training = train_or_load_mlp(
        paths, cfg, train_pairs, validation_pairs,
        means, scales, mean_residual_std, device,
    )
    validation_mlp_residual_std = predict_residual_standardized(
        mlp, validation_pairs, means, scales, device, cfg.inference_batch_size
    )
    mlp_sweep, mlp_selected, _ = select_alpha_validation(
        "direct_residual_mlp", validation_pairs, validation_mlp_residual_std,
        scales, cfg.blend_alpha_candidates,
    )
    mean_target = np.asarray(validation_pairs["target_idx"], dtype=np.int64)
    validation_mean_residual_std = mean_residual_std[mean_target]
    mean_sweep, mean_selected, _ = select_alpha_validation(
        "target_mean_residual", validation_pairs, validation_mean_residual_std,
        scales, cfg.blend_alpha_candidates,
    )
    sweep = pd.concat([mlp_sweep, mean_sweep], ignore_index=True)
    sweep.to_csv(paths.validation_sweep, index=False)
    selected_payload = {
        "status": "PASS",
        "selection_split": "validation",
        "test_metrics_used_for_selection": False,
        "direct_residual_mlp": mlp_selected,
        "target_mean_residual": mean_selected,
    }
    atomic_json(paths.selected_inference, selected_payload)

    pretest_lock = {
        "status": "PASS",
        "module": "MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1",
        "locked_before_test_teacher_pairs_loaded": True,
        "test_metrics_used_for_training": False,
        "test_metrics_used_for_checkpoint_selection": False,
        "test_metrics_used_for_alpha_selection": False,
        "test_subset_rule": {
            "per_target": int(cfg.test_per_target),
            "seed": int(cfg.test_subset_seed),
            "selection_is_metric_independent": True,
        },
        "train_pairs_sha256": sha256_file(paths.train_pairs),
        "validation_pairs_sha256": sha256_file(paths.validation_pairs),
        "mlp_checkpoint_sha256": sha256_file(paths.checkpoint),
        "mlp_state_hash": state_hash(mlp),
        "selected_inference_sha256": sha256_file(paths.selected_inference),
        "normalization_sha256": sha256_file(paths.output_dir / "MODULE21_TARGET_NORMALIZATION.npz"),
        "training_summary": training,
        "selected_inference": selected_payload,
    }
    atomic_json(paths.pretest_lock, pretest_lock)
    print("Pretest MLP/inference lock: PASS")
    return {
        "device": str(device),
        "training": training,
        "selected_inference": selected_payload,
        "checkpoint_sha256": sha256_file(paths.checkpoint),
        "pretest_lock_sha256": sha256_file(paths.pretest_lock),
    }


def run_locked_test(paths: Paths, cfg: Config, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    require_file(paths.pretest_lock, "Module-21 pretest lock")
    require_file(paths.checkpoint, "Module-21 MLP checkpoint")
    require_file(paths.selected_inference, "Module-21 selected inference")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if cfg.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA is required by default. Use --allow-cpu only for a deliberate CPU run.")

    checkpoint = torch_load(paths.checkpoint, map_location=device)
    mlp = DirectConditionalResidualMLP(cfg).to(device)
    if checkpoint.get("model_config", {}) != mlp.config:
        raise RuntimeError(
            "The current test command does not match the locked MLP architecture. "
            f"Checkpoint={checkpoint.get('model_config', {})}, requested={mlp.config}."
        )
    mlp.load_state_dict(checkpoint["model_state_dict"], strict=True)
    mlp.eval()
    means = np.asarray(checkpoint["target_z_base_means"], dtype=np.float32)
    scales = np.asarray(checkpoint["target_z_base_scales"], dtype=np.float32)
    mean_residual_std = np.asarray(
        checkpoint["target_mean_residual_standardized"], dtype=np.float32
    )
    selected = read_json(paths.selected_inference)
    lock = read_json(paths.pretest_lock)
    locked_subset = lock.get("test_subset_rule", {})
    if int(locked_subset.get("per_target", -1)) != int(cfg.test_per_target) or int(
        locked_subset.get("seed", -1)
    ) != int(cfg.test_subset_seed):
        raise RuntimeError(
            "The current TEST subset command differs from the pretest lock. "
            f"Locked={locked_subset}, requested={{'per_target': {cfg.test_per_target}, "
            f"'seed': {cfg.test_subset_seed}}}."
        )

    # TEST is opened only here, after the pretest lock exists.
    test_pairs_full = load_npz(paths.test_pairs)
    validate_teacher_pairs(test_pairs_full, "test")
    train_pairs = load_npz(paths.train_pairs)
    validation_pairs = load_npz(paths.validation_pairs)
    overlap = {
        "train_validation": len(
            set(np.asarray(train_pairs["anchor_graph_index"], dtype=np.int64))
            & set(np.asarray(validation_pairs["anchor_graph_index"], dtype=np.int64))
        ),
        "train_test": len(
            set(np.asarray(train_pairs["anchor_graph_index"], dtype=np.int64))
            & set(np.asarray(test_pairs_full["anchor_graph_index"], dtype=np.int64))
        ),
        "validation_test": len(
            set(np.asarray(validation_pairs["anchor_graph_index"], dtype=np.int64))
            & set(np.asarray(test_pairs_full["anchor_graph_index"], dtype=np.int64))
        ),
    }
    if any(overlap.values()):
        raise AssertionError(f"Permanent split graph leakage detected: {overlap}")

    subset_index = deterministic_test_subset_indices(
        test_pairs_full, cfg.test_per_target, cfg.test_subset_seed
    )
    test_pairs = subset_pairs(test_pairs_full, subset_index)
    if pair_row_count(test_pairs) != len(subset_index):
        raise AssertionError(
            "Subselected teacher-pair payload is not row-aligned: "
            f"pairs={pair_row_count(test_pairs)}, indices={len(subset_index)}"
        )
    print(f"Locked TEST subset: {len(subset_index):,} rows ({len(subset_index)//10:,} per target)")

    mlp_residual_std = predict_residual_standardized(
        mlp, test_pairs, means, scales, device, cfg.inference_batch_size
    )
    mlp_alpha = float(selected["direct_residual_mlp"]["blend_alpha"])
    z_mlp = endpoint_from_residual(test_pairs, mlp_residual_std, scales, mlp_alpha)
    target = np.asarray(test_pairs["target_idx"], dtype=np.int64)
    mean_alpha = float(selected["target_mean_residual"]["blend_alpha"])
    z_mean = endpoint_from_residual(
        test_pairs, mean_residual_std[target], scales, mean_alpha
    )

    module15_latents_full = load_npz(paths.module15_final_latents)
    validate_module15_latent_alignment(module15_latents_full, test_pairs_full)
    z_cfm = np.asarray(module15_latents_full["z_residual"], dtype=np.float32)[subset_index]

    latent_metrics = {
        "target_mean_residual": latent_recovery_metrics(test_pairs, z_mean, scales),
        "direct_residual_mlp": latent_recovery_metrics(test_pairs, z_mlp, scales),
        "residual_cfm_student": latent_recovery_metrics(test_pairs, z_cfm, scales),
    }
    np.savez_compressed(
        paths.heldout_latents,
        original_test_row_index=subset_index,
        z_base=np.asarray(test_pairs["z_base"], dtype=np.float32),
        z_teacher=np.asarray(test_pairs["z_optimized"], dtype=np.float32),
        z_target_mean_residual=z_mean,
        z_direct_residual_mlp=z_mlp,
        z_residual_cfm=z_cfm,
        target_idx=target,
        anchor_graph_index=np.asarray(test_pairs["anchor_graph_index"], dtype=np.int64),
        anchor_molecule_id=np.asarray(test_pairs["anchor_molecule_id"], dtype=str),
        anchor_smiles=np.asarray(test_pairs["anchor_smiles"], dtype=str),
        motif_names=np.asarray(MOTIF_NAMES, dtype="U32"),
    )

    modules = load_package_modules(paths)
    cvae, cvae_checkpoint = load_cvae(
        paths, modules, inputs["module14_summary"], device
    )
    frozen_cvae_state_before = state_hash(cvae)
    graphs = modules["interface"].load_graph_arrays(paths.graph_npz)
    reference = build_reference(graphs)

    if paths.mlp_attempts.is_file() and not cfg.force_redecode:
        mlp_attempts = pd.read_csv(paths.mlp_attempts)
        expected_rows = pair_row_count(test_pairs)
        cached_indices = np.sort(mlp_attempts["row_index"].astype(int).to_numpy())
        if len(mlp_attempts) != expected_rows or not np.array_equal(
            cached_indices, np.sort(subset_index)
        ):
            raise RuntimeError(
                "Cached MLP attempts do not match the locked TEST subset. "
                "Use --force-redecode."
            )
        print(f"Loaded cached direct-MLP decoded attempts: {len(mlp_attempts):,}")
    else:
        mlp_attempts = decode_latents(
            z_mlp, test_pairs, subset_index, "direct_residual_mlp",
            cvae, device, inputs["decoder"], reference, modules,
            cfg.decode_batch_size,
        )
        mlp_attempts.to_csv(paths.mlp_attempts, index=False, compression="gzip")

    extra_attempts = [mlp_attempts]
    if cfg.decode_mean_residual:
        if paths.mean_attempts.is_file() and not cfg.force_redecode:
            mean_attempts = pd.read_csv(paths.mean_attempts)
            if len(mean_attempts) != pair_row_count(test_pairs):
                raise RuntimeError("Cached target-mean attempts have wrong row count; use --force-redecode")
        else:
            mean_attempts = decode_latents(
                z_mean, test_pairs, subset_index, "target_mean_residual",
                cvae, device, inputs["decoder"], reference, modules,
                cfg.decode_batch_size,
            )
            mean_attempts.to_csv(paths.mean_attempts, index=False, compression="gzip")
        extra_attempts.append(mean_attempts)

    existing = pd.read_csv(paths.module15_test_attempts)
    required_methods = {
        "baseline_bank_std_jitter",
        "optimized_bank_jitter_teacher",
        "residual_cfm_student",
    }
    if required_methods - set(existing["method"].unique()):
        raise KeyError(
            f"Module-15 attempts are missing methods: {sorted(required_methods - set(existing['method'].unique()))}"
        )
    existing = existing[
        existing["row_index"].astype(int).isin(set(subset_index.tolist()))
    ].copy()
    for method in required_methods:
        subset = existing[existing["method"] == method]
        if len(subset) != pair_row_count(test_pairs):
            raise AssertionError(
                f"Existing method {method} has {len(subset)} matched rows; expected {pair_row_count(test_pairs)}"
            )

    combined = mark_unique_tiers(pd.concat([existing, *extra_attempts], ignore_index=True, sort=False))
    combined.to_csv(paths.combined_attempts, index=False, compression="gzip")
    target_summary = method_target_summary(combined)
    target_summary.to_csv(paths.target_summary, index=False)
    overall = overall_summary(combined)
    overall.to_csv(paths.overall_summary, index=False)
    statistics = all_pairwise_statistics(target_summary)
    atomic_json(paths.pairwise_statistics, statistics)

    _, profile_summary, profile_headline = profile_latent_methods(
        paths, cfg, mlp, test_pairs, means, scales, device
    )

    if state_hash(cvae) != frozen_cvae_state_before:
        raise AssertionError("Frozen CVAE changed during Module 21")
    lock = read_json(paths.pretest_lock)
    if sha256_file(paths.checkpoint) != lock["mlp_checkpoint_sha256"]:
        raise AssertionError("MLP checkpoint changed after pretest lock")
    if sha256_file(paths.selected_inference) != lock["selected_inference_sha256"]:
        raise AssertionError("MLP selected-inference file changed after pretest lock")

    target_pivot = target_summary.pivot(
        index="target", columns="method", values="requested_hit_percent_of_attempts"
    ).reindex(MOTIF_NAMES)
    tier3_pivot = target_summary.pivot(
        index="target", columns="method", values="unique_tier3_percent_of_attempts"
    ).reindex(MOTIF_NAMES)

    def mean_delta(pivot: pd.DataFrame, a: str, b: str) -> float:
        return float(np.mean(pivot[a].to_numpy(float) - pivot[b].to_numpy(float)))

    baseline_hit = target_pivot["baseline_bank_std_jitter"].to_numpy(float)
    teacher_hit = target_pivot["optimized_bank_jitter_teacher"].to_numpy(float)
    mlp_hit = target_pivot["direct_residual_mlp"].to_numpy(float)
    cfm_hit = target_pivot["residual_cfm_student"].to_numpy(float)
    teacher_gain = teacher_hit - baseline_hit
    mlp_gain = mlp_hit - baseline_hit
    cfm_gain = cfm_hit - baseline_hit
    mlp_recovery = np.divide(
        mlp_gain, teacher_gain,
        out=np.full_like(mlp_gain, np.nan), where=np.abs(teacher_gain) > 1.0e-12,
    )
    cfm_recovery = np.divide(
        cfm_gain, teacher_gain,
        out=np.full_like(cfm_gain, np.nan), where=np.abs(teacher_gain) > 1.0e-12,
    )

    headline = {
        "test_pairs_total": pair_row_count(test_pairs),
        "test_pairs_per_target": int(pair_row_count(test_pairs) // len(MOTIF_NAMES)),
        "direct_mlp_selected_alpha": mlp_alpha,
        "target_mean_selected_alpha": mean_alpha,
        "teacher_minus_baseline_requested_hit_pp": mean_delta(
            target_pivot, "optimized_bank_jitter_teacher", "baseline_bank_std_jitter"
        ),
        "cfm_minus_baseline_requested_hit_pp": mean_delta(
            target_pivot, "residual_cfm_student", "baseline_bank_std_jitter"
        ),
        "mlp_minus_baseline_requested_hit_pp": mean_delta(
            target_pivot, "direct_residual_mlp", "baseline_bank_std_jitter"
        ),
        "cfm_minus_mlp_requested_hit_pp": mean_delta(
            target_pivot, "residual_cfm_student", "direct_residual_mlp"
        ),
        "teacher_minus_baseline_unique_tier3_pp": mean_delta(
            tier3_pivot, "optimized_bank_jitter_teacher", "baseline_bank_std_jitter"
        ),
        "cfm_minus_baseline_unique_tier3_pp": mean_delta(
            tier3_pivot, "residual_cfm_student", "baseline_bank_std_jitter"
        ),
        "mlp_minus_baseline_unique_tier3_pp": mean_delta(
            tier3_pivot, "direct_residual_mlp", "baseline_bank_std_jitter"
        ),
        "cfm_minus_mlp_unique_tier3_pp": mean_delta(
            tier3_pivot, "residual_cfm_student", "direct_residual_mlp"
        ),
        "targets_mlp_beats_baseline_requested_hit": int(np.sum(mlp_gain > 0)),
        "targets_cfm_beats_baseline_requested_hit": int(np.sum(cfm_gain > 0)),
        "targets_cfm_beats_mlp_requested_hit": int(np.sum(cfm_hit > mlp_hit)),
        "mean_fraction_teacher_gain_recovered_mlp": (
            float(np.nanmean(mlp_recovery)) if np.isfinite(mlp_recovery).any() else None
        ),
        "mean_fraction_teacher_gain_recovered_cfm": (
            float(np.nanmean(cfm_recovery)) if np.isfinite(cfm_recovery).any() else None
        ),
        "mlp_test_mean_endpoint_rmse": latent_metrics["direct_residual_mlp"]["mean_endpoint_rmse"],
        "cfm_test_mean_endpoint_rmse": latent_metrics["residual_cfm_student"]["mean_endpoint_rmse"],
        "mlp_test_mean_correction_cosine": latent_metrics["direct_residual_mlp"]["mean_correction_cosine"],
        "cfm_test_mean_correction_cosine": latent_metrics["residual_cfm_student"]["mean_correction_cosine"],
        **profile_headline,
    }

    if headline["cfm_minus_mlp_requested_hit_pp"] > 0.0:
        interpretation = (
            "Residual CFM exceeds the direct residual MLP on mean requested-motif success; "
            "the flow formulation has empirical support beyond direct regression."
        )
    elif headline["cfm_minus_mlp_requested_hit_pp"] < 0.0:
        interpretation = (
            "The direct residual MLP exceeds residual CFM on mean requested-motif success; "
            "the manuscript should emphasize optimizer-residual distillation rather than "
            "claiming that flow matching is uniquely necessary."
        )
    else:
        interpretation = (
            "Residual CFM and the direct residual MLP tie on mean requested-motif success; "
            "efficiency and secondary metrics determine the preferred method."
        )

    final = {
        "status": "PASS",
        "module": "MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1",
        "created_utc": utc_now(),
        "scientific_question": (
            "Does residual conditional flow matching outperform a simple direct conditional "
            "regressor trained on the same optimizer-induced latent residual pairs?"
        ),
        "selection_protocol": {
            "checkpoint_selection": "validation residual MSE only",
            "blend_selection": "validation teacher-endpoint RMSE only",
            "test_opened_after_pretest_lock": True,
            "test_used_for_training_or_selection": False,
        },
        "frozen_components": {
            "cvae_retrained": False,
            "decoder_tuned": False,
            "ranker_retrained": False,
            "teacher_rerun": False,
            "residual_cfm_retrained": False,
            "cvae_checkpoint": str(cvae_checkpoint),
            "cvae_checkpoint_sha256": sha256_file(cvae_checkpoint),
        },
        "permanent_split_graph_overlap": overlap,
        "latent_recovery": latent_metrics,
        "headline": headline,
        "interpretation": interpretation,
        "pairwise_target_statistics": statistics,
        "latent_inference_profiling": profile_headline,
        "external_baseline_evaluation_performed": False,
    }
    atomic_json(paths.final_summary, final)
    write_readme(paths, cfg, final)
    copy_code_snapshot(paths)
    manifest = build_manifest(paths, cfg, final)
    atomic_json(paths.manifest, manifest)
    print_primary_results(final, target_summary, overall)
    return final


def report_existing(paths: Paths) -> None:
    require_file(paths.final_summary, "Module-21 final summary")
    require_file(paths.target_summary, "Module-21 target summary")
    require_file(paths.overall_summary, "Module-21 overall summary")
    final = read_json(paths.final_summary)
    target_summary = pd.read_csv(paths.target_summary)
    overall = pd.read_csv(paths.overall_summary)
    print_primary_results(final, target_summary, overall)


def self_test() -> None:
    cfg = Config(
        hidden_dim=32,
        residual_blocks=2,
        dropout=0.0,
        batch_size=16,
        max_steps=2,
        validation_interval=1,
        early_stopping_patience=2,
        require_cuda=False,
    )
    model = DirectConditionalResidualMLP(cfg)
    base = torch.randn(7, LATENT_DIM)
    target = torch.arange(7) % len(MOTIF_NAMES)
    output = model(base, target)
    assert output.shape == base.shape
    flow_cfg = {"hidden_dim": 32, "depth": 2, "dropout": 0.0, "time_embedding_dim": 8}
    flow = ResidualConditionalFlow(flow_cfg)
    velocity = flow(torch.zeros_like(base), torch.rand(7), base, target)
    assert velocity.shape == base.shape
    fake_pairs = {
        "z_base": np.zeros((20, LATENT_DIM), dtype=np.float32),
        "z_optimized": np.ones((20, LATENT_DIM), dtype=np.float32),
        "target_idx": np.repeat(np.arange(10), 2).astype(np.int64),
    }
    # Regression test for the production failure fixed in V2: dictionaries count
    # NPZ arrays, whereas pair_row_count counts row-aligned molecular pairs.
    assert len(fake_pairs) == 3
    assert pair_row_count(fake_pairs) == 20
    production_shape_mock = dict(fake_pairs)
    for key_index in range(10):
        production_shape_mock[f"metadata_{key_index}"] = np.asarray(key_index)
    assert len(production_shape_mock) == 13
    assert pair_row_count(production_shape_mock) == 20
    scales = np.ones((10, LATENT_DIM), dtype=np.float32)
    endpoint = endpoint_from_residual(
        fake_pairs, np.ones((20, LATENT_DIM), dtype=np.float32), scales, 1.0
    )
    metrics = latent_recovery_metrics(fake_pairs, endpoint, scales)
    assert abs(metrics["mean_endpoint_rmse"]) < 1.0e-8
    print("MODULE21 synthetic self-test: PASS")


def run(cfg: Config, stage: str) -> None:
    if stage == "self-test":
        self_test()
        return

    mount_drive()
    paths = resolve_paths(cfg)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    if paths.failure.exists():
        paths.failure.unlink()

    inputs = validate_inputs(paths, stage)
    print("=" * 120)
    print("MODULE 21 — DIRECT CONDITIONAL RESIDUAL-MLP BASELINE")
    print("=" * 120)
    print("Root:", paths.root)
    print("Output:", paths.output_dir)
    print("CVAE retrained: NO")
    print("Decoder tuned: NO")
    print("Ranker retrained: NO")
    print("Teacher optimization rerun: NO")
    print("Residual CFM retrained: NO")
    print("TEST used for training/selection: NO")

    if stage in {"all", "train"}:
        prepare_training_and_lock(paths, cfg, inputs)
    if stage in {"all", "test"}:
        run_locked_test(paths, cfg, inputs)
    if stage == "report":
        report_existing(paths)

    print("\n" + "=" * 120)
    print("MODULE 21 COMPLETE: PASS")
    print("=" * 120)
    print("Output:", paths.output_dir)
    if paths.final_summary.is_file():
        print("Final summary:", paths.final_summary)
    if paths.manifest.is_file():
        print("Manifest:", paths.manifest)
    print("=" * 120)


# ==================================================================================================
# 13. COLAB-SAFE CLI
# ==================================================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Direct conditional residual-MLP baseline for the frozen multi-motif pipeline."
    )
    parser.add_argument("--stage", choices=("all", "train", "test", "report", "self-test"), default="all")
    parser.add_argument("--root", default=str(default_root()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-name", default="MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--residual-blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--validation-interval", type=int, default=250)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--test-per-target", type=int, default=5000)
    parser.add_argument("--test-subset-seed", type=int, default=421337)
    parser.add_argument("--decode-mean-residual", action="store_true")
    parser.add_argument("--profile-sizes", nargs="+", default=["100", "1000", "10000", "50000"])
    parser.add_argument("--profile-repeats", type=int, default=3)
    parser.add_argument("--profile-warmups", type=int, default=1)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-redecode", action="store_true")

    # Jupyter/Colab injects: -f /path/to/kernel.json. Strip only that pair.
    argv = list(sys.argv[1:])
    cleaned: List[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "-f" and index + 1 < len(argv):
            index += 2
            continue
        cleaned.append(argv[index])
        index += 1
    return parser.parse_args(cleaned)


def config_from_args(args: argparse.Namespace) -> Config:
    if args.hidden_dim <= 0 or args.residual_blocks <= 0:
        raise ValueError("hidden_dim and residual_blocks must be positive")
    if args.batch_size <= 0 or args.max_steps <= 0:
        raise ValueError("batch_size and max_steps must be positive")
    if args.test_per_target < 0:
        raise ValueError("test_per_target must be >= 0")
    return Config(
        seed=int(args.seed),
        root=str(args.root),
        output_name=str(args.output_name),
        hidden_dim=int(args.hidden_dim),
        residual_blocks=int(args.residual_blocks),
        dropout=float(args.dropout),
        batch_size=int(args.batch_size),
        max_steps=int(args.max_steps),
        validation_interval=int(args.validation_interval),
        early_stopping_patience=int(args.early_stopping_patience),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        test_per_target=int(args.test_per_target),
        test_subset_seed=int(args.test_subset_seed),
        decode_mean_residual=bool(args.decode_mean_residual),
        profile_sizes=parse_int_tuple(args.profile_sizes),
        profile_repeats=int(args.profile_repeats),
        profile_warmups=int(args.profile_warmups),
        require_cuda=not bool(args.allow_cpu),
        force_retrain=bool(args.force_retrain),
        force_redecode=bool(args.force_redecode),
    )


if __name__ == "__main__":
    args = parse_args()
    cfg = config_from_args(args)
    try:
        run(cfg, args.stage)
    except Exception as exc:
        try:
            paths = resolve_paths(cfg)
            paths.output_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(
                paths.failure,
                {
                    "status": "FAILED_RESUMABLE",
                    "module": "MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "created_utc": utc_now(),
                },
            )
        except Exception:
            pass
        raise
