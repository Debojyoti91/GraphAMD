# -*- coding: utf-8 -*-
"""
Module 14 — Optimized bank-jitter teacher for residual-CFM distillation.

Purpose
-------
Construct the scientifically required teacher stage before residual CFM:

    frozen train posterior banks
        -> bank_std_jitter_s0p15 baseline
        -> frozen latent Tier-3 ranker ensemble
        -> bounded direct latent optimization
        -> paired optimized-jitter teacher targets

Scientific contract
-------------------
- Package v1.0.0 is consumed read-only.
- CVAE checkpoint, decoder, and Module-11 anchor are frozen.
- Ranker training uses TRAIN generated outcomes only.
- Ranker checkpoint selection uses VALIDATION generated outcomes only.
- The optimization rule is written and locked before TEST latent banks are loaded.
- TEST is evaluated once after locking.
- No scaffold-family split is introduced; the permanent original molecule-disjoint
  train/validation/test split is preserved exactly.
- The previous plain-CFM experiment is not used and is not deleted.
- This module does not modify or version-bump the package.

Outputs include deterministic TRAIN/VALIDATION/TEST paired teacher files required
by the next residual-CFM module.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def install_if_missing(package: str, import_name: Optional[str] = None) -> None:
    import importlib.util
    if importlib.util.find_spec(import_name or package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])


install_if_missing("rdkit", "rdkit")
install_if_missing("pytest", "pytest")
install_if_missing("pandas", "pandas")
install_if_missing("scikit-learn", "sklearn")
install_if_missing("scipy", "scipy")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception:
    pass


# =====================================================================================================================
# 1. Frozen paths and configuration
# =====================================================================================================================
BASE = Path("/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL")
PACKAGE_ROOT = BASE / "MULTIMOTIF_GENERATOR_PACKAGE"
PACKAGE_SRC = PACKAGE_ROOT / "src"
PACKAGE_DIR = PACKAGE_SRC / "multimotif_generator"
TEST_DIR = PACKAGE_ROOT / "tests"
VERSION_PATH = PACKAGE_DIR / "version.py"
PYPROJECT_PATH = PACKAGE_ROOT / "pyproject.toml"

GRAPH_NPZ = BASE / "MULTIMOTIF_PACKAGE_PREPROCESSING_V1" / "PREPROCESSING_graph_arrays.npz"
PRODUCTION_TRAINING_DIR = BASE / "MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1" / "seed_42"
CHECKPOINT_DIR = PRODUCTION_TRAINING_DIR / "model_checkpoints"
LEGACY_BEST_CHECKPOINT = CHECKPOINT_DIR / "cvae_only_best_validation_checkpoint.pt"
TRAINING_MANIFEST = PRODUCTION_TRAINING_DIR / "CVAE_ONLY_production_manifest.json"
SELECTED_DECODER_CONFIG = PACKAGE_ROOT / "artifacts" / "decoder_calibration_v1" / "SELECTED_DECODER_CONFIG.json"
BASELINE_FREEZE = PACKAGE_ROOT / "artifacts" / "baseline_generation_v1" / "PACKAGE_BASELINE_GENERATION_V1_FREEZE_MANIFEST.json"
PACKAGED_ANCHOR_CONFIG = (
    PACKAGE_ROOT / "artifacts" / "latent_sampling_v1" / "module11_anchor_sampling"
    / "MODULE11_SELECTED_ANCHOR_CONFIG.json"
)
FINAL_RELEASE_MANIFEST = PACKAGE_ROOT / "artifacts" / "final_release_v1" / "PACKAGE_V1_FINAL_RELEASE_MANIFEST.json"

BASELINE_DIR = BASE / "MULTIMOTIF_BASELINE_GENERATION_EVALUATION_V1" / "seed_42"
LATENT_BANK_DIR = BASELINE_DIR / "latent_banks"
TRAIN_BANK_PATH = LATENT_BANK_DIR / "CVAE_ONLY_train_condition_latent_bank.npz"
VALIDATION_BANK_PATH = LATENT_BANK_DIR / "CVAE_ONLY_validation_condition_latent_bank.npz"
TEST_BANK_PATH = LATENT_BANK_DIR / "CVAE_ONLY_test_condition_latent_bank.npz"

OUTPUT_ROOT = BASE / "MULTIMOTIF_MODULE14_OPTIMIZED_BANK_JITTER_TEACHER_V1"
OUTPUT_DIR = OUTPUT_ROOT / "seed_42"
CACHE_DIR = OUTPUT_DIR / "cache"
RANKER_DIR = OUTPUT_DIR / "ranker_ensemble"
RUN_CONFIG_PATH = OUTPUT_DIR / "MODULE14_RUN_CONFIG.json"
LOCK_PATH = OUTPUT_DIR / "MODULE14_OPTIMIZATION_RULE_LOCK_PRETEST.json"
SUMMARY_PATH = OUTPUT_DIR / "MODULE14_OPTIMIZED_BANK_JITTER_FINAL_SUMMARY.json"
MANIFEST_PATH = OUTPUT_DIR / "MODULE14_MANIFEST.json"
REPRO_DIR = BASE / "MULTIMOTIF_MODULE14_OPTIMIZED_BANK_JITTER_TEACHER_V1_REPRODUCTION"
REPRO_MANIFEST = REPRO_DIR / "MODULE14_reproduction_manifest.json"

EXPECTED_PACKAGE_VERSION = "1.0.0"
EXPECTED_MODEL_FAMILY = "CVAE_ONLY"
EXPECTED_ARCHITECTURE_SHA256 = "8931d4cf7bd4fb8ed2727e22e9760e52c5353056caa179f9004f3a8c89bffd2d"
EXPECTED_PARAMETER_COUNT = 8_865_769
EXPECTED_SELECTED_DECODER = {
    "threshold": 0.50,
    "decode_mode": "patched_arom1_ringfirst",
    "budget_mode": "atom_count",
    "budget_multiplier": 1.00,
}
EXPECTED_ANCHOR_LABEL = "bank_std_jitter_s0p15"
EXPECTED_ANCHOR_MODE = "bank_std_jitter"
EXPECTED_ANCHOR_SCALE = 0.15
LATENT_DIM = 128

MOTIF_NAMES: Tuple[str, ...] = (
    "aromatic_n", "pyridine", "pyrimidine", "diazine", "triazine",
    "azole", "n_rich", "strict_n_rich", "n_rich_diazine", "fused_aza",
)
ATOM_TYPES: Tuple[str, ...] = (
    "PAD", "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "UNK",
)
BOND_CHANNELS: Tuple[str, ...] = ("NO_BOND", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
CLASSIFICATION_HEADS: Tuple[str, ...] = (
    "valid", "tier1", "novel", "quality", "scaffold_novel", "tier3",
)


@dataclass(frozen=True)
class Module14Config:
    seed: int = 42
    max_bank_rows_per_target: int = 12_000
    train_outcomes_per_target: int = 5_000
    validation_outcomes_per_target: int = 1_000
    teacher_pairs_train_per_target: int = 5_000
    teacher_pairs_validation_per_target: int = 2_000
    teacher_pairs_test_per_target: int = 5_000
    outcome_neighborhood_scales: Tuple[float, ...] = (0.0, 0.025, 0.05, 0.075, 0.10)
    candidate_count: int = 16
    candidate_local_scales: Tuple[float, ...] = (0.025, 0.05, 0.075, 0.10)
    minimum_bank_std: float = 1.0e-4
    max_correction_rms: float = 0.10
    gradient_refine: bool = True
    gradient_steps: int = 8
    gradient_step_size: float = 0.025
    ensemble_size: int = 3
    ranker_hidden_dim: int = 384
    ranker_layers: int = 4
    ranker_condition_dim: int = 48
    ranker_dropout: float = 0.10
    ranker_batch_size: int = 512
    ranker_epochs: int = 60
    ranker_patience: int = 10
    ranker_lr: float = 2.0e-4
    ranker_weight_decay: float = 1.0e-5
    ranker_grad_clip: float = 5.0
    uncertainty_penalty: float = 0.15
    correction_penalty_weight: float = 0.25
    utility_valid_weight: float = 0.35
    utility_tier1_weight: float = 0.75
    utility_novel_weight: float = 0.50
    utility_quality_weight: float = 0.75
    utility_scaffold_weight: float = 0.40
    utility_tier3_weight: float = 4.00
    utility_qed_weight: float = 0.75
    min_qed: float = 0.25
    decode_batch_size: int = 256
    require_cuda: bool = True
    resume: bool = True


CFG = Module14Config()


# =====================================================================================================================
# 2. General helpers
# =====================================================================================================================
def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    """Recursively convert scientific/Python objects to strict JSON values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        return json_ready(tensor.item() if tensor.numel() == 1 else tensor.tolist())
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, type):
        return value.__name__
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # Fail-safe for path-like and other descriptive metadata objects.
    if hasattr(value, "__fspath__"):
        return os.fspath(value)
    return str(value)


def canonical_json_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        json_ready(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            json_ready(payload),
            indent=2,
            sort_keys=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def torch_load(path: Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def parse_package_version() -> str:
    text = VERSION_PATH.read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not match:
        raise RuntimeError(f"Could not parse package version from {VERSION_PATH}")
    return match.group(1)


def package_invariant_sha256() -> str:
    digest = hashlib.sha256()
    paths: List[Path] = []
    for path in PACKAGE_ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(PACKAGE_ROOT)
        if any(part in {"__pycache__", ".pytest_cache"} for part in relative.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        paths.append(path)
    for path in sorted(paths, key=lambda item: str(item.relative_to(PACKAGE_ROOT))):
        relative = str(path.relative_to(PACKAGE_ROOT))
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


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


def stable_molecule_id(smiles: str) -> str:
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:20]


def run_package_tests(label: str) -> Dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PACKAGE_SRC) + os.pathsep + environment.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(TEST_DIR), "-q"],
        cwd=str(PACKAGE_ROOT), env=environment, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    print(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f"Package tests failed {label}")
    return {"status": "PASS", "label": label, "stdout": result.stdout}


def load_package_modules():
    source = str(PACKAGE_SRC)
    if source not in sys.path:
        sys.path.insert(0, source)
    for name in list(sys.modules):
        if name == "multimotif_generator" or name.startswith("multimotif_generator."):
            del sys.modules[name]
    interface = importlib.import_module("multimotif_generator.pytorch_interface")
    model_module = importlib.import_module("multimotif_generator.cvae_model")
    decoder_module = importlib.import_module("multimotif_generator.patched_decoder")
    calibration_module = importlib.import_module("multimotif_generator.decoder_calibration")
    preprocessing_module = importlib.import_module("multimotif_generator.preprocessing")
    motif_prior_module = importlib.import_module("multimotif_generator.motif_prior")
    anchor_sampling_module = importlib.import_module("multimotif_generator.anchor_sampling")
    return (
        interface, model_module, decoder_module, calibration_module,
        preprocessing_module, motif_prior_module, anchor_sampling_module,
    )


def _optional_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_finite_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def checkpoint_epoch(payload: Mapping[str, Any]) -> int:
    """Return the epoch represented by the saved model weights."""
    for key in ("completed_epoch", "selected_best_epoch", "epoch"):
        value = _optional_int(payload.get(key))
        if value is not None and value >= 0:
            return value
    raise RuntimeError(
        "Checkpoint does not record the epoch represented by its model_state_dict "
        "(expected completed_epoch, selected_best_epoch, or epoch)."
    )


def checkpoint_best_validation_epoch(payload: Mapping[str, Any]) -> int:
    value = _optional_int(payload.get("best_validation_epoch"))
    return checkpoint_epoch(payload) if value is None else value


def inspect_cvae_checkpoint(path: Path) -> Dict[str, Any]:
    payload = torch_load(path, "cpu")
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"Checkpoint is not a mapping: {path}")
    if payload.get("model_family") != EXPECTED_MODEL_FAMILY:
        raise RuntimeError(
            f"Checkpoint model family mismatch for {path}: {payload.get('model_family')!r}"
        )
    if payload.get("architecture_sha256") != EXPECTED_ARCHITECTURE_SHA256:
        raise RuntimeError(f"Checkpoint architecture hash mismatch: {path}")
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise RuntimeError(f"Checkpoint lacks a non-empty model_state_dict: {path}")

    represented_epoch = checkpoint_epoch(payload)
    best_epoch = checkpoint_best_validation_epoch(payload)
    validation_loss = _optional_finite_float(
        payload.get("best_validation_loss", payload.get("validation_loss"))
    )
    return {
        "path": path.resolve(),
        "sha256": sha256_file(path),
        "payload": payload,
        "represented_epoch": represented_epoch,
        "best_validation_epoch": best_epoch,
        "best_validation_loss": validation_loss,
        "contains_best_validation_weights": represented_epoch == best_epoch,
    }


def resolve_selected_cvae_checkpoint(
    release: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Resolve the frozen production checkpoint without hard-coding a filename or epoch.

    Selection priority:
      1. package-v1 release checkpoint SHA256 (authoritative package identity);
      2. production-training manifest best-validation checkpoint SHA256;
      3. minimum recorded validation loss among checkpoints whose saved weights are
         from their own best-validation epoch.

    Paths in manifests may become stale after Drive moves, so hashes are matched
    against every checkpoint file in the production checkpoint directory.
    """
    production = release.get("production_pipeline", {})
    if not isinstance(production, Mapping):
        production = {}

    release_path_text = str(production.get("cvae_checkpoint", "")).strip()
    release_sha = str(production.get("cvae_checkpoint_sha256", "")).strip().lower()
    release_epoch = _optional_int(production.get("cvae_checkpoint_epoch"))

    training_manifest: Dict[str, Any] = {}
    training_best: Mapping[str, Any] = {}
    if TRAINING_MANIFEST.is_file():
        training_manifest = read_json(TRAINING_MANIFEST)
        if training_manifest.get("status") not in (None, "PASS"):
            raise RuntimeError(f"Production training manifest is not PASS: {TRAINING_MANIFEST}")
        candidate = training_manifest.get("best_validation", {})
        if isinstance(candidate, Mapping):
            training_best = candidate

    training_path_text = str(training_best.get("checkpoint", "")).strip()
    training_sha = str(training_best.get("checkpoint_sha256", "")).strip().lower()
    training_epoch = _optional_int(training_best.get("epoch"))
    training_loss = _optional_finite_float(training_best.get("total_loss"))

    if release_sha and training_sha and release_sha != training_sha:
        raise RuntimeError(
            "Package release and production-training manifests identify different "
            "best CVAE checkpoints. Refusing to choose silently."
        )

    candidate_paths: List[Path] = []
    for value in (release_path_text, training_path_text):
        if value:
            candidate_paths.append(Path(value))
    candidate_paths.append(LEGACY_BEST_CHECKPOINT)
    if CHECKPOINT_DIR.is_dir():
        candidate_paths.extend(sorted(CHECKPOINT_DIR.glob("*.pt")))
        candidate_paths.extend(sorted(CHECKPOINT_DIR.glob("*.pth")))
        candidate_paths.extend(sorted(CHECKPOINT_DIR.glob("*.ckpt")))

    unique_existing: List[Path] = []
    seen: set[str] = set()
    for path in candidate_paths:
        try:
            resolved = path.expanduser().resolve()
        except Exception:
            resolved = path.expanduser()
        key = str(resolved)
        if key in seen or not resolved.is_file():
            continue
        seen.add(key)
        unique_existing.append(resolved)

    if not unique_existing:
        raise FileNotFoundError(
            "No CVAE checkpoint candidates were found under "
            f"{CHECKPOINT_DIR} or the package/training manifests."
        )

    inspected: List[Dict[str, Any]] = []
    rejected: List[str] = []
    for path in unique_existing:
        try:
            inspected.append(inspect_cvae_checkpoint(path))
        except Exception as exc:
            rejected.append(f"{path}: {type(exc).__name__}: {exc}")

    if not inspected:
        raise RuntimeError(
            "No valid CVAE checkpoint candidate survived identity validation.\n"
            + "\n".join(rejected)
        )

    authoritative_sha = release_sha or training_sha
    if authoritative_sha:
        matching = [item for item in inspected if item["sha256"].lower() == authoritative_sha]
        if not matching:
            available = "\n".join(
                f"  {item['sha256']}  {item['path']}" for item in inspected
            )
            raise RuntimeError(
                "The checkpoint hash frozen by the package/training manifest was not found.\n"
                f"Expected SHA256: {authoritative_sha}\nAvailable valid checkpoints:\n{available}"
            )
        selected = sorted(matching, key=lambda item: str(item["path"]))[0]
        selection_source = (
            "package_release_manifest_sha256" if release_sha
            else "production_training_manifest_sha256"
        )
    else:
        eligible = [
            item for item in inspected
            if item["contains_best_validation_weights"]
            and item["best_validation_loss"] is not None
        ]
        if not eligible:
            raise RuntimeError(
                "No authoritative checkpoint hash was available and no candidate "
                "could be proven to contain best-validation weights."
            )
        selected = min(
            eligible,
            key=lambda item: (
                float(item["best_validation_loss"]),
                int(item["represented_epoch"]),
                str(item["path"]),
            ),
        )
        selection_source = "dynamic_minimum_best_validation_loss"

    if not selected["contains_best_validation_weights"]:
        raise RuntimeError(
            "The authoritative checkpoint does not contain weights from its recorded "
            "best-validation epoch. This usually means a last/resume checkpoint was "
            "mistakenly frozen as production."
        )

    selected_epoch = int(selected["represented_epoch"])
    selected_loss = selected["best_validation_loss"]
    if release_epoch is not None and selected_epoch != release_epoch:
        raise RuntimeError(
            f"Release manifest epoch {release_epoch} does not match selected checkpoint "
            f"epoch {selected_epoch}."
        )
    if training_epoch is not None and selected_epoch != training_epoch:
        raise RuntimeError(
            f"Training manifest best epoch {training_epoch} does not match selected "
            f"checkpoint epoch {selected_epoch}."
        )
    if (
        training_loss is not None
        and selected_loss is not None
        and abs(float(selected_loss) - float(training_loss)) > 1.0e-12
    ):
        raise RuntimeError(
            "Training manifest best-validation loss does not match the selected checkpoint."
        )

    return {
        **selected,
        "selection_source": selection_source,
        "release_manifest_sha256": release_sha or None,
        "training_manifest_sha256": training_sha or None,
        "training_manifest_path": str(TRAINING_MANIFEST) if TRAINING_MANIFEST.is_file() else None,
        "rejected_candidates": rejected,
        "valid_candidate_count": len(inspected),
    }


def initialize_run_config(input_hashes: Mapping[str, str]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "module": "MODULE14_OPTIMIZED_BANK_JITTER_TEACHER_V1",
        "config": asdict(CFG),
        "input_hashes": dict(input_hashes),
        "package_version": EXPECTED_PACKAGE_VERSION,
        "model_family": EXPECTED_MODEL_FAMILY,
        "decoder": EXPECTED_SELECTED_DECODER,
        "baseline_anchor": EXPECTED_ANCHOR_LABEL,
        "scaffold_family_split_applied": False,
    }
    payload["config_sha256"] = canonical_json_hash(payload)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RANKER_DIR.mkdir(parents=True, exist_ok=True)
    if RUN_CONFIG_PATH.exists():
        existing = read_json(RUN_CONFIG_PATH)
        if existing.get("config_sha256") != payload["config_sha256"]:
            raise RuntimeError(
                "Existing Module-14 output directory was created with a different configuration. "
                "Move or rename the old output directory before running the new configuration."
            )
    else:
        atomic_json(RUN_CONFIG_PATH, payload)
    return payload


# =====================================================================================================================
# 3. Frozen input verification
# =====================================================================================================================
def verify_selected_decoder(payload: Mapping[str, Any]) -> Dict[str, Any]:
    if payload.get("status") != "PASS":
        raise RuntimeError("Selected decoder configuration is not PASS")
    selected = dict(payload.get("selected_setting", {}))
    for key, expected in EXPECTED_SELECTED_DECODER.items():
        actual = selected.get(key)
        if isinstance(expected, float):
            if abs(float(actual) - expected) > 1.0e-12:
                raise RuntimeError(f"Decoder mismatch: {key}={actual}, expected {expected}")
        elif actual != expected:
            raise RuntimeError(f"Decoder mismatch: {key}={actual}, expected {expected}")
    return selected


def verify_inputs() -> Dict[str, Any]:
    required = [
        PACKAGE_ROOT, PACKAGE_SRC, PACKAGE_DIR, TEST_DIR, VERSION_PATH, PYPROJECT_PATH,
        GRAPH_NPZ, CHECKPOINT_DIR, SELECTED_DECODER_CONFIG, BASELINE_FREEZE,
        PACKAGED_ANCHOR_CONFIG, FINAL_RELEASE_MANIFEST, TRAIN_BANK_PATH,
        VALIDATION_BANK_PATH, TEST_BANK_PATH,
        PACKAGE_DIR / "cvae_model.py", PACKAGE_DIR / "patched_decoder.py",
        PACKAGE_DIR / "decoder_calibration.py", PACKAGE_DIR / "preprocessing.py",
        PACKAGE_DIR / "motif_prior.py", PACKAGE_DIR / "anchor_sampling.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required Module-14 input(s):\n" + "\n".join(missing))

    version = parse_package_version()
    if version != EXPECTED_PACKAGE_VERSION:
        raise RuntimeError(f"Package version {version} != {EXPECTED_PACKAGE_VERSION}")

    release = read_json(FINAL_RELEASE_MANIFEST)
    if release.get("status") != "PASS" or release.get("package_version") != EXPECTED_PACKAGE_VERSION:
        raise RuntimeError("Package v1.0.0 release manifest is not PASS")

    checkpoint_selection = resolve_selected_cvae_checkpoint(release)
    checkpoint_path = Path(checkpoint_selection["path"])
    checkpoint = checkpoint_selection["payload"]
    checkpoint_sha = str(checkpoint_selection["sha256"])
    checkpoint_epoch_value = int(checkpoint_selection["represented_epoch"])

    decoder = verify_selected_decoder(read_json(SELECTED_DECODER_CONFIG))
    anchor = read_json(PACKAGED_ANCHOR_CONFIG)
    selected_anchor = anchor.get("selected_global_setting", {})
    if anchor.get("status") != "PASS":
        raise RuntimeError("Packaged anchor config is not PASS")
    if selected_anchor.get("label") != EXPECTED_ANCHOR_LABEL:
        raise RuntimeError("Unexpected packaged anchor label")
    if selected_anchor.get("mode") != EXPECTED_ANCHOR_MODE:
        raise RuntimeError("Unexpected packaged anchor mode")
    if abs(float(selected_anchor.get("jitter_scale")) - EXPECTED_ANCHOR_SCALE) > 1.0e-12:
        raise RuntimeError("Unexpected packaged anchor scale")

    baseline_freeze = read_json(BASELINE_FREEZE)
    if baseline_freeze.get("status") != "PASS":
        raise RuntimeError("Baseline latent-bank freeze manifest is not PASS")
    frozen_banks = baseline_freeze.get("latent_banks", {})
    for split_name, expected_path in (("train", TRAIN_BANK_PATH), ("validation", VALIDATION_BANK_PATH), ("test", TEST_BANK_PATH)):
        if split_name not in frozen_banks:
            raise RuntimeError(f"Baseline freeze manifest lacks {split_name} latent bank")
        recorded_path = Path(str(frozen_banks[split_name].get("path", "")))
        if recorded_path.resolve() != expected_path.resolve():
            raise RuntimeError(f"Frozen {split_name} latent-bank path mismatch: {recorded_path}")
    train_bank_sha = sha256_file(TRAIN_BANK_PATH)
    validation_bank_sha = sha256_file(VALIDATION_BANK_PATH)
    if frozen_banks["train"].get("sha256") and train_bank_sha != frozen_banks["train"]["sha256"]:
        raise RuntimeError("Frozen TRAIN latent-bank SHA256 mismatch")
    if frozen_banks["validation"].get("sha256") and validation_bank_sha != frozen_banks["validation"]["sha256"]:
        raise RuntimeError("Frozen VALIDATION latent-bank SHA256 mismatch")
    expected_test_bank_sha = str(frozen_banks["test"].get("sha256", ""))
    if not expected_test_bank_sha:
        raise RuntimeError("Frozen TEST latent-bank SHA256 is missing")

    input_hashes = {
        "graph_npz": sha256_file(GRAPH_NPZ),
        "checkpoint": checkpoint_sha,
        "decoder_config": sha256_file(SELECTED_DECODER_CONFIG),
        "anchor_config": sha256_file(PACKAGED_ANCHOR_CONFIG),
        "release_manifest": sha256_file(FINAL_RELEASE_MANIFEST),
        "baseline_freeze_manifest": sha256_file(BASELINE_FREEZE),
        "train_bank": train_bank_sha,
        "validation_bank": validation_bank_sha,
        "test_bank_expected_from_freeze": expected_test_bank_sha,
    }

    return {
        "version": version,
        "release": release,
        "decoder": decoder,
        "anchor": anchor,
        "checkpoint": checkpoint,
        "checkpoint_path": checkpoint_path,
        "checkpoint_epoch": checkpoint_epoch_value,
        "checkpoint_best_validation_loss": checkpoint_selection["best_validation_loss"],
        "checkpoint_selection_source": checkpoint_selection["selection_source"],
        "checkpoint_selection": {
            key: value for key, value in checkpoint_selection.items()
            if key != "payload"
        },
        "input_hashes": input_hashes,
        "expected_test_bank_sha256": expected_test_bank_sha,
        "package_hash_before": package_invariant_sha256(),
    }


def verify_bank(bank: Mapping[str, np.ndarray], split: str) -> None:
    required = {"z_mean", "z_logvar", "graph_indices", "target_indices", "motif_names"}
    if not required.issubset(bank):
        raise RuntimeError(f"{split} latent bank lacks arrays: {sorted(required - set(bank))}")
    if bank["z_mean"].ndim != 2 or bank["z_mean"].shape[1] != LATENT_DIM:
        raise RuntimeError(f"{split} z_mean has unexpected shape {bank['z_mean'].shape}")
    if bank["z_logvar"].shape != bank["z_mean"].shape:
        raise RuntimeError(f"{split} z_logvar shape mismatch")
    if len(bank["graph_indices"]) != len(bank["z_mean"]):
        raise RuntimeError(f"{split} graph-index length mismatch")
    if len(bank["target_indices"]) != len(bank["z_mean"]):
        raise RuntimeError(f"{split} target-index length mismatch")
    motif_names = tuple(str(value) for value in bank["motif_names"].tolist())
    if motif_names != MOTIF_NAMES:
        raise RuntimeError(f"{split} motif order mismatch: {motif_names}")


# =====================================================================================================================
# 4. Frozen model and chemistry
# =====================================================================================================================
def instantiate_model(model_module, checkpoint: Mapping[str, Any], device: torch.device):
    config = model_module.CVAEConfig()
    model = model_module.OriginalCVAEOnlyBundle(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    architecture_hash = model_module.architecture_sha256(model, config)
    parameter_count = model_module.parameter_count(model)
    if architecture_hash != EXPECTED_ARCHITECTURE_SHA256:
        raise RuntimeError(f"Architecture hash mismatch: {architecture_hash}")
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"Parameter count mismatch: {parameter_count}")
    return model, architecture_hash, parameter_count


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


def build_reference(graphs) -> Dict[str, Any]:
    print("Building exact source-molecule and Murcko-scaffold references...")
    source_smiles = {str(value) for value in graphs.graph_key_smiles}
    source_scaffolds: set[str] = set()
    for index, smiles in enumerate(graphs.graph_key_smiles):
        if index and index % 10_000 == 0:
            print(f"  processed {index:,}/{len(graphs.graph_key_smiles):,} source molecules")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            continue
        scaffold = scaffold_smiles(molecule)
        if scaffold:
            source_scaffolds.add(scaffold)
    return {"source_smiles": source_smiles, "source_scaffolds": source_scaffolds}


def empty_score(reason: str) -> Dict[str, Any]:
    return {
        "decode_reason": reason, "smiles": "", "scaffold": "",
        "valid": 0.0, "tier1": 0.0, "novel": 0.0, "quality": 0.0,
        "scaffold_novel": 0.0, "tier3": 0.0, "qed": 0.0,
        "MW": np.nan, "LogP": np.nan, "HBD": np.nan, "HBA": np.nan,
    }


def score_decoded_molecule(
    molecule: Optional[Chem.Mol], reason: str, target: str,
    reference: Mapping[str, Any], decoder_module, preprocessing_module,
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
        descriptors["MW"] <= 500.0 and descriptors["LogP"] <= 5.0
        and descriptors["HBD"] <= 5.0 and descriptors["HBA"] <= 10.0
    )
    quality = bool(ro5 and descriptors["qed"] >= CFG.min_qed)
    tier3 = bool(target_hit and exact_novel and quality)
    return {
        "decode_reason": str(reason), "smiles": smiles,
        "scaffold": scaffold or "", "valid": 1.0,
        "tier1": float(target_hit), "novel": float(exact_novel),
        "quality": float(quality), "scaffold_novel": float(scaffold_novel),
        "tier3": float(tier3), **descriptors,
    }


def decode_latents(
    *, z: np.ndarray, target_idx: np.ndarray, anchor_graph_index: np.ndarray,
    anchor_molecule_id: np.ndarray, anchor_smiles: np.ndarray, split: str, method: str,
    model, device: torch.device, selected_decoder: Mapping[str, Any],
    reference: Mapping[str, Any], decoder_module, calibration_module, preprocessing_module,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    decoder_config = decoder_module.PatchedDecoderConfig(
        threshold=float(selected_decoder["threshold"])
    )
    unknown_index = ATOM_TYPES.index("UNK")
    for start in range(0, len(z), CFG.decode_batch_size):
        end = min(start + CFG.decode_batch_size, len(z))
        conditions = np.zeros((end - start, len(MOTIF_NAMES)), dtype=np.float32)
        conditions[np.arange(end - start), target_idx[start:end]] = 1.0
        with torch.inference_mode():
            adjacency_logits, feature_logits = model.decoder(
                torch.from_numpy(z[start:end].astype(np.float32)).to(device),
                torch.from_numpy(conditions).to(device),
            )
            adjacency_probability = torch.softmax(adjacency_logits, dim=-1).cpu().numpy()
            feature_probability = torch.softmax(feature_logits, dim=-1).cpu().numpy()
        for local in range(end - start):
            global_index = start + local
            budget_k = calibration_module.estimate_bond_budget(
                mode=str(selected_decoder["budget_mode"]),
                multiplier=float(selected_decoder["budget_multiplier"]),
                adjacency_probability=adjacency_probability[local],
                feature_probability=feature_probability[local],
                threshold=float(selected_decoder["threshold"]),
                pad_index=0, unknown_index=unknown_index,
            )
            molecule, reason, _, stats = calibration_module.decode_graph_probabilities_with_budget(
                adjacency_probability[local], feature_probability[local],
                mode=str(selected_decoder["decode_mode"]), atom_types=ATOM_TYPES,
                bond_budget_k=budget_k, pad_index=0, unknown_index=unknown_index,
                true_edges=None, config=decoder_config,
            )
            target = MOTIF_NAMES[int(target_idx[global_index])]
            score = score_decoded_molecule(
                molecule, str(reason), target, reference, decoder_module, preprocessing_module
            )
            rows.append({
                "row_index": int(global_index), "split": split, "method": method,
                "target": target, "target_idx": int(target_idx[global_index]),
                "anchor_graph_index": int(anchor_graph_index[global_index]),
                "anchor_molecule_id": str(anchor_molecule_id[global_index]),
                "anchor_smiles": str(anchor_smiles[global_index]),
                "decode_budget_k": int(stats.get("budget_k", -1)),
                "decode_selected_bond_count": int(stats.get("selected_bond_count", 0)),
                **score,
            })
        print(f"  decoded {method:28s} {split:10s}: {end:6d}/{len(z):6d}")
    return pd.DataFrame(rows)


# =====================================================================================================================
# 5. Target banks and deterministic outcome sampling
# =====================================================================================================================
def select_target_banks(
    full_bank: Mapping[str, np.ndarray], split: str, graphs, motif_prior_module,
) -> Dict[str, Dict[str, np.ndarray]]:
    banks: Dict[str, Dict[str, np.ndarray]] = {}
    for target_index, target in enumerate(MOTIF_NAMES):
        bank = motif_prior_module.select_target_bank(
            full_bank, target_index=target_index,
            seed=CFG.seed + {"train": 0, "validation": 100_000, "test": 200_000}[split],
            max_rows=CFG.max_bank_rows_per_target, unique_graphs=True,
        )
        z_mean = np.asarray(bank["z_mean"], dtype=np.float32)
        graph_indices = np.asarray(bank["graph_indices"], dtype=np.int64)
        if len(z_mean) < 2:
            raise RuntimeError(f"Too few {split} anchors for {target}: {len(z_mean)}")
        smiles = np.asarray([str(graphs.graph_key_smiles[int(i)]) for i in graph_indices], dtype=str)
        banks[target] = {
            **{key: np.asarray(value) for key, value in bank.items()},
            "z_mean": z_mean,
            "graph_indices": graph_indices,
            "anchor_smiles": smiles,
            "anchor_molecule_id": np.asarray([stable_molecule_id(value) for value in smiles], dtype=str),
        }
        print(f"{split:10s} bank {target:18s}: {len(z_mean):6d} unique anchors")
    return banks


def bank_statistics(bank: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    z = np.asarray(bank["z_mean"], dtype=np.float32)
    return z.mean(axis=0).astype(np.float32), np.maximum(
        z.std(axis=0, ddof=0), CFG.minimum_bank_std
    ).astype(np.float32)


def normalization_arrays(train_banks: Mapping[str, Mapping[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    means, stds = [], []
    for target in MOTIF_NAMES:
        mean, std = bank_statistics(train_banks[target])
        means.append(mean)
        stds.append(std)
    return np.stack(means).astype(np.float32), np.stack(stds).astype(np.float32)


def normalize_latents(z: np.ndarray, target_idx: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    target_idx = np.asarray(target_idx, dtype=np.int64)
    return ((np.asarray(z, dtype=np.float32) - means[target_idx]) / stds[target_idx]).astype(np.float32)


def sample_outcome_payload(
    banks: Mapping[str, Mapping[str, np.ndarray]], n_per_target: int, split: str,
) -> Dict[str, np.ndarray]:
    pieces: Dict[str, List[np.ndarray]] = {
        key: [] for key in (
            "z", "z_base", "target_idx", "anchor_graph_index",
            "anchor_molecule_id", "anchor_smiles",
        )
    }
    split_offset = {"train": 1_000_000, "validation": 2_000_000}[split]
    scales = np.asarray(CFG.outcome_neighborhood_scales, dtype=np.float32)
    for target_index, target in enumerate(MOTIF_NAMES):
        bank = banks[target]
        rng = np.random.RandomState(CFG.seed + split_offset + 1009 * (target_index + 1))
        z_mean = np.asarray(bank["z_mean"], dtype=np.float32)
        _, bank_std = bank_statistics(bank)
        anchor_index = rng.choice(len(z_mean), size=n_per_target, replace=len(z_mean) < n_per_target)
        epsilon = rng.normal(size=(n_per_target, LATENT_DIM)).astype(np.float32)
        z_base = z_mean[anchor_index] + EXPECTED_ANCHOR_SCALE * epsilon * bank_std[None, :]
        local_scale = rng.choice(scales, size=n_per_target)
        local_epsilon = rng.normal(size=z_base.shape).astype(np.float32)
        z = z_base + local_scale[:, None] * local_epsilon * bank_std[None, :]
        pieces["z"].append(z.astype(np.float32))
        pieces["z_base"].append(z_base.astype(np.float32))
        pieces["target_idx"].append(np.full(n_per_target, target_index, dtype=np.int64))
        pieces["anchor_graph_index"].append(bank["graph_indices"][anchor_index].astype(np.int64))
        pieces["anchor_molecule_id"].append(bank["anchor_molecule_id"][anchor_index].astype(str))
        pieces["anchor_smiles"].append(bank["anchor_smiles"][anchor_index].astype(str))
    return {key: np.concatenate(values, axis=0) for key, values in pieces.items()}


def payload_cache_paths(split: str) -> Tuple[Path, Path]:
    return (
        CACHE_DIR / f"MODULE14_{split.upper()}_RANKER_OUTCOME_LATENTS.npz",
        CACHE_DIR / f"MODULE14_{split.upper()}_RANKER_OUTCOME_LABELS.csv.gz",
    )


def get_or_build_outcome_cache(
    *, split: str, banks, n_per_target: int, model, device, selected_decoder,
    reference, decoder_module, calibration_module, preprocessing_module,
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    npz_path, csv_path = payload_cache_paths(split)
    expected_n = n_per_target * len(MOTIF_NAMES)
    if CFG.resume and npz_path.exists() and csv_path.exists():
        payload = load_npz(npz_path)
        labels = pd.read_csv(csv_path)
        if len(payload.get("z", [])) == expected_n and len(labels) == expected_n:
            print(f"Loaded cached {split} ranker outcomes: {expected_n:,}")
            return payload, labels
    payload = sample_outcome_payload(banks, n_per_target, split)
    labels = decode_latents(
        z=payload["z"], target_idx=payload["target_idx"],
        anchor_graph_index=payload["anchor_graph_index"],
        anchor_molecule_id=payload["anchor_molecule_id"], anchor_smiles=payload["anchor_smiles"],
        split=split, method="ranker_outcome_sampling", model=model, device=device,
        selected_decoder=selected_decoder, reference=reference,
        decoder_module=decoder_module, calibration_module=calibration_module,
        preprocessing_module=preprocessing_module,
    )
    np.savez_compressed(npz_path, **payload)
    labels.to_csv(csv_path, index=False, compression="gzip")
    return payload, labels


# =====================================================================================================================
# 6. Frozen latent ranker ensemble
# =====================================================================================================================
class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ConditionalLatentRanker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.condition_embedding = nn.Embedding(len(MOTIF_NAMES), CFG.ranker_condition_dim)
        modules: List[nn.Module] = [
            nn.Linear(LATENT_DIM + CFG.ranker_condition_dim, CFG.ranker_hidden_dim), nn.SiLU(),
        ]
        for _ in range(max(1, CFG.ranker_layers)):
            modules.append(ResidualBlock(CFG.ranker_hidden_dim, CFG.ranker_dropout))
        modules.append(nn.LayerNorm(CFG.ranker_hidden_dim))
        self.trunk = nn.Sequential(*modules)
        self.classification_head = nn.Linear(CFG.ranker_hidden_dim, len(CLASSIFICATION_HEADS))
        self.qed_head = nn.Linear(CFG.ranker_hidden_dim, 1)

    def forward(self, normalized_z: torch.Tensor, target_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        condition = self.condition_embedding(target_idx.long())
        hidden = self.trunk(torch.cat([normalized_z, condition], dim=-1))
        return {
            "classification_logits": self.classification_head(hidden),
            "qed": torch.sigmoid(self.qed_head(hidden)).squeeze(-1),
        }


def make_ranker_dataset(
    payload: Mapping[str, np.ndarray], labels: pd.DataFrame,
    means: np.ndarray, stds: np.ndarray,
) -> TensorDataset:
    target_idx = np.asarray(payload["target_idx"], dtype=np.int64)
    normalized = normalize_latents(payload["z"], target_idx, means, stds)
    y_class = labels[list(CLASSIFICATION_HEADS)].to_numpy(np.float32)
    y_qed = labels["qed"].to_numpy(np.float32)
    y_valid = labels["valid"].to_numpy(np.float32)
    return TensorDataset(
        torch.from_numpy(normalized), torch.from_numpy(target_idx),
        torch.from_numpy(y_class), torch.from_numpy(y_qed), torch.from_numpy(y_valid),
    )


def ranker_loss(
    outputs: Mapping[str, torch.Tensor], y_class: torch.Tensor,
    y_qed: torch.Tensor, y_valid: torch.Tensor, positive_weight: torch.Tensor,
) -> torch.Tensor:
    classification_loss = F.binary_cross_entropy_with_logits(
        outputs["classification_logits"], y_class, pos_weight=positive_weight
    )
    mask = y_valid > 0.5
    qed_loss = (
        F.smooth_l1_loss(outputs["qed"][mask], y_qed[mask])
        if mask.any() else outputs["qed"].sum() * 0.0
    )
    return classification_loss + 0.5 * qed_loss


def evaluate_ranker(
    model: ConditionalLatentRanker, loader: DataLoader,
    positive_weight: torch.Tensor, device: torch.device,
) -> Tuple[float, Dict[str, np.ndarray]]:
    model.eval()
    losses, probabilities, truths, qpred, qtrue, valid = [], [], [], [], [], []
    with torch.inference_mode():
        for normalized, target_idx, y_class, y_qed, y_valid in loader:
            normalized, target_idx = normalized.to(device), target_idx.to(device)
            y_class, y_qed, y_valid = y_class.to(device), y_qed.to(device), y_valid.to(device)
            outputs = model(normalized, target_idx)
            losses.append(float(ranker_loss(outputs, y_class, y_qed, y_valid, positive_weight).cpu()))
            probabilities.append(torch.sigmoid(outputs["classification_logits"]).cpu().numpy())
            truths.append(y_class.cpu().numpy())
            qpred.append(outputs["qed"].cpu().numpy())
            qtrue.append(y_qed.cpu().numpy())
            valid.append(y_valid.cpu().numpy())
    return float(np.mean(losses)), {
        "prob": np.concatenate(probabilities), "true": np.concatenate(truths),
        "qed_pred": np.concatenate(qpred), "qed_true": np.concatenate(qtrue),
        "valid": np.concatenate(valid),
    }


def train_or_load_rankers(
    train_payload, train_labels, validation_payload, validation_labels,
    train_banks, device: torch.device, checkpoint_sha256: str, run_config_sha256: str,
) -> Tuple[List[ConditionalLatentRanker], np.ndarray, np.ndarray, pd.DataFrame]:
    means, stds = normalization_arrays(train_banks)
    np.savez_compressed(
        OUTPUT_DIR / "MODULE14_RANKER_NORMALIZATION.npz",
        means=means, stds=stds, motif_names=np.asarray(MOTIF_NAMES, dtype="U32"),
    )
    train_dataset = make_ranker_dataset(train_payload, train_labels, means, stds)
    validation_dataset = make_ranker_dataset(validation_payload, validation_labels, means, stds)
    train_values = train_labels[list(CLASSIFICATION_HEADS)].to_numpy(np.float64)
    positives = train_values.sum(axis=0)
    negatives = len(train_values) - positives
    positive_weight = torch.from_numpy(
        np.clip(negatives / np.maximum(positives, 1.0), 1.0, 30.0).astype(np.float32)
    ).to(device)
    diagnostics_rows: List[Dict[str, Any]] = []
    models: List[ConditionalLatentRanker] = []
    for member in range(CFG.ensemble_size):
        path = RANKER_DIR / f"ranker_member_{member:02d}.pt"
        model = ConditionalLatentRanker().to(device)
        loaded = False
        if CFG.resume and path.exists():
            checkpoint = torch_load(path, "cpu")
            if (
                checkpoint.get("cvae_checkpoint_sha256") == checkpoint_sha256
                and checkpoint.get("run_config_sha256") == run_config_sha256
            ):
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                loaded = True
                print(f"Loaded ranker member {member} from checkpoint")
        if not loaded:
            set_seeds(CFG.seed + 10_000 + member)
            model = ConditionalLatentRanker().to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=CFG.ranker_lr, weight_decay=CFG.ranker_weight_decay
            )
            train_generator = torch.Generator().manual_seed(CFG.seed + 20_000 + member)
            train_loader = DataLoader(
                train_dataset, batch_size=CFG.ranker_batch_size, shuffle=True,
                num_workers=0, generator=train_generator,
            )
            validation_loader = DataLoader(
                validation_dataset, batch_size=CFG.ranker_batch_size,
                shuffle=False, num_workers=0,
            )
            best_loss = float("inf")
            best_state = None
            patience = 0
            for epoch in range(1, CFG.ranker_epochs + 1):
                model.train()
                train_losses = []
                for normalized, target_idx, y_class, y_qed, y_valid in train_loader:
                    normalized, target_idx = normalized.to(device), target_idx.to(device)
                    y_class, y_qed, y_valid = y_class.to(device), y_qed.to(device), y_valid.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(normalized, target_idx)
                    loss = ranker_loss(outputs, y_class, y_qed, y_valid, positive_weight)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.ranker_grad_clip)
                    optimizer.step()
                    train_losses.append(float(loss.detach().cpu()))
                validation_loss, _ = evaluate_ranker(
                    model, validation_loader, positive_weight, device
                )
                print(
                    f"Ranker {member} epoch {epoch:03d} | "
                    f"train={np.mean(train_losses):.6f} | validation={validation_loss:.6f}"
                )
                if validation_loss < best_loss - 1.0e-6:
                    best_loss = validation_loss
                    patience = 0
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                else:
                    patience += 1
                    if patience >= CFG.ranker_patience:
                        break
            if best_state is None:
                raise RuntimeError(f"Ranker member {member} produced no valid checkpoint")
            model.load_state_dict(best_state, strict=True)
            torch.save({
                "model_state_dict": model.state_dict(), "member": member,
                "cvae_checkpoint_sha256": checkpoint_sha256,
                "run_config_sha256": run_config_sha256,
                "train_split": "train", "selection_split": "validation",
                "test_split_used": False, "config": asdict(CFG),
            }, path)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        validation_loader = DataLoader(
            validation_dataset, batch_size=CFG.ranker_batch_size,
            shuffle=False, num_workers=0,
        )
        _, collected = evaluate_ranker(model, validation_loader, positive_weight, device)
        for index, head in enumerate(CLASSIFICATION_HEADS):
            truth = collected["true"][:, index]
            probability = collected["prob"][:, index]
            diagnostics_rows.append({
                "member": member, "task": head,
                "positive_fraction": float(truth.mean()),
                "roc_auc": float(roc_auc_score(truth, probability)) if len(np.unique(truth)) == 2 else np.nan,
                "average_precision": float(average_precision_score(truth, probability)) if truth.sum() > 0 else np.nan,
            })
        models.append(model)
    diagnostics = pd.DataFrame(diagnostics_rows)
    diagnostics.to_csv(OUTPUT_DIR / "MODULE14_RANKER_VALIDATION_DIAGNOSTICS.csv", index=False)
    return models, means, stds, diagnostics


def ensemble_predictions(
    models: Sequence[ConditionalLatentRanker], normalized_z: torch.Tensor,
    target_idx: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    probability_stack, qed_stack = [], []
    for model in models:
        outputs = model(normalized_z, target_idx)
        probability_stack.append(torch.sigmoid(outputs["classification_logits"]))
        qed_stack.append(outputs["qed"])
    probabilities = torch.stack(probability_stack, dim=0)
    qeds = torch.stack(qed_stack, dim=0)
    return {
        "prob_mean": probabilities.mean(0),
        "prob_std": probabilities.std(0, unbiased=False),
        "qed_mean": qeds.mean(0), "qed_std": qeds.std(0, unbiased=False),
    }


def utility(prediction: Mapping[str, torch.Tensor], correction_rms: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor([
        CFG.utility_valid_weight, CFG.utility_tier1_weight, CFG.utility_novel_weight,
        CFG.utility_quality_weight, CFG.utility_scaffold_weight, CFG.utility_tier3_weight,
    ], dtype=prediction["prob_mean"].dtype, device=prediction["prob_mean"].device)
    value = (prediction["prob_mean"] * weights[None, :]).sum(-1)
    value = value + CFG.utility_qed_weight * prediction["qed_mean"]
    uncertainty = prediction["prob_std"].mean(-1) + prediction["qed_std"]
    return value - CFG.uncertainty_penalty * uncertainty - CFG.correction_penalty_weight * correction_rms


# =====================================================================================================================
# 7. Bounded optimized bank jitter
# =====================================================================================================================
def predicted_utility_numpy(
    z: np.ndarray, baseline: np.ndarray, target_index: int, bank_std: np.ndarray,
    models, means, stds, device: torch.device,
) -> np.ndarray:
    target_indices = np.full(len(z), target_index, dtype=np.int64)
    normalized = normalize_latents(z, target_indices, means, stds)
    correction = np.sqrt(np.mean(((z - baseline) / bank_std[None, :]) ** 2, axis=1)).astype(np.float32)
    with torch.inference_mode():
        prediction = ensemble_predictions(
            models, torch.from_numpy(normalized).to(device),
            torch.from_numpy(target_indices).long().to(device),
        )
        values = utility(prediction, torch.from_numpy(correction).to(device))
    return values.cpu().numpy().astype(np.float32)


def refine_selected_latents(
    selected: np.ndarray, baseline: np.ndarray, target_index: int, bank_std: np.ndarray,
    models, means, stds, device: torch.device,
) -> np.ndarray:
    if not CFG.gradient_refine or CFG.gradient_steps <= 0:
        return selected.astype(np.float32)
    base = torch.from_numpy(baseline.astype(np.float32)).to(device)
    bank_std_t = torch.from_numpy(bank_std.astype(np.float32)).to(device)[None, :]
    mean_t = torch.from_numpy(means[target_index].astype(np.float32)).to(device)[None, :]
    std_t = torch.from_numpy(stds[target_index].astype(np.float32)).to(device)[None, :]
    target_t = torch.full((len(selected),), target_index, dtype=torch.long, device=device)
    delta = torch.from_numpy(((selected - baseline) / bank_std[None, :]).astype(np.float32)).to(device)
    delta.requires_grad_(True)
    for _ in range(CFG.gradient_steps):
        z = base + delta * bank_std_t
        normalized = (z - mean_t) / std_t
        correction_rms = torch.sqrt(torch.mean(delta.square(), dim=1) + 1.0e-12)
        prediction = ensemble_predictions(models, normalized, target_t)
        score = utility(prediction, correction_rms)
        gradient = torch.autograd.grad(score.sum(), delta, create_graph=False)[0]
        gradient_rms = torch.sqrt(torch.mean(gradient.square(), dim=1, keepdim=True) + 1.0e-12)
        with torch.no_grad():
            delta.add_(CFG.gradient_step_size * gradient / gradient_rms)
            rms = torch.sqrt(torch.mean(delta.square(), dim=1, keepdim=True) + 1.0e-12)
            factor = torch.clamp(CFG.max_correction_rms / rms, max=1.0)
            delta.mul_(factor)
        delta.requires_grad_(True)
    refined = (base + delta.detach() * bank_std_t).cpu().numpy().astype(np.float32)
    original_score = predicted_utility_numpy(
        selected, baseline, target_index, bank_std, models, means, stds, device
    )
    refined_score = predicted_utility_numpy(
        refined, baseline, target_index, bank_std, models, means, stds, device
    )
    use_refined = refined_score > original_score
    output = selected.copy()
    output[use_refined] = refined[use_refined]
    return output.astype(np.float32)


def optimize_latents(
    baseline: np.ndarray, target_index: int, bank_std: np.ndarray,
    models, means: np.ndarray, stds: np.ndarray, seed: int, device: torch.device,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    baseline = np.asarray(baseline, dtype=np.float32)
    n, latent_dim = baseline.shape
    rng = np.random.RandomState(seed)
    candidates = np.repeat(baseline[:, None, :], CFG.candidate_count, axis=1)
    for candidate_index in range(1, CFG.candidate_count):
        scale = CFG.candidate_local_scales[(candidate_index - 1) % len(CFG.candidate_local_scales)]
        epsilon = rng.normal(size=(n, latent_dim)).astype(np.float32)
        candidates[:, candidate_index, :] += float(scale) * epsilon * bank_std[None, :]
    delta_std = (candidates - baseline[:, None, :]) / bank_std[None, None, :]
    rms = np.sqrt(np.mean(delta_std ** 2, axis=-1) + 1.0e-12)
    factor = np.minimum(1.0, CFG.max_correction_rms / np.maximum(rms, 1.0e-12))
    candidates = baseline[:, None, :] + delta_std * factor[:, :, None] * bank_std[None, None, :]
    flattened = candidates.reshape(-1, latent_dim)
    repeated_baseline = np.repeat(baseline, CFG.candidate_count, axis=0)
    scores = predicted_utility_numpy(
        flattened, repeated_baseline, target_index, bank_std, models, means, stds, device
    ).reshape(n, CFG.candidate_count)
    best_index = scores.argmax(axis=1)
    selected = candidates[np.arange(n), best_index].astype(np.float32)
    selected = refine_selected_latents(
        selected, baseline, target_index, bank_std, models, means, stds, device
    )
    base_utility = predicted_utility_numpy(
        baseline, baseline, target_index, bank_std, models, means, stds, device
    )
    optimized_utility = predicted_utility_numpy(
        selected, baseline, target_index, bank_std, models, means, stds, device
    )
    correction_rms = np.sqrt(np.mean(((selected - baseline) / bank_std[None, :]) ** 2, axis=1))
    return selected, {
        "selected_candidate_index": best_index.astype(np.int64),
        "ranker_utility_base": base_utility.astype(np.float32),
        "ranker_utility_optimized": optimized_utility.astype(np.float32),
        "correction_rms": correction_rms.astype(np.float32),
    }


def generate_teacher_pairs(
    *, split: str, banks, n_per_target: int, models, means, stds, device: torch.device,
) -> Dict[str, np.ndarray]:
    pieces: Dict[str, List[np.ndarray]] = {
        key: [] for key in (
            "z_base", "z_optimized", "target_idx", "anchor_graph_index",
            "anchor_molecule_id", "anchor_smiles", "selected_candidate_index",
            "ranker_utility_base", "ranker_utility_optimized", "correction_rms",
        )
    }
    split_offset = {"train": 3_000_000, "validation": 4_000_000, "test": 5_000_000}[split]
    for target_index, target in enumerate(MOTIF_NAMES):
        bank = banks[target]
        rng = np.random.RandomState(CFG.seed + split_offset + 1009 * (target_index + 1))
        z_mean = np.asarray(bank["z_mean"], dtype=np.float32)
        _, bank_std = bank_statistics(bank)
        anchor_index = rng.choice(len(z_mean), size=n_per_target, replace=len(z_mean) < n_per_target)
        epsilon = rng.normal(size=(n_per_target, LATENT_DIM)).astype(np.float32)
        z_base = z_mean[anchor_index] + EXPECTED_ANCHOR_SCALE * epsilon * bank_std[None, :]
        z_optimized, metadata = optimize_latents(
            z_base, target_index, bank_std, models, means, stds,
            seed=CFG.seed + 6_000_000 + 100_003 * ({"train": 1, "validation": 2, "test": 3}[split]) + target_index,
            device=device,
        )
        pieces["z_base"].append(z_base.astype(np.float32))
        pieces["z_optimized"].append(z_optimized.astype(np.float32))
        pieces["target_idx"].append(np.full(n_per_target, target_index, dtype=np.int64))
        pieces["anchor_graph_index"].append(bank["graph_indices"][anchor_index].astype(np.int64))
        pieces["anchor_molecule_id"].append(bank["anchor_molecule_id"][anchor_index].astype(str))
        pieces["anchor_smiles"].append(bank["anchor_smiles"][anchor_index].astype(str))
        for key in (
            "selected_candidate_index", "ranker_utility_base",
            "ranker_utility_optimized", "correction_rms",
        ):
            pieces[key].append(metadata[key])
        print(
            f"Generated {split:10s} teacher pairs {target:18s}: {n_per_target:6d} | "
            f"mean correction RMS={metadata['correction_rms'].mean():.5f}"
        )
    payload = {key: np.concatenate(values, axis=0) for key, values in pieces.items()}
    payload["motif_names"] = np.asarray(MOTIF_NAMES, dtype="U32")
    payload["split"] = np.asarray(split)
    payload["baseline_anchor_label"] = np.asarray(EXPECTED_ANCHOR_LABEL)
    return payload


def teacher_pair_path(split: str) -> Path:
    return OUTPUT_DIR / f"MODULE14_{split.upper()}_RESIDUAL_TEACHER_PAIRS.npz"


def get_or_build_teacher_pairs(split: str, banks, n_per_target: int, models, means, stds, device):
    path = teacher_pair_path(split)
    expected = n_per_target * len(MOTIF_NAMES)
    if CFG.resume and path.exists():
        payload = load_npz(path)
        if len(payload.get("z_base", [])) == expected and payload.get("z_optimized", np.empty((0,))).shape == (expected, LATENT_DIM):
            print(f"Loaded cached {split} teacher pairs: {expected:,}")
            return payload
    payload = generate_teacher_pairs(
        split=split, banks=banks, n_per_target=n_per_target,
        models=models, means=means, stds=stds, device=device,
    )
    np.savez_compressed(path, **payload)
    return payload


# =====================================================================================================================
# 8. Matched evaluation and target-level statistics
# =====================================================================================================================
def mark_unique_tiers(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    result["is_unique_within_method_target"] = False
    valid = result[result["valid"] > 0.5]
    unique_indices = valid.drop_duplicates(["method", "target", "smiles"]).index
    result.loc[unique_indices, "is_unique_within_method_target"] = True
    result["unique_tier1"] = (
        (result["tier1"] > 0.5) & result["is_unique_within_method_target"]
    ).astype(float)
    result["unique_tier2"] = (
        (result["tier1"] > 0.5) & (result["novel"] > 0.5)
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
        for target in MOTIF_NAMES:
            subset = method_table[method_table["target"] == target]
            attempts = len(subset)
            tier3_subset = subset[subset["unique_tier3"] > 0.5]
            rows.append({
                "method": method, "target": target, "n_attempts": attempts,
                "valid_percent_of_attempts": 100.0 * float((subset["valid"] > 0.5).sum()) / max(1, attempts),
                "unique_tier1_n": int(subset["unique_tier1"].sum()),
                "unique_tier1_percent_of_attempts": 100.0 * float(subset["unique_tier1"].sum()) / max(1, attempts),
                "unique_tier2_n": int(subset["unique_tier2"].sum()),
                "unique_tier2_percent_of_attempts": 100.0 * float(subset["unique_tier2"].sum()) / max(1, attempts),
                "unique_tier3_n": int(subset["unique_tier3"].sum()),
                "unique_tier3_percent_of_attempts": 100.0 * float(subset["unique_tier3"].sum()) / max(1, attempts),
                "mean_qed_unique_tier3": float(tier3_subset["qed"].mean()) if len(tier3_subset) else np.nan,
                "unique_tier3_scaffolds": int(tier3_subset["scaffold"].replace("", np.nan).nunique()),
            })
    return pd.DataFrame(rows)


def exact_sign_flip_pvalue(deltas: np.ndarray) -> float:
    deltas = np.asarray(deltas, dtype=float)
    deltas = deltas[np.isfinite(deltas)]
    if len(deltas) == 0:
        return 1.0
    observed = abs(float(deltas.mean()))
    extreme = 0
    total = 1 << len(deltas)
    for mask in range(total):
        signs = np.asarray([1.0 if (mask >> index) & 1 else -1.0 for index in range(len(deltas))])
        if abs(float((deltas * signs).mean())) >= observed - 1.0e-15:
            extreme += 1
    return float(extreme / total)


def paired_target_statistics(summary: pd.DataFrame, split: str) -> Dict[str, Any]:
    pivot = summary.pivot(
        index="target", columns="method", values="unique_tier3_percent_of_attempts"
    ).reindex(MOTIF_NAMES)
    baseline = pivot["baseline_bank_std_jitter"].to_numpy(float)
    optimized = pivot["optimized_bank_jitter"].to_numpy(float)
    deltas = optimized - baseline
    try:
        wilcoxon_p = float(wilcoxon(deltas, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        wilcoxon_p = 1.0
    return {
        "split": split, "analysis_unit": "motif_target",
        "n_targets": len(deltas),
        "baseline_mean_unique_tier3_percent": float(np.mean(baseline)),
        "optimized_mean_unique_tier3_percent": float(np.mean(optimized)),
        "mean_delta_percentage_points": float(np.mean(deltas)),
        "median_delta_percentage_points": float(np.median(deltas)),
        "targets_improved": int(np.sum(deltas > 0)),
        "targets_tied": int(np.sum(deltas == 0)),
        "targets_worse": int(np.sum(deltas < 0)),
        "exact_sign_flip_p_value": exact_sign_flip_pvalue(deltas),
        "wilcoxon_signed_rank_p_value": wilcoxon_p,
        "per_target_delta_percentage_points": {
            target: float(delta) for target, delta in zip(MOTIF_NAMES, deltas)
        },
    }


def evaluate_teacher_pairs(
    *, split: str, pairs, model, device, selected_decoder, reference,
    decoder_module, calibration_module, preprocessing_module,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    tables = []
    for method, key in (
        ("baseline_bank_std_jitter", "z_base"),
        ("optimized_bank_jitter", "z_optimized"),
    ):
        tables.append(decode_latents(
            z=np.asarray(pairs[key], dtype=np.float32),
            target_idx=np.asarray(pairs["target_idx"], dtype=np.int64),
            anchor_graph_index=np.asarray(pairs["anchor_graph_index"], dtype=np.int64),
            anchor_molecule_id=np.asarray(pairs["anchor_molecule_id"], dtype=str),
            anchor_smiles=np.asarray(pairs["anchor_smiles"], dtype=str),
            split=split, method=method, model=model, device=device,
            selected_decoder=selected_decoder, reference=reference,
            decoder_module=decoder_module, calibration_module=calibration_module,
            preprocessing_module=preprocessing_module,
        ))
    combined = mark_unique_tiers(pd.concat(tables, ignore_index=True))
    summary = method_target_summary(combined)
    statistics = paired_target_statistics(summary, split)
    combined.to_csv(
        OUTPUT_DIR / f"MODULE14_{split.upper()}_MATCHED_ATTEMPT_OUTCOMES.csv.gz",
        index=False, compression="gzip",
    )
    summary.to_csv(OUTPUT_DIR / f"MODULE14_{split.upper()}_METHOD_TARGET_SUMMARY.csv", index=False)
    atomic_json(OUTPUT_DIR / f"MODULE14_{split.upper()}_TARGET_LEVEL_STATISTICS.json", statistics)
    return combined, summary, statistics


# =====================================================================================================================
# 9. Main workflow
# =====================================================================================================================
def main() -> None:
    started = time.time()
    set_seeds(CFG.seed)
    print("=" * 120)
    print("MODULE 14 — OPTIMIZED BANK-JITTER TEACHER FOR RESIDUAL CFM (serialization fix v1.2)")
    print("=" * 120)
    print("Package mutation: NO")
    print("CVAE retraining: NO")
    print("Decoder tuning: NO")
    print("Previous plain CFM used: NO")
    print("Scaffold-family split introduced: NO")
    print("Baseline source:", EXPECTED_ANCHOR_LABEL)
    print("Output directory:", OUTPUT_DIR)

    inputs = verify_inputs()
    stale_failure = OUTPUT_DIR / "MODULE14_FAILURE.json"
    if stale_failure.exists():
        stale_failure.unlink()
    print("Selected CVAE checkpoint:", inputs["checkpoint_path"])
    print("Checkpoint selection source:", inputs["checkpoint_selection_source"])
    print("Selected checkpoint epoch:", inputs["checkpoint_epoch"])
    print("Selected checkpoint best validation loss:", inputs["checkpoint_best_validation_loss"])
    print("Selected checkpoint SHA256:", inputs["input_hashes"]["checkpoint"])
    run_config = initialize_run_config(inputs["input_hashes"])
    tests_before = run_package_tests("before Module 14")

    (
        interface, model_module, decoder_module, calibration_module,
        preprocessing_module, motif_prior_module, anchor_sampling_module,
    ) = load_package_modules()
    device = interface.explicit_runtime_device()
    if CFG.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA is required for Module 14")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

    graphs = interface.load_graph_arrays(GRAPH_NPZ)
    if tuple(graphs.motif_names) != MOTIF_NAMES:
        raise RuntimeError("Graph motif order mismatch")
    if tuple(graphs.atom_vocabulary) != ATOM_TYPES:
        raise RuntimeError("Atom vocabulary mismatch")
    if tuple(graphs.bond_channels) != BOND_CHANNELS:
        raise RuntimeError("Bond-channel mismatch")

    model, architecture_hash, parameter_count = instantiate_model(
        model_module, inputs["checkpoint"], device
    )
    model_hash_before = hashlib.sha256(
        b"".join(
            tensor.detach().cpu().numpy().tobytes()
            for _, tensor in sorted(model.state_dict().items())
        )
    ).hexdigest()
    reference = build_reference(graphs)

    # TRAIN and VALIDATION only before the optimization rule is locked.
    train_full_bank = load_npz(TRAIN_BANK_PATH)
    validation_full_bank = load_npz(VALIDATION_BANK_PATH)
    verify_bank(train_full_bank, "train")
    verify_bank(validation_full_bank, "validation")
    train_banks = select_target_banks(train_full_bank, "train", graphs, motif_prior_module)
    validation_banks = select_target_banks(validation_full_bank, "validation", graphs, motif_prior_module)

    # Original permanent molecule split audit. No scaffold grouping is added.
    train_graphs = set(np.asarray(train_full_bank["graph_indices"], dtype=np.int64).tolist())
    validation_graphs = set(np.asarray(validation_full_bank["graph_indices"], dtype=np.int64).tolist())
    if train_graphs & validation_graphs:
        raise AssertionError("Train/validation graph identity overlap detected")

    # Verify exact packaged baseline formula.
    setting = anchor_sampling_module.resolve_selected_setting(
        anchor_sampling_module.load_selected_anchor_config(PACKAGED_ANCHOR_CONFIG),
        use_target_specific=False,
    )
    equivalence_bank = train_banks[MOTIF_NAMES[0]]
    rng_package = np.random.RandomState(20260721)
    rng_manual = np.random.RandomState(20260721)
    packaged = anchor_sampling_module.sample_anchor_latents(
        setting=setting, bank=equivalence_bank, count=64, rng=rng_package
    )
    z_mean = np.asarray(equivalence_bank["z_mean"], dtype=np.float32)
    indices = rng_manual.choice(len(z_mean), size=64, replace=len(z_mean) < 64)
    bank_std = np.maximum(z_mean.std(axis=0), CFG.minimum_bank_std).astype(np.float32)
    manual = z_mean[indices] + EXPECTED_ANCHOR_SCALE * rng_manual.normal(
        size=(64, LATENT_DIM)
    ).astype(np.float32) * bank_std[None, :]
    equivalence_max_difference = float(np.max(np.abs(packaged - manual)))
    if equivalence_max_difference > 1.0e-7:
        raise RuntimeError(f"Packaged anchor formula mismatch: {equivalence_max_difference}")
    print("Packaged bank_std_jitter_s0p15 formula equivalence: PASS")

    train_payload, train_labels = get_or_build_outcome_cache(
        split="train", banks=train_banks, n_per_target=CFG.train_outcomes_per_target,
        model=model, device=device, selected_decoder=inputs["decoder"], reference=reference,
        decoder_module=decoder_module, calibration_module=calibration_module,
        preprocessing_module=preprocessing_module,
    )
    validation_payload, validation_labels = get_or_build_outcome_cache(
        split="validation", banks=validation_banks,
        n_per_target=CFG.validation_outcomes_per_target,
        model=model, device=device, selected_decoder=inputs["decoder"], reference=reference,
        decoder_module=decoder_module, calibration_module=calibration_module,
        preprocessing_module=preprocessing_module,
    )

    models, means, stds, diagnostics = train_or_load_rankers(
        train_payload, train_labels, validation_payload, validation_labels,
        train_banks, device, inputs["input_hashes"]["checkpoint"],
        run_config["config_sha256"],
    )

    train_pairs = get_or_build_teacher_pairs(
        "train", train_banks, CFG.teacher_pairs_train_per_target,
        models, means, stds, device,
    )
    validation_pairs = get_or_build_teacher_pairs(
        "validation", validation_banks, CFG.teacher_pairs_validation_per_target,
        models, means, stds, device,
    )
    validation_attempts, validation_summary, validation_statistics = evaluate_teacher_pairs(
        split="validation", pairs=validation_pairs, model=model, device=device,
        selected_decoder=inputs["decoder"], reference=reference,
        decoder_module=decoder_module, calibration_module=calibration_module,
        preprocessing_module=preprocessing_module,
    )

    lock = {
        "status": "PASS",
        "locked_before_test_bank_loading": True,
        "baseline_anchor": {
            "label": EXPECTED_ANCHOR_LABEL, "mode": EXPECTED_ANCHOR_MODE,
            "jitter_scale": EXPECTED_ANCHOR_SCALE,
        },
        "ranker_train_split": "train",
        "ranker_selection_split": "validation",
        "candidate_count": CFG.candidate_count,
        "candidate_local_scales": list(CFG.candidate_local_scales),
        "max_correction_rms": CFG.max_correction_rms,
        "gradient_refine": CFG.gradient_refine,
        "gradient_steps": CFG.gradient_steps,
        "gradient_step_size": CFG.gradient_step_size,
        "utility_weights": {
            "valid": CFG.utility_valid_weight, "tier1": CFG.utility_tier1_weight,
            "novel": CFG.utility_novel_weight, "quality": CFG.utility_quality_weight,
            "scaffold_novel": CFG.utility_scaffold_weight, "tier3": CFG.utility_tier3_weight,
            "qed": CFG.utility_qed_weight,
        },
        "uncertainty_penalty": CFG.uncertainty_penalty,
        "correction_penalty_weight": CFG.correction_penalty_weight,
        "ranker_checkpoint_sha256": [
            sha256_file(RANKER_DIR / f"ranker_member_{member:02d}.pt")
            for member in range(CFG.ensemble_size)
        ],
        "normalization_sha256": sha256_file(OUTPUT_DIR / "MODULE14_RANKER_NORMALIZATION.npz"),
        "validation_statistics": validation_statistics,
        "test_metrics_used_for_any_training_or_selection": False,
        "scaffold_family_split_applied": False,
        "run_config_sha256": run_config["config_sha256"],
    }
    atomic_json(LOCK_PATH, lock)
    print("Optimization rule locked before TEST latent-bank loading: PASS")

    # TEST is loaded only now, after lock.
    test_bank_sha256 = sha256_file(TEST_BANK_PATH)
    if test_bank_sha256 != inputs["expected_test_bank_sha256"]:
        raise RuntimeError("Frozen TEST latent-bank SHA256 mismatch after pretest lock")
    test_full_bank = load_npz(TEST_BANK_PATH)
    verify_bank(test_full_bank, "test")
    test_graphs = set(np.asarray(test_full_bank["graph_indices"], dtype=np.int64).tolist())
    overlap = {
        "train_validation_graph_overlap": len(train_graphs & validation_graphs),
        "train_test_graph_overlap": len(train_graphs & test_graphs),
        "validation_test_graph_overlap": len(validation_graphs & test_graphs),
    }
    if any(overlap.values()):
        raise AssertionError(f"Permanent molecule/graph split leakage detected: {overlap}")
    test_banks = select_target_banks(test_full_bank, "test", graphs, motif_prior_module)
    test_pairs = get_or_build_teacher_pairs(
        "test", test_banks, CFG.teacher_pairs_test_per_target,
        models, means, stds, device,
    )
    test_attempts, test_summary, test_statistics = evaluate_teacher_pairs(
        split="test", pairs=test_pairs, model=model, device=device,
        selected_decoder=inputs["decoder"], reference=reference,
        decoder_module=decoder_module, calibration_module=calibration_module,
        preprocessing_module=preprocessing_module,
    )

    test_delta = float(test_statistics["mean_delta_percentage_points"])
    validation_delta = float(validation_statistics["mean_delta_percentage_points"])
    if validation_delta > 0.0 and test_delta > 0.0:
        recommendation = "OPTIMIZED_BANK_JITTER_TEACHER_CONFIRMED__PROCEED_TO_RESIDUAL_CFM"
    elif test_delta > 0.0:
        recommendation = "OPTIMIZED_BANK_JITTER_IMPROVES_TEST_DESCRIPTIVELY__REVIEW_BEFORE_RESIDUAL_CFM"
    else:
        recommendation = "OPTIMIZED_BANK_JITTER_DOES_NOT_BEAT_BASELINE__DO_NOT_TRAIN_RESIDUAL_CFM"

    model_hash_after = hashlib.sha256(
        b"".join(
            tensor.detach().cpu().numpy().tobytes()
            for _, tensor in sorted(model.state_dict().items())
        )
    ).hexdigest()
    if model_hash_after != model_hash_before:
        raise AssertionError("Frozen CVAE weights changed during Module 14")
    tests_after = run_package_tests("after Module 14")
    package_hash_after = package_invariant_sha256()
    if package_hash_after != inputs["package_hash_before"]:
        raise AssertionError("Package source/artifacts changed during Module 14")

    final = {
        "status": "PASS",
        "module": "MODULE14_OPTIMIZED_BANK_JITTER_TEACHER_V1",
        "package_version": EXPECTED_PACKAGE_VERSION,
        "model_family": EXPECTED_MODEL_FAMILY,
        "best_cvae_checkpoint_epoch": int(inputs["checkpoint_epoch"]),
        "best_cvae_checkpoint_path": str(inputs["checkpoint_path"]),
        "best_cvae_checkpoint_sha256": inputs["input_hashes"]["checkpoint"],
        "best_cvae_checkpoint_validation_loss": inputs["checkpoint_best_validation_loss"],
        "checkpoint_selection_source": inputs["checkpoint_selection_source"],
        "baseline_anchor": EXPECTED_ANCHOR_LABEL,
        "validation": validation_statistics,
        "locked_test": test_statistics,
        "recommendation": recommendation,
        "teacher_pair_counts": {
            "train": int(len(train_pairs["z_base"])),
            "validation": int(len(validation_pairs["z_base"])),
            "test": int(len(test_pairs["z_base"])),
        },
        "scaffold_family_split_applied": False,
        "permanent_molecule_split_overlap": overlap,
        "plain_cfm_used": False,
        "cvae_retrained": False,
        "decoder_tuned": False,
        "package_modified": False,
        "test_loaded_after_optimization_lock": True,
    }
    atomic_json(SUMMARY_PATH, final)

    manifest = {
        **final,
        "config": asdict(CFG),
        "run_config_sha256": run_config["config_sha256"],
        "input_hashes": {**inputs["input_hashes"], "test_bank_loaded_after_lock": test_bank_sha256},
        "cvae_checkpoint_selection": inputs["checkpoint_selection"],
        "architecture_sha256": architecture_hash,
        "parameter_count": parameter_count,
        "anchor_formula_equivalence_max_abs_difference": equivalence_max_difference,
        "optimization_lock": str(LOCK_PATH),
        "optimization_lock_sha256": sha256_file(LOCK_PATH),
        "ranker_validation_diagnostics": str(OUTPUT_DIR / "MODULE14_RANKER_VALIDATION_DIAGNOSTICS.csv"),
        "teacher_pair_files": {
            split: {
                "path": str(teacher_pair_path(split)),
                "sha256": sha256_file(teacher_pair_path(split)),
            }
            for split in ("train", "validation", "test")
        },
        "validation_attempts": str(OUTPUT_DIR / "MODULE14_VALIDATION_MATCHED_ATTEMPT_OUTCOMES.csv.gz"),
        "test_attempts": str(OUTPUT_DIR / "MODULE14_TEST_MATCHED_ATTEMPT_OUTCOMES.csv.gz"),
        "package_tests_before": tests_before,
        "package_tests_after": tests_after,
        "package_invariant_sha256_before": inputs["package_hash_before"],
        "package_invariant_sha256_after": package_hash_after,
        "elapsed_seconds": float(time.time() - started),
        "next_action": (
            "Train robust residual CFM using Module-14 TRAIN teacher pairs, select inference "
            "only on Module-14 VALIDATION teacher pairs, and evaluate once on Module-14 TEST pairs."
        ),
    }
    atomic_json(MANIFEST_PATH, manifest)
    reproduction = {
        **manifest,
        "manifest_path": str(MANIFEST_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
    }
    atomic_json(REPRO_MANIFEST, reproduction)

    print("\nValidation method/target summary")
    print("-" * 180)
    print(validation_summary.round(4).to_string(index=False))
    print("\nLocked-test method/target summary")
    print("-" * 180)
    print(test_summary.round(4).to_string(index=False))
    print("\nFinal target-level readout")
    print(json.dumps(json_ready(final), indent=2, allow_nan=False))
    print("\n" + "=" * 120)
    print("MODULE 14 OPTIMIZED BANK-JITTER TEACHER COMPLETE: PASS")
    print("=" * 120)
    print("Package version unchanged:", EXPECTED_PACKAGE_VERSION)
    print("Package source unchanged: True")
    print("CVAE training restarted: NO")
    print("Decoder tuning performed: NO")
    print("Plain CFM used: NO")
    print("Scaffold-family split applied: NO")
    print("Optimization locked before test loading: YES")
    print("Recommendation:", recommendation)
    print("Train teacher pairs:", teacher_pair_path("train"))
    print("Validation teacher pairs:", teacher_pair_path("validation"))
    print("Test teacher pairs:", teacher_pair_path("test"))
    print("Summary:", SUMMARY_PATH)
    print("Manifest:", MANIFEST_PATH)
    print("Reproduction manifest:", REPRO_MANIFEST)
    print("Next action: residual CFM only if the recommendation authorizes it.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        failure = {
            "status": "FAILED_RESUMABLE",
            "module": "MODULE14_OPTIMIZED_BANK_JITTER_TEACHER_V1",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        atomic_json(OUTPUT_DIR / "MODULE14_FAILURE.json", failure)
        raise
