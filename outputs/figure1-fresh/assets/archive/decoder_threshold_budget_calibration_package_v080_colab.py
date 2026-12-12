# -*- coding: utf-8 -*-
"""
Package v0.8.0 + corrected original threshold/bond-budget calibration.

Scientific workflow:
1. Verify the frozen package v0.7.0 and epoch-3 CVAE-only checkpoint.
2. Add a package-backed decoder calibration module and tests transactionally.
3. Recompute posterior-mean reconstruction probabilities once.
4. Run the complete original threshold/decode/budget grid on the frozen VALIDATION split.
5. Exclude true_bond_count (label-informed diagnostic ceiling) from production selection.
6. Lock the best practical setting, then evaluate that single setting once on the frozen TEST split.
7. Freeze package v0.8.0 and the selected decoder configuration only after every check passes.

No model training, optimizer updates, prior generation, Flow Matching, WGAN, or de novo generation.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import py_compile
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def pip_install_if_missing(package: str, import_name: Optional[str] = None) -> None:
    import importlib.util
    if importlib.util.find_spec(import_name or package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])


pip_install_if_missing("rdkit", "rdkit")
pip_install_if_missing("pytest", "pytest")
pip_install_if_missing("pandas", "pandas")

import numpy as np
import pandas as pd
import torch
from rdkit import rdBase

try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception:
    pass

BASE = Path("/content/drive/MyDrive/gen_CADD_data/druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL")
PACKAGE_ROOT = BASE / "MULTIMOTIF_GENERATOR_PACKAGE"
PACKAGE_DIR = PACKAGE_ROOT / "src" / "multimotif_generator"
TEST_DIR = PACKAGE_ROOT / "tests"
VERSION_PATH = PACKAGE_DIR / "version.py"
PYPROJECT_PATH = PACKAGE_ROOT / "pyproject.toml"
MODULE_PATH = PACKAGE_DIR / "decoder_calibration.py"
TEST_PATH = TEST_DIR / "test_decoder_calibration.py"

PATCHED_DECODER_FREEZE = (
    PACKAGE_ROOT / "artifacts" / "patched_decoder_v1" / "PACKAGE_PATCHED_DECODER_V1_FREEZE_MANIFEST.json"
)
CVAE_FREEZE = PACKAGE_ROOT / "artifacts" / "cvae_only_v1" / "PACKAGE_CVAE_ONLY_V1_FREEZE_MANIFEST.json"
ARTIFACT_DIR = PACKAGE_ROOT / "artifacts" / "decoder_calibration_v1"
FREEZE_PATH = ARTIFACT_DIR / "PACKAGE_DECODER_CALIBRATION_V1_FREEZE_MANIFEST.json"
SELECTED_CONFIG_PATH = ARTIFACT_DIR / "SELECTED_DECODER_CONFIG.json"

GRAPH_NPZ = BASE / "MULTIMOTIF_PACKAGE_PREPROCESSING_V1" / "PREPROCESSING_graph_arrays.npz"
CONDITION_DIR = BASE / "MULTIMOTIF_CONDITION_EXPANSION_V1_PACKAGE_REPRODUCTION"
PRODUCTION_DIR = BASE / "MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1" / "seed_42"
BEST_CHECKPOINT = PRODUCTION_DIR / "model_checkpoints" / "cvae_only_best_validation_checkpoint.pt"
PRODUCTION_ADDENDUM = PRODUCTION_DIR / "CVAE_ONLY_package_v060_equivalence_addendum.json"

OUTPUT_ROOT = BASE / "MULTIMOTIF_PATCHED_DECODER_CALIBRATION_V1"
OUTPUT_DIR = OUTPUT_ROOT / "seed_42"
STAGING_DIR = OUTPUT_ROOT / ".seed_42_staging"
REPRO_DIR = BASE / "MULTIMOTIF_DECODER_CALIBRATION_PACKAGE_REPRODUCTION"

OLD_VERSION = "0.7.0"
NEW_VERSION = "0.8.0"
PROFILE_NAME = "all10_singleton_v1"
EXPECTED_PROFILE_HASH = "b896a01d9f6091f1d59e9b3d9d22dad6d933c4f3a1da5e381826eef68209293d"
EXPECTED_PROFILE_ROWS = 143548
EXPECTED_ARCHITECTURE_SHA256 = "8931d4cf7bd4fb8ed2727e22e9760e52c5353056caa179f9004f3a8c89bffd2d"
EXPECTED_PARAMETER_COUNT = 8865769
EXPECTED_BEST_EPOCH = 3
EXPECTED_CHECKPOINT_FAMILY = "CVAE_ONLY"

SEED = 42
BATCH_SIZE = 128
SAMPLES_PER_TARGET_VALIDATION = 300
SAMPLES_PER_TARGET_TEST = 300
THRESHOLDS: Tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
DECODE_MODES: Tuple[str, ...] = ("patched_arom1", "patched_arom1_ringfirst")
BUDGET_MODES: Tuple[str, ...] = ("none", "prob_sum", "atom_count", "true_bond_count")
BUDGET_MULTIPLIERS: Tuple[float, ...] = (0.90, 1.00, 1.10, 1.25)
HARD_MOTIFS: Tuple[str, ...] = ("pyrimidine", "diazine", "triazine", "azole", "n_rich_diazine")
MIN_PRODUCTION_VALID_PCT = 95.0

MODULE_SOURCE = r'''
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem

from . import patched_decoder as decoder

BUDGET_MODES: Tuple[str, ...] = ("none", "prob_sum", "atom_count", "true_bond_count")


@dataclass(frozen=True)
class CalibrationSetting:
    threshold: float
    decode_mode: str
    budget_mode: str
    budget_multiplier: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "threshold": float(self.threshold),
            "decode_mode": str(self.decode_mode),
            "budget_mode": str(self.budget_mode),
            "budget_multiplier": float(self.budget_multiplier),
        }


def predicted_atom_indices(
    feature_probability: np.ndarray,
    *,
    pad_index: int = 0,
    unknown_index: Optional[int] = None,
) -> List[int]:
    labels = np.argmax(feature_probability, axis=-1)
    excluded = {int(pad_index)}
    if unknown_index is not None:
        excluded.add(int(unknown_index))
    return [int(i) for i, label in enumerate(labels) if int(label) not in excluded]


def estimate_bond_budget(
    *,
    mode: str,
    multiplier: float,
    adjacency_probability: np.ndarray,
    feature_probability: np.ndarray,
    threshold: float,
    require_real_prob_beats_no_bond: bool = True,
    true_adjacency: Optional[np.ndarray] = None,
    true_features: Optional[np.ndarray] = None,
    pad_index: int = 0,
    unknown_index: Optional[int] = None,
) -> Optional[int]:
    mode = str(mode)
    if mode not in BUDGET_MODES:
        raise ValueError(f"Unknown budget mode: {mode}")
    if mode == "none":
        return None

    atoms = predicted_atom_indices(
        feature_probability,
        pad_index=pad_index,
        unknown_index=unknown_index,
    )
    atom_count = len(atoms)
    if atom_count < 2:
        return 0

    if mode == "true_bond_count":
        if true_adjacency is None or true_features is None:
            raise ValueError("true_bond_count requires true adjacency and features.")
        base = len(decoder.true_typed_edges(true_adjacency, true_features, pad_index=pad_index))
        return int(max(0, round(float(multiplier) * float(base))))

    if mode == "prob_sum":
        total = 0.0
        for position, i in enumerate(atoms):
            for j in atoms[position + 1:]:
                best_real_probability = float(np.max(adjacency_probability[i, j, 1:]))
                no_bond_probability = float(adjacency_probability[i, j, 0])
                if require_real_prob_beats_no_bond and best_real_probability <= no_bond_probability:
                    continue
                if best_real_probability >= min(0.25, float(threshold)):
                    total += best_real_probability
        return int(max(0, round(float(multiplier) * total)))

    if mode == "atom_count":
        # Preserve the original pipeline heuristic exactly: base=max(n-1,n)=n.
        base = max(atom_count - 1, atom_count)
        return int(max(0, round(float(multiplier) * float(base))))

    raise AssertionError("Unreachable budget mode.")


def decode_graph_probabilities_with_budget(
    adjacency_probability: np.ndarray,
    feature_probability: np.ndarray,
    *,
    mode: str,
    atom_types: Sequence[str],
    bond_budget_k: Optional[int],
    pad_index: int = 0,
    unknown_index: Optional[int] = None,
    true_edges: Optional[Set[Tuple[int, int, int]]] = None,
    config: Optional[decoder.PatchedDecoderConfig] = None,
):
    if bond_budget_k is None:
        molecule, reason, selected, stats = decoder.decode_graph_probabilities(
            adjacency_probability,
            feature_probability,
            mode=mode,
            atom_types=atom_types,
            pad_index=pad_index,
            unknown_index=unknown_index,
            true_edges=true_edges,
            config=config,
        )
        stats["budget_k"] = -1
        return molecule, reason, selected, stats

    if mode not in decoder.DECODE_MODES:
        raise ValueError(f"Unknown decode mode: {mode}")
    config = config or decoder.PatchedDecoderConfig()
    if unknown_index is None:
        unknown_index = atom_types.index("UNK") if "UNK" in atom_types else len(atom_types) - 1
    budget = max(0, int(bond_budget_k))
    stats: Counter = Counter()
    stats["budget_k"] = budget
    true_edges = true_edges or set()
    true_pairs = {(i, j) for i, j, _ in true_edges}
    true_aromatic_pairs = {(i, j) for i, j, channel in true_edges if channel == 4}

    rw, old_to_new, old_symbols, reason = decoder._build_atom_skeleton(
        feature_probability,
        atom_types=atom_types,
        pad_index=pad_index,
        unknown_index=unknown_index,
    )
    if rw is None:
        stats["skeleton_failed"] += 1
        return None, reason, set(), stats

    new_symbols = {new: old_symbols[old] for old, new in old_to_new.items()}
    candidates = decoder.extract_candidates(
        adjacency_probability,
        feature_probability,
        pad_index=pad_index,
        unknown_index=unknown_index,
        config=config,
    )
    stats["candidate_count"] = len(candidates)
    stats["true_bond_count"] = len(true_pairs)
    stats["true_aromatic_bond_count"] = len(true_aromatic_pairs)
    bond_orders = decoder.BOND_ORDER_OLD if mode == "old_strict_arom15" else decoder.BOND_ORDER_PATCHED
    candidates = sorted(candidates, key=lambda item: decoder.candidate_sort_key(item, mode), reverse=True)

    used_valence: Dict[int, float] = defaultdict(float)
    added_per_atom: Dict[int, int] = defaultdict(int)
    aromatic_degree: Dict[int, int] = defaultdict(int)
    selected: Set[Tuple[int, int, int]] = set()
    rejected_candidates: List[Tuple[Dict[str, Any], str]] = []

    def attempt(candidate: Dict[str, Any], *, repair: bool, relaxed: bool) -> bool:
        i, j, channel = int(candidate["i"]), int(candidate["j"]), int(candidate["ch"])
        first_old, second_old = min(i, j), max(i, j)
        if i not in old_to_new or j not in old_to_new:
            stats["reject_missing_atom_map"] += 1
            return False
        ni, nj = old_to_new[i], old_to_new[j]
        if rw.GetBondBetweenAtoms(ni, nj) is not None:
            stats["reject_duplicate"] += 1
            return False
        true_pair = (first_old, second_old) in true_pairs
        true_aromatic = (first_old, second_old) in true_aromatic_pairs
        if true_pair:
            stats["candidate_true_bond"] += 1
        if true_aromatic:
            stats["candidate_true_aromatic_bond"] += 1
        if not relaxed:
            accepted, reject_reason = decoder._can_add_bond_prefilter(
                ni, nj, channel, new_symbols, used_valence, added_per_atom,
                aromatic_degree, bond_orders, mode, stats, config,
            )
            if not accepted:
                rejected_candidates.append((candidate, reject_reason))
                stats[f"rejected_reason_{reject_reason}"] += 1
                stats[f"rejected_ch_{channel}"] += 1
                if true_pair:
                    stats["rejected_true_bond"] += 1
                    stats[f"rejected_true_bond_reason_{reject_reason}"] += 1
                    stats[f"rejected_true_bond_ch_{channel}"] += 1
                if true_aromatic:
                    stats["rejected_true_aromatic_bond"] += 1
                    stats[f"rejected_true_aromatic_bond_reason_{reject_reason}"] += 1
                return False
        try:
            decoder._add_bond(rw, ni, nj, channel)
            selected.add((first_old, second_old, channel))
            order = float(bond_orders.get(channel, 1.0))
            used_valence[ni] += order
            used_valence[nj] += order
            added_per_atom[ni] += 1
            added_per_atom[nj] += 1
            if channel == 4:
                aromatic_degree[ni] += 1
                aromatic_degree[nj] += 1
            if repair:
                stats["repair_added"] += 1
                if true_pair:
                    stats["repair_added_true_bond"] += 1
                if true_aromatic:
                    stats["repair_added_true_aromatic_bond"] += 1
            else:
                stats["added_first_pass"] += 1
            return True
        except Exception:
            stats["add_bond_exception"] += 1
            return False

    for candidate in candidates:
        if len(selected) >= budget:
            stats["budget_stop_first_pass"] += 1
            break
        attempt(candidate, repair=False, relaxed=False)

    if mode == "patched_arom1_ringfirst_repair":
        repair_pool: List[Dict[str, Any]] = []
        for candidate, _ in rejected_candidates:
            i, j, channel = int(candidate["i"]), int(candidate["j"]), int(candidate["ch"])
            if i not in old_to_new or j not in old_to_new:
                continue
            closes_ring = decoder.candidate_would_close_small_ring(selected, i, j)
            if channel == 4 or closes_ring:
                retry = dict(candidate)
                retry["closes_ring"] = bool(closes_ring)
                repair_pool.append(retry)
        repair_pool.sort(
            key=lambda item: (
                1 if item.get("closes_ring") else 0,
                1 if int(item["ch"]) == 4 else 0,
                float(item["prob"]),
            ),
            reverse=True,
        )
        stats["repair_pool_count"] = len(repair_pool)
        for candidate in repair_pool:
            if len(selected) >= budget:
                stats["budget_stop_repair_pass"] += 1
                break
            attempt(candidate, repair=True, relaxed=bool(config.relaxed_repair))

    stats["selected_bond_count"] = len(selected)
    molecule, final_reason = decoder._sanitize_largest_fragment(rw)
    stats["sanitize_ok_final" if molecule is not None else "sanitize_failed_final"] += 1
    return molecule, final_reason, selected, stats


def summarize_threshold_budget_sweep(
    per_molecule: pd.DataFrame,
    *,
    hard_motifs: Sequence[str],
    minimum_valid_pct: float = 95.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if per_molecule.empty:
        raise ValueError("Cannot summarize an empty sweep.")
    group_columns = ["threshold", "decode_mode", "budget_mode", "budget_multiplier"]
    target_group_columns = group_columns + ["target"]

    target_rows: List[Dict[str, Any]] = []
    for keys, subset in per_molecule.groupby(target_group_columns, sort=False):
        threshold, decode_mode, budget_mode, budget_multiplier, target = keys
        valid_n = int(subset["valid"].sum())
        survived_n = int(subset["motif_survived"].sum())
        target_rows.append({
            "threshold": float(threshold),
            "decode_mode": str(decode_mode),
            "budget_mode": str(budget_mode),
            "budget_multiplier": float(budget_multiplier),
            "target": str(target),
            "n_examples": int(len(subset)),
            "valid_n": valid_n,
            "valid_pct": 100.0 * valid_n / len(subset),
            "motif_survived_n": survived_n,
            "motif_survived_pct_of_valid": 100.0 * survived_n / valid_n if valid_n else 0.0,
            "motif_survived_pct_of_examples": 100.0 * survived_n / len(subset),
            "edge_precision_mean": float(subset["edge_precision"].mean()),
            "edge_recall_mean": float(subset["edge_recall"].mean()),
            "edge_f1_mean": float(subset["edge_f1"].mean()),
            "extra_bonds_mean": float(subset["extra_bonds"].mean()),
            "missing_bonds_mean": float(subset["missing_bonds"].mean()),
            "exact_edge_pair_match_pct": 100.0 * float(subset["exact_edge_pair_match"].mean()),
            "budget_k_median": float(subset["budget_k"].median()),
            "rejected_true_bond_mean": float(subset["rejected_true_bond"].mean()),
            "rejected_true_aromatic_bond_mean": float(subset["rejected_true_aromatic_bond"].mean()),
        })
    target_summary = pd.DataFrame(target_rows)

    global_rows: List[Dict[str, Any]] = []
    hard_set = set(str(value) for value in hard_motifs)
    for keys, subset in per_molecule.groupby(group_columns, sort=False):
        threshold, decode_mode, budget_mode, budget_multiplier = keys
        valid_n = int(subset["valid"].sum())
        survived_n = int(subset["motif_survived"].sum())
        hard = subset[subset["target"].isin(hard_set)]
        hard_valid = int(hard["valid"].sum()) if len(hard) else 0
        hard_survived = int(hard["motif_survived"].sum()) if len(hard) else 0
        global_rows.append({
            "threshold": float(threshold),
            "decode_mode": str(decode_mode),
            "budget_mode": str(budget_mode),
            "budget_multiplier": float(budget_multiplier),
            "n_examples": int(len(subset)),
            "valid_pct": 100.0 * valid_n / len(subset),
            "motif_survived_pct_of_valid": 100.0 * survived_n / valid_n if valid_n else 0.0,
            "motif_survived_pct_of_examples": 100.0 * survived_n / len(subset),
            "hard_motif_survived_pct_of_valid": 100.0 * hard_survived / hard_valid if hard_valid else 0.0,
            "hard_motif_survived_pct_of_examples": 100.0 * hard_survived / len(hard) if len(hard) else 0.0,
            "edge_precision_mean": float(subset["edge_precision"].mean()),
            "edge_recall_mean": float(subset["edge_recall"].mean()),
            "edge_f1_mean": float(subset["edge_f1"].mean()),
            "extra_bonds_mean": float(subset["extra_bonds"].mean()),
            "missing_bonds_mean": float(subset["missing_bonds"].mean()),
            "exact_edge_pair_match_pct": 100.0 * float(subset["exact_edge_pair_match"].mean()),
            "budget_k_median": float(subset["budget_k"].median()),
            "rejected_true_bond_mean": float(subset["rejected_true_bond"].mean()),
            "rejected_true_aromatic_bond_mean": float(subset["rejected_true_aromatic_bond"].mean()),
        })
    global_summary = pd.DataFrame(global_rows)
    # Preserve the original pipeline ranking for auditability.
    global_summary["original_rank_score"] = (
        global_summary["motif_survived_pct_of_valid"]
        + 0.50 * global_summary["hard_motif_survived_pct_of_valid"]
        + 20.0 * global_summary["edge_f1_mean"]
        - global_summary["extra_bonds_mean"]
        - 1.5 * global_summary["missing_bonds_mean"]
    )
    global_summary["eligible_for_production"] = (
        (global_summary["budget_mode"] != "true_bond_count")
        & (global_summary["valid_pct"] >= float(minimum_valid_pct))
    )
    global_summary = global_summary.sort_values(
        ["eligible_for_production", "original_rank_score", "motif_survived_pct_of_examples", "edge_f1_mean"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    eligible = global_summary[global_summary["eligible_for_production"]].copy()
    if eligible.empty:
        raise RuntimeError("No practical decoder setting passed the production validity constraint.")
    selected = eligible.iloc[[0]].copy()

    best_target_rows: List[Dict[str, Any]] = []
    for target, subset in target_summary.groupby("target", sort=False):
        practical = subset[subset["budget_mode"] != "true_bond_count"].copy()
        ranked = practical.sort_values(
            ["motif_survived_pct_of_examples", "edge_f1_mean", "edge_recall_mean", "extra_bonds_mean"],
            ascending=[False, False, False, True],
        )
        best_target_rows.append(ranked.iloc[0].to_dict())
    best_by_target = pd.DataFrame(best_target_rows)
    return target_summary, global_summary, selected, best_by_target
'''

TEST_SOURCE = r'''
from __future__ import annotations

import numpy as np
import pandas as pd

from multimotif_generator.decoder_calibration import (
    decode_graph_probabilities_with_budget,
    estimate_bond_budget,
    summarize_threshold_budget_sweep,
)
from multimotif_generator.patched_decoder import PatchedDecoderConfig

ATOM_TYPES = ("PAD", "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "UNK")


def simple_probabilities():
    adjacency = np.zeros((37, 37, 5), dtype=np.float32)
    adjacency[:, :, 0] = 0.99
    features = np.zeros((37, len(ATOM_TYPES)), dtype=np.float32)
    features[:, 0] = 0.99
    for index in range(4):
        features[index, :] = 0.0
        features[index, 1] = 0.99
    for i, j, probability in ((0, 1, 0.95), (1, 2, 0.90), (2, 3, 0.85)):
        adjacency[i, j, 0] = adjacency[j, i, 0] = 0.01
        adjacency[i, j, 1] = adjacency[j, i, 1] = probability
    return adjacency, features


def test_budget_estimators():
    adjacency, features = simple_probabilities()
    assert estimate_bond_budget(
        mode="none", multiplier=1.0, adjacency_probability=adjacency,
        feature_probability=features, threshold=0.35, unknown_index=12,
    ) is None
    assert estimate_bond_budget(
        mode="atom_count", multiplier=1.0, adjacency_probability=adjacency,
        feature_probability=features, threshold=0.35, unknown_index=12,
    ) == 4
    assert estimate_bond_budget(
        mode="prob_sum", multiplier=1.0, adjacency_probability=adjacency,
        feature_probability=features, threshold=0.35, unknown_index=12,
    ) == 3


def test_decode_budget_cap_is_enforced():
    adjacency, features = simple_probabilities()
    molecule, reason, selected, stats = decode_graph_probabilities_with_budget(
        adjacency, features,
        mode="patched_arom1",
        atom_types=ATOM_TYPES,
        bond_budget_k=2,
        unknown_index=12,
        config=PatchedDecoderConfig(threshold=0.35),
    )
    assert molecule is not None, reason
    assert len(selected) == 2
    assert stats["budget_k"] == 2
    assert stats["budget_stop_first_pass"] >= 1


def test_production_selection_excludes_true_bond_count():
    rows = []
    for mode, survival, budget in (
        ("patched_arom1", 1, "atom_count"),
        ("patched_arom1", 1, "true_bond_count"),
    ):
        for target in ("pyrimidine", "azole"):
            rows.append({
                "threshold": 0.35,
                "decode_mode": mode,
                "budget_mode": budget,
                "budget_multiplier": 1.0,
                "target": target,
                "valid": True,
                "motif_survived": bool(survival),
                "edge_precision": 1.0 if budget == "true_bond_count" else 0.8,
                "edge_recall": 1.0 if budget == "true_bond_count" else 0.8,
                "edge_f1": 1.0 if budget == "true_bond_count" else 0.8,
                "extra_bonds": 0.0,
                "missing_bonds": 0.0,
                "exact_edge_pair_match": True,
                "budget_k": 3,
                "rejected_true_bond": 0,
                "rejected_true_aromatic_bond": 0,
            })
    _, global_summary, selected, _ = summarize_threshold_budget_sweep(
        pd.DataFrame(rows), hard_motifs=("pyrimidine", "azole")
    )
    assert not bool(global_summary.loc[global_summary.budget_mode == "true_bond_count", "eligible_for_production"].iloc[0])
    assert selected.iloc[0]["budget_mode"] == "atom_count"
'''


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def parse_version() -> str:
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)', VERSION_PATH.read_text(encoding="utf-8"))
    if match is None:
        raise RuntimeError("Could not parse package version.")
    return match.group(1)


def set_package_version(version: str) -> None:
    VERSION_PATH.write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    text = PYPROJECT_PATH.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(?m)^version\s*=\s*["\'][^"\']+["\']',
        f'version = "{version}"',
        text,
        count=1,
    )
    if count != 1:
        raise RuntimeError("Could not update pyproject.toml version.")
    PYPROJECT_PATH.write_text(updated, encoding="utf-8")


def verify_inputs() -> Dict[str, Any]:
    required = [
        PACKAGE_ROOT, VERSION_PATH, PYPROJECT_PATH, GRAPH_NPZ, CONDITION_DIR,
        CVAE_FREEZE, PATCHED_DECODER_FREEZE, BEST_CHECKPOINT, PRODUCTION_ADDENDUM,
        PACKAGE_DIR / "patched_decoder.py", PACKAGE_DIR / "cvae_model.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required artifacts: " + ", ".join(missing))
    if parse_version() != OLD_VERSION:
        raise RuntimeError(f"Expected package {OLD_VERSION}, found {parse_version()}.")
    for manifest_path in (CVAE_FREEZE, PATCHED_DECODER_FREEZE, PRODUCTION_ADDENDUM):
        manifest = read_json(manifest_path)
        if manifest.get("status") != "PASS":
            raise RuntimeError(f"Required manifest is not PASS: {manifest_path}")
    checkpoint = torch_load(BEST_CHECKPOINT)
    if checkpoint.get("model_family") != EXPECTED_CHECKPOINT_FAMILY:
        raise RuntimeError("Best checkpoint is not CVAE-only.")
    if checkpoint.get("architecture_sha256") != EXPECTED_ARCHITECTURE_SHA256:
        raise RuntimeError("Checkpoint architecture mismatch.")
    if int(checkpoint.get("completed_epoch")) != EXPECTED_BEST_EPOCH:
        raise RuntimeError("Checkpoint is not the epoch-3 best-validation model.")
    return {"checkpoint": checkpoint}


def write_sources() -> None:
    MODULE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODULE_PATH.write_text(MODULE_SOURCE, encoding="utf-8")
    TEST_PATH.write_text(TEST_SOURCE, encoding="utf-8")
    set_package_version(NEW_VERSION)
    py_compile.compile(str(MODULE_PATH), doraise=True)
    py_compile.compile(str(TEST_PATH), doraise=True)


def run_tests() -> Dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PACKAGE_ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(TEST_DIR), "-q"],
        cwd=str(PACKAGE_ROOT),
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(result.stdout)
    if result.returncode != 0:
        raise RuntimeError("Package tests failed.")
    return {"status": "PASS", "returncode": int(result.returncode), "stdout": result.stdout}


def load_package_modules():
    source = str(PACKAGE_ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    for name in list(sys.modules):
        if name == "multimotif_generator" or name.startswith("multimotif_generator."):
            del sys.modules[name]
    interface = importlib.import_module("multimotif_generator.pytorch_interface")
    model_module = importlib.import_module("multimotif_generator.cvae_model")
    decoder_module = importlib.import_module("multimotif_generator.patched_decoder")
    calibration_module = importlib.import_module("multimotif_generator.decoder_calibration")
    return interface, model_module, decoder_module, calibration_module


def select_rows(profile, motif_names: Sequence[str], split_code: int, requested: int) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(SEED + 1000 * int(split_code))
    split_rows = np.where(profile.split_codes == int(split_code))[0]
    selected: Dict[str, np.ndarray] = {}
    for motif_index, motif in enumerate(motif_names):
        candidates = split_rows[
            (profile.condition_matrix[split_rows, motif_index] == 1)
            & (profile.condition_matrix[split_rows].sum(axis=1) == 1)
        ]
        if len(candidates) == 0:
            raise RuntimeError(f"No frozen split rows for motif {motif}, split code {split_code}.")
        count = min(int(requested), len(candidates))
        selected[motif] = np.asarray(rng.choice(candidates, size=count, replace=False), dtype=np.int64)
    return selected


def collect_probability_examples(
    *,
    model,
    device: torch.device,
    graphs,
    profile,
    selected_rows: Mapping[str, np.ndarray],
) -> List[Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []
    with torch.inference_mode():
        for motif_index, motif in enumerate(graphs.motif_names):
            rows = selected_rows[motif]
            for batch_start in range(0, len(rows), BATCH_SIZE):
                condition_rows = rows[batch_start: batch_start + BATCH_SIZE]
                graph_indices = profile.base_indices[condition_rows]
                adjacency_true = graphs.adjacency[graph_indices].astype(np.float32)
                features_true = graphs.features[graph_indices].astype(np.float32)
                conditions = profile.condition_matrix[condition_rows].astype(np.float32)
                adjacency_tensor = torch.from_numpy(adjacency_true).to(device)
                feature_tensor = torch.from_numpy(features_true).to(device)
                condition_tensor = torch.from_numpy(conditions).to(device)
                means, _, _ = model.encoder(adjacency_tensor, feature_tensor, condition_tensor, sample=False)
                adjacency_logits, feature_logits = model.decoder(means, condition_tensor)
                adjacency_probability = torch.softmax(adjacency_logits, dim=-1).cpu().numpy()
                feature_probability = torch.softmax(feature_logits, dim=-1).cpu().numpy()
                for local_index, graph_index in enumerate(graph_indices):
                    examples.append({
                        "target": str(motif),
                        "target_idx": int(motif_index),
                        "condition_row_index": int(condition_rows[local_index]),
                        "graph_index": int(graph_index),
                        "smiles_true": str(graphs.graph_key_smiles[int(graph_index)]),
                        "adjacency_true": adjacency_true[local_index],
                        "features_true": features_true[local_index],
                        "adjacency_probability": adjacency_probability[local_index],
                        "feature_probability": feature_probability[local_index],
                    })
            print(f"{motif:18s} collected {len(rows)} posterior-mean reconstructions")
    return examples


def setting_grid() -> List[Tuple[float, str, str, float]]:
    settings: List[Tuple[float, str, str, float]] = []
    for threshold in THRESHOLDS:
        for decode_mode in DECODE_MODES:
            for budget_mode in BUDGET_MODES:
                multipliers = (1.0,) if budget_mode == "none" else BUDGET_MULTIPLIERS
                for multiplier in multipliers:
                    settings.append((float(threshold), str(decode_mode), str(budget_mode), float(multiplier)))
    return settings


def evaluate_settings(
    *,
    examples: Sequence[Mapping[str, Any]],
    settings: Sequence[Tuple[float, str, str, float]],
    atom_types: Sequence[str],
    decoder_module,
    calibration_module,
    progress_label: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    unknown_index = atom_types.index("UNK")
    diagnostic_columns = [
        "candidate_count", "selected_bond_count", "true_bond_count",
        "true_aromatic_bond_count", "candidate_true_bond", "candidate_true_aromatic_bond",
        "rejected_true_bond", "rejected_true_aromatic_bond", "reject_valence",
        "reject_degree_cap", "reject_aromatic_degree_cap", "budget_stop_first_pass",
        "budget_stop_repair_pass", "repair_pool_count", "repair_added",
        "repair_added_true_bond", "repair_added_true_aromatic_bond",
        "sanitize_ok_final", "sanitize_failed_final",
    ]
    total_settings = len(settings)
    start = time.perf_counter()
    for setting_index, (threshold, decode_mode, budget_mode, multiplier) in enumerate(settings, start=1):
        print(
            f"{progress_label} setting {setting_index:3d}/{total_settings}: "
            f"threshold={threshold:.2f} decode={decode_mode} budget={budget_mode} multiplier={multiplier:.2f}"
        )
        decode_config = decoder_module.PatchedDecoderConfig(threshold=float(threshold))
        for example_id, example in enumerate(examples):
            true_edges = decoder_module.true_typed_edges(
                example["adjacency_true"], example["features_true"], pad_index=0
            )
            budget_k = calibration_module.estimate_bond_budget(
                mode=budget_mode,
                multiplier=multiplier,
                adjacency_probability=example["adjacency_probability"],
                feature_probability=example["feature_probability"],
                threshold=threshold,
                true_adjacency=example["adjacency_true"],
                true_features=example["features_true"],
                pad_index=0,
                unknown_index=unknown_index,
            )
            molecule, reason, selected_edges, stats = calibration_module.decode_graph_probabilities_with_budget(
                example["adjacency_probability"],
                example["feature_probability"],
                mode=decode_mode,
                atom_types=atom_types,
                bond_budget_k=budget_k,
                pad_index=0,
                unknown_index=unknown_index,
                true_edges=true_edges,
                config=decode_config,
            )
            valid = molecule is not None
            survived = bool(valid and decoder_module.target_hit(molecule, example["target"]))
            metrics = decoder_module.edge_metrics(
                selected_edges,
                example["adjacency_true"],
                example["features_true"],
                pad_index=0,
            )
            row = {
                "example_id": int(example_id),
                "target": str(example["target"]),
                "target_idx": int(example["target_idx"]),
                "condition_row_index": int(example["condition_row_index"]),
                "graph_index": int(example["graph_index"]),
                "smiles_true": str(example["smiles_true"]),
                "threshold": float(threshold),
                "decode_mode": str(decode_mode),
                "budget_mode": str(budget_mode),
                "budget_multiplier": float(multiplier),
                "budget_k": -1 if budget_k is None else int(budget_k),
                "valid": bool(valid),
                "motif_survived": bool(survived),
                "decode_reason": str(reason),
                "smiles_decoded": decoder_module.canonical_decoded_smiles(molecule),
            }
            row.update(metrics)
            for column in diagnostic_columns:
                row[column] = int(stats.get(column, 0))
            rows.append(row)
    elapsed = time.perf_counter() - start
    print(f"{progress_label} evaluation elapsed seconds: {elapsed:.1f}")
    return pd.DataFrame(rows)


def summarize_single_setting(per_molecule: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    target_rows: List[Dict[str, Any]] = []
    for target, subset in per_molecule.groupby("target", sort=False):
        valid_n = int(subset.valid.sum())
        survived_n = int(subset.motif_survived.sum())
        target_rows.append({
            "target": str(target),
            "n_examples": int(len(subset)),
            "valid_pct": 100.0 * valid_n / len(subset),
            "motif_survived_pct_of_valid": 100.0 * survived_n / valid_n if valid_n else 0.0,
            "motif_survived_pct_of_examples": 100.0 * survived_n / len(subset),
            "edge_precision_mean": float(subset.edge_precision.mean()),
            "edge_recall_mean": float(subset.edge_recall.mean()),
            "edge_f1_mean": float(subset.edge_f1.mean()),
            "extra_bonds_mean": float(subset.extra_bonds.mean()),
            "missing_bonds_mean": float(subset.missing_bonds.mean()),
            "exact_edge_pair_match_pct": 100.0 * float(subset.exact_edge_pair_match.mean()),
        })
    valid_n = int(per_molecule.valid.sum())
    survived_n = int(per_molecule.motif_survived.sum())
    global_summary = pd.DataFrame([{
        "n_examples": int(len(per_molecule)),
        "valid_pct": 100.0 * valid_n / len(per_molecule),
        "motif_survived_pct_of_valid": 100.0 * survived_n / valid_n if valid_n else 0.0,
        "motif_survived_pct_of_examples": 100.0 * survived_n / len(per_molecule),
        "edge_precision_mean": float(per_molecule.edge_precision.mean()),
        "edge_recall_mean": float(per_molecule.edge_recall.mean()),
        "edge_f1_mean": float(per_molecule.edge_f1.mean()),
        "extra_bonds_mean": float(per_molecule.extra_bonds.mean()),
        "missing_bonds_mean": float(per_molecule.missing_bonds.mean()),
        "exact_edge_pair_match_pct": 100.0 * float(per_molecule.exact_edge_pair_match.mean()),
    }])
    return pd.DataFrame(target_rows), global_summary


def run_calibration(inputs: Mapping[str, Any], tests: Mapping[str, Any]) -> Dict[str, Any]:
    interface, model_module, decoder_module, calibration_module = load_package_modules()
    graphs = interface.load_graph_arrays(GRAPH_NPZ)
    profile = interface.load_condition_profile(
        CONDITION_DIR, PROFILE_NAME, EXPECTED_PROFILE_HASH, EXPECTED_PROFILE_ROWS
    )
    atom_types = tuple(graphs.atom_vocabulary)
    if tuple(graphs.motif_names) != tuple(decoder_module.MOTIF_NAMES):
        raise RuntimeError("Frozen motif order does not match packaged decoder.")
    if atom_types[0] != "PAD" or "UNK" not in atom_types:
        raise RuntimeError("Frozen atom vocabulary is not decoder-compatible.")

    config = model_module.CVAEConfig()
    model = model_module.OriginalCVAEOnlyBundle(config)
    model.load_state_dict(inputs["checkpoint"]["model_state_dict"], strict=True)
    architecture_hash = model_module.architecture_sha256(model, config)
    parameter_count = model_module.parameter_count(model)
    if architecture_hash != EXPECTED_ARCHITECTURE_SHA256 or parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("Packaged model identity mismatch before calibration.")
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    print("Device:", device)

    validation_rows = select_rows(profile, graphs.motif_names, split_code=1, requested=SAMPLES_PER_TARGET_VALIDATION)
    test_rows = select_rows(profile, graphs.motif_names, split_code=2, requested=SAMPLES_PER_TARGET_TEST)
    validation_counts = {name: int(len(rows)) for name, rows in validation_rows.items()}
    test_counts = {name: int(len(rows)) for name, rows in test_rows.items()}
    print("Frozen validation examples selected:", validation_counts)
    print("Frozen test examples reserved:", test_counts)

    print("\nCollecting validation probability tensors once...")
    validation_examples = collect_probability_examples(
        model=model, device=device, graphs=graphs, profile=profile, selected_rows=validation_rows
    )
    settings = setting_grid()
    expected_settings = len(THRESHOLDS) * len(DECODE_MODES) * (1 + 3 * len(BUDGET_MULTIPLIERS))
    if len(settings) != expected_settings:
        raise RuntimeError(f"Setting-grid mismatch: {len(settings)} != {expected_settings}")
    print("Total validation sweep settings:", len(settings))
    validation_detail = evaluate_settings(
        examples=validation_examples,
        settings=settings,
        atom_types=atom_types,
        decoder_module=decoder_module,
        calibration_module=calibration_module,
        progress_label="VALIDATION",
    )
    expected_validation_rows = len(validation_examples) * len(settings)
    if len(validation_detail) != expected_validation_rows:
        raise RuntimeError(
            f"Validation detail row mismatch: {len(validation_detail)} != {expected_validation_rows}"
        )
    target_summary, global_summary, selected_frame, best_by_target = calibration_module.summarize_threshold_budget_sweep(
        validation_detail,
        hard_motifs=HARD_MOTIFS,
        minimum_valid_pct=MIN_PRODUCTION_VALID_PCT,
    )
    selected_row = selected_frame.iloc[0]
    selected_setting = {
        "threshold": float(selected_row.threshold),
        "decode_mode": str(selected_row.decode_mode),
        "budget_mode": str(selected_row.budget_mode),
        "budget_multiplier": float(selected_row.budget_multiplier),
    }
    if selected_setting["budget_mode"] == "true_bond_count":
        raise RuntimeError("Label-informed true_bond_count was incorrectly selected for production.")
    print("\nLocked practical decoder setting from validation:", selected_setting)

    print("\nCollecting reserved test probability tensors once...")
    test_examples = collect_probability_examples(
        model=model, device=device, graphs=graphs, profile=profile, selected_rows=test_rows
    )
    selected_tuple = [(
        selected_setting["threshold"],
        selected_setting["decode_mode"],
        selected_setting["budget_mode"],
        selected_setting["budget_multiplier"],
    )]
    test_detail = evaluate_settings(
        examples=test_examples,
        settings=selected_tuple,
        atom_types=atom_types,
        decoder_module=decoder_module,
        calibration_module=calibration_module,
        progress_label="LOCKED TEST",
    )
    test_target_summary, test_global_summary = summarize_single_setting(test_detail)

    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "validation_detail": STAGING_DIR / "PATCHED_SWEEP_validation_per_molecule_detail.csv.gz",
        "validation_target": STAGING_DIR / "PATCHED_SWEEP_validation_summary_by_target.csv",
        "validation_global": STAGING_DIR / "PATCHED_SWEEP_validation_global_summary.csv",
        "validation_best_by_target": STAGING_DIR / "PATCHED_SWEEP_validation_best_by_target.csv",
        "selected_config": STAGING_DIR / "PATCHED_SWEEP_selected_decoder_config.json",
        "test_detail": STAGING_DIR / "PATCHED_SWEEP_locked_test_per_molecule_detail.csv.gz",
        "test_target": STAGING_DIR / "PATCHED_SWEEP_locked_test_summary_by_target.csv",
        "test_global": STAGING_DIR / "PATCHED_SWEEP_locked_test_global_summary.csv",
        "manifest": STAGING_DIR / "PATCHED_SWEEP_calibration_manifest.json",
    }
    validation_detail.to_csv(paths["validation_detail"], index=False, compression="gzip")
    target_summary.to_csv(paths["validation_target"], index=False)
    global_summary.to_csv(paths["validation_global"], index=False)
    best_by_target.to_csv(paths["validation_best_by_target"], index=False)
    test_detail.to_csv(paths["test_detail"], index=False, compression="gzip")
    test_target_summary.to_csv(paths["test_target"], index=False)
    test_global_summary.to_csv(paths["test_global"], index=False)

    selected_payload = {
        "status": "PASS",
        "model_family": "CVAE_ONLY",
        "package_version": NEW_VERSION,
        "selection_split": "validation",
        "locked_test_split_used_only_after_selection": True,
        "checkpoint": str(BEST_CHECKPOINT),
        "checkpoint_epoch": EXPECTED_BEST_EPOCH,
        "architecture_sha256": architecture_hash,
        "parameter_count": parameter_count,
        "profile": PROFILE_NAME,
        "profile_sha256": EXPECTED_PROFILE_HASH,
        "selected_setting": selected_setting,
        "selection_metrics": {
            key: (bool(value) if isinstance(value, (np.bool_, bool)) else float(value) if isinstance(value, (np.floating, float)) else int(value) if isinstance(value, (np.integer, int)) else str(value))
            for key, value in selected_row.to_dict().items()
        },
        "test_metrics": test_global_summary.iloc[0].to_dict(),
        "true_bond_count_excluded_from_production_selection": True,
        "minimum_production_valid_pct": MIN_PRODUCTION_VALID_PCT,
        "latent_used": "z_mean",
        "training_performed": False,
        "prior_generation_performed": False,
        "flow_matching_performed": False,
        "wgan_component": False,
    }
    paths["selected_config"].write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    manifest = {
        "status": "PASS",
        "audit": "CORRECTED_ORIGINAL_THRESHOLD_BUDGET_CALIBRATION",
        "scientific_contract": {
            "validation_split_used_for_setting_selection": True,
            "test_split_evaluated_once_after_locking_setting": True,
            "best_validation_cvae_checkpoint_only": True,
            "posterior_mean_reconstruction": True,
            "complete_original_grid_evaluated": True,
            "true_bond_count_retained_as_diagnostic_ceiling": True,
            "true_bond_count_excluded_from_production_selection": True,
            "no_training": True,
        },
        "identity": {
            "package_version": NEW_VERSION,
            "architecture_sha256": architecture_hash,
            "parameter_count": parameter_count,
            "checkpoint_sha256": sha256_file(BEST_CHECKPOINT),
            "profile_sha256": EXPECTED_PROFILE_HASH,
        },
        "counts": {
            "validation_examples": int(len(validation_examples)),
            "test_examples": int(len(test_examples)),
            "sweep_settings": int(len(settings)),
            "validation_setting_rows": int(len(validation_detail)),
            "test_setting_rows": int(len(test_detail)),
        },
        "selected_setting": selected_setting,
        "package_tests": tests,
        "outputs": {key: str(path) for key, path in paths.items() if key != "manifest"},
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Commit staging atomically after all outputs have been written.
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    STAGING_DIR.rename(OUTPUT_DIR)
    final_paths = {key: OUTPUT_DIR / path.name for key, path in paths.items()}
    manifest_path = final_paths["manifest"]
    committed_manifest = read_json(manifest_path)
    committed_manifest["outputs"] = {
        key: str(path) for key, path in final_paths.items() if key != "manifest"
    }
    committed_manifest["output_sha256"] = {
        key: sha256_file(path) for key, path in final_paths.items() if key != "manifest"
    }
    manifest_path.write_text(json.dumps(committed_manifest, indent=2), encoding="utf-8")
    return {
        "paths": final_paths,
        "manifest": committed_manifest,
        "selected": selected_payload,
        "validation_global": global_summary,
        "test_global": test_global_summary,
    }


def freeze_package(result: Mapping[str, Any], tests: Mapping[str, Any]) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPRO_DIR.mkdir(parents=True, exist_ok=True)
    selected_payload = result["selected"]
    SELECTED_CONFIG_PATH.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")
    freeze = {
        "status": "PASS",
        "package_version": NEW_VERSION,
        "artifact": "decoder_calibration_v1",
        "source": {
            "module": str(MODULE_PATH),
            "module_sha256": sha256_file(MODULE_PATH),
            "test": str(TEST_PATH),
            "test_sha256": sha256_file(TEST_PATH),
        },
        "production_identity": {
            "checkpoint": str(BEST_CHECKPOINT),
            "checkpoint_sha256": sha256_file(BEST_CHECKPOINT),
            "architecture_sha256": EXPECTED_ARCHITECTURE_SHA256,
            "parameter_count": EXPECTED_PARAMETER_COUNT,
            "best_epoch": EXPECTED_BEST_EPOCH,
        },
        "selected_decoder_config": str(SELECTED_CONFIG_PATH),
        "selected_decoder_config_sha256": sha256_file(SELECTED_CONFIG_PATH),
        "calibration_manifest": str(result["paths"]["manifest"]),
        "calibration_manifest_sha256": sha256_file(result["paths"]["manifest"]),
        "package_tests": tests,
        "training_restarted": False,
        "decoder_calibration_completed": True,
        "prior_generation_started": False,
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    reproduction = dict(freeze)
    reproduction["freeze_manifest"] = str(FREEZE_PATH)
    reproduction["freeze_manifest_sha256"] = sha256_file(FREEZE_PATH)
    (REPRO_DIR / "DECODER_CALIBRATION_package_reproduction_manifest.json").write_text(
        json.dumps(reproduction, indent=2), encoding="utf-8"
    )


def main() -> None:
    print("RDKit dependency: PASS")
    print("RDKit runtime version:", rdBase.rdkitVersion)
    print("=" * 120)
    print("PACKAGE v0.8.0 + CORRECTED ORIGINAL THRESHOLD/BOND-BUDGET CALIBRATION")
    print("=" * 120)
    print("Model training: NO")
    print("Prior generation: NO")
    print("Flow Matching: NO")
    print("Selection split: frozen validation")
    print("Locked evaluation split: frozen test")
    print("Checkpoint:", BEST_CHECKPOINT)
    inputs = verify_inputs()
    print("Package v0.7.0 + epoch-3 checkpoint verification: PASS")

    backup_dir = Path(tempfile.mkdtemp(prefix="decoder_v080_backup_"))
    tracked = [MODULE_PATH, TEST_PATH, VERSION_PATH, PYPROJECT_PATH]
    existed = {path: path.exists() for path in tracked}
    for path in tracked:
        if path.exists():
            shutil.copy2(path, backup_dir / path.name)
    try:
        write_sources()
        print("Package source syntax checks: PASS")
        tests = run_tests()
        print("All package tests: PASS")
        result = run_calibration(inputs, tests)
        freeze_package(result, tests)
    except Exception:
        print("\nPACKAGE/CALIBRATION FAILED — restoring transaction backup.")
        for path in tracked:
            backup = backup_dir / path.name
            if existed[path] and backup.exists():
                shutil.copy2(backup, path)
            elif not existed[path] and path.exists():
                path.unlink()
        if STAGING_DIR.exists():
            shutil.rmtree(STAGING_DIR, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)

    selected = result["selected"]["selected_setting"]
    print("\nTop eligible validation settings:")
    eligible = result["validation_global"][result["validation_global"].eligible_for_production]
    display_columns = [
        "threshold", "decode_mode", "budget_mode", "budget_multiplier", "valid_pct",
        "motif_survived_pct_of_examples", "hard_motif_survived_pct_of_examples",
        "edge_precision_mean", "edge_recall_mean", "edge_f1_mean",
        "extra_bonds_mean", "missing_bonds_mean", "original_rank_score",
    ]
    print(eligible[display_columns].head(20).to_string(index=False))
    print("\nLocked test result:")
    print(result["test_global"].to_string(index=False))
    print("\n" + "=" * 120)
    print("PACKAGE v0.8.0 + DECODER CALIBRATION COMPLETE: PASS")
    print("=" * 120)
    print("Package version:", parse_version())
    print("Model family: CVAE ONLY")
    print("Best checkpoint epoch:", EXPECTED_BEST_EPOCH)
    print("Selected from: frozen validation split")
    print("Evaluated once on: frozen test split")
    print("Selected threshold:", selected["threshold"])
    print("Selected decode mode:", selected["decode_mode"])
    print("Selected budget mode:", selected["budget_mode"])
    print("Selected budget multiplier:", selected["budget_multiplier"])
    print("true_bond_count used for production selection: NO")
    print("Package tests: PASS")
    print("Validation global summary:", result["paths"]["validation_global"])
    print("Locked test global summary:", result["paths"]["test_global"])
    print("Selected config:", SELECTED_CONFIG_PATH)
    print("Freeze manifest:", FREEZE_PATH)
    print("Training restarted: NO")
    print("Prior generation started: NO")
    print("Next action: reconstruction/prior/oracle/posterior-bank evaluation with the frozen selected decoder setting")


if __name__ == "__main__":
    main()
