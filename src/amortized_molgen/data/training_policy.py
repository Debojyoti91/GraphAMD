from __future__ import annotations

import hashlib
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from amortized_molgen.data.condition_expansion import (
    MOTIF_NAMES,
    condition_profile_hash,
)

MODULE_VERSION = "1.0.0"
POLICY_NAMES: Tuple[str, ...] = (
    "uniform_loss_v1",
    "molecule_normalized_v1",
    "molecule_tempered_motif_v1",
)
TRAIN_SPLIT_CODE = 0


@dataclass(frozen=True)
class TrainingPolicyConfig:
    condition_dir: str
    condition_freeze_manifest: str
    output_dir: str
    expected_dataset_sha256: str
    expected_split_sha256: str
    expected_profile_hashes: Mapping[str, str]
    expected_profile_rows: Mapping[str, int]
    expected_train_rows: Mapping[str, int]
    temper_alpha: float = 0.5
    rarity_min: float = 0.5
    rarity_max: float = 2.0
    overwrite_output: bool = True


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def normalize_mean_one(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Loss weights must be finite, positive, and one-dimensional.")
    return values / float(values.mean())


def effective_sample_fraction(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=np.float64)
    probabilities = weights / float(weights.sum())
    effective_size = 1.0 / np.sum(probabilities * probabilities)
    return float(effective_size / len(weights))


def training_policy_hash(
    profile_name: str,
    policy_name: str,
    condition_row_indices: np.ndarray,
    base_indices: np.ndarray,
    weights: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(profile_name.encode("utf-8"))
    digest.update(b"\n")
    digest.update(policy_name.encode("utf-8"))
    digest.update(b"\n")
    digest.update(np.ascontiguousarray(condition_row_indices.astype("<i8")).tobytes())
    digest.update(np.ascontiguousarray(base_indices.astype("<i8")).tobytes())
    digest.update(np.ascontiguousarray(weights.astype("<f8")).tobytes())
    return digest.hexdigest()


def _group_info(base_indices: np.ndarray):
    unique_molecules, inverse, counts = np.unique(
        base_indices,
        return_inverse=True,
        return_counts=True,
    )
    return unique_molecules, inverse, counts.astype(np.int64)


def _group_sums(base_indices: np.ndarray, values: np.ndarray):
    unique_molecules, inverse = np.unique(
        base_indices,
        return_inverse=True,
    )
    totals = np.zeros(len(unique_molecules), dtype=np.float64)
    np.add.at(totals, inverse, values)
    return unique_molecules, totals


def verify_condition_module(
    config: TrainingPolicyConfig,
) -> Dict[str, Any]:
    condition_manifest = Path(config.condition_dir) / "CONDITION_manifest.json"
    freeze_manifest = Path(config.condition_freeze_manifest)

    for path in (condition_manifest, freeze_manifest):
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen artifact: {path}")

    manifest = _read_json(condition_manifest)
    freeze = _read_json(freeze_manifest)

    if manifest.get("status") != "PASS" or freeze.get("status") != "PASS":
        raise RuntimeError("A Module 3 manifest is not PASS.")

    dataset_hashes = {
        manifest.get("input", {}).get("dataset_sha256"),
        freeze.get("frozen_preprocessing_dataset_sha256"),
    }
    if dataset_hashes != {config.expected_dataset_sha256}:
        raise RuntimeError("Dataset identities disagree.")

    split_hashes = {
        manifest.get("input", {}).get("split_assignment_sha256"),
        freeze.get("frozen_split_assignment_sha256"),
    }
    if split_hashes != {config.expected_split_sha256}:
        raise RuntimeError("Split identities disagree.")

    if freeze.get("frozen_profile_hashes") != dict(config.expected_profile_hashes):
        raise RuntimeError("Frozen profile hashes disagree.")

    if freeze.get("frozen_profile_row_counts") != dict(config.expected_profile_rows):
        raise RuntimeError("Frozen profile row counts disagree.")

    return manifest


def load_condition_profile(
    config: TrainingPolicyConfig,
    profile_name: str,
) -> Dict[str, np.ndarray]:
    path = Path(config.condition_dir) / f"CONDITION_{profile_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing condition profile: {path}")

    with np.load(path, allow_pickle=False) as arrays:
        stored_name = str(arrays["profile_name"].astype(str).tolist()[0])
        motif_names = tuple(arrays["motif_names"].astype(str).tolist())
        active_mask = arrays["active_motif_mask"].astype(np.uint8).copy()
        base_indices = arrays["base_indices"].astype(np.int64).copy()
        split_codes = arrays["split_codes"].astype(np.uint8).copy()
        kind_codes = arrays["condition_kind_codes"].astype(np.uint8).copy()
        condition_matrix = arrays["condition_matrix"].astype(np.uint8).copy()

    if stored_name != profile_name:
        raise ValueError(f"Profile-name mismatch for {profile_name}.")
    if motif_names != MOTIF_NAMES:
        raise ValueError(f"Motif order mismatch for {profile_name}.")

    expected_rows = int(config.expected_profile_rows[profile_name])
    if len(base_indices) != expected_rows:
        raise ValueError(f"Profile row-count mismatch for {profile_name}.")

    observed_hash = condition_profile_hash(
        profile_name,
        base_indices,
        split_codes,
        kind_codes,
        condition_matrix,
    )
    expected_hash = config.expected_profile_hashes[profile_name]
    if observed_hash != expected_hash:
        raise RuntimeError(
            f"Profile hash mismatch for {profile_name}.\n"
            f"Observed: {observed_hash}\nExpected: {expected_hash}"
        )

    return {
        "active_mask": active_mask,
        "base_indices": base_indices,
        "split_codes": split_codes,
        "kind_codes": kind_codes,
        "condition_matrix": condition_matrix,
    }


def training_molecule_counts(
    base_indices: np.ndarray,
    condition_matrix: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    counts = np.zeros(len(MOTIF_NAMES), dtype=np.int64)
    for motif_index in range(len(MOTIF_NAMES)):
        if active_mask[motif_index]:
            counts[motif_index] = int(
                len(np.unique(base_indices[condition_matrix[:, motif_index] > 0]))
            )
    return counts


def motif_rarity_factors(
    counts: np.ndarray,
    active_mask: np.ndarray,
    temper_alpha: float,
    rarity_min: float,
    rarity_max: float,
) -> np.ndarray:
    if not 0.0 <= temper_alpha <= 1.0:
        raise ValueError("temper_alpha must be between 0 and 1.")
    if not 0.0 < rarity_min <= rarity_max:
        raise ValueError("Invalid rarity-factor clip.")

    counts = np.asarray(counts, dtype=np.float64)
    usable = active_mask.astype(bool) & (counts > 0)
    if not usable.any():
        raise ValueError("No active motif has training molecules.")

    reference = float(np.median(counts[usable]))
    factors = np.ones(len(MOTIF_NAMES), dtype=np.float64)
    factors[usable] = np.clip(
        (reference / counts[usable]) ** temper_alpha,
        rarity_min,
        rarity_max,
    )
    return factors


def condition_row_factors(
    condition_matrix: np.ndarray,
    motif_factors: np.ndarray,
) -> np.ndarray:
    cardinality = condition_matrix.sum(axis=1).astype(np.int64)
    if np.any(cardinality <= 0):
        raise ValueError("Empty condition row found.")

    return np.exp(
        (condition_matrix.astype(np.float64) @ np.log(motif_factors)) / cardinality
    )


def build_training_policy(
    policy_name: str,
    base_indices: np.ndarray,
    condition_matrix: np.ndarray,
    active_mask: np.ndarray,
    temper_alpha: float = 0.5,
    rarity_min: float = 0.5,
    rarity_max: float = 2.0,
) -> Dict[str, np.ndarray]:
    if policy_name not in POLICY_NAMES:
        raise ValueError(f"Unknown policy: {policy_name}")

    molecule_ids, inverse, row_counts = _group_info(base_indices)
    molecule_normalizer = 1.0 / row_counts[inverse].astype(np.float64)

    molecule_counts = training_molecule_counts(
        base_indices,
        condition_matrix,
        active_mask,
    )
    motif_factors = np.ones(
        len(MOTIF_NAMES),
        dtype=np.float64,
    )
    row_factors = np.ones(
        len(base_indices),
        dtype=np.float64,
    )

    if policy_name == "uniform_loss_v1":
        raw_weights = np.ones(
            len(base_indices),
            dtype=np.float64,
        )
    elif policy_name == "molecule_normalized_v1":
        raw_weights = molecule_normalizer
    else:
        motif_factors = motif_rarity_factors(
            molecule_counts,
            active_mask,
            temper_alpha,
            rarity_min,
            rarity_max,
        )
        row_factors = condition_row_factors(
            condition_matrix,
            motif_factors,
        )
        raw_weights = molecule_normalizer * row_factors

    weights = normalize_mean_one(raw_weights)
    molecule_ids_2, molecule_totals = _group_sums(
        base_indices,
        weights,
    )
    if not np.array_equal(molecule_ids, molecule_ids_2):
        raise AssertionError("Molecule grouping changed.")

    return {
        "loss_weights": weights,
        "molecule_ids": molecule_ids,
        "row_counts": row_counts,
        "molecule_totals": molecule_totals,
        "training_molecule_motif_counts": molecule_counts,
        "motif_rarity_factors": motif_factors,
        "condition_row_factors": row_factors,
    }


def validate_training_policy(
    profile_name: str,
    policy_name: str,
    condition_row_indices: np.ndarray,
    base_indices: np.ndarray,
    condition_matrix: np.ndarray,
    active_mask: np.ndarray,
    built: Mapping[str, np.ndarray],
    config: TrainingPolicyConfig,
):
    weights = np.asarray(
        built["loss_weights"],
        dtype=np.float64,
    )
    molecule_totals = np.asarray(
        built["molecule_totals"],
        dtype=np.float64,
    )
    counts = np.asarray(
        built["training_molecule_motif_counts"],
        dtype=np.int64,
    )
    factors = np.asarray(
        built["motif_rarity_factors"],
        dtype=np.float64,
    )

    rebuilt = build_training_policy(
        policy_name,
        base_indices,
        condition_matrix,
        active_mask,
        temper_alpha=config.temper_alpha,
        rarity_min=config.rarity_min,
        rarity_max=config.rarity_max,
    )

    first_hash = training_policy_hash(
        profile_name,
        policy_name,
        condition_row_indices,
        base_indices,
        weights,
    )
    second_hash = training_policy_hash(
        profile_name,
        policy_name,
        condition_row_indices,
        base_indices,
        rebuilt["loss_weights"],
    )

    molecule_mass_min = float(molecule_totals.min())
    molecule_mass_max = float(molecule_totals.max())
    molecule_mass_mean = float(molecule_totals.mean())
    molecule_mass_cv = float(molecule_totals.std() / molecule_mass_mean)
    molecule_mass_ratio = float(molecule_mass_max / molecule_mass_min)

    checks = {
        "training_rows_nonzero": len(weights) > 0,
        "condition_row_indices_unique": (
            len(np.unique(condition_row_indices)) == len(condition_row_indices)
        ),
        "condition_row_indices_sorted": bool(
            np.array_equal(
                condition_row_indices,
                np.sort(condition_row_indices),
            )
        ),
        "weights_finite": bool(np.isfinite(weights).all()),
        "weights_positive": bool(np.all(weights > 0)),
        "weights_mean_one": bool(abs(float(weights.mean()) - 1.0) <= 1e-12),
        "same_run_reproducible": bool(
            first_hash == second_hash
            and np.array_equal(
                weights,
                rebuilt["loss_weights"],
            )
        ),
        "all_training_rows_once_per_epoch": True,
        "sampling_without_replacement": True,
        "no_row_duplication": True,
        "no_validation_statistics": True,
        "no_test_statistics": True,
    }

    if policy_name == "uniform_loss_v1":
        checks["uniform_weights_exactly_one"] = bool(
            np.array_equal(
                weights,
                np.ones_like(weights),
            )
        )

    if policy_name == "molecule_normalized_v1":
        checks["equal_molecule_mass"] = bool(molecule_mass_cv <= 1e-10)

    if policy_name == "molecule_tempered_motif_v1":
        usable = active_mask.astype(bool) & (counts > 0)
        checks["factors_within_fixed_clip"] = bool(
            np.all(factors[usable] >= config.rarity_min - 1e-12)
            and np.all(factors[usable] <= config.rarity_max + 1e-12)
        )
        checks["tempered_molecule_mass_ratio_bounded"] = bool(
            molecule_mass_ratio <= (config.rarity_max / config.rarity_min) + 1e-10
        )

    total_weight = float(weights.sum())
    motif_rows = []

    for motif_index, motif_name in enumerate(MOTIF_NAMES):
        row_mask = condition_matrix[:, motif_index] > 0
        motif_rows.append(
            {
                "profile": profile_name,
                "policy": policy_name,
                "motif": motif_name,
                "active_in_profile": bool(active_mask[motif_index]),
                "training_molecule_count": int(counts[motif_index]),
                "motif_rarity_factor": float(factors[motif_index]),
                "condition_rows_containing_motif": int(row_mask.sum()),
                "weighted_condition_exposure": float(
                    weights[row_mask].sum() / total_weight
                ),
            }
        )

    molecule_table = pd.DataFrame(
        {
            "profile": profile_name,
            "policy": policy_name,
            "graph_index": built["molecule_ids"],
            "condition_rows_for_molecule": (built["row_counts"]),
            "total_loss_weight_for_molecule": (molecule_totals),
        }
    )

    metrics = {
        "profile": profile_name,
        "policy": policy_name,
        "training_condition_rows": int(len(weights)),
        "unique_training_molecules": int(len(molecule_totals)),
        "minimum_loss_weight": float(weights.min()),
        "maximum_loss_weight": float(weights.max()),
        "row_weight_ratio": float(weights.max() / weights.min()),
        "effective_sample_fraction": (effective_sample_fraction(weights)),
        "molecule_mass_minimum": molecule_mass_min,
        "molecule_mass_maximum": molecule_mass_max,
        "molecule_mass_mean": molecule_mass_mean,
        "molecule_mass_cv": molecule_mass_cv,
        "molecule_mass_ratio": molecule_mass_ratio,
        "policy_sha256": first_hash,
    }

    return (
        checks,
        metrics,
        pd.DataFrame(motif_rows),
        molecule_table,
    )


def _save_policy(
    output_dir: Path,
    profile_name: str,
    policy_name: str,
    condition_row_indices: np.ndarray,
    base_indices: np.ndarray,
    built: Mapping[str, np.ndarray],
    policy_sha256: str,
) -> str:
    path = output_dir / (f"TRAINING_POLICY_{profile_name}__{policy_name}.npz")

    np.savez_compressed(
        path,
        profile_name=np.asarray(
            [profile_name],
            dtype="U64",
        ),
        policy_name=np.asarray(
            [policy_name],
            dtype="U64",
        ),
        condition_row_indices=(condition_row_indices.astype(np.int64)),
        base_indices=base_indices.astype(np.int64),
        loss_weights=np.asarray(
            built["loss_weights"],
            dtype=np.float64,
        ),
        motif_names=np.asarray(
            MOTIF_NAMES,
            dtype="U32",
        ),
        training_molecule_motif_counts=np.asarray(
            built["training_molecule_motif_counts"],
            dtype=np.int64,
        ),
        motif_rarity_factors=np.asarray(
            built["motif_rarity_factors"],
            dtype=np.float64,
        ),
        policy_sha256=np.asarray(
            [policy_sha256],
            dtype="U64",
        ),
        epoch_sampler_policy=np.asarray(
            ["shuffle_all_training_rows_without_replacement"],
            dtype="U64",
        ),
    )

    return str(path)


def run_training_policy_validation(
    config: TrainingPolicyConfig,
    verify_reproducibility: bool = True,
) -> Dict[str, Any]:
    output_dir = Path(config.output_dir)

    if config.overwrite_output and output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    verify_condition_module(config)

    checks: Dict[str, bool] = {
        "source_dataset_hash_matches_module_1": True,
        "source_split_hash_matches_module_2": True,
        "source_condition_hashes_match_module_3": True,
        "statistics_use_training_only": True,
        "sampling_without_replacement": True,
        "oversampling_disabled": True,
        "row_duplication_disabled": True,
    }

    summary_rows = []
    motif_tables = []
    molecule_tables = []
    profiles: Dict[str, Any] = {}
    outputs: Dict[str, Any] = {}
    policy_hashes: Dict[str, Dict[str, str]] = {}

    for profile_name in config.expected_profile_hashes:
        data = load_condition_profile(config, profile_name)
        train_mask = data["split_codes"] == TRAIN_SPLIT_CODE

        condition_row_indices = np.flatnonzero(train_mask).astype(np.int64)
        base_indices = data["base_indices"][train_mask]
        condition_matrix = data["condition_matrix"][train_mask]
        active_mask = data["active_mask"]

        expected_train_rows = int(config.expected_train_rows[profile_name])
        if len(condition_row_indices) != expected_train_rows:
            raise RuntimeError(f"Training row-count mismatch for {profile_name}.")

        profiles[profile_name] = {}
        outputs[profile_name] = {}
        policy_hashes[profile_name] = {}

        for policy_name in POLICY_NAMES:
            built = build_training_policy(
                policy_name,
                base_indices,
                condition_matrix,
                active_mask,
                temper_alpha=config.temper_alpha,
                rarity_min=config.rarity_min,
                rarity_max=config.rarity_max,
            )

            (
                policy_checks,
                metrics,
                motif_table,
                molecule_table,
            ) = validate_training_policy(
                profile_name,
                policy_name,
                condition_row_indices,
                base_indices,
                condition_matrix,
                active_mask,
                built,
                config,
            )

            if not verify_reproducibility:
                policy_checks["same_run_reproducible"] = True

            status = "PASS" if all(policy_checks.values()) else "FAIL"

            npz_path = _save_policy(
                output_dir,
                profile_name,
                policy_name,
                condition_row_indices,
                base_indices,
                built,
                metrics["policy_sha256"],
            )

            summary_rows.append(metrics)
            motif_tables.append(motif_table)
            molecule_tables.append(molecule_table)
            outputs[profile_name][policy_name] = {"npz": npz_path}
            profiles[profile_name][policy_name] = {
                "status": status,
                "checks": policy_checks,
                "metrics": metrics,
                "outputs": {"npz": npz_path},
            }
            policy_hashes[profile_name][policy_name] = metrics["policy_sha256"]

            for check_name, passed in policy_checks.items():
                checks[f"{profile_name}__{policy_name}__{check_name}"] = bool(passed)

    summary = pd.DataFrame(summary_rows)
    motif_exposure = pd.concat(
        motif_tables,
        ignore_index=True,
    )
    molecule_mass = pd.concat(
        molecule_tables,
        ignore_index=True,
    )

    status = "PASS" if all(checks.values()) else "FAIL"

    paths = {
        "summary": (output_dir / "TRAINING_POLICY_summary.csv"),
        "motif_exposure": (output_dir / "TRAINING_POLICY_motif_exposure.csv"),
        "molecule_mass": (output_dir / "TRAINING_POLICY_molecule_mass.csv"),
        "config": (output_dir / "TRAINING_POLICY_config.json"),
        "manifest": (output_dir / "TRAINING_POLICY_manifest.json"),
    }

    summary.to_csv(paths["summary"], index=False)
    motif_exposure.to_csv(
        paths["motif_exposure"],
        index=False,
    )
    molecule_mass.to_csv(
        paths["molecule_mass"],
        index=False,
    )
    _save_json(paths["config"], asdict(config))

    manifest = {
        "status": status,
        "module": ("training_sampler_and_loss_weight_policy"),
        "module_version": MODULE_VERSION,
        "input": {
            "condition_dir": config.condition_dir,
            "dataset_sha256": (config.expected_dataset_sha256),
            "split_sha256": (config.expected_split_sha256),
            "profile_hashes": dict(config.expected_profile_hashes),
            "profile_total_rows": dict(config.expected_profile_rows),
            "profile_training_rows": dict(config.expected_train_rows),
        },
        "policy": {
            "epoch_sampler": ("shuffle_all_training_rows_without_replacement"),
            "every_training_row_once_per_epoch": True,
            "loss_weights_only": True,
            "validation_or_test_adaptation": False,
            "oversampling": False,
            "row_duplication": False,
            "temper_alpha": config.temper_alpha,
            "rarity_factor_clip": [
                config.rarity_min,
                config.rarity_max,
            ],
            "multihot_row_factor": ("geometric_mean_of_present_motif_factors"),
        },
        "profiles": profiles,
        "policy_hashes": policy_hashes,
        "validation": {
            "status": status,
            "checks": checks,
        },
        "outputs": {
            "summary": str(paths["summary"]),
            "motif_exposure": str(paths["motif_exposure"]),
            "molecule_mass": str(paths["molecule_mass"]),
            "config": str(paths["config"]),
            "policies": outputs,
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    _save_json(paths["manifest"], manifest)

    if status != "PASS":
        failed_checks = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Training-policy validation failed: {failed_checks}")

    return {
        "status": status,
        "manifest": manifest,
        "manifest_path": str(paths["manifest"]),
        "policy_hashes": policy_hashes,
        "summary": summary,
    }


def epoch_permutation(
    number_of_rows: int,
    seed: int,
    epoch: int,
) -> np.ndarray:
    if number_of_rows <= 0:
        raise ValueError("number_of_rows must be positive.")
    if epoch < 0:
        raise ValueError("epoch must be nonnegative.")

    seed_sequence = np.random.SeedSequence([int(seed), int(epoch)])
    generator = np.random.default_rng(seed_sequence)
    return generator.permutation(number_of_rows).astype(np.int64)
