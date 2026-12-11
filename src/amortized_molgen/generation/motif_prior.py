from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class MotifPriorConfig:
    posterior_jitter_std: float = 0.25
    target_gaussian_scale: float = 1.0
    gaussian_min_std: float = 1.0e-3
    gmm_covariance_type: str = "diag"
    gmm_max_iter: int = 300
    gmm_reg_covar: float = 1.0e-5


def _require_2d(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty rank-2 array; got {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values.")
    return array


def validate_latent_bank(
    bank: Mapping[str, np.ndarray], *, require_logvar: bool = True
) -> Dict[str, np.ndarray]:
    if "z_mean" not in bank:
        raise KeyError("Latent bank is missing z_mean.")
    z_mean = _require_2d("z_mean", np.asarray(bank["z_mean"], dtype=np.float32))
    result: Dict[str, np.ndarray] = {"z_mean": z_mean}
    if require_logvar:
        if "z_logvar" not in bank:
            raise KeyError("Latent bank is missing z_logvar.")
        z_logvar = _require_2d(
            "z_logvar", np.asarray(bank["z_logvar"], dtype=np.float32)
        )
        if z_logvar.shape != z_mean.shape:
            raise ValueError(
                f"z_logvar shape {z_logvar.shape} != z_mean shape {z_mean.shape}."
            )
        result["z_logvar"] = z_logvar
    for optional in ("graph_indices", "target_indices", "bank_row_indices"):
        if optional in bank:
            values = np.asarray(bank[optional])
            if values.ndim != 1 or len(values) != len(z_mean):
                raise ValueError(f"{optional} must be rank-1 with {len(z_mean)} rows.")
            result[optional] = values
    return result


def select_target_bank(
    bank: Mapping[str, np.ndarray],
    *,
    target_index: int,
    seed: int = 42,
    max_rows: Optional[int] = 12_000,
    unique_graphs: bool = True,
) -> Dict[str, np.ndarray]:
    validated = validate_latent_bank(bank, require_logvar=True)
    if "target_indices" not in bank:
        raise KeyError("Latent bank is missing target_indices.")
    target_indices = np.asarray(bank["target_indices"], dtype=np.int64)
    if target_indices.ndim != 1 or len(target_indices) != len(validated["z_mean"]):
        raise ValueError("target_indices is incompatible with z_mean.")
    selected = np.where(target_indices == int(target_index))[0].astype(np.int64)
    if len(selected) == 0:
        raise ValueError(f"No latent rows for target index {target_index}.")

    if unique_graphs:
        if "graph_indices" not in bank:
            raise KeyError("unique_graphs=True requires graph_indices.")
        graph_indices = np.asarray(bank["graph_indices"], dtype=np.int64)
        selected_graphs = graph_indices[selected]
        _, first_positions = np.unique(selected_graphs, return_index=True)
        selected = selected[np.sort(first_positions)]

    if max_rows is not None and len(selected) > int(max_rows):
        rng = np.random.RandomState(int(seed) + 4100 + int(target_index))
        selected = np.sort(
            rng.choice(selected, size=int(max_rows), replace=False).astype(np.int64)
        )

    result = {
        "z_mean": np.asarray(bank["z_mean"], dtype=np.float32)[selected],
        "z_logvar": np.asarray(bank["z_logvar"], dtype=np.float32)[selected],
        "bank_row_indices": selected,
    }
    if "graph_indices" in bank:
        result["graph_indices"] = np.asarray(bank["graph_indices"], dtype=np.int64)[
            selected
        ]
    return result


def sample_posterior_jitter(
    z_mean: np.ndarray,
    z_logvar: np.ndarray,
    *,
    count: int,
    rng: np.random.RandomState,
    scale: float = 0.25,
) -> np.ndarray:
    z_mean = _require_2d("z_mean", np.asarray(z_mean, dtype=np.float32))
    z_logvar = _require_2d("z_logvar", np.asarray(z_logvar, dtype=np.float32))
    if z_logvar.shape != z_mean.shape:
        raise ValueError("z_mean and z_logvar must have the same shape.")
    if int(count) < 0 or float(scale) < 0.0:
        raise ValueError("count and scale must be non-negative.")
    indices = rng.choice(len(z_mean), size=int(count), replace=len(z_mean) < int(count))
    epsilon = rng.normal(size=(int(count), z_mean.shape[1])).astype(np.float32)
    posterior_std = np.exp(0.5 * np.clip(z_logvar[indices], -10.0, 4.0)).astype(
        np.float32
    )
    return (z_mean[indices] + float(scale) * epsilon * posterior_std).astype(np.float32)


def sample_target_gaussian(
    z_mean: np.ndarray,
    *,
    count: int,
    rng: np.random.RandomState,
    scale: float = 1.0,
    min_std: float = 1.0e-3,
) -> np.ndarray:
    z_mean = _require_2d("z_mean", np.asarray(z_mean, dtype=np.float32))
    if int(count) < 0 or float(scale) < 0.0 or float(min_std) <= 0.0:
        raise ValueError("Invalid count, scale, or min_std.")
    mean = z_mean.mean(axis=0).astype(np.float32)
    std = np.maximum(z_mean.std(axis=0), float(min_std)).astype(np.float32)
    epsilon = rng.normal(size=(int(count), z_mean.shape[1])).astype(np.float32)
    return (mean[None, :] + float(scale) * epsilon * std[None, :]).astype(np.float32)


def fit_diagonal_gmm(
    z_mean: np.ndarray,
    *,
    n_components: int,
    seed: int = 42,
    target_index: int = 0,
    max_iter: int = 300,
    reg_covar: float = 1.0e-5,
):
    from sklearn.mixture import GaussianMixture

    z_mean = _require_2d("z_mean", np.asarray(z_mean, dtype=np.float32))
    components = int(min(max(1, int(n_components)), len(z_mean)))
    model = GaussianMixture(
        n_components=components,
        covariance_type="diag",
        reg_covar=float(reg_covar),
        max_iter=int(max_iter),
        random_state=int(seed) + 9000 + 13 * int(target_index) + components,
        init_params="kmeans",
    )
    model.fit(z_mean.astype(np.float64))
    if not bool(model.converged_):
        raise RuntimeError("Diagonal GMM did not converge.")
    return model


def sample_diagonal_gmm(
    model: Any, *, count: int, rng: np.random.RandomState
) -> np.ndarray:
    if getattr(model, "covariance_type", None) != "diag":
        raise ValueError("Only diagonal-covariance GMMs are supported.")
    weights = np.asarray(model.weights_, dtype=np.float64)
    if weights.ndim != 1 or not np.isfinite(weights).all() or weights.sum() <= 0.0:
        raise ValueError("Invalid GMM weights.")
    weights = weights / weights.sum()
    means = np.asarray(model.means_, dtype=np.float64)
    covariances = np.asarray(model.covariances_, dtype=np.float64)
    components = rng.choice(len(weights), size=int(count), replace=True, p=weights)
    epsilon = rng.normal(size=(int(count), means.shape[1]))
    values = means[components] + epsilon * np.sqrt(
        np.maximum(covariances[components], 1.0e-12)
    )
    return values.astype(np.float32)


def sample_motif_prior(
    *,
    mode: str,
    bank: Mapping[str, np.ndarray],
    count: int,
    rng: np.random.RandomState,
    gmm: Optional[Any] = None,
    config: MotifPriorConfig = MotifPriorConfig(),
) -> np.ndarray:
    validated = validate_latent_bank(bank, require_logvar=True)
    if mode == "posterior_jitter_bank_std0.25":
        return sample_posterior_jitter(
            validated["z_mean"],
            validated["z_logvar"],
            count=count,
            rng=rng,
            scale=config.posterior_jitter_std,
        )
    if mode == "target_gaussian_scale1.00":
        return sample_target_gaussian(
            validated["z_mean"],
            count=count,
            rng=rng,
            scale=config.target_gaussian_scale,
            min_std=config.gaussian_min_std,
        )
    if mode.startswith("target_gmm_k"):
        if gmm is None:
            raise ValueError(f"Mode {mode} requires a fitted GMM.")
        return sample_diagonal_gmm(gmm, count=count, rng=rng)
    raise ValueError(f"Unknown motif-prior mode: {mode}")


def calibration_rank_score(
    *,
    tier0_percent_of_attempts: float,
    tier1_percent_of_attempts: float,
    tier3_percent_of_attempts: float,
) -> float:
    return (
        float(tier1_percent_of_attempts)
        + 0.30 * float(tier3_percent_of_attempts)
        + 0.05 * float(tier0_percent_of_attempts)
    )


def rank_mode_summary(summary: "Any"):
    required = {
        "mode",
        "tier0_percent_of_attempts",
        "tier1_percent_of_attempts",
        "tier1_percent_of_tier0",
        "tier2_percent_of_attempts",
        "tier3_percent_of_attempts",
        "mean_qed_tier1",
        "scaffold_novel_tier1_pct",
    }
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"Summary is missing columns: {sorted(missing)}")
    ranking = summary.groupby("mode", as_index=False).agg(
        mean_tier0_pct_attempts=("tier0_percent_of_attempts", "mean"),
        mean_tier1_pct_attempts=("tier1_percent_of_attempts", "mean"),
        mean_tier1_pct_tier0=("tier1_percent_of_tier0", "mean"),
        mean_tier2_pct_attempts=("tier2_percent_of_attempts", "mean"),
        mean_tier3_pct_attempts=("tier3_percent_of_attempts", "mean"),
        mean_qed_tier1=("mean_qed_tier1", "mean"),
        mean_scaffold_novel_tier1_pct=("scaffold_novel_tier1_pct", "mean"),
    )
    ranking["calibration_rank_score"] = (
        ranking["mean_tier1_pct_attempts"]
        + 0.30 * ranking["mean_tier3_pct_attempts"]
        + 0.05 * ranking["mean_tier0_pct_attempts"]
    )
    return ranking.sort_values(
        [
            "calibration_rank_score",
            "mean_tier1_pct_attempts",
            "mean_tier3_pct_attempts",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)
