"""Paired target-level statistics used by the historical student evaluation."""

import numpy as np


def exact_sign_flip_pvalue(deltas: np.ndarray) -> float:
    values = np.asarray(deltas, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 1.0
    observed = abs(float(values.mean()))
    extreme = 0
    total = 1 << len(values)
    for mask in range(total):
        signs = np.asarray(
            [1.0 if (mask >> index) & 1 else -1.0 for index in range(len(values))]
        )
        if abs(float((values * signs).mean())) >= observed - 1.0e-15:
            extreme += 1
    return float(extreme / total)


def paired_percentage_points(
    first: np.ndarray,
    second: np.ndarray,
    attempts: np.ndarray,
) -> np.ndarray:
    """Compute paired rate differences against the total attempts per request."""
    denominator = np.asarray(attempts, dtype=float)
    if np.any(denominator <= 0):
        raise ValueError("Each request requires a positive attempt count")
    return 100 * (np.asarray(second) - np.asarray(first)) / denominator


def paired_bootstrap_interval(
    differences: np.ndarray,
    *,
    replicates: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Resample paired differences using the supplied analysis unit."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite paired differences")
    if replicates <= 0 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(values[indices].mean(axis=1), [tail, 1 - tail])
    return float(lower), float(upper)


def matched_depth_yields(
    source_positive: list[str],
    source_negative: list[str],
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    """Subsample attempts to common depth, retaining failures as empty identities."""
    depth = min(len(source_positive), len(source_negative))
    if depth == 0 or replicates <= 0:
        raise ValueError("Both cohorts and the replicate count must be nonempty")
    rng = np.random.default_rng(seed)
    means = []
    for pool in (source_positive, source_negative):
        total_distinct = 0
        for _ in range(replicates):
            sample = rng.choice(pool, size=depth, replace=False)
            total_distinct += len(set(sample) - {""})
        means.append(100 * total_distinct / (replicates * depth))
    return means[0], means[1]
