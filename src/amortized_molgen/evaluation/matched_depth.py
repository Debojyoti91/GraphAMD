"""Replay the stratified Module 26 matched-depth analysis from archived flags."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

ARMS = (
    "M26_source_positive",
    "M26_source_negative",
    "M26_diagonal",
    "M26_switched_all",
)
METHOD = "B_fixed_MLP"
DEPTH = 200
REPETITIONS = 1_000
SEED = 20261231


def _summary(counts: np.ndarray, denominator: int) -> dict[str, float]:
    percentages = 100.0 * counts / denominator
    lower, upper = np.quantile(percentages, [0.025, 0.975])
    return {
        "mean_pct": float(percentages.mean()),
        "lower_95_pct": float(lower),
        "upper_95_pct": float(upper),
    }


def stratified_matched_depth(
    attempts: Iterable[tuple[str, str, bool, str]],
    *,
    motifs: Sequence[str] = MOTIF_NAMES,
    depth: int = DEPTH,
    repetitions: int = REPETITIONS,
    seed: int = SEED,
) -> dict:
    """Subsample ordered (request, source motif, source-positive, qualified identity) rows.

    Ineligible identities are empty strings, so all sampled attempts remain in
    the denominator. A distinct qualified identity counts once per request and
    may count again for another request. The aggregate interval is calculated
    across aggregate repetition yields.
    """
    if depth <= 0 or repetitions <= 0:
        raise ValueError("Depth and repetitions must be positive")
    if not motifs or len(set(motifs)) != len(motifs):
        raise ValueError("Requested motif order must contain distinct motifs")
    pools: dict[str, dict[str, list[str]]] = {
        arm: {motif: [] for motif in motifs} for arm in ARMS
    }
    for request, source, positive, identity in attempts:
        if request not in pools[ARMS[0]] or source not in pools[ARMS[0]]:
            raise ValueError(
                f"Unknown Module 26 motif in request {request!r}, source {source!r}"
            )
        pools[ARMS[0 if positive else 1]][request].append(identity)
        pools[ARMS[2 if source == request else 3]][request].append(identity)

    rng = np.random.default_rng(seed)
    summary = {}
    per_motif = {}
    for arm, strata in pools.items():
        counts = np.empty((len(motifs), repetitions), dtype=np.int64)
        per_motif[arm] = {}
        for i, (motif, identities) in enumerate(strata.items()):
            if len(identities) < depth:
                raise ValueError(
                    f"{arm}/{motif} has {len(identities)} attempts, requires {depth}"
                )
            for j in range(repetitions):
                indices = rng.choice(len(identities), size=depth, replace=False)
                counts[i, j] = len({identities[index] for index in indices} - {""})
            per_motif[arm][motif] = {
                "pool_attempts": len(identities),
                **_summary(counts[i], depth),
            }
        summary[arm] = {
            "pool_attempts": sum(map(len, strata.values())),
            **_summary(counts.sum(axis=0), depth * len(motifs)),
        }
    return {"summary": summary, "per_motif": per_motif}


def module26_attempts(
    rows: Iterable[Mapping[str, str]],
) -> Iterable[tuple[str, str, bool, str]]:
    """Select the archived direct residual arm without standardizing its SMILES."""
    from amortized_molgen.evaluation.archive import flag

    for row in rows:
        if row["method"] != METHOD:
            continue
        qualified = flag(row["qualified"])
        if qualified and not row["smiles"]:
            raise ValueError("Archived qualified attempt has no canonical identity")
        yield (
            row["request"],
            row["source_motif"],
            flag(row["anchor_has_requested_motif"]),
            row["smiles"] if qualified else "",
        )
