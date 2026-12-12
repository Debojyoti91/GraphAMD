
# =============================================================================
# STEP 4C — V2 OPTIMIZER-TEACHER DIRECTION AUDIT
#
# COMPLETE SINGLE-CELL GOOGLE COLAB CODE
#
# Uses corrected Module14-aligned Step4C V2 outputs.
# No training, no optimizer retuning, no new molecular decoding.
# No ZINC test evaluation. No ChEMBL access.
#
# Audits:
#   1. Teacher correction norm and trust-region saturation
#   2. Frozen ranker predictive discrimination
#   3. Predicted utility versus actual molecular improvement
#   4. Teacher versus three norm-matched random directions
#   5. Target-specific strict Tier-3 yields
#   6. Anchor-cluster uncertainty for paired raw success
#   7. Immutable provenance and separate diagnostic outputs
# =============================================================================

from __future__ import annotations

import os
import json
import hashlib
import itertools

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.stats import spearmanr

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from IPython.display import display
from google.colab import drive


# =============================================================================
# 1. PATHS AND LOCKED EXPERIMENT PARAMETERS
# =============================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

if not ROOT.is_dir():
    drive.mount("/content/drive")

assert ROOT.is_dir()

C = (
    ROOT
    / "MULTIMOTIF_STEP4C_OXO_THIO_MODULE14_ALIGNED_V2"
)

OUT = (
    ROOT
    / "MULTIMOTIF_STEP4C_V2_TEACHER_DIRECTION_DIAGNOSTIC_ONLY_V1"
)

OUT.mkdir(parents=True, exist_ok=True)

TARGETS = (
    "oxo_any_ring",
    "oxo_aromatic_five",
    "oxo_fused_aromatic",
    "oxo_saturated_five",
    "oxo_saturated_six",
    "oxo_dioxa_five",
    "thio_any_ring",
    "thio_aromatic_five",
    "thio_saturated_five",
    "thio_saturated_six",
)

METHODS = (
    "baseline_bank_std_jitter",
    "surrogate_optimized_teacher",
    "random_norm_matched_7101",
    "random_norm_matched_7102",
    "random_norm_matched_7103",
)

RANDOM_SEEDS = (7101, 7102, 7103)

LATENT = 128
N_PER_TARGET = 2000

TRUST_REGION_RMS = 0.10

UTILITY_WEIGHTS = (
    0.35,
    0.75,
    0.50,
    0.75,
    0.40,
    4.00,
)

QED_WEIGHT = 0.75
UNCERTAINTY_PENALTY = 0.15
CORRECTION_PENALTY = 0.25

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 78)
print("STEP 4C V2 — OPTIMIZER-TEACHER DIRECTION AUDIT")
print("Device:", DEVICE)
print("=" * 78)


# =============================================================================
# 2. FILE HANDLING
# =============================================================================

def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as stream:

        for block in iter(
            lambda: stream.read(4 * 1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def save_json(obj, path):

    tmp = path.with_name(path.name + ".tmp")

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"
    )

    os.replace(tmp, path)


def save_csv(frame, path):

    tmp = path.with_name(path.name + ".tmp")

    frame.to_csv(
        tmp,
        index=False,
        compression=(
            "gzip" if path.suffix == ".gz"
            else None
        ),
    )

    os.replace(tmp, path)


def load_npz(path):

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        return {
            key: data[key].copy()
            for key in data.files
        }


def finite_or_none(value):

    if value is None:
        return None

    try:
        number = float(value)

        return (
            number if np.isfinite(number)
            else None
        )

    except (TypeError, ValueError):
        return None


def classification_metric(y, prediction, metric):

    if len(np.unique(y)) < 2:
        return None

    try:
        return finite_or_none(
            metric(y, prediction)
        )

    except ValueError:
        return None


FILES = {
    "teacher_lock":
        C / "STEP4C_TEACHER_PRETEST_LOCK.json",

    "protocol":
        C / "STEP4C_PROTOCOL_LOCK.json",

    "summary":
        C / "STEP4C_FINAL_SUMMARY.json",

    "validation_pairs":
        C / "STEP4C_VALIDATION_TEACHER_PAIRS.npz",

    "validation_attempts":
        C / "STEP4C_VALIDATION_MATCHED_ATTEMPTS.csv.gz",

    "normalization":
        C / "STEP4C_RANKER_BANK_NORMALIZATION.npz",
}

for name, path in FILES.items():

    assert path.exists(), (
        f"Missing completed Step4C V2 input: "
        f"{name}: {path}"
    )


# =============================================================================
# 3. VERIFY FROZEN STEP4C V2 PROVENANCE
# =============================================================================

summary = json.loads(
    FILES["summary"].read_text()
)

assert summary["status"] == (
    "PASS_TEACHER_FROZEN_ZINC_TEST_PAIRS_SEALED"
)

pretest = json.loads(
    FILES["teacher_lock"].read_text()
)

assert (
    summary["pretest_teacher_lock_sha256"]
    == sha256(FILES["teacher_lock"])
)

assert pretest["test_not_used_for_any_choice"]

assert pretest["chembl_not_used"]

assert (
    pretest["validation_pairs_sha256"]
    == sha256(FILES["validation_pairs"])
)

assert (
    pretest["normalization_sha256"]
    == sha256(FILES["normalization"])
)

assert (
    pretest["protocol_sha256"]
    == sha256(FILES["protocol"])
)

assert len(pretest["ranker_sha256"]) == 3

pairs = load_npz(
    FILES["validation_pairs"]
)

norm = load_npz(
    FILES["normalization"]
)

base = pairs["z_base"].astype(np.float32)
teacher = pairs["z_teacher"].astype(np.float32)
target_indices = pairs["target_idx"].astype(np.int64)
anchor_indices = pairs["anchor_graph_index"].astype(np.int64)

means = norm["means"].astype(np.float32)
stds = norm["stds"].astype(np.float32)

assert base.shape == teacher.shape == (
    20000,
    LATENT,
)

assert means.shape == stds.shape == (
    10,
    LATENT,
)

assert (stds > 0).all()

assert np.array_equal(
    target_indices,
    np.repeat(np.arange(10), N_PER_TARGET),
)

assert tuple(
    pairs["target_names"].astype(str)
) == TARGETS


# =============================================================================
# 4. LOAD AND ALIGN THE FIVE VALIDATION METHODS
# =============================================================================

observed = pd.read_csv(
    FILES["validation_attempts"],
    compression="gzip",
    keep_default_na=False,
)

assert len(observed) == 100000

assert set(
    observed["method"].unique()
) == set(METHODS)

required_columns = {
    "method",
    "attempt_idx",
    "target",
    "target_idx",
    "anchor_graph_index",
    "tier3",
    "tier1",
    "valid",
    "qed",
    "smiles",
}

assert required_columns.issubset(
    observed.columns
)

by_method = {}

for method in METHODS:

    subset = (
        observed.loc[
            observed["method"].eq(method)
        ]
        .sort_values("attempt_idx")
        .reset_index(drop=True)
    )

    assert len(subset) == 20000

    assert np.array_equal(
        subset["attempt_idx"].to_numpy(),
        np.arange(20000),
    )

    assert np.array_equal(
        subset["target_idx"].to_numpy(
            dtype=np.int64
        ),
        target_indices,
    )

    assert np.array_equal(
        subset["anchor_graph_index"].to_numpy(
            dtype=np.int64
        ),
        anchor_indices,
    )

    for column in ("valid", "tier1", "tier3"):

        subset[column] = pd.to_numeric(
            subset[column],
            errors="raise",
        ).astype(np.int8)

    by_method[method] = subset

print(
    "Verified:",
    len(METHODS),
    "methods × 20,000 matched validation attempts"
)


# =============================================================================
# 5. TEACHER TRUST-REGION AUDIT
# =============================================================================

correction = (
    (teacher - base)
    / stds[target_indices]
)

teacher_rms = np.sqrt(
    np.mean(
        correction.astype(np.float64) ** 2,
        axis=1,
    )
)

assert np.max(teacher_rms) <= (
    TRUST_REGION_RMS + 2e-5
)

assert np.allclose(
    teacher_rms,
    pairs["correction_rms"],
    atol=2e-5,
)

print(
    "Teacher RMS mean:",
    float(np.mean(teacher_rms))
)

print(
    "Teacher at boundary:",
    float(
        np.mean(
            teacher_rms >= TRUST_REGION_RMS - 1e-4
        )
    )
)


# =============================================================================
# 6. RESTORE THE EXACT FROZEN RANKER ARCHITECTURE
# =============================================================================

class RankerResidualBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.layers = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(384, 384),
        )

    def forward(self, x):

        return x + self.layers(x)


class Ranker(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(10, 48)

        self.body = nn.Sequential(
            nn.Linear(128 + 48, 384),
            nn.SiLU(),

            *[
                RankerResidualBlock()
                for _ in range(4)
            ],

            nn.LayerNorm(384),
        )

        self.cls = nn.Linear(384, 6)
        self.qed = nn.Linear(384, 1)

    def forward(self, x, target):

        h = self.body(
            torch.cat(
                [
                    x,
                    self.embedding(target.long()),
                ],
                dim=1,
            )
        )

        return (
            self.cls(h),
            torch.sigmoid(
                self.qed(h).squeeze(-1)
            ),
        )


rankers = []
ranker_information = []

for member in range(3):

    path = (
        C / "RANKERS"
        / f"RANKER_{member:02d}.pt"
    )

    assert path.exists()

    assert sha256(path) == (
        pretest["ranker_sha256"][member]
    )

    saved = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    assert saved["protocol_sha"] == (
        sha256(FILES["protocol"])
    )

    ranker = Ranker().to(DEVICE)

    ranker.load_state_dict(
        saved["state_dict"],
        strict=True,
    )

    ranker.eval()

    for parameter in ranker.parameters():
        parameter.requires_grad_(False)

    rankers.append(ranker)

    ranker_information.append({
        "member": member,
        "selected_epoch": int(
            saved["selected_epoch"]
        ),
        "validation_loss": float(
            saved["validation_loss"]
        ),
    })

print(
    "Selected ranker epochs:",
    [
        r["selected_epoch"]
        for r in ranker_information
    ]
)


# =============================================================================
# 7. REPRODUCE ORIGINAL OPTIMIZER UTILITY
# =============================================================================

WEIGHT_TENSOR = torch.tensor(
    UTILITY_WEIGHTS,
    dtype=torch.float32,
    device=DEVICE,
)


@torch.inference_mode()
def predict_ranker(z, targets, origin=None):

    z = np.asarray(z, dtype=np.float32)

    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    utility_blocks = []
    tier3_blocks = []

    batch_size = 1024

    for start in range(
        0,
        len(z),
        batch_size,
    ):

        stop = min(
            len(z),
            start + batch_size,
        )

        ids = targets[start:stop]

        zz = torch.as_tensor(
            z[start:stop],
            device=DEVICE,
        )

        tt = torch.as_tensor(
            ids,
            device=DEVICE,
            dtype=torch.long,
        )

        mean = torch.as_tensor(
            means[ids],
            device=DEVICE,
        )

        scale = torch.as_tensor(
            stds[ids],
            device=DEVICE,
        )

        normalized_z = (
            (zz - mean) / scale
        )

        probabilities = []
        qed_predictions = []

        for ranker in rankers:

            logits, qed = ranker(
                normalized_z,
                tt,
            )

            probabilities.append(
                torch.sigmoid(logits)
            )

            qed_predictions.append(qed)

        probabilities = torch.stack(
            probabilities
        )

        qed_predictions = torch.stack(
            qed_predictions
        )

        mean_prob = probabilities.mean(0)

        mean_qed = qed_predictions.mean(0)

        uncertainty = (
            probabilities.std(
                0,
                unbiased=False,
            ).mean(-1)
            +
            qed_predictions.std(
                0,
                unbiased=False,
            )
        )

        if origin is None:

            rms = torch.zeros(
                len(zz),
                device=DEVICE,
            )

        else:

            original = torch.as_tensor(
                origin[start:stop],
                device=DEVICE,
            )

            rms = (
                ((zz - original) / scale)
                .square()
                .mean(-1)
                .add(1e-12)
                .sqrt()
            )

        utility = (
            (mean_prob * WEIGHT_TENSOR)
            .sum(-1)
            +
            QED_WEIGHT * mean_qed
            -
            UNCERTAINTY_PENALTY * uncertainty
            -
            CORRECTION_PENALTY * rms
        )

        utility_blocks.append(
            utility.cpu().numpy()
        )

        tier3_blocks.append(
            mean_prob[:, 5].cpu().numpy()
        )

    return (
        np.concatenate(
            utility_blocks
        ).astype(np.float32),

        np.concatenate(
            tier3_blocks
        ).astype(np.float32),
    )


# =============================================================================
# 8. RECREATE THE THREE FROZEN RANDOM-DIRECTION LATENTS
# =============================================================================

latents = {
    "baseline_bank_std_jitter": base,
    "surrogate_optimized_teacher": teacher,
}

for seed in RANDOM_SEEDS:

    method = (
        f"random_norm_matched_{seed}"
    )

    random_latents = np.empty_like(base)

    for target in range(10):

        start = target * N_PER_TARGET
        stop = start + N_PER_TARGET

        rng = np.random.default_rng(
            seed + target * 101
        )

        direction = rng.standard_normal(
            (N_PER_TARGET, LATENT)
        ).astype(np.float32)

        direction /= np.maximum(
            np.sqrt(
                np.mean(
                    direction ** 2,
                    axis=1,
                    keepdims=True,
                )
            ),
            1e-12,
        )

        random_latents[start:stop] = (
            base[start:stop]
            +
            direction
            *
            pairs["correction_rms"][
                start:stop, None
            ]
            *
            stds[target]
        )

        random_rms = np.sqrt(
            np.mean(
                (
                    (
                        random_latents[start:stop]
                        -
                        base[start:stop]
                    )
                    /
                    stds[target]
                ) ** 2,
                axis=1,
            )
        )

        assert np.allclose(
            random_rms,
            teacher_rms[start:stop],
            atol=2e-5,
        )

    latents[method] = random_latents


# =============================================================================
# 9. MEASURE RANKER SCORES FOR ALL FIVE METHODS
# =============================================================================

predictions = {}

for method in METHODS:

    utility, tier3_probability = predict_ranker(
        latents[method],
        target_indices,
        origin=base,
    )

    predictions[method] = {
        "utility": utility,
        "tier3_probability": tier3_probability,
    }


# =============================================================================
# 10. VERIFY RANDOM-CONTROL PERTURBATION MAGNITUDES
# =============================================================================

norm_rows = []

for method in METHODS:

    displacement = (
        latents[method] - base
    ) / stds[target_indices]

    rms = np.sqrt(
        np.mean(
            displacement.astype(np.float64) ** 2,
            axis=1,
        )
    )

    norm_rows.append({
        "method": method,
        "mean_rms": float(rms.mean()),
        "median_rms": float(np.median(rms)),
        "max_rms": float(rms.max()),
        "fraction_at_boundary": float(
            np.mean(
                rms >= TRUST_REGION_RMS - 1e-4
            )
        ),
    })

norm_table = pd.DataFrame(norm_rows)

save_csv(
    norm_table,
    OUT / "DIAG_CORRECTION_RMS.csv",
)


# =============================================================================
# 11. OBSERVED STRICT TIER-3 AND UNIQUE-MOLECULE PERFORMANCE
# =============================================================================

baseline_observed = (
    by_method["baseline_bank_std_jitter"][
        "tier3"
    ].to_numpy()
)

baseline_utility = (
    predictions["baseline_bank_std_jitter"][
        "utility"
    ]
)

per_target_rows = []

for method in METHODS:

    frame = by_method[method]

    actual = frame["tier3"].to_numpy()

    predicted_utility = (
        predictions[method]["utility"]
    )

    predicted_p3 = (
        predictions[method][
            "tier3_probability"
        ]
    )

    for target, name in enumerate(TARGETS):

        start = target * N_PER_TARGET
        stop = start + N_PER_TARGET

        subset = frame.iloc[
            start:stop
        ]

        successful = subset.loc[
            subset["tier3"].eq(1),
            "smiles",
        ].astype(str)

        unique_count = int(
            successful.loc[
                successful.ne("")
            ].nunique()
        )

        actual_difference = (
            actual[start:stop].astype(float)
            -
            baseline_observed[
                start:stop
            ].astype(float)
        )

        predicted_difference = (
            predicted_utility[
                start:stop
            ].astype(float)
            -
            baseline_utility[
                start:stop
            ].astype(float)
        )

        if (
            np.std(actual_difference) > 0
            and
            np.std(predicted_difference) > 1e-10
        ):

            correlation = spearmanr(
                predicted_difference,
                actual_difference,
            ).statistic

        else:
            correlation = np.nan

        per_target_rows.append({
            "method": method,
            "target": name,
            "n_attempts": N_PER_TARGET,

            "raw_tier3_pct": (
                100 * float(
                    actual[start:stop].mean()
                )
            ),

            "unique_tier3_n": unique_count,

            "unique_tier3_pct": (
                100 * unique_count / N_PER_TARGET
            ),

            "predicted_mean_utility_gain": float(
                predicted_difference.mean()
            ),

            "actual_raw_tier3_gain_pp": (
                100 * float(
                    actual_difference.mean()
                )
            ),

            "predicted_vs_actual_gain_spearman":
                finite_or_none(correlation),

            "predicted_tier3_mean": float(
                predicted_p3[
                    start:stop
                ].mean()
            ),
        })

per_target = pd.DataFrame(
    per_target_rows
)

save_csv(
    per_target,
    OUT / "DIAG_PER_TARGET_METHOD.csv",
)


# =============================================================================
# 12. ANCHOR-CLUSTER BOOTSTRAP FOR RAW PAIRED TIER-3
# =============================================================================

# Each anchor can appear repeatedly because sparse motif
# banks are sampled with replacement.
#
# Bootstrap clusters of repeated anchors rather than
# treating all 2,000 decoding attempts as independent.
#
# IMPORTANT:
# Unique Tier-3 is NONADDITIVE and is kept separate.
# These CIs apply to RAW paired Tier-3 differences only.


def anchor_cluster_ci(method, target, n_boot=2500):

    j = TARGETS.index(target)

    start = j * N_PER_TARGET
    stop = start + N_PER_TARGET

    current = (
        by_method[method]["tier3"]
        .to_numpy()[start:stop]
        .astype(float)
    )

    baseline = (
        baseline_observed[
            start:stop
        ].astype(float)
    )

    delta = current - baseline

    anchors = anchor_indices[
        start:stop
    ]

    groups = {}

    for anchor, change in zip(
        anchors,
        delta,
    ):

        groups.setdefault(
            int(anchor),
            [],
        ).append(float(change))

    cluster_means = np.asarray(
        [
            np.mean(values)
            for values in groups.values()
        ]
    )

    cluster_sizes = np.asarray(
        [
            len(values)
            for values in groups.values()
        ],
        dtype=float,
    )

    if len(groups) < 2:
        return None, None, len(groups)

    rng = np.random.default_rng(
        100011
        + 1009 * j
        + METHODS.index(method)
    )

    bootstrap = np.empty(
        n_boot,
        dtype=float,
    )

    for b in range(n_boot):

        indices = rng.integers(
            0,
            len(groups),
            size=len(groups),
        )

        bootstrap[b] = (
            100
            *
            np.sum(
                cluster_means[indices]
                *
                cluster_sizes[indices]
            )
            /
            np.sum(
                cluster_sizes[indices]
            )
        )

    low, high = np.quantile(
        bootstrap,
        [0.025, 0.975],
    )

    return (
        float(low),
        float(high),
        len(groups),
    )


ci_rows = []

for method in METHODS[1:]:

    for target in TARGETS:

        low, high, n_anchors = (
            anchor_cluster_ci(
                method,
                target,
            )
        )

        observed_delta = per_target.loc[
            (
                per_target["method"].eq(method)
                &
                per_target["target"].eq(target)
            ),
            "actual_raw_tier3_gain_pp",
        ].iloc[0]

        ci_rows.append({
            "method": method,
            "target": target,
            "independent_anchor_count": n_anchors,
            "raw_delta_pp": float(
                observed_delta
            ),
            "anchor_cluster_ci95_low": low,
            "anchor_cluster_ci95_high": high,
        })

cluster_results = pd.DataFrame(
    ci_rows
)

save_csv(
    cluster_results,
    OUT / "DIAG_ANCHOR_CLUSTER_CI.csv",
)


# =============================================================================
# 13. EVALUATE RANKER DISCRIMINATION ON EXISTING VALIDATION OUTCOMES
# =============================================================================

# This validation set selected ranker checkpoints.
# These are diagnostics, NOT independent test statistics.
#
# Also note that weighted BCE makes raw sigmoid outputs
# unsuitable for interpreting as calibrated probabilities.

ranker_rows = []
ranker_prediction_rows = []

for target, name in enumerate(TARGETS):

    npz_path = (
        C / "CACHE"
        / f"OUTCOME_validation_{target:02d}.npz"
    )

    csv_path = (
        C / "CACHE"
        / f"OUTCOME_validation_{target:02d}.csv.gz"
    )

    assert npz_path.exists()
    assert csv_path.exists()

    outcome_latents = load_npz(
        npz_path
    )

    outcome_records = pd.read_csv(
        csv_path,
        compression="gzip",
        keep_default_na=False,
    )

    assert len(
        outcome_latents["z"]
    ) == len(outcome_records) == 1000

    assert np.array_equal(
        outcome_latents["anchor_graph_index"],
        outcome_records[
            "anchor_graph_index"
        ].to_numpy(dtype=np.int64),
    )

    predicted_utility, predicted_p3 = (
        predict_ranker(
            outcome_latents["z"],
            outcome_latents["target_idx"],
        )
    )

    actual = pd.to_numeric(
        outcome_records["tier3"],
        errors="raise",
    ).to_numpy(dtype=np.int32)

    auc = classification_metric(
        actual,
        predicted_p3,
        roc_auc_score,
    )

    precision = classification_metric(
        actual,
        predicted_p3,
        average_precision_score,
    )

    brier = finite_or_none(
        brier_score_loss(
            actual,
            predicted_p3,
        )
    )

    if np.std(actual) > 0:

        utility_rho = spearmanr(
            predicted_utility,
            actual,
        ).statistic

    else:
        utility_rho = np.nan

    ranker_rows.append({
        "target": name,
        "n": len(actual),
        "actual_tier3_prevalence": float(
            actual.mean()
        ),
        "mean_predicted_tier3": float(
            predicted_p3.mean()
        ),
        "tier3_AUROC": auc,
        "tier3_average_precision": precision,
        "tier3_Brier_uncalibrated": brier,
        "utility_vs_tier3_spearman": finite_or_none(
            utility_rho
        ),
    })

    ranker_prediction_rows.append(
        pd.DataFrame({
            "target": name,

            "anchor_graph_index":
                outcome_latents[
                    "anchor_graph_index"
                ],

            "actual_tier3": actual,

            "predicted_tier3":
                predicted_p3,

            "predicted_utility":
                predicted_utility,
        })
    )

ranker_table = pd.DataFrame(
    ranker_rows
)

save_csv(
    ranker_table,
    OUT / "DIAG_RANKER_VALIDATION_DISCRIMINATION.csv",
)

save_csv(
    pd.concat(
        ranker_prediction_rows,
        ignore_index=True,
    ),
    OUT / "DIAG_RANKER_VALIDATION_PREDICTIONS.csv.gz",
)


# =============================================================================
# 14. TEACHER VS THREE PRESPECIFIED RANDOM DIRECTIONS
# =============================================================================

unique_pivot = per_target.pivot(
    index="target",
    columns="method",
    values="unique_tier3_pct",
).reindex(TARGETS)

raw_pivot = per_target.pivot(
    index="target",
    columns="method",
    values="raw_tier3_pct",
).reindex(TARGETS)

random_methods = [
    f"random_norm_matched_{seed}"
    for seed in RANDOM_SEEDS
]

teacher_unique_gain = (
    unique_pivot["surrogate_optimized_teacher"]
    -
    unique_pivot[
        random_methods
    ].mean(axis=1)
)

teacher_raw_gain = (
    raw_pivot["surrogate_optimized_teacher"]
    -
    raw_pivot[
        random_methods
    ].mean(axis=1)
)

# Exploratory, related-motif sign-flip analysis.
# Do not interpret the ten targets as independent domains.

observed_delta = float(
    teacher_unique_gain.mean()
)

signflip = sum(
    abs(
        np.mean(
            teacher_unique_gain.to_numpy()
            *
            np.asarray(signs)
        )
    )
    >= abs(observed_delta) - 1e-12

    for signs in itertools.product(
        (-1.0, 1.0),
        repeat=10,
    )
) / 1024

comparison = {
    "teacher_minus_random_mean_unique_tier3_pp":
        float(
            teacher_unique_gain.mean()
        ),

    "teacher_minus_random_mean_raw_tier3_pp":
        float(
            teacher_raw_gain.mean()
        ),

    "teacher_minus_each_random_unique_pp": {
        method: float(
            (
                unique_pivot[
                    "surrogate_optimized_teacher"
                ]
                -
                unique_pivot[method]
            ).mean()
        )
        for method in random_methods
    },

    "teacher_minus_random_by_target_pp": {
        name: float(value)
        for name, value
        in teacher_unique_gain.items()
    },

    "teacher_better_than_random_mean_targets": int(
        (teacher_unique_gain > 0).sum()
    ),

    "teacher_worse_than_random_mean_targets": int(
        (teacher_unique_gain < 0).sum()
    ),

    "exploratory_target_signflip_p":
        float(signflip),

    "validation_is_development_only": True,

    "optimizer_or_student_retrained": False,

    "zinc_test_evaluated": False,

    "chembl_evaluated": False,
}

save_json(
    comparison,
    OUT / "DIAG_TEACHER_VS_RANDOM.json",
)


# =============================================================================
# 15. FINAL REPORT — PRESERVE THE ORIGINAL RESULTS
# =============================================================================

report = {
    "status": "READ_ONLY_DEVELOPMENT_AUDIT_COMPLETE",

    "teacher_pretest_lock_sha256":
        sha256(
            FILES["teacher_lock"]
        ),

    "validation_attempts_sha256":
        sha256(
            FILES["validation_attempts"]
        ),

    "validation_pairs_sha256":
        sha256(
            FILES["validation_pairs"]
        ),

    "selected_rankers":
        ranker_information,

    "validation_attempts_per_method":
        20000,

    "max_trust_region_rms":
        TRUST_REGION_RMS,

    "teacher_at_boundary_fraction":
        float(
            np.mean(
                teacher_rms
                >= TRUST_REGION_RMS - 1e-4
            )
        ),

    "teacher_random_comparison":
        comparison,

    "limitations": [
        "All molecular chemistry results are ZINC validation/development only.",

        "The ranker validation outcomes were already used in checkpoint selection.",

        "No ranker, optimizer, decoder, or CVAE parameter was changed.",

        "Positive-class weighting prevents interpreting raw ranker sigmoid outputs as calibrated probabilities.",

        "Anchor-cluster intervals quantify raw paired Tier-3 uncertainty, not unique Tier-3 uncertainty.",

        "The ten motif targets are chemically related.",

        "No held-out ZINC test outcomes or ChEMBL data were read.",
    ],
}

save_json(
    report,
    OUT / "DIAG_FINAL_SUMMARY.json",
)


# =============================================================================
# 16. DISPLAY ALL RESULTS
# =============================================================================

print("\n" + "=" * 78)
print("STEP 4C — TEACHER-DIRECTION DIAGNOSTIC COMPLETE")
print("=" * 78)

print("\n1. TRUST REGION")
display(norm_table)

print("\n2. RANKER VALIDATION DISCRIMINATION")
display(ranker_table)

print("\n3. MATCHED UNIQUE TIER-3 YIELD (%)")
display(
    unique_pivot.round(3)
)

print("\n4. PAIRED RAW TIER-3 ANCHOR-CLUSTER INTERVALS")
display(cluster_results)

print(
    "\nTeacher minus mean random — UNIQUE Tier-3:",
    round(
        comparison[
            "teacher_minus_random_mean_unique_tier3_pp"
        ],
        5,
    ),
    "percentage points",
)

print(
    "\nTeacher minus mean random — RAW Tier-3:",
    round(
        comparison[
            "teacher_minus_random_mean_raw_tier3_pp"
        ],
        5,
    ),
    "percentage points",
)

print(
    "\nTargets beating mean random control:",
    comparison[
        "teacher_better_than_random_mean_targets"
    ],
    "/ 10",
)

print(
    "\nExploratory target-level sign-flip p:",
    comparison[
        "exploratory_target_signflip_p"
    ],
)

print("\nRESULTS SAVED TO:")
print(OUT)

print(
    "\nOriginal Step4C V2 teacher, models, "
    "training pairs, and sealed ZINC TEST "
    "remain unchanged."
)

print("=" * 78)
