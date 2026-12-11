
# =============================================================================
# STEP 2 — OPTIMIZER-DISTILLATION ABLATION
#
# ONE SELF-CONTAINED GOOGLE COLAB CELL
#
# Existing locked-test molecular comparisons:
#   1. Unoptimized bank-jitter baseline
#   2. Optimization teacher
#   3. Residual CFM student
#   4. Direct residual MLP student
#
# New experimental negative control:
#   5. Capacity-matched MLP trained on within-target
#      shuffled teacher corrections
#
# Additional zero-parameter latent reference:
#   6. Target-mean teacher correction
#
# All scientific analysis and new-model training code is here.
# Drive is used only to READ existing scientific data/checkpoints
# and SAVE new results, checkpoints, tables, and figures.
#
# IMPORTANT:
#   - Existing 50,000-pair locked test is NOT used for training.
#   - Existing pretrained models are NOT modified.
#   - The shuffled-label control tests anchor/correction pairing.
#   - Its molecular yield is NOT inferred without actual decoding.
#   - Previously recorded methods use identical locked test attempts.
#   - Existing inference and training times are not added together
#     unless they represent compatible accounting boundaries.
# =============================================================================

import os
import sys
import json
import time
import math
import random
import hashlib
import itertools
import platform
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from IPython.display import display
from google.colab import drive

# =============================================================================
# 1. USER CONFIGURATION
# =============================================================================

SEED = 42

LATENT_DIM = 128
N_TARGETS = 10

BATCH_SIZE = 1024
MAX_STEPS = 30000
VALIDATION_INTERVAL = 250
PATIENCE = 20

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 5.0

MIN_SCALE = 1e-4
INFERENCE_BATCH = 4096

BOOTSTRAP_REPEATS = 20000
CHECKPOINT_INTERVAL = 1000

# Set True only if deliberately starting a NEW control experiment.
FORCE_RETRAIN_CONTROL = False

MOTIFS = (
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

METHOD_NAMES = {
    "baseline_bank_std_jitter": "Unoptimized bank jitter",
    "optimized_bank_jitter_teacher": "Optimization teacher",
    "residual_cfm_student": "Residual CFM",
    "direct_residual_mlp": "Direct residual MLP",
}

BASE = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

OUTPUT = BASE / "MULTIMOTIF_STEP2_OPTIMIZER_DISTILLATION_ABLATION_V1"

MODULE14 = (
    BASE /
    "MULTIMOTIF_MODULE14_OPTIMIZED_BANK_JITTER_TEACHER_V1" /
    "seed_42"
)

MODULE21 = (
    BASE /
    "MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1" /
    "seed_42"
)

# =============================================================================
# 2. ENVIRONMENT
# =============================================================================

if not BASE.is_dir():
    drive.mount("/content/drive")

assert BASE.is_dir(), f"Drive project not found: {BASE}"

OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

assert DEVICE.type == "cuda", (
    "Select a GPU runtime in Colab: "
    "Runtime > Change runtime type > GPU"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("=" * 75)
print("STEP 2: OPTIMIZER-DISTILLATION ABLATION")
print("=" * 75)
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Project:", BASE)
print("Output:", OUTPUT)
print("=" * 75)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def save_json(path, data):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, dict):
            return {str(k): convert(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [convert(x) for x in v]
        return v

    path.write_text(
        json.dumps(convert(data), indent=2, allow_nan=False)
    )

def load_npz(path):
    assert path.is_file(), f"Missing file: {path}"
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}

# =============================================================================
# 3. REQUIRED ORIGINAL SCIENTIFIC OUTPUTS
# =============================================================================

TRAIN_PATH = MODULE14 / "MODULE14_TRAIN_RESIDUAL_TEACHER_PAIRS.npz"
VAL_PATH = MODULE14 / "MODULE14_VALIDATION_RESIDUAL_TEACHER_PAIRS.npz"
TEST_PATH = MODULE14 / "MODULE14_TEST_RESIDUAL_TEACHER_PAIRS.npz"

ATTEMPTS_PATH = (
    MODULE21 / "MODULE21_TEST_ALL_METHODS_MATCHED_ATTEMPTS.csv.gz"
)

SUMMARY_PATH = MODULE21 / "MODULE21_FINAL_SUMMARY.json"

for path in [
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    ATTEMPTS_PATH,
    SUMMARY_PATH,
]:
    assert path.is_file(), f"Required input missing:\n{path}"

print("\nOriginal scientific files located.")

# Record input identities before loading.
INPUT_HASHES = {
    p.name: sha256_file(p)
    for p in [
        TRAIN_PATH,
        VAL_PATH,
        TEST_PATH,
        ATTEMPTS_PATH,
        SUMMARY_PATH,
    ]
}

original_summary = json.loads(SUMMARY_PATH.read_text())

assert original_summary["status"] == "PASS"

# =============================================================================
# 4. LOAD ORIGINAL MATCHED CHEMICAL RESULTS
# =============================================================================

print("\nLoading the original locked-test molecular records...")

attempts = pd.read_csv(ATTEMPTS_PATH)

EXPECTED_METHODS = set(METHOD_NAMES)

assert set(attempts["method"]) == EXPECTED_METHODS
assert set(attempts["target"]) == set(MOTIFS)

counts = attempts.groupby(["method", "target"]).size()

assert len(attempts) == 200000, (
    f"Expected 200000 rows; found {len(attempts)}"
)

assert len(counts) == 40
assert (counts == 5000).all(), (
    "Unequal or incomplete method-target attempt counts"
)

assert attempts.groupby("method")["row_index"].nunique().eq(50000).all()

required_columns = [
    "row_index",
    "method",
    "target",
    "smiles",
    "valid",
    "tier1",
    "novel",
    "quality",
    "tier3",
    "unique_tier3",
    "qed",
]

assert all(c in attempts.columns for c in required_columns)

# Scientific contract: recompute unique strict Tier-3 counting.
# The original methodology counts uniqueness WITHIN each
# method/target combination, not globally across the 10 tasks.

attempts["valid"] = pd.to_numeric(attempts["valid"])
attempts["tier1"] = pd.to_numeric(attempts["tier1"])
attempts["tier3"] = pd.to_numeric(attempts["tier3"])
attempts["unique_tier3"] = pd.to_numeric(
    attempts["unique_tier3"]
)

assert (
    (attempts["tier3"] > 0.5)
    <= (attempts["valid"] > 0.5)
).all()

assert (
    (attempts["unique_tier3"] > 0.5)
    <= (attempts["tier3"] > 0.5)
).all()

recomputed_unique = []

for (method, target), g in attempts.groupby(
    ["method", "target"], sort=False
):
    strict_smiles = (
        g.loc[g["tier3"] > 0.5, "smiles"]
        .dropna()
        .astype(str)
    )

    recomputed_unique.append({
        "method": method,
        "target": target,
        "saved_unique_tier3": int(g["unique_tier3"].sum()),
        "recomputed_unique_tier3": int(strict_smiles.nunique()),
    })

uniqueness_audit = pd.DataFrame(recomputed_unique)

assert (
    uniqueness_audit["saved_unique_tier3"]
    == uniqueness_audit["recomputed_unique_tier3"]
).all(), (
    "Original unique Tier-3 counts failed reconciliation"
)

uniqueness_audit.to_csv(
    OUTPUT / "STEP2_UNIQUENESS_RECONCILIATION.csv",
    index=False
)

print("PASS: 200,000 attempts")
print("PASS: 50,000 attempts per method")
print("PASS: 5,000 attempts per target/method")
print("PASS: unique Tier-3 counts recomputed correctly")

# =============================================================================
# 5. RECOMPUTE ALL CHEMICAL PERFORMANCE METRICS
# =============================================================================

chemical_rows = []

for (method, target), g in attempts.groupby(
    ["method", "target"], sort=False
):
    n = len(g)
    valid_mask = g["valid"] > 0.5
    tier3_mask = g["tier3"] > 0.5

    unique_tier3 = int(g["unique_tier3"].sum())
    unique_valid = (
        g.loc[valid_mask, "smiles"]
        .dropna()
        .astype(str)
        .nunique()
    )

    unique_tier3_rows = g.loc[g["unique_tier3"] > 0.5]

    chemical_rows.append({
        "method": method,
        "method_label": METHOD_NAMES[method],
        "target": target,
        "attempts": n,
        "valid_n": int(valid_mask.sum()),
        "validity_pct": 100 * valid_mask.mean(),
        "requested_hit_n": int((g["tier1"] > 0.5).sum()),
        "requested_hit_pct": 100 * (g["tier1"] > 0.5).mean(),
        "tier3_n": int(tier3_mask.sum()),
        "tier3_pct": 100 * tier3_mask.mean(),
        "unique_valid_n": int(unique_valid),
        "unique_valid_pct": 100 * unique_valid / n,
        "unique_tier3_n": unique_tier3,
        "unique_tier3_pct": 100 * unique_tier3 / n,
        "unique_tier3_per_1000": 1000 * unique_tier3 / n,
        "mean_qed_valid": g.loc[valid_mask, "qed"].mean(),
        "mean_qed_unique_tier3": (
            unique_tier3_rows["qed"].mean()
            if len(unique_tier3_rows) else np.nan
        ),
    })

chemical = pd.DataFrame(chemical_rows)

chemical.to_csv(
    OUTPUT / "STEP2_CHEMICAL_PER_TARGET.csv",
    index=False
)

chemical_overall = (
    chemical.groupby(
        ["method", "method_label"], as_index=False
    )
    .agg(
        attempts=("attempts", "sum"),
        valid_n=("valid_n", "sum"),
        requested_hit_n=("requested_hit_n", "sum"),
        unique_tier3_n=("unique_tier3_n", "sum"),
    )
)

chemical_overall["validity_pct"] = (
    100 * chemical_overall["valid_n"]
    / chemical_overall["attempts"]
)

chemical_overall["requested_hit_pct"] = (
    100 * chemical_overall["requested_hit_n"]
    / chemical_overall["attempts"]
)

chemical_overall["unique_tier3_pct"] = (
    100 * chemical_overall["unique_tier3_n"]
    / chemical_overall["attempts"]
)

chemical_overall["unique_tier3_per_1000"] = (
    1000 * chemical_overall["unique_tier3_n"]
    / chemical_overall["attempts"]
)

chemical_overall.to_csv(
    OUTPUT / "STEP2_CHEMICAL_OVERALL.csv",
    index=False
)

print("\nFOUR-METHOD LOCKED CHEMICAL COMPARISON")
display(
    chemical_overall[
        [
            "method_label",
            "attempts",
            "validity_pct",
            "requested_hit_pct",
            "unique_tier3_n",
            "unique_tier3_pct",
        ]
    ].round(4)
)

# =============================================================================
# 6. PAIRED STATISTICAL TESTING ACROSS MOTIF TARGETS
# =============================================================================

def exact_signflip_pvalue(d):
    d = np.asarray(d, dtype=float)
    observed = abs(d.mean())

    means = [
        abs(np.mean(d * np.asarray(signs)))
        for signs in itertools.product((-1.0, 1.0), repeat=len(d))
    ]

    return float(
        np.mean(np.asarray(means) >= observed - 1e-12)
    )

def paired_bootstrap(d, seed=42, repeats=20000):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0, len(d), size=(repeats, len(d))
    )

    means = d[indices].mean(axis=1)

    return np.quantile(means, [0.025, 0.975])

COMPARISONS = [
    (
        "optimized_bank_jitter_teacher",
        "baseline_bank_std_jitter",
    ),
    (
        "direct_residual_mlp",
        "baseline_bank_std_jitter",
    ),
    (
        "residual_cfm_student",
        "baseline_bank_std_jitter",
    ),
    (
        "direct_residual_mlp",
        "residual_cfm_student",
    ),
    (
        "direct_residual_mlp",
        "optimized_bank_jitter_teacher",
    ),
]

METRICS = [
    "validity_pct",
    "requested_hit_pct",
    "unique_valid_pct",
    "unique_tier3_pct",
]

stats_rows = []

for metric in METRICS:
    pivot = chemical.pivot(
        index="target", columns="method", values=metric
    ).reindex(MOTIFS)

    for method, reference in COMPARISONS:
        delta = (
            pivot[method].to_numpy(float)
            - pivot[reference].to_numpy(float)
        )

        ci = paired_bootstrap(
            delta,
            seed=SEED + len(stats_rows),
            repeats=BOOTSTRAP_REPEATS,
        )

        stats_rows.append({
            "metric": metric,
            "method": method,
            "reference": reference,
            "mean_delta_pp": float(delta.mean()),
            "median_delta_pp": float(np.median(delta)),
            "bootstrap_95ci_low_pp": float(ci[0]),
            "bootstrap_95ci_high_pp": float(ci[1]),
            "exact_signflip_p": exact_signflip_pvalue(delta),
            "n_motifs": len(delta),
            "targets_improved": int((delta > 0).sum()),
            "targets_worse": int((delta < 0).sum()),
            "targets_tied": int((delta == 0).sum()),
        })

paired_stats = pd.DataFrame(stats_rows)

paired_stats.to_csv(
    OUTPUT / "STEP2_PAIRED_CHEMICAL_STATISTICS.csv",
    index=False
)

print("\nPAIRED STRICT TIER-3 COMPARISONS")
display(
    paired_stats.loc[
        paired_stats.metric == "unique_tier3_pct"
    ].round(6)
)

# =============================================================================
# 7. LOAD TRAIN AND VALIDATION TEACHER PAIRS
#
# Important: locked TEST is deliberately not opened until
# model fitting and validation are finished.
# =============================================================================

print("\nLoading TRAIN and VALIDATION teacher pairs...")

train = load_npz(TRAIN_PATH)
val = load_npz(VAL_PATH)

def validate_pairs(pairs, split):
    required = [
        "z_base",
        "z_optimized",
        "target_idx",
        "anchor_graph_index",
        "motif_names",
        "split",
    ]

    assert all(k in pairs for k in required), (
        f"Missing fields in {split}"
    )

    z0 = np.asarray(pairs["z_base"])
    z1 = np.asarray(pairs["z_optimized"])
    targets = np.asarray(pairs["target_idx"])

    assert z0.shape == z1.shape
    assert z0.ndim == 2 and z0.shape[1] == LATENT_DIM
    assert len(targets) == len(z0)
    assert np.isfinite(z0).all()
    assert np.isfinite(z1).all()
    assert set(np.unique(targets)) == set(range(N_TARGETS))

    assert tuple(
        np.asarray(pairs["motif_names"]).astype(str)
    ) == MOTIFS

    assert str(np.asarray(pairs["split"]).item()) == split

    return z0, z1, targets

train_z0, train_z1, train_targets = validate_pairs(
    train, "train"
)

val_z0, val_z1, val_targets = validate_pairs(
    val, "validation"
)

assert len(train_z0) == 50000
assert len(val_z0) == 20000

# Check graph-disjoint train/validation partitions.
train_graphs = set(
    np.asarray(train["anchor_graph_index"]).astype(int)
)

val_graphs = set(
    np.asarray(val["anchor_graph_index"]).astype(int)
)

assert not (train_graphs & val_graphs), (
    "TRAIN/VALIDATION molecule leakage detected"
)

# =============================================================================
# 8. FIT NORMALIZATION ON TRAIN ONLY
# =============================================================================

means = np.zeros(
    (N_TARGETS, LATENT_DIM), dtype=np.float32
)

scales = np.zeros_like(means)
target_mean_residual = np.zeros_like(means)

for t in range(N_TARGETS):
    mask = train_targets == t

    z = train_z0[mask]
    delta = train_z1[mask] - train_z0[mask]

    means[t] = z.mean(axis=0)
    scales[t] = np.maximum(
        z.std(axis=0), MIN_SCALE
    )

    target_mean_residual[t] = (
        delta / scales[t]
    ).mean(axis=0)

def standardized_data(z0, z1, targets):
    base = (
        (z0 - means[targets]) / scales[targets]
    ).astype(np.float32)

    residual = (
        (z1 - z0) / scales[targets]
    ).astype(np.float32)

    return base, residual

x_train, y_train_true = standardized_data(
    train_z0, train_z1, train_targets
)

x_val, y_val_true = standardized_data(
    val_z0, val_z1, val_targets
)

# =============================================================================
# 9. CREATE SHUFFLED TEACHER-LABEL NEGATIVE CONTROL
#
# Preserve each motif's residual distribution while destroying
# the correct pairing between base latent and optimized correction.
#
# This distinguishes learning the optimizer mapping from merely
# reproducing a target-specific correction distribution.
# =============================================================================

rng_shuffle = np.random.default_rng(20261019)

y_train_shuffled = y_train_true.copy()

for t in range(N_TARGETS):
    positions = np.flatnonzero(train_targets == t)

    permutation = rng_shuffle.permutation(
        len(positions)
    )

    y_train_shuffled[positions] = (
        y_train_true[positions[permutation]]
    )

assert y_train_shuffled.shape == y_train_true.shape

# Preserve the target-conditional correction means.
for t in range(N_TARGETS):
    mask = train_targets == t
    assert np.allclose(
        y_train_shuffled[mask].mean(axis=0),
        y_train_true[mask].mean(axis=0),
        atol=1e-5,
    )

print("\nShuffled-label control constructed.")
print("Architecture will match the original direct MLP.")
print("Train pairs:", len(x_train))
print("Validation pairs:", len(x_val))

# =============================================================================
# 10. EXACT DIRECT-MLP ARCHITECTURE
# =============================================================================

class ResidualBlock(nn.Module):
    def __init__(self, hidden=512, dropout=0.05):
        super().__init__()

        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        update = self.fc2(
            self.dropout(
                F.silu(self.fc1(self.norm(x)))
            )
        )
        return x + update

class ConditionalResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.input = nn.Sequential(
            nn.Linear(LATENT_DIM + N_TARGETS, 512),
            nn.SiLU(),
            nn.LayerNorm(512),
        )

        self.blocks = nn.ModuleList(
            [
                ResidualBlock(hidden=512, dropout=0.05)
                for _ in range(4)
            ]
        )

        self.output = nn.Linear(512, LATENT_DIM)

    def forward(self, z, target):
        condition = F.one_hot(
            target.long(),
            num_classes=N_TARGETS,
        ).to(z.dtype)

        x = self.input(
            torch.cat([z, condition], dim=1)
        )

        for block in self.blocks:
            x = block(x)

        return self.output(x)

model = ConditionalResidualMLP().to(DEVICE)

parameter_count = sum(
    p.numel() for p in model.parameters()
)

assert parameter_count == 2243200, (
    f"Architecture mismatch: {parameter_count}"
)

print("\nControl parameters:", f"{parameter_count:,}")
print("Original MLP parameters: 2,243,200")

# =============================================================================
# 11. GPU TENSORS
# =============================================================================

X = torch.as_tensor(
    x_train, dtype=torch.float32, device=DEVICE
)

Y = torch.as_tensor(
    y_train_shuffled, dtype=torch.float32, device=DEVICE
)

T = torch.as_tensor(
    train_targets, dtype=torch.long, device=DEVICE
)

XV = torch.as_tensor(
    x_val, dtype=torch.float32, device=DEVICE
)

YV = torch.as_tensor(
    y_val_true, dtype=torch.float32, device=DEVICE
)

TV = torch.as_tensor(
    val_targets, dtype=torch.long, device=DEVICE
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

# =============================================================================
# 12. RESUMABLE CONTROL TRAINING
# =============================================================================

BEST_PATH = OUTPUT / "STEP2_SHUFFLED_MLP_BEST.pt"
LAST_PATH = OUTPUT / "STEP2_SHUFFLED_MLP_LAST.pt"
DONE_PATH = OUTPUT / "STEP2_SHUFFLED_MLP_TRAINING_DONE.json"
HISTORY_PATH = OUTPUT / "STEP2_SHUFFLED_MLP_HISTORY.csv"

def evaluate_validation():
    model.eval()
    losses = []

    with torch.inference_mode():
        for start in range(0, len(XV), INFERENCE_BATCH):
            end = min(
                start + INFERENCE_BATCH, len(XV)
            )

            p = model(
                XV[start:end],
                TV[start:end],
            )

            losses.append(
                F.mse_loss(
                    p,
                    YV[start:end],
                    reduction="sum",
                ).item()
            )

    return sum(losses) / (
        len(XV) * LATENT_DIM
    )

def save_training_state(step, best, stale, history):
    state = {
        "step": step,
        "best_validation_mse": best,
        "stale": stale,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "parameter_count": parameter_count,
        "train_sha256": INPUT_HASHES[TRAIN_PATH.name],
        "validation_sha256": INPUT_HASHES[VAL_PATH.name],
        "history": history,
    }

    temp = LAST_PATH.with_suffix(".pt.tmp")
    torch.save(state, temp)
    os.replace(temp, LAST_PATH)

def save_best(step, best):
    state = {
        "step": step,
        "best_validation_mse": best,
        "model_state_dict": model.state_dict(),
        "parameter_count": parameter_count,
        "train_sha256": INPUT_HASHES[TRAIN_PATH.name],
        "validation_sha256": INPUT_HASHES[VAL_PATH.name],
    }

    temp = BEST_PATH.with_suffix(".pt.tmp")
    torch.save(state, temp)
    os.replace(temp, BEST_PATH)

def safe_load(path):
    try:
        return torch.load(
            path, map_location=DEVICE, weights_only=False
        )
    except TypeError:
        return torch.load(
            path, map_location=DEVICE
        )

start_step = 1
best_loss = float("inf")
stale = 0
history = []

if FORCE_RETRAIN_CONTROL:
    for path in [
        BEST_PATH, LAST_PATH, DONE_PATH, HISTORY_PATH
    ]:
        if path.exists():
            path.unlink()

if DONE_PATH.exists():
    print("\nCompleted shuffled-control training found.")
    print("Reusing saved checkpoint.")

else:
    if LAST_PATH.exists():
        saved = safe_load(LAST_PATH)

        assert saved["parameter_count"] == parameter_count
        assert saved["train_sha256"] == INPUT_HASHES[TRAIN_PATH.name]
        assert saved["validation_sha256"] == INPUT_HASHES[VAL_PATH.name]

        model.load_state_dict(
            saved["model_state_dict"]
        )

        optimizer.load_state_dict(
            saved["optimizer_state_dict"]
        )

        start_step = int(saved["step"]) + 1
        best_loss = float(saved["best_validation_mse"])
        stale = int(saved["stale"])
        history = saved.get("history", [])

        print(
            f"\nResuming control training from "
            f"step {start_step:,}"
        )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED + 210001)

    # Resume batch sampling deterministically by advancing
    # the local generator for previously completed steps.
    for _ in range(start_step - 1):
        torch.randint(
            0, len(X), (BATCH_SIZE,), generator=generator
        )

    started = time.perf_counter()
    final_step = start_step - 1

    for step in range(start_step, MAX_STEPS + 1):
        model.train()

        indices_cpu = torch.randint(
            0,
            len(X),
            (BATCH_SIZE,),
            generator=generator,
        )

        indices = indices_cpu.to(DEVICE)

        predicted = model(
            X[indices],
            T[indices],
        )

        loss = F.mse_loss(
            predicted, Y[indices]
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP,
        )

        optimizer.step()

        final_step = step

        if (
            step == 1
            or step % VALIDATION_INTERVAL == 0
        ):
            val_loss = evaluate_validation()

            improved = val_loss < best_loss - 1e-12

            if improved:
                best_loss = val_loss
                stale = 0
                save_best(step, best_loss)
            else:
                stale += 1

            history.append({
                "step": step,
                "training_mse": float(loss.item()),
                "validation_true_teacher_mse": val_loss,
                "best": improved,
                "elapsed_seconds_since_resumption": (
                    time.perf_counter() - started
                ),
            })

            print(
                f"Step {step:6,d} | "
                f"train={loss.item():.7f} | "
                f"validation={val_loss:.7f} | "
                f"best={best_loss:.7f}"
            )

        if step % CHECKPOINT_INTERVAL == 0:
            save_training_state(
                step, best_loss, stale, history
            )

        if stale >= PATIENCE:
            print(
                "\nEarly stopping: no validation improvement."
            )
            break

    assert BEST_PATH.is_file(), (
        "No valid control checkpoint saved."
    )

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False,
    )

    save_json(
        DONE_PATH,
        {
            "status": "PASS",
            "best_validation_mse": best_loss,
            "final_step": final_step,
            "parameter_count": parameter_count,
            "negative_control": (
                "within-target shuffled TRAIN teacher corrections"
            ),
            "test_used_for_training": False,
        },
    )

# Load selected BEST checkpoint, not the final weights.
best_checkpoint = safe_load(BEST_PATH)

assert best_checkpoint["train_sha256"] == INPUT_HASHES[TRAIN_PATH.name]
assert best_checkpoint["validation_sha256"] == INPUT_HASHES[VAL_PATH.name]

model.load_state_dict(
    best_checkpoint["model_state_dict"],
    strict=True,
)

model.eval()

# =============================================================================
# 13. OPEN THE LOCKED TEST ONLY AFTER TRAINING
# =============================================================================

print("\nOpening original locked TEST teacher pairs...")

test = load_npz(TEST_PATH)

test_z0, test_z1, test_targets = validate_pairs(
    test, "test"
)

assert len(test_z0) == 50000

test_graphs = set(
    np.asarray(test["anchor_graph_index"]).astype(int)
)

assert not (train_graphs & test_graphs)
assert not (val_graphs & test_graphs)

xtest, ytest = standardized_data(
    test_z0, test_z1, test_targets
)

# Zero-parameter anchor reference
baseline_residual = np.zeros_like(ytest)

# Train-derived target-mean reference
mean_residual = target_mean_residual[
    test_targets
].copy()

# New shuffled-teacher-label student
predicted_residual = np.empty_like(ytest)

with torch.inference_mode():
    for start in range(
        0, len(xtest), INFERENCE_BATCH
    ):
        end = min(
            start + INFERENCE_BATCH,
            len(xtest),
        )

        zb = torch.as_tensor(
            xtest[start:end],
            dtype=torch.float32,
            device=DEVICE,
        )

        tt = torch.as_tensor(
            test_targets[start:end],
            dtype=torch.long,
            device=DEVICE,
        )

        predicted_residual[start:end] = (
            model(zb, tt)
            .cpu()
            .numpy()
        )

# =============================================================================
# 14. LATENT RECOVERY — ALL AVAILABLE REFERENCES
# =============================================================================

def latent_metrics(pred, truth):
    error = pred - truth

    sample_rmse = np.sqrt(
        np.mean(error**2, axis=1)
    )

    dot = np.sum(pred * truth, axis=1)

    norm = (
        np.linalg.norm(pred, axis=1)
        * np.linalg.norm(truth, axis=1)
    )

    cosine = dot / np.maximum(norm, 1e-12)

    projection = dot / np.maximum(
        np.sum(truth**2, axis=1),
        1e-12,
    )

    return {
        "mean_endpoint_rmse": float(sample_rmse.mean()),
        "median_endpoint_rmse": float(np.median(sample_rmse)),
        "mean_correction_cosine": float(cosine.mean()),
        "mean_teacher_projection_recovery": float(
            projection.mean()
        ),
    }

latent_rows = []

for name, prediction in [
    ("Unoptimized bank jitter", baseline_residual),
    ("Target-mean correction", mean_residual),
    ("Shuffled-label MLP", predicted_residual),
    ("Optimization teacher", ytest),
]:
    metrics = latent_metrics(
        prediction,
        ytest,
    )

    latent_rows.append({
        "method": name,
        "source": (
            "fresh locked-test evaluation"
            if name != "Optimization teacher"
            else "reference endpoint"
        ),
        **metrics,
    })

# Recover saved locked-test latent performance for
# the actual trained direct MLP and residual CFM.
saved_latent = original_summary["latent_recovery"]

for key, name in [
    ("direct_residual_mlp", "Direct residual MLP"),
    ("residual_cfm_student", "Residual CFM"),
]:
    m = saved_latent[key]

    latent_rows.append({
        "method": name,
        "source": "original locked-test evaluation",
        "mean_endpoint_rmse": float(
            m["mean_endpoint_rmse"]
        ),
        "median_endpoint_rmse": float(
            m["median_endpoint_rmse"]
        ),
        "mean_correction_cosine": float(
            m["mean_correction_cosine"]
        ),
        "mean_teacher_projection_recovery": float(
            m["mean_teacher_projection_recovery"]
        ),
    })

latent_table = pd.DataFrame(latent_rows)

latent_table.to_csv(
    OUTPUT / "STEP2_LATENT_RECOVERY_ALL_METHODS.csv",
    index=False,
)

print("\nLATENT RECOVERY ABLATION")
display(
    latent_table.sort_values(
        "mean_endpoint_rmse"
    ).round(6)
)

# A shuffled-label control must not be presented as
# having measured molecular-generation performance.
# Its molecular scoring would require decoding its
# predicted endpoints using the original locked decoder.

# =============================================================================
# 15. PER-TARGET SHUFFLED CONTROL LATENT PERFORMANCE
# =============================================================================

per_target_latent = []

for t, motif in enumerate(MOTIFS):
    mask = test_targets == t

    for method, prediction in [
        ("Unoptimized bank jitter", baseline_residual),
        ("Target-mean correction", mean_residual),
        ("Shuffled-label MLP", predicted_residual),
        ("Optimization teacher", ytest),
    ]:
        result = latent_metrics(
            prediction[mask],
            ytest[mask],
        )

        per_target_latent.append({
            "target": motif,
            "method": method,
            "n_test_pairs": int(mask.sum()),
            **result,
        })

per_target_latent = pd.DataFrame(
    per_target_latent
)

per_target_latent.to_csv(
    OUTPUT / "STEP2_CONTROL_LATENT_PER_TARGET.csv",
    index=False,
)

# Save predictions for reproducibility without rerunning training.
np.savez_compressed(
    OUTPUT / "STEP2_SHUFFLED_CONTROL_TEST_LATENTS.npz",
    z_base=test_z0,
    z_teacher=test_z1,
    target_idx=test_targets,
    predicted_residual_standardized=predicted_residual,
    predicted_z_optimized=(
        test_z0
        + predicted_residual * scales[test_targets]
    ),
    anchor_graph_index=np.asarray(
        test["anchor_graph_index"]
    ),
    motif_names=np.asarray(MOTIFS),
)

# =============================================================================
# 16. FIGURE 1 — MOLECULAR YIELD ACROSS FOUR LOCKED METHODS
# =============================================================================

plot_order = [
    "baseline_bank_std_jitter",
    "optimized_bank_jitter_teacher",
    "residual_cfm_student",
    "direct_residual_mlp",
]

plot_data = chemical_overall.set_index(
    "method"
).loc[plot_order]

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(
    range(len(plot_data)),
    plot_data["unique_tier3_pct"].to_numpy(),
)

ax.set_xticks(
    range(len(plot_data)),
    [
        METHOD_NAMES[m]
        for m in plot_order
    ],
    rotation=15,
    ha="right",
)

ax.set_ylabel(
    "Unique strict Tier-3 yield (% of attempts)"
)

ax.set_title(
    "Optimizer-distillation ablation: locked molecular test"
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

for bar, value in zip(
    bars, plot_data["unique_tier3_pct"]
):
    ax.annotate(
        f"{value:.3f}%",
        (
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
        ),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )

plt.tight_layout()

fig.savefig(
    OUTPUT / "FIG1_LOCKED_STRICT_TIER3_YIELD.png",
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT / "FIG1_LOCKED_STRICT_TIER3_YIELD.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

# =============================================================================
# 17. FIGURE 2 — PER-TARGET PAIRED YIELD ADVANTAGES
# =============================================================================

pivot = chemical.pivot(
    index="target",
    columns="method",
    values="unique_tier3_pct",
).reindex(MOTIFS)

fig, ax = plt.subplots(figsize=(10, 5.5))

for method in [
    "optimized_bank_jitter_teacher",
    "residual_cfm_student",
    "direct_residual_mlp",
]:
    delta = (
        pivot[method]
        - pivot["baseline_bank_std_jitter"]
    )

    ax.plot(
        MOTIFS,
        delta.to_numpy(),
        marker="o",
        label=METHOD_NAMES[method],
    )

ax.axhline(0, linestyle="--", linewidth=1)

ax.set_ylabel(
    "Change in unique strict Tier-3 yield (percentage points)"
)

ax.set_title(
    "Paired target-level effect relative to unoptimized sampling"
)

ax.tick_params(
    axis="x", rotation=45
)

ax.grid(alpha=0.2)
ax.legend()

plt.tight_layout()

fig.savefig(
    OUTPUT / "FIG2_PAIRED_TARGET_EFFECTS.png",
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT / "FIG2_PAIRED_TARGET_EFFECTS.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

# =============================================================================
# 18. FIGURE 3 — LATENT RECOVERY
# =============================================================================

latent_plot = latent_table[
    latent_table["method"] != "Optimization teacher"
].sort_values(
    "mean_endpoint_rmse",
    ascending=False,
)

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.barh(
    latent_plot["method"],
    latent_plot["mean_endpoint_rmse"],
)

ax.set_xlabel(
    "Mean standardized teacher-endpoint RMSE (lower is better)"
)

ax.set_title(
    "Ablation of optimizer-correction learning"
)

ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

for bar, value in zip(
    bars,
    latent_plot["mean_endpoint_rmse"],
):
    ax.annotate(
        f"{value:.5f}",
        (bar.get_width(), bar.get_y() + bar.get_height()/2),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
    )

plt.tight_layout()

fig.savefig(
    OUTPUT / "FIG3_LATENT_RECOVERY_ABLATION.png",
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT / "FIG3_LATENT_RECOVERY_ABLATION.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

# =============================================================================
# 19. FIGURE 4 — CHEMICAL VALIDITY VERSUS PRODUCTIVITY
# =============================================================================

fig, ax = plt.subplots(figsize=(8.5, 6))

for _, row in chemical_overall.iterrows():
    ax.scatter(
        row["validity_pct"],
        row["unique_tier3_pct"],
        s=130,
    )

    ax.annotate(
        row["method_label"],
        (
            row["validity_pct"],
            row["unique_tier3_pct"],
        ),
        xytext=(6, 5),
        textcoords="offset points",
        fontsize=9,
    )

ax.set_xlabel("Molecular validity (%)")
ax.set_ylabel(
    "Unique strict Tier-3 yield (% of attempts)"
)

ax.set_title(
    "Chemical validity–productivity trade-off"
)

ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    OUTPUT / "FIG4_VALIDITY_PRODUCTIVITY.png",
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT / "FIG4_VALIDITY_PRODUCTIVITY.pdf",
    bbox_inches="tight",
)

plt.show()
plt.close(fig)

# =============================================================================
# 20. COMPUTATIONAL COST ACCOUNTING
#
# Avoid mixing:
# - original teacher pair construction
# - full offline model training
# - MLP single-pass latent inference
# - CFM 32-step latent inference
# - decoding + chemical screening
# - complete online REINVENT4 adaptation + generation
#
# These are different cost boundaries.
# =============================================================================

headline = original_summary["headline"]

cost_information = {
    "mlp_parameter_count": int(
        headline["direct_mlp_parameter_count"]
    ),
    "cfm_parameter_count": int(
        headline["cfm_parameter_count"]
    ),
    "shuffled_control_parameter_count": parameter_count,
    "cfm_ode_steps": int(
        headline["cfm_ode_steps"]
    ),
    "mlp_vs_cfm_latent_inference_speedup": float(
        headline["direct_mlp_vs_cfm_latent_speedup"]
    ),
    "latent_profile_attempts": int(
        headline["largest_profile_n"]
    ),
    "hardware_current": (
        torch.cuda.get_device_name(0)
    ),
    "historical_teacher_training_time_matched": False,
    "historical_cvae_training_time_matched": False,
    "historical_student_training_time_matched": False,
    "end_to_end_training_plus_deployment_break_even_verified": False,
}

save_json(
    OUTPUT / "STEP2_COST_ACCOUNTING.json",
    cost_information,
)

# =============================================================================
# 21. EXPERIMENT PROVENANCE
# =============================================================================

protocol = {
    "status": "PASS",
    "experiment": "optimizer_distillation_ablation",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "seed": SEED,
    "motif_names": MOTIFS,
    "n_targets": N_TARGETS,
    "matched_attempts_per_method": 50000,
    "matched_attempts_per_target": 5000,
    "chemical_methods": list(METHOD_NAMES),
    "latent_control_methods": [
        "unoptimized_anchor",
        "optimization_teacher",
        "original_direct_mlp",
        "original_residual_cfm",
        "target_mean_correction",
        "new_shuffled_teacher_label_mlp",
    ],
    "new_control": {
        "architecture": "exact original direct residual MLP",
        "parameter_count": parameter_count,
        "training_pairs": len(x_train),
        "validation_pairs": len(x_val),
        "locked_test_pairs": len(test_z0),
        "shuffle": "within-target TRAIN residual permutation",
        "validation_uses_true_teacher_labels": True,
        "test_used_for_training_or_selection": False,
        "chemical_decode_of_new_control_performed": False,
    },
    "training_configuration": {
        "batch_size": BATCH_SIZE,
        "max_steps": MAX_STEPS,
        "validation_interval": VALIDATION_INTERVAL,
        "early_stopping_patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": GRAD_CLIP,
    },
    "original_file_sha256": INPUT_HASHES,
    "platform": platform.platform(),
    "python_version": sys.version,
    "torch_version": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "scientific_limitations": [
        "Original four-method chemical scores are reanalyzed from saved locked attempts.",
        "Shuffled-label MLP chemical endpoints are not decoded in this analysis.",
        "Target-specific shuffling is a pairing negative control, not a teacher-free training dataset.",
        "Original model-training costs are not hardware-matched.",
        "Motif tasks are related chemical objectives, not independent chemical domains.",
        "Single frozen CVAE and student training seed remain the original model identities.",
    ],
}

save_json(
    OUTPUT / "STEP2_PROTOCOL.json",
    protocol,
)

# =============================================================================
# 22. WRITE A READABLE SCIENTIFIC RESULTS REPORT
# =============================================================================

def df_markdown(frame, digits=5):
    return frame.round(digits).to_markdown(index=False)

report = []

report.append("# Step 2 — Optimizer-Distillation Ablation\n")

report.append(
    f"Generated: {protocol['created_utc']}\n"
)

report.append("## Scientific question\n")

report.append(
    "Does a conditional student learn the actual optimizer-induced "
    "latent correction, and how does the learned model compare with "
    "unoptimized sampling, the optimizer teacher, and residual CFM?\n"
)

report.append("## Matched molecular-generation results\n")

report.append(
    df_markdown(
        chemical_overall[
            [
                "method_label",
                "attempts",
                "validity_pct",
                "requested_hit_pct",
                "unique_tier3_n",
                "unique_tier3_pct",
            ]
        ]
    )
)

report.append("\n## Locked-test latent recovery\n")

report.append(
    df_markdown(
        latent_table.sort_values(
            "mean_endpoint_rmse"
        )
    )
)

report.append("\n## Paired chemical statistics\n")

report.append(
    df_markdown(
        paired_stats[
            paired_stats.metric == "unique_tier3_pct"
        ]
    )
)

report.append("\n## Scientific interpretation boundaries\n")

report.append(
    "- The four molecular-generation methods were evaluated on "
    "the original matched locked-test attempts.\n"
    "- The new shuffled-label control is evaluated on the original "
    "locked teacher-pair test for latent recovery.\n"
    "- Its chemical productivity is not measured here, because "
    "its predicted latents have not been decoded using the "
    "original production decoder.\n"
    "- The target-mean correction is a zero-parameter "
    "latent-only reference.\n"
    "- Teacher generation, student training, inference and decoding "
    "have distinct computational costs.\n"
    "- The reported 18.8-fold MLP/CFM advantage concerns latent "
    "inference, not complete molecular generation.\n"
)

report_path = OUTPUT / "STEP2_COMPLETE_RESULTS.md"

report_path.write_text(
    "\n\n".join(report),
    encoding="utf-8",
)

# =============================================================================
# 23. FINAL VERIFICATION AND OUTPUT INVENTORY
# =============================================================================

required_outputs = [
    "STEP2_CHEMICAL_PER_TARGET.csv",
    "STEP2_CHEMICAL_OVERALL.csv",
    "STEP2_PAIRED_CHEMICAL_STATISTICS.csv",
    "STEP2_LATENT_RECOVERY_ALL_METHODS.csv",
    "STEP2_CONTROL_LATENT_PER_TARGET.csv",
    "STEP2_SHUFFLED_CONTROL_TEST_LATENTS.npz",
    "STEP2_UNIQUENESS_RECONCILIATION.csv",
    "STEP2_COST_ACCOUNTING.json",
    "STEP2_PROTOCOL.json",
    "STEP2_COMPLETE_RESULTS.md",
    "FIG1_LOCKED_STRICT_TIER3_YIELD.png",
    "FIG2_PAIRED_TARGET_EFFECTS.png",
    "FIG3_LATENT_RECOVERY_ABLATION.png",
    "FIG4_VALIDITY_PRODUCTIVITY.png",
]

missing = [
    name for name in required_outputs
    if not (OUTPUT / name).is_file()
]

assert not missing, (
    f"Missing expected outputs: {missing}"
)

assert len(chemical) == 40
assert len(chemical_overall) == 4
assert len(test_z0) == 50000
assert len(latent_table) == 6
assert BEST_PATH.is_file()

print("\n" + "=" * 75)
print("STEP 2 — OPTIMIZER-DISTILLATION ABLATION COMPLETE")
print("=" * 75)

print("\nCHEMICAL PERFORMANCE")
display(
    chemical_overall[
        [
            "method_label",
            "validity_pct",
            "requested_hit_pct",
            "unique_tier3_n",
            "unique_tier3_pct",
        ]
    ].round(5)
)

print("\nLATENT RECOVERY")
display(
    latent_table.sort_values(
        "mean_endpoint_rmse"
    ).round(6)
)

print("\nSTRICT TIER-3 PAIRED COMPARISONS")
display(
    paired_stats.loc[
        paired_stats.metric == "unique_tier3_pct"
    ].round(6)
)

print("\nOutputs saved to:")
print(OUTPUT)

print("\nMain report:")
print(report_path)

print("\nFigures, numerical tables, provenance, "
      "and the trained negative-control checkpoint are saved.")

print("=" * 75)
