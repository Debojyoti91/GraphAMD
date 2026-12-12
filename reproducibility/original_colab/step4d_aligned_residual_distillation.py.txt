
# =============================================================================
# STEP 4D V2 — MODULE21-ALIGNED OXO/THIO RESIDUAL DISTILLATION
# COMPLETE SINGLE-CELL GOOGLE COLAB CODE
#
# Prerequisite: completed corrected Step 4C V2.
#
# Original protocol:
#   - 50,000 TRAIN teacher pairs
#   - 20,000 VALIDATION teacher pairs
#   - 2,243,200-parameter direct residual MLP
#   - 30,000 maximum optimization steps
#   - checkpoint selection on ZINC validation only
#   - alpha selected from [0.5, 0.75, 1.0]
#   - frozen models and inference settings before ZINC TEST
#   - 5,000 matched ZINC TEST attempts per target/method
#
# Controls:
#   baseline, optimized teacher, residual MLP,
#   independently shuffled MLP, target mean,
#   three teacher-norm-matched random directions
#
# NO ChEMBL evaluation or adaptation.
# Resumable model training and test decoding.
# =============================================================================

from __future__ import annotations

import os
import sys
import json
import random
import itertools
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from google.colab import drive
from IPython.display import display


# =============================================================================
# 1. PROJECT PATHS
# =============================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

if not ROOT.is_dir():
    drive.mount("/content/drive")

assert ROOT.is_dir(), "Project directory not found."

LIB = ROOT / "MULTIMOTIF_GENERATOR_PACKAGE/src"
sys.path.insert(0, str(LIB))

C = ROOT / "MULTIMOTIF_STEP4C_OXO_THIO_MODULE14_ALIGNED_V2"

assert (
    C / "STEP4_V2_COMMON.py"
).exists(), "Corrected Step 4C V2 must complete first."

sys.path.insert(0, str(C))

import STEP4_V2_COMMON as H

OUT = ROOT / "MULTIMOTIF_STEP4D_OXO_THIO_MODULE21_ALIGNED_V2"
OUT.mkdir(parents=True, exist_ok=True)

MDIR = OUT / "MODELS"
MDIR.mkdir(exist_ok=True)

CHUNKS = OUT / "TEST_DECODE_CHUNKS"
CHUNKS.mkdir(exist_ok=True)


# =============================================================================
# 2. EXACT MODULE21 TRAINING SETTINGS
# =============================================================================

SEED = 42

LATENT = 128
HIDDEN = 512
BLOCKS = 4
DROPOUT = 0.05

STEPS = 30000
VAL_INTERVAL = 250
PATIENCE = 20

BATCH = 1024
INFER_BATCH = 4096

LR = 0.0002
WEIGHT_DECAY = 0.00001

CAP = 0.10

ALPHAS = (1.0, 0.75, 0.5)

RANDOM_SEEDS = (7101, 7102, 7103)

assert torch.cuda.is_available(), "Enable a Colab GPU."

DEVICE = torch.device("cuda")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("STEP 4D V2")
print("GPU:", torch.cuda.get_device_name(0))


# =============================================================================
# 3. VERIFY FROZEN STEP4C INPUTS
# =============================================================================

C_SUM = C / "STEP4C_FINAL_SUMMARY.json"
TRAIN = C / "STEP4C_TRAIN_TEACHER_PAIRS.npz"
VAL = C / "STEP4C_VALIDATION_TEACHER_PAIRS.npz"
C_LOCK = C / "STEP4C_TEACHER_PRETEST_LOCK.json"

for path in (
    C_SUM,
    TRAIN,
    VAL,
    C_LOCK,
    H.B_CKPT,
):
    assert path.exists(), f"Missing {path}"

up = json.loads(C_SUM.read_text())

assert up["status"] == (
    "PASS_TEACHER_FROZEN_ZINC_TEST_PAIRS_SEALED"
)

assert (
    up["pretest_teacher_lock_sha256"]
    == H.sha(C_LOCK)
)

assert (
    up["adapted_cvae_sha256"]
    == H.sha(H.B_CKPT)
)

train = H.load_npz(TRAIN)
val = H.load_npz(VAL)

assert len(train["z_base"]) == 50000
assert len(val["z_base"]) == 20000

assert (
    tuple(train["target_names"].astype(str))
    == tuple(val["target_names"].astype(str))
    == H.TARGETS
)

for data, n in (
    (train, 50000),
    (val, 20000),
):
    assert (
        data["z_base"].shape
        == data["z_teacher"].shape
        == (n, LATENT)
    )

    assert np.array_equal(
        data["target_idx"],
        np.repeat(np.arange(10), n // 10),
    )

    assert np.isfinite(data["z_base"]).all()
    assert np.isfinite(data["z_teacher"]).all()


# =============================================================================
# 4. MODULE21 TARGET-SPECIFIC TRAINING NORMALIZATION
# =============================================================================

# Student normalization is computed from TRAIN teacher-pair
# baseline endpoints only.
#
# Importantly, this differs from the teacher BANK normalization
# used to enforce the original 0.10 RMS optimizer trust region.

t = train["target_idx"]
vt = val["target_idx"]

means = np.stack([
    train["z_base"][t == j].mean(axis=0)
    for j in range(10)
]).astype(np.float32)

stds = np.stack([
    np.maximum(
        train["z_base"][t == j].std(axis=0),
        1e-4,
    )
    for j in range(10)
]).astype(np.float32)

teacher_bank_stds = H.load_npz(
    C / "STEP4C_RANKER_BANK_NORMALIZATION.npz"
)["stds"]

assert teacher_bank_stds.shape == (10, LATENT)
assert (teacher_bank_stds > 0).all()

H.atomic_npz(
    OUT / "STEP4D_TRAIN_BASE_NORMALIZATION.npz",
    means=means,
    stds=stds,
)

train_x = (
    (train["z_base"] - means[t])
    / stds[t]
).astype(np.float32)

val_x = (
    (val["z_base"] - means[vt])
    / stds[vt]
).astype(np.float32)

train_y = (
    (train["z_teacher"] - train["z_base"])
    / stds[t]
).astype(np.float32)

val_y = (
    (val["z_teacher"] - val["z_base"])
    / stds[vt]
).astype(np.float32)

train_mean = np.stack([
    train_y[t == j].mean(axis=0)
    for j in range(10)
]).astype(np.float32)


# =============================================================================
# 5. INDEPENDENTLY SHUFFLED-LABEL NEGATIVE CONTROL
# =============================================================================

rng = np.random.default_rng(SEED + 314159)

train_shuf = train_y.copy()
val_shuf = val_y.copy()

for j in range(10):

    ix = np.flatnonzero(t == j)
    vx = np.flatnonzero(vt == j)

    train_shuf[ix] = train_y[
        ix[rng.permutation(len(ix))]
    ]

    val_shuf[vx] = val_y[
        vx[rng.permutation(len(vx))]
    ]


# =============================================================================
# 6. FREEZE THE TRAINING PROTOCOL
# =============================================================================

config = {
    "stage": "4D_v2_module21_aligned",
    "module14_teacher_lock_sha256": H.sha(C_LOCK),
    "module14_summary_sha256": H.sha(C_SUM),
    "teacher_train_sha256": H.sha(TRAIN),
    "teacher_validation_sha256": H.sha(VAL),
    "helper_sha256": H.sha(C / "STEP4_V2_COMMON.py"),
    "teacher_bank_normalization_sha256": H.sha(
        C / "STEP4C_RANKER_BANK_NORMALIZATION.npz"
    ),
    "seed": SEED,
    "hidden": HIDDEN,
    "blocks": BLOCKS,
    "dropout": DROPOUT,
    "max_steps": STEPS,
    "validation_interval": VAL_INTERVAL,
    "patience": PATIENCE,
    "batch": BATCH,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "alphas": list(ALPHAS),
    "teacher_correction_cap": CAP,
    "random_seeds": list(RANDOM_SEEDS),
    "selection": (
        "True MLP: true-pair validation MSE; "
        "shuffled MLP: independently shuffled validation MSE"
    ),
    "alpha": (
        "Mean per-example validation teacher-endpoint RMSE"
    ),
    "heldout_ZINC_test": (
        "5000 matched attempts per motif per method; "
        "test opened after student pretest lock"
    ),
    "external_chembl_accessed": False,
    "target_names": list(H.TARGETS),
}

LOCK = OUT / "STEP4D_PROTOCOL_LOCK.json"

H.lock(LOCK, config)


# =============================================================================
# 7. EXACT ORIGINAL 2,243,200-PARAMETER RESIDUAL MLP
# =============================================================================

class ResidualBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.norm = nn.LayerNorm(HIDDEN)

        self.fc1 = nn.Linear(
            HIDDEN, HIDDEN
        )

        self.fc2 = nn.Linear(
            HIDDEN, HIDDEN
        )

        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):

        return x + self.fc2(
            self.drop(
                F.silu(
                    self.fc1(self.norm(x))
                )
            )
        )


class DirectConditionalResidualMLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.input = nn.Sequential(
            nn.Linear(LATENT + 10, HIDDEN),
            nn.SiLU(),
            nn.LayerNorm(HIDDEN),
        )

        self.blocks = nn.ModuleList([
            ResidualBlock()
            for _ in range(BLOCKS)
        ])

        self.output = nn.Linear(
            HIDDEN, LATENT
        )

    def forward(self, z, target):

        conditions = F.one_hot(
            target.long(),
            num_classes=10,
        ).to(z.dtype)

        x = self.input(
            torch.cat(
                [z, conditions],
                dim=1,
            )
        )

        for block in self.blocks:
            x = block(x)

        return self.output(x)


PARAMETERS = sum(
    p.numel()
    for p in DirectConditionalResidualMLP().parameters()
)

assert PARAMETERS == 2243200

print("Direct MLP parameters:", PARAMETERS)


# =============================================================================
# 8. PREPARE TRAINING AND VALIDATION TENSORS
# =============================================================================

x = torch.as_tensor(
    train_x,
    device=DEVICE,
)

ix = torch.as_tensor(
    t,
    dtype=torch.long,
    device=DEVICE,
)

xval = torch.as_tensor(
    val_x,
    device=DEVICE,
)

vix = torch.as_tensor(
    vt,
    dtype=torch.long,
    device=DEVICE,
)


@torch.inference_mode()
def validation_loss(net, truth):

    net.eval()

    total = 0.0
    count = 0

    for i in range(
        0,
        len(vix),
        INFER_BATCH,
    ):

        sl = slice(i, i + INFER_BATCH)

        prediction = net(
            xval[sl],
            vix[sl],
        )

        target = truth[sl]

        total += float(
            (prediction - target)
            .square()
            .sum()
            .item()
        )

        count += prediction.numel()

    return total / count


# =============================================================================
# 9. RESUMABLE STUDENT TRAINING
# =============================================================================

def fit(control, ytr, yva, seed):

    bestfile = (
        MDIR / f"{control}_BEST.pt"
    )

    resume = (
        MDIR / f"{control}_RESUME.pt"
    )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    net = DirectConditionalResidualMLP().to(DEVICE)

    opt = torch.optim.AdamW(
        net.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    y = torch.as_tensor(
        ytr,
        device=DEVICE,
    )

    yv = torch.as_tensor(
        yva,
        device=DEVICE,
    )

    gen = torch.Generator()
    gen.manual_seed(seed + 100000)

    best = float("inf")
    best_step = 0
    stale = 0
    start = 0
    history = []

    if resume.exists():

        cp = torch.load(
            resume,
            map_location="cpu",
            weights_only=False,
        )

        assert cp["protocol_sha"] == H.sha(LOCK)
        assert cp["control"] == control

        net.load_state_dict(cp["model"])
        opt.load_state_dict(cp["optimizer"])

        for state in opt.state.values():

            for key, value in state.items():

                if isinstance(value, torch.Tensor):
                    state[key] = value.to(DEVICE)

        gen.set_state(cp["generator"])
        torch.set_rng_state(cp["torch_rng"])
        torch.cuda.set_rng_state_all(
            cp["cuda_rng"]
        )

        start = int(cp["step"])
        best = float(cp["best"])
        stale = int(cp["stale"])
        best_step = int(cp["best_step"])
        history = cp["history"]

        assert bestfile.exists()

        print(
            "RESUMED", control,
            "step", start,
        )

    for step in range(
        start + 1,
        STEPS + 1,
    ):

        if stale >= PATIENCE:
            break

        chosen = torch.randint(
            0,
            len(t),
            (BATCH,),
            generator=gen,
        ).to(DEVICE)

        net.train()

        prediction = net(
            x[chosen],
            ix[chosen],
        )

        loss = F.mse_loss(
            prediction,
            y[chosen],
        )

        assert torch.isfinite(loss)

        opt.zero_grad(set_to_none=True)
        loss.backward()

        nn.utils.clip_grad_norm_(
            net.parameters(),
            5.0,
        )

        opt.step()

        if (
            step == 1
            or step % VAL_INTERVAL == 0
        ):

            validation = validation_loss(
                net,
                yv,
            )

            improved = (
                validation < best - 1e-12
            )

            if improved:

                best = validation
                best_step = step
                stale = 0

                H.atomic_pt(
                    {
                        "model": {
                            k: w.detach().cpu().clone()
                            for k, w in net.state_dict().items()
                        },
                        "step": step,
                        "val_mse": validation,
                        "control": control,
                        "protocol_sha": H.sha(LOCK),
                    },
                    bestfile,
                )

            else:
                stale += 1

            history.append({
                "step": step,
                "training_mse": float(loss.item()),
                "selection_validation_mse": validation,
                "improved": improved,
            })

            H.atomic_csv(
                pd.DataFrame(history),
                MDIR / f"{control}_TRAINING_HISTORY.csv",
            )

            H.atomic_pt(
                {
                    "model": {
                        k: w.detach().cpu().clone()
                        for k, w in net.state_dict().items()
                    },
                    "optimizer": opt.state_dict(),
                    "generator": gen.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                    "step": step,
                    "best": best,
                    "best_step": best_step,
                    "stale": stale,
                    "history": history,
                    "control": control,
                    "protocol_sha": H.sha(LOCK),
                },
                resume,
            )

            if (
                step == 1
                or step % 1000 == 0
            ):

                print(
                    control,
                    "step", step,
                    "train", round(loss.item(), 6),
                    "validation", round(validation, 6),
                    "best", round(best, 6),
                    "stale", stale,
                    flush=True,
                )

    assert bestfile.exists()

    cp = torch.load(
        bestfile,
        map_location="cpu",
        weights_only=False,
    )

    net.load_state_dict(cp["model"])
    net.eval()

    for p in net.parameters():
        p.requires_grad_(False)

    return net, {
        "selected_step": cp["step"],
        "selected_validation_mse": cp["val_mse"],
        "sha256": H.sha(bestfile),
        "checkpoint": str(bestfile),
    }


models = {}
training = {}

models["direct_residual_mlp"], training[
    "direct_residual_mlp"
] = fit(
    "direct_residual_mlp",
    train_y,
    val_y,
    SEED + 1,
)

models["within_target_shuffled_mlp"], training[
    "within_target_shuffled_mlp"
] = fit(
    "within_target_shuffled_mlp",
    train_shuf,
    val_shuf,
    SEED + 2,
)


# =============================================================================
# 10. VALIDATION-ONLY RESIDUAL AND BLEND SELECTION
# =============================================================================

@torch.inference_mode()
def predict(net):

    return np.concatenate([
        net(
            xval[i:i + INFER_BATCH],
            vix[i:i + INFER_BATCH],
        ).cpu().numpy().astype(np.float32)

        for i in range(
            0,
            len(vix),
            INFER_BATCH,
        )
    ])


predictions = {
    name: predict(net)
    for name, net in models.items()
}

predictions["target_mean_residual_control"] = (
    train_mean[vt]
)


def endpoint_rmse(residual, alpha, truth):

    return float(
        np.mean(
            np.sqrt(
                np.mean(
                    (
                        alpha * residual - truth
                    ) ** 2,
                    axis=1,
                )
            )
        )
    )


alpha_selection = {}

for method, prediction in predictions.items():

    # The shuffled control is selected against its OWN
    # independently shuffled validation targets.

    truth = (
        val_shuf
        if method == "within_target_shuffled_mlp"
        else val_y
    )

    values = {
        str(alpha): endpoint_rmse(
            prediction,
            alpha,
            truth,
        )
        for alpha in ALPHAS
    }

    alpha = min(
        ALPHAS,
        key=lambda a: (
            values[str(a)], a
        ),
    )

    alpha_selection[method] = {
        "alpha": float(alpha),
        "candidate_endpoint_rmse": values,
        "selection_target": (
            "shuffled_validation_labels"
            if method == "within_target_shuffled_mlp"
            else "true_validation_teacher_endpoints"
        ),
        "post_selection_true_validation_endpoint_rmse":
            endpoint_rmse(
                prediction,
                alpha,
                val_y,
            ),
    }


H.atomic_json(
    alpha_selection,
    OUT / "STEP4D_VALIDATION_ALPHA_LOCK.json",
)

print("\nValidation-selected model checkpoints:")
display(pd.DataFrame([
    {"method": name, **information}
    for name, information in training.items()
]))

print("\nValidation-selected inference settings:")
display(pd.DataFrame([
    {
        "method": name,
        "alpha": information["alpha"],
        "true_validation_endpoint_rmse": information[
            "post_selection_true_validation_endpoint_rmse"
        ],
    }
    for name, information in alpha_selection.items()
]))


# =============================================================================
# 11. CRYPTOGRAPHIC PRETEST LOCK — BEFORE OPENING HELD-OUT PAIRS
# =============================================================================

pretest = {
    "module": "4D_student_inference_frozen_before_ZINC_TEST_read",
    "4C_teacher_lock_sha256": H.sha(C_LOCK),
    "4D_protocol_sha256": H.sha(LOCK),
    "student_checkpoints": {
        k: v["sha256"]
        for k, v in training.items()
    },
    "alpha_selection_sha256": H.sha(
        OUT / "STEP4D_VALIDATION_ALPHA_LOCK.json"
    ),
    "base_normalization_sha256": H.sha(
        OUT / "STEP4D_TRAIN_BASE_NORMALIZATION.npz"
    ),
    "teacher_bank_normalization_sha256": H.sha(
        C / "STEP4C_RANKER_BANK_NORMALIZATION.npz"
    ),
    "original_decoder": {
        "threshold": 0.5,
        "mode": "patched_arom1_ringfirst",
        "budget": "atom_count",
    },
    "test_pair_attempts_per_target": 5000,
    "test_used_for_selection": False,
    "chembl_accessed": False,
}

PRETEST = OUT / "STEP4D_STUDENT_PRETEST_LOCK.json"

H.lock(
    PRETEST,
    pretest,
)

print(
    "\nSTUDENT AND INFERENCE SELECTIONS FROZEN."
)
print(
    "Opening locked ZINC test pairs."
)


# =============================================================================
# 12. OPEN LOCKED ZINC TEST TEACHER PAIRS
# =============================================================================

TEST = C / "STEP4C_TEST_TEACHER_PAIRS_SEALED.npz"

assert H.sha(TEST) == up[
    "sealed_test_pairs_sha256"
]

test = H.load_npz(TEST)

assert (
    test["z_base"].shape
    == test["z_teacher"].shape
    == (50000, LATENT)
)

assert np.array_equal(
    test["target_idx"],
    np.repeat(np.arange(10), 5000),
)

assert (
    tuple(test["target_names"].astype(str))
    == H.TARGETS
)

zbase = test["z_base"]
zteacher = test["z_teacher"]

tt = test["target_idx"]
graph_ids = test["anchor_graph_index"]

test_normal = (
    (zbase - means[tt])
    / stds[tt]
).astype(np.float32)


# =============================================================================
# 13. APPLY MLP CORRECTIONS WITH ORIGINAL TEACHER TRUST REGION
# =============================================================================

@torch.inference_mode()
def apply_model(net, alpha):

    batches = []

    for i in range(
        0,
        len(zbase),
        INFER_BATCH,
    ):

        j = min(
            i + INFER_BATCH,
            len(zbase),
        )

        zz = torch.as_tensor(
            test_normal[i:j],
            device=DEVICE,
        )

        target = torch.as_tensor(
            tt[i:j],
            device=DEVICE,
            dtype=torch.long,
        )

        residual = (
            alpha
            * net(zz, target)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        physical_delta = (
            residual * stds[tt[i:j]]
        )

        # The cap is enforced in TEACHER-BANK coordinates.
        correction_rms = np.sqrt(
            np.mean(
                (
                    physical_delta
                    / teacher_bank_stds[tt[i:j]]
                ) ** 2,
                axis=1,
                keepdims=True,
            )
            + 1e-12
        )

        physical_delta *= np.minimum(
            1.0,
            CAP / np.maximum(
                correction_rms,
                1e-12,
            ),
        )

        batches.append(
            zbase[i:j] + physical_delta
        )

    return np.concatenate(
        batches
    ).astype(np.float32)


endpoints = {
    "baseline_bank_std_jitter": zbase,
    "surrogate_optimized_teacher": zteacher,
}

for name, net in models.items():

    endpoints[name] = apply_model(
        net,
        alpha_selection[name]["alpha"],
    )


# =============================================================================
# 14. TRAIN-ONLY TARGET-MEAN RESIDUAL CONTROL
# =============================================================================

mean_residual = (
    train_mean[tt]
    * alpha_selection[
        "target_mean_residual_control"
    ]["alpha"]
)

physical_delta = (
    mean_residual * stds[tt]
)

rms = np.sqrt(
    np.mean(
        (
            physical_delta
            / teacher_bank_stds[tt]
        ) ** 2,
        axis=1,
        keepdims=True,
    )
    + 1e-12
)

physical_delta *= np.minimum(
    1.0,
    CAP / np.maximum(rms, 1e-12),
)

endpoints["target_mean_residual_control"] = (
    zbase + physical_delta
).astype(np.float32)


# =============================================================================
# 15. THREE NORM-MATCHED RANDOM-DIRECTION CONTROLS
# =============================================================================

for seed in RANDOM_SEEDS:

    random_end = np.zeros_like(zbase)

    for target in range(10):

        rows = np.flatnonzero(
            tt == target
        )

        rng = np.random.default_rng(
            seed + 101 * target
        )

        eps = rng.standard_normal(
            (len(rows), LATENT)
        ).astype(np.float32)

        eps /= np.maximum(
            np.sqrt(
                np.mean(
                    eps * eps,
                    axis=1,
                    keepdims=True,
                )
            ),
            1e-12,
        )

        random_end[rows] = (
            zbase[rows]
            +
            eps
            * test["correction_rms"][
                rows, None
            ]
            * teacher_bank_stds[
                target
            ][None, :]
        )

    endpoints[
        f"random_norm_matched_{seed}"
    ] = random_end


# =============================================================================
# 16. VERIFY ALL METHOD ENDPOINTS
# =============================================================================

assert len(endpoints) == 8

for name, z in endpoints.items():

    assert z.shape == (
        50000, LATENT
    ), name

    assert np.isfinite(z).all(), name

    if name != "baseline_bank_std_jitter":

        displacement = (
            (z - zbase)
            / teacher_bank_stds[tt]
        )

        rms = np.sqrt(
            np.mean(
                displacement ** 2,
                axis=1,
            )
        )

        assert np.max(rms) <= (
            CAP + 2e-5
        ), f"Trust region exceeded: {name}"

print(
    "\nEight methods verified: "
    "identical matched test anchors."
)


# =============================================================================
# 17. LOAD ORIGINAL CHEMICAL REFERENCES AND FROZEN ADAPTED CVAE
# =============================================================================

with np.load(
    H.SRC,
    allow_pickle=False,
) as source:

    source_smiles = (
        source["graph_key_smiles"]
        .astype(str)
    )

source_set = set(
    source_smiles.tolist()
)

source_scaffolds = H.source_scaffolds(
    source_smiles,
    C / "SOURCE_TYPED_SCAFFOLDS.txt.gz",
)

model = H.load_model(
    DEVICE
)


# =============================================================================
# 18. LOCKED 50,000-ATTEMPT TEST DECODING PER METHOD
# =============================================================================

tables = []

for method, z in endpoints.items():

    for target in range(10):

        rows = np.arange(
            target * 5000,
            (target + 1) * 5000,
        )

        path = (
            CHUNKS
            / f"TEST_{method}_{target:02d}.csv.gz"
        )

        if path.exists():

            table = pd.read_csv(
                path,
                compression="gzip",
                keep_default_na=False,
            )

            assert len(table) == 5000

            assert np.array_equal(
                table[
                    "anchor_graph_index"
                ].to_numpy(dtype=np.int64),
                graph_ids[rows],
            )

        else:

            table = H.decode_latents(
                model,
                z[rows],
                tt[rows],
                graph_ids[rows],
                method,
                "test",
                source_smiles,
                source_set,
                source_scaffolds,
                DEVICE,
            )

            table["attempt_idx"] = rows

            H.atomic_csv(
                table,
                path,
            )

        table["attempt_idx"] = rows

        tables.append(table)

        print(
            "TEST",
            method,
            H.TARGETS[target],
            "raw Tier-3:",
            int(table["tier3"].sum()),
            flush=True,
        )


# =============================================================================
# 19. MATCHED CHEMICAL SUMMARY
# =============================================================================

all_rows = pd.concat(
    tables,
    ignore_index=True,
)

all_rows, per_target = H.summarize(
    all_rows
)

H.atomic_csv(
    all_rows,
    OUT / "STEP4D_ZINC_HELDOUT_MATCHED_ATTEMPTS.csv.gz",
)

H.atomic_csv(
    per_target,
    OUT / "STEP4D_ZINC_HELDOUT_METHOD_TARGET.csv",
)

overall = (
    per_target.groupby(
        "method",
        as_index=False,
    )
    .agg(
        attempts=("attempts", "sum"),
        unique_tier3=("unique_tier3", "sum"),
        macro_unique_tier3_pct=(
            "unique_tier3_pct", "mean"
        ),
        raw_tier3=("raw_tier3", "sum"),
    )
)

overall["raw_tier3_pct"] = (
    100.0
    * overall["raw_tier3"]
    / overall["attempts"]
)

H.atomic_csv(
    overall,
    OUT / "STEP4D_ZINC_HELDOUT_METHOD_OVERALL.csv",
)

print(
    "\nHELD-OUT ZINC — "
    "50,000 MATCHED ATTEMPTS PER METHOD"
)

display(
    overall.sort_values(
        "macro_unique_tier3_pct",
        ascending=False,
    )
)


# =============================================================================
# 20. EXPLORATORY TARGET-LEVEL COMPARISONS
# =============================================================================

pivot = per_target.pivot(
    index="target",
    columns="method",
    values="unique_tier3_pct",
).reindex(H.TARGETS)

comparisons = [
    (
        "surrogate_optimized_teacher",
        "baseline_bank_std_jitter",
    ),
    (
        "surrogate_optimized_teacher",
        "random_norm_matched_7101",
    ),
    (
        "direct_residual_mlp",
        "baseline_bank_std_jitter",
    ),
    (
        "direct_residual_mlp",
        "surrogate_optimized_teacher",
    ),
    (
        "direct_residual_mlp",
        "within_target_shuffled_mlp",
    ),
    (
        "direct_residual_mlp",
        "target_mean_residual_control",
    ),
]

statistics = []

for method, reference in comparisons:

    delta = (
        pivot[method] - pivot[reference]
    ).to_numpy(dtype=float)

    observed = float(
        delta.mean()
    )

    pvalue = sum(
        abs(
            float(
                (
                    delta
                    * np.asarray(signs)
                ).mean()
            )
        ) >= abs(observed) - 1e-12

        for signs in itertools.product(
            (-1.0, 1.0),
            repeat=10,
        )
    ) / 1024.0

    statistics.append({
        "method": method,
        "reference": reference,
        "delta_unique_tier3_pp": observed,
        "positive_motifs": int(
            (delta > 0).sum()
        ),
        "negative_motifs": int(
            (delta < 0).sum()
        ),
        "signflip_p_exploratory": pvalue,
    })


random_average = np.stack([
    pivot[
        f"random_norm_matched_{seed}"
    ].to_numpy(dtype=float)
    for seed in RANDOM_SEEDS
]).mean(axis=0)

for method in (
    "surrogate_optimized_teacher",
    "direct_residual_mlp",
):

    delta = (
        pivot[method].to_numpy(dtype=float)
        - random_average
    )

    observed = float(
        delta.mean()
    )

    pvalue = sum(
        abs(
            float(
                (
                    delta
                    * np.asarray(signs)
                ).mean()
            )
        ) >= abs(observed) - 1e-12

        for signs in itertools.product(
            (-1.0, 1.0),
            repeat=10,
        )
    ) / 1024.0

    statistics.append({
        "method": method,
        "reference": (
            "mean_of_three_norm_matched_random_seeds"
        ),
        "delta_unique_tier3_pp": observed,
        "positive_motifs": int(
            (delta > 0).sum()
        ),
        "negative_motifs": int(
            (delta < 0).sum()
        ),
        "signflip_p_exploratory": pvalue,
    })


stats = pd.DataFrame(
    statistics
)

H.atomic_csv(
    stats,
    OUT / "STEP4D_EXPLORATORY_TARGET_COMPARISONS.csv",
)

print("\nEXPLORATORY TEN-TARGET COMPARISONS")
display(stats)


# =============================================================================
# 21. PAIRED ANCHOR-CLUSTER BOOTSTRAP FOR RAW TIER-3
# =============================================================================

# Repeated draws of the same original anchor are clustered.
# This analysis is for RAW Tier-3 changes.
# Distinct-molecule yield is nonlinear and is reported separately.

paired = []

rng = np.random.default_rng(
    SEED + 540012
)

cluster_comparisons = [
    (
        "direct_residual_mlp",
        "baseline_bank_std_jitter",
    ),
    (
        "direct_residual_mlp",
        "within_target_shuffled_mlp",
    ),
    (
        "surrogate_optimized_teacher",
        "baseline_bank_std_jitter",
    ),
    (
        "surrogate_optimized_teacher",
        "random_norm_matched_7101",
    ),
]

for method, reference in cluster_comparisons:

    target_effect = []
    boot_per_target = []
    n_anchors = []

    for target in range(10):

        left = all_rows.loc[
            (all_rows.method == method)
            &
            (all_rows.target_idx == target)
        ].sort_values("attempt_idx")

        right = all_rows.loc[
            (all_rows.method == reference)
            &
            (all_rows.target_idx == target)
        ].sort_values("attempt_idx")

        assert np.array_equal(
            left.anchor_graph_index.to_numpy(),
            right.anchor_graph_index.to_numpy(),
        )

        diff = (
            left.tier3.to_numpy(dtype=float)
            -
            right.tier3.to_numpy(dtype=float)
        )

        groups = (
            left.anchor_graph_index
            .to_numpy(dtype=np.int64)
        )

        keys, inverse = np.unique(
            groups,
            return_inverse=True,
        )

        n_anchors.append(
            len(keys)
        )

        counts = np.bincount(
            inverse
        )

        means_anchor = (
            np.bincount(
                inverse,
                weights=diff,
            ) / counts
        )

        target_effect.append(
            float(np.mean(diff))
        )

        draws = rng.integers(
            0,
            len(keys),
            size=(1000, len(keys)),
        )

        numerator = (
            (means_anchor * counts)[draws]
            .sum(axis=1)
        )

        denominator = (
            counts[draws]
            .sum(axis=1)
        )

        boot_per_target.append(
            numerator / denominator
        )

    bootstrap = (
        np.stack(
            boot_per_target
        ).mean(axis=0)
        * 100
    )

    paired.append({
        "method": method,
        "reference": reference,
        "mean_delta_RAW_tier3_pp": (
            100 * float(
                np.mean(target_effect)
            )
        ),
        "anchor_cluster_bootstrap_95_low_pp": float(
            np.quantile(bootstrap, 0.025)
        ),
        "anchor_cluster_bootstrap_95_high_pp": float(
            np.quantile(bootstrap, 0.975)
        ),
        "unique_anchors_per_target": n_anchors,
    })


H.atomic_json(
    {
        "comparisons": paired,
        "bootstrap_unit": (
            "Original ZINC source anchor graph index, "
            "clustered within each target"
        ),
        "warning": (
            "These intervals quantify anchor-sampling "
            "uncertainty, not model-training-seed uncertainty."
        ),
    },
    OUT / "STEP4D_ANCHOR_CLUSTER_BOOTSTRAP.json",
)


# =============================================================================
# 22. FINAL SCIENTIFIC REPORT
# =============================================================================

summary = {
    "status": "COMPLETE_ZINC_HELDOUT_TEST",
    "methods": list(endpoints.keys()),
    "attempts_each": 50000,
    "training_teacher_pairs": 50000,
    "validation_teacher_pairs": 20000,
    "teacher_lock_sha": H.sha(C_LOCK),
    "student_pretest_lock_sha": H.sha(PRETEST),
    "test_teacher_pair_sha": H.sha(TEST),
    "student_selection": training,
    "inference_alpha": alpha_selection,
    "method_overall": overall.to_dict("records"),
    "target_signflip_exploratory": stats.to_dict("records"),
    "anchor_cluster_bootstrap": paired,
    "limitations": [
        (
            "CVAE was adapted to O/S conditions using "
            "original ZINC train and validation; "
            "this is not zero-shot adaptation."
        ),
        (
            "Module14 hyperparameters were adopted from "
            "the original run manifest; exact original "
            "optimizer source-code reproduction "
            "was not independently established."
        ),
        (
            "Unique Tier-3 means unique within each "
            "method and target, for 5000 attempts."
        ),
        (
            "The ten motif targets overlap chemically. "
            "Target-level sign-flip tests are exploratory."
        ),
        (
            "50000 generation attempts do not imply "
            "50000 independent source anchors."
        ),
        (
            "External ChEMBL remains sealed."
        ),
    ],
}

H.atomic_json(
    summary,
    OUT / "STEP4D_FINAL_SUMMARY.json",
)


# =============================================================================
# 23. DISPLAY
# =============================================================================

print("\n" + "=" * 78)
print("STEP 4D V2 COMPLETE")
print("ORIGINAL MODULE21-ALIGNED ZINC HELD-OUT COMPARISON")
print("=" * 78)

print("\nOverall results:")
display(
    overall.sort_values(
        "macro_unique_tier3_pct",
        ascending=False,
    )
)

print("\nPaired target-level comparisons:")
display(stats)

print("\nAnchor-cluster comparisons:")
display(pd.DataFrame(paired))

print("\nResults saved:")
print(OUT)

print(
    "\nChEMBL evaluation remains sealed. "
    "Do not change model selection or optimizer settings "
    "using these held-out ZINC results."
)
