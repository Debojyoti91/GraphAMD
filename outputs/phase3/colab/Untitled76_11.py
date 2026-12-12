
# ================================================================
# MODULE 29E — STRONGER, TIMESTEP-CONSISTENT GRAPH DiT
#
# Full original training dataset
# Official torch-molecule training methods
# Periodic persistent checkpoints
# Resumable optimizer state
# No test-set-based model selection
# ================================================================

import sys
import gc
import json
import time
import random
import hashlib
import inspect

from pathlib import Path
from datetime import datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm
from rdkit import Chem, RDLogger
from google.colab import drive
from torch_molecule import GraphDITMolecularGenerator

RDLogger.DisableLog("rdApp.*")

drive.mount("/content/drive")

# ================================================================
# 1. CONFIGURATION
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

PREVIOUS = (
    ROOT
    / "MULTIMOTIF_MODULE29B_GRAPHDIT_FULL_DATA_V1"
    / "run_20261209_053021"
)

TRAINING_ROWS = (
    PREVIOUS / "TRAINING_SINGLETON_ROWS.csv.gz"
)

assert ROOT.is_dir()
assert TRAINING_ROWS.is_file()
assert torch.cuda.is_available()
assert version("torch-molecule") == "0.2.1"

DEVICE = "cuda"
SEED = 42

# Maximum planned training budget.
MAX_EPOCHS = 100

# Initial stopping point.
# Increase to 60, 80 or 100 when continuing.
RUN_TO_EPOCH = 100

SAVE_EVERY = 5
DIAGNOSTIC_EVERY = 20

DIAGNOSTIC_PER_MOTIF = 100
GENERATION_BATCH_SIZE = 32

# Persistent directory. Reuse the same directory
# when reconnecting to Colab.

OUT = (
    ROOT
    / "MULTIMOTIF_MODULE29E_GRAPHDIT_STRONG_V1"
    / "seed_42"
)

OUT.mkdir(parents=True, exist_ok=True)

LATEST = OUT / "LATEST_TRAINING_CHECKPOINT.pt"

MOTIFS = [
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
]

CONFIG = {
    "num_layer": 6,
    "hidden_size": 512,
    "num_head": 8,
    "mlp_ratio": 4,
    "task_type": ["classification"] * 10,
    "drop_condition": 0.1,
    "timesteps": 500,
    "batch_size": 64,
    "epochs": MAX_EPOCHS,
    "learning_rate": 2e-4,
    "guide_scale": 2.0,
    "grad_clip_value": 1.0,
    "use_lr_scheduler": False,
    "verbose": "progress_bar",
    "device": DEVICE,
}

assert 1 <= RUN_TO_EPOCH <= MAX_EPOCHS

def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_torch_save(payload, path):

    temporary = path.with_suffix(
        path.suffix + ".temporary"
    )

    torch.save(payload, temporary)

    temporary.replace(path)


seed_all(SEED)

# Release the previous smaller model.

if "model" in globals():
    del model

gc.collect()
torch.cuda.empty_cache()

print("=" * 80)
print("MODULE 29E — STRONGER GRAPH DiT")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("Package:", version("torch-molecule"))
print("PyTorch:", torch.__version__)
print("Output:", OUT)
print("Run through epoch:", RUN_TO_EPOCH)
print("Resume checkpoint exists:", LATEST.exists())

# ================================================================
# 2. VERIFY ORIGINAL TRAINING INVENTORY
# ================================================================

GRAPH_FILE = (
    ROOT
    / "MULTIMOTIF_PACKAGE_PREPROCESSING_V1_PACKAGE_REPRODUCTION"
    / "PREPROCESSING_graph_arrays.npz"
)

SPLIT_FILE = (
    ROOT
    / "MULTIMOTIF_DATASET_SPLIT_V1_PACKAGE_REPRODUCTION"
    / "SPLIT_assignments.csv"
)

assert GRAPH_FILE.is_file()
assert SPLIT_FILE.is_file()

with np.load(GRAPH_FILE, allow_pickle=False) as archive:

    source_smiles = (
        archive["graph_key_smiles"].astype(str)
    )

    source_motifs = archive["motif_matrix"]

    archived_names = (
        archive["motif_names"]
        .astype(str)
        .tolist()
    )

assert archived_names == MOTIFS
assert len(source_smiles) == 93814
assert source_motifs.shape == (93814, 10)

split = pd.read_csv(SPLIT_FILE)

split_col = next(
    c for c in split.columns
    if c.lower() in {
        "split",
        "split_name",
        "dataset_split",
        "assigned_split",
    }
)

train_ids = split.loc[
    split[split_col]
    .astype(str)
    .str.lower()
    .str.strip()
    .isin(["train", "training"]),
    "graph_index",
].to_numpy(dtype=np.int64)

assert len(np.unique(train_ids)) == 70364

training = pd.read_csv(TRAINING_ROWS)

graph_ids = training[
    "graph_index"
].to_numpy(dtype=np.int64)

target_ids = training[
    "target_index"
].to_numpy(dtype=np.int64)

assert len(training) == 106981
assert len(np.unique(graph_ids)) == 33124

assert np.isin(graph_ids, train_ids).all()

assert (
    source_motifs[graph_ids, target_ids] == 1
).all()

assert not training.duplicated(
    ["graph_index", "target_index"]
).any()

expected_rows = int(
    source_motifs[
        np.unique(train_ids)
    ].sum()
)

assert expected_rows == len(training)

assert np.array_equal(
    training["smiles"].astype(str).to_numpy(),
    source_smiles[graph_ids],
)

X_train = training["smiles"].astype(str).tolist()

Y_train = np.eye(
    len(MOTIFS), dtype=np.float32
)[target_ids]

training_sha256 = sha256_file(TRAINING_ROWS)

print("\nTraining inventory: PASS")
print("Training pairs:", len(X_train))
print("Distinct graphs:", len(set(X_train)))
print("Training inventory SHA-256:", training_sha256)

# ================================================================
# 3. IMPORT ORIGINAL FROZEN CHEMICAL PREDICATES
# ================================================================

PACKAGE = (
    ROOT / "MULTIMOTIF_GENERATOR_PACKAGE" / "src"
)

sys.path.insert(0, str(PACKAGE))

from multimotif_generator.preprocessing import (
    motif_labels_from_summary,
    motif_summary_from_mol,
)

assert motif_labels_from_summary(
    motif_summary_from_mol(
        Chem.MolFromSmiles("c1ccncc1")
    )
)["pyridine"]

# ================================================================
# 4. VERIFY OFFICIAL PACKAGE INTERFACE
# ================================================================

official_module = inspect.getmodule(
    GraphDITMolecularGenerator
)

DataLoader = official_module.DataLoader

model = GraphDITMolecularGenerator(**CONFIG)

for name in [
    "_validate_inputs",
    "_setup_diffusion_params",
    "_initialize_model",
    "_setup_optimizers",
    "_convert_to_pytorch_data",
    "_train_epoch",
    "apply_noise",
    "sample_p_zs_given_zt",
]:
    assert hasattr(model, name), name

training_noise_source = inspect.getsource(
    model.apply_noise
)

sampling_source = inspect.getsource(
    model.sample_p_zs_given_zt
)

assert "t_float * self.timesteps" in (
    training_noise_source
), (
    "Installed training timestep implementation changed. "
    "Do not apply the previously audited correction blindly."
)

source_path = Path(
    inspect.getfile(GraphDITMolecularGenerator)
)

source_sha256 = sha256_file(source_path)

config_record = {
    "module": "29E",
    "package_version": version("torch-molecule"),
    "model_config": CONFIG,
    "seed": SEED,
    "training_rows": len(X_train),
    "training_inventory_sha256": training_sha256,
    "implementation_sha256": source_sha256,
    "sampling_timestep_correction": (
        "Multiply normalized inference timestep by "
        "number of diffusion steps before network forward"
    ),
    "diagnostic_attempts_per_motif":
        DIAGNOSTIC_PER_MOTIF,
    "diagnostic_every": DIAGNOSTIC_EVERY,
}

CONFIG_PATH = OUT / "LOCKED_CONFIG.json"

if CONFIG_PATH.exists():

    old_config = json.loads(
        CONFIG_PATH.read_text()
    )

    assert old_config == config_record, (
        "Existing run configuration differs."
    )

else:

    CONFIG_PATH.write_text(
        json.dumps(config_record, indent=2)
    )

(OUT / "OFFICIAL_IMPLEMENTATION.py").write_text(
    source_path.read_text()
)

(OUT / "TIMESTEP_SOURCE_AUDIT.txt").write_text(
    training_noise_source
    + "\n\n"
    + sampling_source
)

print("\nPackage interface preflight: PASS")

# ================================================================
# 5. INITIALIZE MODEL USING OFFICIAL METHODS
# ================================================================

print("\nInitializing diffusion model...")

X_train, Y_train = model._validate_inputs(
    X_train,
    Y_train,
    num_task=10,
)

model._setup_diffusion_params(X_train)

model._initialize_model(
    model.model_class
)

model.model.initialize_parameters()

optimizer, scheduler = (
    model._setup_optimizers()
)

assert scheduler is None

n_params = sum(
    p.numel()
    for p in model.model.parameters()
)

print("Parameters:", f"{n_params:,}")
print("Diffusion steps:", model.timesteps)
print("Maximum nodes:", model.max_node)

# ================================================================
# 6. PREPARE TRAINING LOADER
# ================================================================

print("\nPreparing training graphs...")

training_dataset = (
    model._convert_to_pytorch_data(
        X_train,
        Y_train,
    )
)

assert len(training_dataset) == 106981

train_loader = DataLoader(
    training_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    num_workers=0,
)

print("Batches per epoch:", len(train_loader))

# ================================================================
# 7. CHECKPOINT RECOVERY
# ================================================================

history = []
completed_epochs = 0
total_training_seconds = 0.0

if LATEST.exists():

    print("\nLoading saved training checkpoint...")

    # This is a locally generated, trusted checkpoint
    # belonging to this experiment, not an external download.

    checkpoint = torch.load(
        LATEST,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["config"] == config_record

    model.model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    history = checkpoint["history"]

    completed_epochs = int(
        checkpoint["completed_epochs"]
    )

    total_training_seconds = float(
        checkpoint["total_training_seconds"]
    )

    random.setstate(
        checkpoint["python_rng_state"]
    )

    np.random.set_state(
        checkpoint["numpy_rng_state"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng_state"]
    )

    torch.cuda.set_rng_state_all(
        checkpoint["cuda_rng_state"]
    )

    del checkpoint

    print("Resume from epoch:", completed_epochs)

else:

    print("\nStarting a new training run.")

assert len(history) == completed_epochs

model.fitting_loss = [
    row["training_loss"]
    for row in history
]

model.fitting_epoch = completed_epochs - 1
model.is_fitted_ = completed_epochs > 0

print("Completed epochs:", completed_epochs)

# ================================================================
# 8. TIMESTEP-CONSISTENT SAMPLING
# ================================================================

def timestep_consistency_hook(module, args):

    noisy = args[0]

    assert isinstance(noisy, dict)
    assert "t" in noisy

    # Correct only the timestep supplied to the network.
    # The diffusion transition probabilities are unchanged.

    corrected = dict(noisy)

    corrected["t"] = (
        noisy["t"] * model.timesteps
    )

    return (
        corrected,
        *args[1:],
    )


def get_rng_state():

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state):

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def save_training_checkpoint(epoch):

    model.fitting_epoch = epoch - 1
    model.is_fitted_ = True

    rng_state = get_rng_state()

    payload = {
        "config": config_record,
        "completed_epochs": epoch,
        "model_state_dict":
            model.model.state_dict(),
        "optimizer_state_dict":
            optimizer.state_dict(),
        "history": history,
        "total_training_seconds":
            total_training_seconds,
        "python_rng_state":
            rng_state["python"],
        "numpy_rng_state":
            rng_state["numpy"],
        "torch_rng_state":
            rng_state["torch"],
        "cuda_rng_state":
            rng_state["cuda"],
    }

    atomic_torch_save(payload, LATEST)

    pd.DataFrame(history).to_csv(
        OUT / "TRAINING_HISTORY.csv",
        index=False,
    )

    print(
        f"\nPersistent checkpoint saved: epoch {epoch}",
        flush=True,
    )

# ================================================================
# 9. CHEMICAL GENERATION DIAGNOSTIC
# ================================================================

def evaluate_generation(epoch):

    print("\n" + "=" * 80)
    print(f"CHEMICAL DIAGNOSTIC — EPOCH {epoch}")
    print("=" * 80)

    saved_rng = get_rng_state()

    was_training = model.model.training

    model.model.eval()
    model.is_fitted_ = True

    hook = model.model.register_forward_pre_hook(
        timestep_consistency_hook
    )

    rows = []

    try:

        with torch.inference_mode():

            for target_idx, motif in enumerate(MOTIFS):

                group = []

                # Same diagnostic sampling seeds
                # at every checkpoint.

                seed_all(20261212 + target_idx)

                counts = (
                    model.dataset_info["num_nodes_dist"]
                    .sample_n(
                        DIAGNOSTIC_PER_MOTIF,
                        model.device,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                    .astype(np.int64)
                )

                assert len(counts) == (
                    DIAGNOSTIC_PER_MOTIF
                )

                t0 = time.perf_counter()

                for start in range(
                    0,
                    DIAGNOSTIC_PER_MOTIF,
                    GENERATION_BATCH_SIZE,
                ):

                    end = min(
                        start + GENERATION_BATCH_SIZE,
                        DIAGNOSTIC_PER_MOTIF,
                    )

                    n = end - start

                    seed_all(
                        20262000
                        + target_idx * 1000
                        + start
                    )

                    labels = np.repeat(
                        np.eye(
                            10,
                            dtype=np.float32,
                        )[target_idx:target_idx+1],
                        n,
                        axis=0,
                    )

                    generated = list(
                        model.generate(
                            labels=labels,
                            num_nodes=counts[start:end],
                        )
                    )

                    assert len(generated) == n

                    for j, raw in enumerate(generated):

                        mol = None

                        if (
                            isinstance(raw, str)
                            and raw.strip()
                        ):
                            try:
                                mol = Chem.MolFromSmiles(raw)
                            except Exception:
                                mol = None

                        valid = bool(
                            mol is not None
                            and mol.GetNumAtoms() > 0
                        )

                        canonical = ""
                        connected = False

                        predicates = {
                            name: False
                            for name in MOTIFS
                        }

                        if valid:

                            canonical = Chem.MolToSmiles(
                                mol,
                                canonical=True,
                            )

                            connected = (
                                len(Chem.GetMolFrags(mol))
                                == 1
                            )

                            found = (
                                motif_labels_from_summary(
                                    motif_summary_from_mol(
                                        mol
                                    )
                                )
                            )

                            predicates = {
                                name: bool(
                                    found.get(name, False)
                                )
                                for name in MOTIFS
                            }

                        group.append({
                            "epoch": epoch,
                            "requested_motif": motif,
                            "attempt": start + j,
                            "requested_nodes":
                                int(counts[start + j]),
                            "raw_smiles":
                                raw if isinstance(raw, str)
                                else "",
                            "canonical_smiles": canonical,
                            "valid": valid,
                            "connected": connected,
                            "motif_hit": predicates[motif],
                            **{
                                f"predicate_{name}": value
                                for name, value
                                in predicates.items()
                            },
                        })

                torch.cuda.synchronize()

                elapsed = time.perf_counter() - t0

                df = pd.DataFrame(group)

                rows.extend(group)

                print(
                    f"{motif:20s} | "
                    f"valid={df.valid.sum():3d}/100 | "
                    f"connected={df.connected.sum():3d} | "
                    f"hit={df.motif_hit.sum():3d} | "
                    f"seconds={elapsed:.2f}",
                    flush=True,
                )

    finally:

        hook.remove()

        model.model.train(was_training)

        restore_rng_state(saved_rng)

    attempts = pd.DataFrame(rows)

    assert len(attempts) == (
        10 * DIAGNOSTIC_PER_MOTIF
    )

    matrix = np.zeros((10, 10))

    per_motif = []

    for i, motif in enumerate(MOTIFS):

        sub = attempts[
            attempts.requested_motif == motif
        ]

        per_motif.append({
            "requested_motif": motif,
            "attempts": len(sub),
            "validity_pct":
                float(100 * sub.valid.mean()),
            "connected_pct":
                float(100 * sub.connected.mean()),
            "motif_hit_pct":
                float(100 * sub.motif_hit.mean()),
            "distinct_valid":
                int(
                    sub.loc[
                        sub.valid,
                        "canonical_smiles"
                    ].nunique()
                ),
        })

        for j, evaluated in enumerate(MOTIFS):

            matrix[i, j] = sub[
                f"predicate_{evaluated}"
            ].mean()

    H = float(np.trace(matrix) / 10)
    R = float(matrix.mean())

    aromatic = attempts[
        attempts.requested_motif != "n_rich"
    ]

    report = {
        "epoch": epoch,
        "parameter_count": n_params,
        "training_loss":
            history[-1]["training_loss"],
        "attempts": len(attempts),
        "validity_pct":
            float(100 * attempts.valid.mean()),
        "connected_pct":
            float(100 * attempts.connected.mean()),
        "motif_compliance_pct":
            float(100 * attempts.motif_hit.mean()),
        "aromatic_N_request_compliance_pct":
            float(100 * aromatic.motif_hit.mean()),
        "random_request_reference_pct": 100 * R,
        "conditional_gain_pp": 100 * (H - R),
        "timestep_consistent_sampling": True,
        "per_motif": per_motif,
        "publication_benchmark": False,
    }

    diagnostic_dir = OUT / f"epoch_{epoch:03d}"

    diagnostic_dir.mkdir(exist_ok=True)

    attempts.to_csv(
        diagnostic_dir / "ATTEMPTS.csv.gz",
        index=False,
        compression="gzip",
    )

    pd.DataFrame(
        matrix * 100,
        index=MOTIFS,
        columns=MOTIFS,
    ).to_csv(
        diagnostic_dir / "CROSS_MOTIF_MATRIX.csv"
    )

    (diagnostic_dir / "DIAGNOSTIC_REPORT.json").write_text(
        json.dumps(report, indent=2)
    )

    # Save independently loadable inference model.
    # The timestep correction must be reapplied
    # whenever this model is used for generation.

    inference_rng = get_rng_state()

    try:

        model.save_to_local(
            str(
                diagnostic_dir
                / "GRAPHDIT_MODEL.pt"
            )
        )

    finally:

        restore_rng_state(inference_rng)

    print("\nDIAGNOSTIC SUMMARY")

    print(json.dumps(
        report,
        indent=2,
    ))

    return report

# ================================================================
# 10. RECOVER MISSING DIAGNOSTICS AFTER DISCONNECTION
# ================================================================

if (
    completed_epochs > 0
    and completed_epochs % DIAGNOSTIC_EVERY == 0
):

    previous_report = (
        OUT
        / f"epoch_{completed_epochs:03d}"
        / "DIAGNOSTIC_REPORT.json"
    )

    previous_model = (
        OUT
        / f"epoch_{completed_epochs:03d}"
        / "GRAPHDIT_MODEL.pt"
    )

    if not (
        previous_report.exists()
        and previous_model.exists()
    ):

        print(
            "\nRecovering incomplete diagnostic..."
        )

        evaluate_generation(completed_epochs)

# ================================================================
# 11. RESUMABLE TRAINING LOOP
# ================================================================

remaining = max(
    RUN_TO_EPOCH - completed_epochs,
    0,
)

progress = tqdm(
    total=remaining * len(train_loader),
    desc="Module 29E training",
)

try:

    for epoch in range(
        completed_epochs,
        RUN_TO_EPOCH,
    ):

        torch.cuda.reset_peak_memory_stats()

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        losses = model._train_epoch(
            train_loader,
            optimizer,
            epoch,
            progress,
        )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - t0

        mean_loss = float(
            np.mean(losses)
        )

        assert np.isfinite(mean_loss)

        total_training_seconds += elapsed

        finished = epoch + 1

        record = {
            "epoch": finished,
            "training_loss": mean_loss,
            "epoch_seconds": elapsed,
            "cumulative_training_seconds":
                total_training_seconds,
            "peak_allocated_gpu_GB":
                float(
                    torch.cuda.max_memory_allocated()
                    / 1024**3
                ),
        }

        history.append(record)

        model.fitting_loss.append(mean_loss)
        model.fitting_epoch = epoch
        model.is_fitted_ = True

        print(
            f"\nEpoch {finished:3d} | "
            f"loss={mean_loss:.6f} | "
            f"seconds={elapsed:.2f} | "
            f"peak GB="
            f"{record['peak_allocated_gpu_GB']:.3f}",
            flush=True,
        )

        if (
            finished % SAVE_EVERY == 0
            or finished % DIAGNOSTIC_EVERY == 0
            or finished == RUN_TO_EPOCH
        ):

            save_training_checkpoint(finished)

        if (
            finished % DIAGNOSTIC_EVERY == 0
            or finished == RUN_TO_EPOCH
        ):

            evaluate_generation(finished)

finally:

    progress.close()

# ================================================================
# 12. COLLECT ALL COMPLETED DIAGNOSTICS
# ================================================================

reports = []

for report_path in sorted(
    OUT.glob(
        "epoch_*/DIAGNOSTIC_REPORT.json"
    )
):

    reports.append(
        json.loads(report_path.read_text())
    )

comparison = pd.DataFrame([
    {
        "epoch": r["epoch"],
        "training_loss": r["training_loss"],
        "validity_pct": r["validity_pct"],
        "connected_pct": r["connected_pct"],
        "motif_compliance_pct":
            r["motif_compliance_pct"],
        "aromatic_N_request_compliance_pct":
            r["aromatic_N_request_compliance_pct"],
        "conditional_gain_pp":
            r["conditional_gain_pp"],
    }
    for r in reports
])

if not comparison.empty:

    comparison = comparison.sort_values(
        "epoch"
    )

print("\n" + "=" * 80)
print("MODULE 29E CHECKPOINT COMPARISON")
print("=" * 80)

print(comparison.to_string(index=False))

comparison.to_csv(
    OUT / "CHECKPOINT_DIAGNOSTICS.csv",
    index=False,
)

final_report = {
    **config_record,
    "status": "TRAINING_STAGE_COMPLETE",
    "parameter_count": n_params,
    "completed_epochs": len(history),
    "total_training_seconds":
        total_training_seconds,
    "training_history": history,
    "diagnostics": reports,
    "publication_benchmark": False,
}

REPORT = OUT / "MODULE29E_REPORT.json"

REPORT.write_text(
    json.dumps(final_report, indent=2)
)

print("\nSaved report:", REPORT)
print("Resumable checkpoint:", LATEST)
print("Completed epochs:", len(history))
print("Original CVAE files remain unchanged.")

from google.colab import files

files.download(str(REPORT))
