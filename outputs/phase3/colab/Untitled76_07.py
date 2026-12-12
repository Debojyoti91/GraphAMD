
# ============================================================
# MODULE 29A — GRAPH DiT EXTERNAL BASELINE FEASIBILITY
# Official torch-molecule implementation
# Original training split only
# ============================================================

import sys
import subprocess
import time
import json
import random
from pathlib import Path
from datetime import datetime

from google.colab import drive

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

assert ROOT.is_dir(), ROOT

# ============================================================
# 1. Install official implementation
# ============================================================

subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "-q", "torch-molecule==0.2.1"
])

import numpy as np
import pandas as pd
import torch

from rdkit import Chem, RDLogger
from importlib.metadata import version
from torch_molecule import GraphDITMolecularGenerator

RDLogger.DisableLog("rdApp.*")

assert torch.cuda.is_available(), "Enable GPU runtime first."

DEVICE = "cuda"
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

rng = np.random.default_rng(SEED)

print("=" * 75)
print("GRAPH DiT BASELINE FEASIBILITY")
print("=" * 75)

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("torch-molecule:", version("torch-molecule"))

# ============================================================
# 2. Original archived molecular inventory
# ============================================================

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

assert GRAPH_FILE.is_file(), GRAPH_FILE
assert SPLIT_FILE.is_file(), SPLIT_FILE

with np.load(GRAPH_FILE, allow_pickle=False) as data:

    smiles = data["graph_key_smiles"].astype(str)
    motifs = data["motif_matrix"]
    motif_names = data["motif_names"].astype(str).tolist()

assert len(smiles) == 93814
assert motifs.shape == (93814, 10)
assert len(set(smiles)) == 93814

split = pd.read_csv(SPLIT_FILE)

assert "graph_index" in split.columns

split_cols = [
    c for c in split.columns
    if c.lower() in {
        "split", "split_name",
        "dataset_split", "assigned_split"
    }
]

assert split_cols, list(split.columns)

split_col = split_cols[0]

split_labels = (
    split[split_col]
    .astype(str)
    .str.lower()
    .str.strip()
)

train_ids = np.sort(
    split.loc[
        split_labels.isin(["train", "training"]),
        "graph_index"
    ].unique().astype(np.int64)
)

assert len(train_ids) == 70364
assert train_ids.min() >= 0
assert train_ids.max() < len(smiles)

print("\nOriginal source molecules:", len(smiles))
print("Training molecules:", len(train_ids))
print("Motif names:", motif_names)

# ============================================================
# 3. Balanced singleton conditioning pilot
# ============================================================

# These settings are ONLY for feasibility testing.

ROWS_PER_MOTIF = 100
PILOT_EPOCHS = 2
DIFFUSION_STEPS = 50
SAMPLES_PER_MOTIF = 10
BATCH_SIZE = 16

selected_graphs = []
selected_targets = []

for target_idx, motif in enumerate(motif_names):

    eligible = train_ids[
        motifs[train_ids, target_idx] == 1
    ]

    assert len(eligible) >= ROWS_PER_MOTIF

    selected = rng.choice(
        eligible,
        size=ROWS_PER_MOTIF,
        replace=False
    )

    selected_graphs.extend(selected.tolist())

    selected_targets.extend(
        [target_idx] * ROWS_PER_MOTIF
    )

    print(
        f"{motif:20s} | "
        f"eligible={len(eligible):6d} | "
        f"selected={len(selected):4d}"
    )

selected_graphs = np.asarray(selected_graphs)
selected_targets = np.asarray(selected_targets)

assert np.isin(selected_graphs, train_ids).all()

X_train = smiles[selected_graphs].tolist()

# Ten binary conditioning channels.
# These are singleton REQUEST codes, not mutually
# exclusive chemical truth labels.

Y_train = np.eye(
    10, dtype=np.float32
)[selected_targets]

assert Y_train.shape == (1000, 10)
assert np.all(Y_train.sum(axis=1) == 1)

assert all(
    Chem.MolFromSmiles(s) is not None
    for s in X_train
)

print("\nTraining condition-molecule pairs:", len(X_train))
print("Distinct training graphs:", len(set(X_train)))
print("Condition matrix:", Y_train.shape)

# ============================================================
# 4. Official Graph DiT model
# ============================================================

# Compact configuration for Colab feasibility.
# This is NOT the full published configuration.

model_config = {
    "num_layer": 3,
    "hidden_size": 128,
    "num_head": 4,
    "mlp_ratio": 4,
    "task_type": ["classification"] * 10,
    "drop_condition": 0.1,
    "timesteps": DIFFUSION_STEPS,
    "batch_size": BATCH_SIZE,
    "epochs": PILOT_EPOCHS,
    "learning_rate": 2e-4,
    "guide_scale": 2.0,
    "grad_clip_value": 1.0,
    "verbose": "progress_bar",
    "device": DEVICE,
}

model = GraphDITMolecularGenerator(
    **model_config
)

print("\nGraph DiT initialization successful.")

# ============================================================
# 5. Train pilot model
# ============================================================

torch.cuda.synchronize()
start = time.perf_counter()

model.fit(X_train, Y_train)

torch.cuda.synchronize()
training_seconds = time.perf_counter() - start

print("\nTraining completed.")
print("Training wall seconds:", training_seconds)

loss_history = [
    float(x)
    for x in getattr(model, "fitting_loss", [])
]

print("Training loss history:", loss_history)

assert loss_history
assert np.isfinite(loss_history).all()

parameter_count = sum(
    p.numel()
    for p in model.model.parameters()
)

print("Model parameters:", parameter_count)

# ============================================================
# 6. Save model and exact pilot configuration
# ============================================================

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUT = (
    ROOT
    / "MULTIMOTIF_MODULE29_GRAPHDIТ_PILOT_V1"
    / f"run_{STAMP}"
)

OUT.mkdir(parents=True, exist_ok=False)

MODEL_PATH = OUT / "GRAPHDIТ_PILOT.pt"

model.save_to_local(str(MODEL_PATH))

pd.DataFrame({
    "graph_index": selected_graphs,
    "target_index": selected_targets,
    "smiles": X_train,
}).to_csv(
    OUT / "PILOT_TRAINING_ROWS.csv",
    index=False
)

print("Pilot model saved:", MODEL_PATH)

# ============================================================
# 7. Conditional sampling feasibility
# ============================================================

records = []

for target_idx, motif in enumerate(motif_names):

    labels = np.repeat(
        np.eye(10, dtype=np.float32)[
            target_idx:target_idx + 1
        ],
        SAMPLES_PER_MOTIF,
        axis=0
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    generated = model.generate(
        labels=labels,
        batch_size=SAMPLES_PER_MOTIF
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    generated = list(generated)

    assert len(generated) == SAMPLES_PER_MOTIF, (
        "Generation returned a different number of "
        "outputs than requested. Inspect attempt accounting."
    )

    valid_count = 0

    for attempt, raw in enumerate(generated):

        mol = (
            Chem.MolFromSmiles(raw)
            if isinstance(raw, str) and raw.strip()
            else None
        )

        valid = mol is not None

        canonical = (
            Chem.MolToSmiles(mol)
            if valid else ""
        )

        valid_count += int(valid)

        records.append({
            "target_index": target_idx,
            "requested_motif": motif,
            "attempt": attempt,
            "raw_smiles": raw,
            "valid": valid,
            "canonical_smiles": canonical,
            "batch_wall_seconds": elapsed,
        })

    print(
        f"{motif:20s} | "
        f"valid={valid_count}/{SAMPLES_PER_MOTIF} | "
        f"seconds={elapsed:.3f}"
    )

# ============================================================
# 8. Feasibility report
# ============================================================

attempts = pd.DataFrame(records)

attempts.to_csv(
    OUT / "PILOT_GENERATED_ATTEMPTS.csv",
    index=False
)

summary = (
    attempts.groupby("requested_motif")
    .agg(
        attempts=("attempt", "size"),
        valid=("valid", "sum"),
        wall_seconds=("batch_wall_seconds", "first")
    )
    .reset_index()
)

summary["validity_pct"] = (
    100 * summary["valid"] / summary["attempts"]
)

report = {
    "status": "PILOT_ONLY",
    "package": "torch-molecule",
    "package_version": version("torch-molecule"),
    "torch_version": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "seed": SEED,
    "model_config": model_config,
    "parameter_count": parameter_count,
    "source_molecules": len(smiles),
    "training_split_molecules": len(train_ids),
    "pilot_training_rows": len(X_train),
    "pilot_distinct_training_graphs": len(set(X_train)),
    "training_seconds": training_seconds,
    "training_loss_history": loss_history,
    "generation_attempts": len(attempts),
    "validity_pct": float(100 * attempts["valid"].mean()),
    "per_motif": summary.to_dict(orient="records"),
    "publication_benchmark": False,
}

report_path = OUT / "GRAPHDIТ_PILOT_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 75)
print("GRAPH DiT FEASIBILITY COMPLETE")
print("=" * 75)

print(summary.to_string(index=False))
print("\nOverall validity:", report["validity_pct"])
print("Training seconds:", training_seconds)
print("Model parameters:", parameter_count)
print("Results saved:", OUT)

print(
    "\nThis is a software and computational feasibility test,"
    " not a scientific comparison against the CVAE."
)

from google.colab import files

files.download(str(report_path))
