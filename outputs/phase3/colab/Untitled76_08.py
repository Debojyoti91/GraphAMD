
# ================================================================
# MODULE 29B — FULL-DATA GRAPH DiT TRAINING
# External conditional molecular graph generation baseline
#
# Original training partition only
# All ten singleton structural requests
# No test-set access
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

from google.colab import drive

drive.mount("/content/drive")

from rdkit import Chem, RDLogger
from torch_molecule import GraphDITMolecularGenerator

RDLogger.DisableLog("rdApp.*")

# ================================================================
# 1. Configuration
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

assert ROOT.is_dir(), ROOT
assert torch.cuda.is_available(), "GPU runtime required."

DEVICE = "cuda"
SEED = 42

EPOCHS = 20
BATCH_SIZE = 64
HIDDEN_SIZE = 256
NUM_LAYERS = 4
NUM_HEADS = 8
DIFFUSION_STEPS = 100

DIAGNOSTIC_SAMPLES_PER_MOTIF = 100
GENERATION_BATCH_SIZE = 32

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Release previous pilot GPU allocations if present.

if "model" in globals():
    del model

gc.collect()
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUT = (
    ROOT
    / "MULTIMOTIF_MODULE29B_GRAPHDIT_FULL_DATA_V1"
    / f"run_{STAMP}"
)

OUT.mkdir(parents=True, exist_ok=False)

print("=" * 80)
print("MODULE 29B — FULL-DATA GRAPH DiT")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("torch-molecule:", version("torch-molecule"))
print("Output directory:", OUT)

assert version("torch-molecule") == "0.2.1"

# ================================================================
# 2. Import original frozen chemical predicates
# ================================================================

PACKAGE = ROOT / "MULTIMOTIF_GENERATOR_PACKAGE" / "src"

assert PACKAGE.is_dir(), PACKAGE

sys.path.insert(0, str(PACKAGE))

from multimotif_generator.preprocessing import (
    motif_labels_from_summary,
    motif_summary_from_mol,
)

print("\nOriginal chemical predicates imported.")

# ================================================================
# 3. Original source inventory and split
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

assert GRAPH_FILE.is_file(), GRAPH_FILE
assert SPLIT_FILE.is_file(), SPLIT_FILE

with np.load(GRAPH_FILE, allow_pickle=False) as data:

    smiles = data["graph_key_smiles"].astype(str)
    motif_matrix = data["motif_matrix"]
    motif_names = data["motif_names"].astype(str).tolist()

assert len(smiles) == 93814
assert motif_matrix.shape == (93814, 10)
assert len(set(smiles)) == 93814

split = pd.read_csv(SPLIT_FILE)

split_cols = [
    c for c in split.columns
    if c.lower() in {
        "split", "split_name",
        "assigned_split", "dataset_split"
    }
]

assert split_cols, list(split.columns)
assert "graph_index" in split.columns

split_col = split_cols[0]

split_labels = (
    split[split_col]
    .astype(str)
    .str.strip()
    .str.lower()
)

train_ids = np.sort(
    split.loc[
        split_labels.isin(["train", "training"]),
        "graph_index"
    ].unique().astype(np.int64)
)

val_ids = np.sort(
    split.loc[
        split_labels.isin(
            ["val", "validation", "valid"]
        ),
        "graph_index"
    ].unique().astype(np.int64)
)

test_ids = np.sort(
    split.loc[
        split_labels.eq("test"),
        "graph_index"
    ].unique().astype(np.int64)
)

assert len(train_ids) == 70364
assert len(val_ids) == 11724
assert len(test_ids) == 11726

assert len(np.intersect1d(train_ids, val_ids)) == 0
assert len(np.intersect1d(train_ids, test_ids)) == 0
assert len(np.intersect1d(val_ids, test_ids)) == 0

print("\nSource inventory:", len(smiles))
print("Training partition:", len(train_ids))
print("Validation partition:", len(val_ids))
print("Test partition:", len(test_ids))

print("Partition integrity: PASS")

# ================================================================
# 4. Reconstruct all original singleton training rows
# ================================================================

graph_blocks = []
target_blocks = []

print("\nOriginal singleton conditioning inventory:")

for target_idx, motif in enumerate(motif_names):

    eligible = train_ids[
        motif_matrix[train_ids, target_idx] == 1
    ]

    graph_blocks.append(eligible)

    target_blocks.append(
        np.full(
            len(eligible),
            target_idx,
            dtype=np.int64
        )
    )

    print(f"{motif:20s}: {len(eligible):7,d}")

training_graphs = np.concatenate(graph_blocks)
training_targets = np.concatenate(target_blocks)

assert len(training_graphs) == 106981
assert np.isin(training_graphs, train_ids).all()

rng = np.random.default_rng(SEED)

permutation = rng.permutation(len(training_graphs))

training_graphs = training_graphs[permutation]
training_targets = training_targets[permutation]

X_train = smiles[training_graphs].tolist()

Y_train = np.eye(
    10, dtype=np.float32
)[training_targets]

assert len(X_train) == 106981
assert Y_train.shape == (106981, 10)
assert np.all(Y_train.sum(axis=1) == 1)

print("\nTraining rows:", len(X_train))
print("Distinct training graphs:", len(set(X_train)))
print("Condition matrix:", Y_train.shape)

# Record the exact training inventory before fitting.

pd.DataFrame({
    "graph_index": training_graphs,
    "target_index": training_targets,
    "smiles": X_train
}).to_csv(
    OUT / "TRAINING_SINGLETON_ROWS.csv.gz",
    index=False,
    compression="gzip"
)

# ================================================================
# 5. Verify chemical predicate interface
# ================================================================

example_mol = Chem.MolFromSmiles(
    "c1ccncc1"
)

example_labels = motif_labels_from_summary(
    motif_summary_from_mol(example_mol)
)

assert isinstance(example_labels, dict), (
    "Unexpected motif predicate interface: "
    + str(type(example_labels))
)

assert all(
    name in example_labels
    for name in motif_names
), example_labels

assert bool(example_labels["pyridine"])

print("\nFrozen predicate preflight: PASS")
print("Pyridine check:", example_labels)

# ================================================================
# 6. Graph DiT configuration
# ================================================================

MODEL_CONFIG = {
    "num_layer": NUM_LAYERS,
    "hidden_size": HIDDEN_SIZE,
    "num_head": NUM_HEADS,
    "mlp_ratio": 4,
    "task_type": ["classification"] * 10,
    "drop_condition": 0.1,
    "timesteps": DIFFUSION_STEPS,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": 2e-4,
    "guide_scale": 2.0,
    "grad_clip_value": 1.0,
    "verbose": "progress_bar",
    "device": DEVICE,
}

config_record = {
    "module": "29B",
    "status": "TRAINING_CANDIDATE",
    "seed": SEED,
    "package": "torch-molecule",
    "package_version": version("torch-molecule"),
    "torch_version": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "training_rows": len(X_train),
    "training_graphs": len(set(X_train)),
    "source_graphs": len(smiles),
    "model_config": MODEL_CONFIG,
    "diagnostic_samples_per_motif":
        DIAGNOSTIC_SAMPLES_PER_MOTIF,
    "test_set_used_for_training": False,
    "publication_benchmark": False,
}

(OUT / "TRAINING_CONFIG.json").write_text(
    json.dumps(config_record, indent=2)
)

# Archive the installed implementation for provenance.

implementation_file = Path(
    inspect.getfile(GraphDITMolecularGenerator)
)

(OUT / "OFFICIAL_MODEL_IMPLEMENTATION.py").write_text(
    implementation_file.read_text()
)

model = GraphDITMolecularGenerator(
    **MODEL_CONFIG
)

print("\nGraph DiT configuration:")
print(json.dumps(MODEL_CONFIG, indent=2))

# ================================================================
# 7. Full-data training
# ================================================================

print("\n" + "=" * 80)
print("STARTING FULL-DATA TRAINING")
print("=" * 80)

torch.cuda.synchronize()

training_start = time.perf_counter()

model.fit(X_train, Y_train)

torch.cuda.synchronize()

training_seconds = (
    time.perf_counter() - training_start
)

loss_history = [
    float(x)
    for x in getattr(model, "fitting_loss", [])
]

assert len(loss_history) > 0
assert np.isfinite(loss_history).all()

parameter_count = sum(
    p.numel()
    for p in model.model.parameters()
)

peak_training_memory_gb = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

print("\nTraining completed.")
print("Training seconds:", training_seconds)
print("Parameter count:", parameter_count)
print("Peak allocated GPU GB:", peak_training_memory_gb)

print("\nTraining loss history:")

for epoch, loss in enumerate(
    loss_history, start=1
):
    print(f"Epoch {epoch:3d}: {loss:.8f}")

pd.DataFrame({
    "epoch": np.arange(
        1, len(loss_history) + 1
    ),
    "training_loss": loss_history
}).to_csv(
    OUT / "TRAINING_HISTORY.csv",
    index=False
)

# Save trained weights BEFORE diagnostic sampling.

MODEL_PATH = OUT / "GRAPHDIT_FULL_DATA.pt"

model.save_to_local(str(MODEL_PATH))

assert MODEL_PATH.is_file()

digest = hashlib.sha256()

with MODEL_PATH.open("rb") as f:
    for chunk in iter(
        lambda: f.read(1024 * 1024), b""
    ):
        digest.update(chunk)

model_sha256 = digest.hexdigest()

print("\nModel saved:", MODEL_PATH)
print("Model SHA-256:", model_sha256)

training_record = {
    **config_record,
    "status": "TRAINED",
    "training_seconds": training_seconds,
    "training_loss_history": loss_history,
    "parameter_count": parameter_count,
    "peak_training_memory_gb":
        peak_training_memory_gb,
    "model_sha256": model_sha256,
}

(OUT / "TRAINING_REPORT.json").write_text(
    json.dumps(training_record, indent=2)
)

# ================================================================
# 8. Diagnostic generation
# ================================================================

# Do not reject or replace invalid outputs.
# All requested attempts remain in the denominator.

print("\n" + "=" * 80)
print("CONDITIONAL GENERATION DIAGNOSTICS")
print("=" * 80)

source_set = set(smiles.tolist())

records = []

model.model.eval()

torch.manual_seed(20261209)
torch.cuda.manual_seed_all(20261209)
np.random.seed(20261209)

for target_idx, motif in enumerate(motif_names):

    labels = np.repeat(
        np.eye(10, dtype=np.float32)[
            target_idx:target_idx + 1
        ],
        DIAGNOSTIC_SAMPLES_PER_MOTIF,
        axis=0
    )

    torch.cuda.synchronize()

    t0 = time.perf_counter()

    generated = list(
        model.generate(
            labels=labels,
            batch_size=GENERATION_BATCH_SIZE
        )
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0

    assert len(generated) == (
        DIAGNOSTIC_SAMPLES_PER_MOTIF
    ), (
        "Unexpected generation count: "
        f"{len(generated)}"
    )

    target_records = []

    for attempt, raw in enumerate(generated):

        mol = None

        if isinstance(raw, str) and raw.strip():
            try:
                mol = Chem.MolFromSmiles(raw)
            except Exception:
                mol = None

        valid = mol is not None

        canonical = ""
        hit = False

        all_labels = {
            name: False for name in motif_names
        }

        if valid:

            canonical = Chem.MolToSmiles(
                mol,
                canonical=True
            )

            result = motif_labels_from_summary(
                motif_summary_from_mol(mol)
            )

            all_labels = {
                name: bool(result.get(name, False))
                for name in motif_names
            }

            hit = all_labels[motif]

        # This is a preliminary canonical-string
        # novelty check, NOT yet the fully certified
        # original source-relative screening pipeline.

        preliminary_source_disjoint = bool(
            valid
            and canonical not in source_set
        )

        row = {
            "target_index": target_idx,
            "requested_motif": motif,
            "attempt": attempt,
            "raw_smiles": raw,
            "canonical_smiles": canonical,
            "valid": valid,
            "requested_motif_hit": hit,
            "preliminary_source_disjoint":
                preliminary_source_disjoint,
            "generation_wall_seconds": elapsed,
        }

        for name in motif_names:
            row[f"predicate_{name}"] = (
                all_labels[name]
            )

        target_records.append(row)

    records.extend(target_records)

    current = pd.DataFrame(target_records)

    n_valid = int(current["valid"].sum())

    n_hit = int(
        current["requested_motif_hit"].sum()
    )

    distinct_valid = current.loc[
        current["valid"],
        "canonical_smiles"
    ].nunique()

    print(
        f"{motif:20s} | "
        f"valid={n_valid:3d}/"
        f"{DIAGNOSTIC_SAMPLES_PER_MOTIF} | "
        f"hit={n_hit:3d} | "
        f"unique={distinct_valid:3d} | "
        f"seconds={elapsed:.3f}"
    )

    # Save completed targets immediately to Drive.

    pd.DataFrame(records).to_csv(
        OUT / "DIAGNOSTIC_ATTEMPTS_PARTIAL.csv.gz",
        index=False,
        compression="gzip"
    )

# ================================================================
# 9. Diagnostic chemical accounting
# ================================================================

attempts = pd.DataFrame(records)

assert len(attempts) == (
    10 * DIAGNOSTIC_SAMPLES_PER_MOTIF
)

summaries = []

for motif in motif_names:

    group = attempts[
        attempts["requested_motif"] == motif
    ]

    valid_rows = group[group["valid"]]

    matched_rows = group[
        group["requested_motif_hit"]
    ]

    preliminary_novel_matched = matched_rows[
        matched_rows["preliminary_source_disjoint"]
    ]

    summaries.append({
        "requested_motif": motif,
        "attempts": len(group),
        "validity_pct":
            100 * group["valid"].mean(),
        "motif_hit_pct":
            100 * group["requested_motif_hit"].mean(),
        "distinct_valid":
            valid_rows["canonical_smiles"].nunique(),
        "distinct_motif_matched":
            matched_rows["canonical_smiles"].nunique(),
        "preliminary_source_disjoint_motif_matched":
            preliminary_novel_matched[
                "canonical_smiles"
            ].nunique(),
        "generation_wall_seconds":
            float(
                group["generation_wall_seconds"].iloc[0]
            ),
    })

summary = pd.DataFrame(summaries)

# Cross-predicate compliance matrix.
#
# H = requested-predicate hit rate
# R = uniform random-request reference
#
# This measures preliminary conditional selectivity,
# rather than validity alone.

compliance_matrix = np.zeros(
    (10, 10),
    dtype=np.float64
)

for i, requested in enumerate(motif_names):

    group = attempts[
        attempts["requested_motif"] == requested
    ]

    for j, evaluated in enumerate(motif_names):

        compliance_matrix[i, j] = (
            group[f"predicate_{evaluated}"].mean()
        )

H = float(np.trace(compliance_matrix) / 10)
R = float(compliance_matrix.mean())

conditional_gain_pp = 100 * (H - R)

pd.DataFrame(
    100 * compliance_matrix,
    index=motif_names,
    columns=motif_names
).to_csv(
    OUT / "DIAGNOSTIC_CROSS_MOTIF_MATRIX.csv"
)

# ================================================================
# 10. Final diagnostic report
# ================================================================

overall_validity = float(
    100 * attempts["valid"].mean()
)

overall_motif_compliance = float(
    100 * attempts["requested_motif_hit"].mean()
)

report = {
    **training_record,
    "status": "DIAGNOSTIC_COMPLETE",
    "diagnostic_attempts": len(attempts),
    "overall_validity_pct": overall_validity,
    "overall_motif_compliance_pct":
        overall_motif_compliance,
    "random_request_reference_pct": 100 * R,
    "conditional_gain_pp": conditional_gain_pp,
    "total_generation_wall_seconds":
        float(
            summary["generation_wall_seconds"].sum()
        ),
    "per_motif": summary.to_dict(
        orient="records"
    ),
    "qualification_screen_certified": False,
    "publication_benchmark": False,
}

attempts.to_csv(
    OUT / "DIAGNOSTIC_ATTEMPTS.csv.gz",
    index=False,
    compression="gzip"
)

summary.to_csv(
    OUT / "DIAGNOSTIC_SUMMARY.csv",
    index=False
)

REPORT_PATH = OUT / "MODULE29B_REPORT.json"

REPORT_PATH.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 80)
print("MODULE 29B COMPLETE")
print("=" * 80)

print(summary.to_string(index=False))

print("\nOverall molecular validity:",
      overall_validity)

print("Overall requested motif compliance:",
      overall_motif_compliance)

print("Random-request reference:", 100 * R)

print("Conditional gain (pp):",
      conditional_gain_pp)

print("Training seconds:", training_seconds)

print("Peak GPU memory (GB):",
      peak_training_memory_gb)

print("Parameter count:", parameter_count)

print("\nSaved model:", MODEL_PATH)
print("Saved report:", REPORT_PATH)

print(
    "\nThis is a full-data training candidate "
    "and diagnostic evaluation, not yet "
    "the frozen 50,000-attempt benchmark."
)

from google.colab import files

files.download(str(REPORT_PATH))
