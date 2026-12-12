
# ============================================================
# MODULE 29D — GRAPH DiT TIMESTEP CONSISTENCY AUDIT
#
# Investigate training/inference timestep discrepancy
# Frozen Module 29B weights
# No retraining | No rejection sampling | No test data
# ============================================================

import sys
import inspect
import json
import time
import random
import hashlib

from pathlib import Path
from datetime import datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rdkit import Chem, RDLogger
from torch_molecule import GraphDITMolecularGenerator

RDLogger.DisableLog("rdApp.*")

# ============================================================
# 1. Configuration
# ============================================================

from google.colab import drive

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

TRAINED_DIR = (
    ROOT
    / "MULTIMOTIF_MODULE29B_GRAPHDIT_FULL_DATA_V1"
    / "run_20261209_053021"
)

CHECKPOINT = TRAINED_DIR / "GRAPHDIT_FULL_DATA.pt"

EXPECTED_SHA256 = (
    "4ae06ccffdbe8500eaa7ac8efa08013e564043b60d3d96156976aa61f25e27bb"
)

assert ROOT.is_dir()
assert CHECKPOINT.is_file()
assert torch.cuda.is_available()
assert version("torch-molecule") == "0.2.1"

DEVICE = "cuda"
SEED = 20261211
N_PER_MOTIF = 100
GUIDANCE = 2.0
GENERATION_BATCH = 50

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

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUT = (
    ROOT
    / "MULTIMOTIF_MODULE29D_GRAPHDIT_TIMESTEP_AUDIT_V1"
    / f"run_{STAMP}"
)

OUT.mkdir(parents=True, exist_ok=False)

print("=" * 80)
print("MODULE 29D — GRAPH DiT TIMESTEP AUDIT")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("Package:", version("torch-molecule"))
print("Output:", OUT)

# ============================================================
# 2. Verify and reload archived model
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


assert sha256_file(CHECKPOINT) == EXPECTED_SHA256

print("\nOriginal checkpoint SHA-256: PASS")

if "model" not in globals():

    model = GraphDITMolecularGenerator(
        device=DEVICE
    )

    model.load_from_local(
        str(CHECKPOINT)
    )

assert model.is_fitted_
assert model.timesteps == 100
assert model.hidden_size == 256
assert model.num_layer == 4

parameter_count = sum(
    p.numel()
    for p in model.model.parameters()
)

assert parameter_count == 5466691

model.model.eval()

print("Model parameters:", parameter_count)
print("Diffusion steps:", model.timesteps)

# ============================================================
# 3. Inspect actual installed source code
# ============================================================

training_source = inspect.getsource(
    model.apply_noise
)

sampling_source = inspect.getsource(
    model.sample_p_zs_given_zt
)

network_source = inspect.getsource(
    type(model.model).forward
)

loss_source = inspect.getsource(
    type(model.model).compute_loss
)

source_record = (
    "TRAINING NOISE IMPLEMENTATION\n"
    + training_source
    + "\n\nSAMPLING IMPLEMENTATION\n"
    + sampling_source
    + "\n\nNETWORK FORWARD\n"
    + network_source
    + "\n\nTRAINING LOSS IMPLEMENTATION\n"
    + loss_source
)

(OUT / "INSTALLED_SOURCE_AUDIT.txt").write_text(
    source_record
)

print("\n" + "=" * 80)
print("ACTUAL INSTALLED TRAINING IMPLEMENTATION")
print("=" * 80)

print(training_source)

print("\nSAMPLING TIMESTEP ASSIGNMENTS:")

for line in sampling_source.splitlines():

    if (
        '"t"' in line
        or "'t'" in line
        or "self.model(" in line
    ):
        print(line)

print("\nNETWORK FORWARD IMPLEMENTATION:")

print(network_source)

# ============================================================
# 4. Load frozen chemical predicates
# ============================================================

PACKAGE = ROOT / "MULTIMOTIF_GENERATOR_PACKAGE" / "src"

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

# ============================================================
# 5. Measure actual training timestep values
# ============================================================

def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_all(SEED)

training_rows = pd.read_csv(
    TRAINED_DIR / "TRAINING_SINGLETON_ROWS.csv.gz",
    nrows=128,
)

assert len(training_rows) == 128

training_smiles = (
    training_rows["smiles"].astype(str).tolist()
)

training_labels = np.eye(
    10, dtype=np.float32
)[training_rows["target_index"].to_numpy()]

official_module = inspect.getmodule(
    type(model)
)

official_DataLoader = official_module.DataLoader
official_to_dense = official_module.to_dense

graph_data = model._convert_to_pytorch_data(
    training_smiles,
    training_labels,
)

loader = official_DataLoader(
    graph_data,
    batch_size=64,
    shuffle=False,
    num_workers=0,
)

training_timesteps = []

with torch.inference_mode():

    for batch in loader:

        batch = batch.to(model.device)

        active_index = (
            model.dataset_info["active_index"]
        )

        node_onehot = F.one_hot(
            batch.x,
            num_classes=118,
        ).float()[:, active_index]

        edge_onehot = F.one_hot(
            batch.edge_attr,
            num_classes=5,
        ).float()

        dense, node_mask = official_to_dense(
            node_onehot,
            batch.edge_index,
            edge_onehot,
            batch.batch,
            model.max_node,
        )

        dense = dense.mask(node_mask)

        # Observe several noise realizations.

        for _ in range(10):

            noisy = model.apply_noise(
                dense.X,
                dense.E,
                batch.y,
                node_mask,
            )

            t = (
                noisy["t"]
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
            )

            training_timesteps.extend(
                t.tolist()
            )

train_t = np.asarray(
    training_timesteps,
    dtype=float,
)

assert len(train_t) > 0
assert np.isfinite(train_t).all()

print("\n" + "=" * 80)
print("OBSERVED TRAINING TIMESTEPS")
print("=" * 80)

print("Observed timestep count:", len(train_t))
print("Minimum:", train_t.min())
print("Maximum:", train_t.max())
print("Mean:", train_t.mean())

# ============================================================
# 6. Observe actual sampling network input
# ============================================================

observed_sampling_t = []


def observe_timestep(module, args):

    noisy = args[0]

    assert isinstance(noisy, dict)
    assert "t" in noisy

    t = noisy["t"].detach()

    observed_sampling_t.append({
        "min": float(t.min().cpu()),
        "max": float(t.max().cpu()),
    })

    # Returning None leaves network input unchanged.

    return None


original_guidance = model.guide_scale

model.guide_scale = GUIDANCE

hook = model.model.register_forward_pre_hook(
    observe_timestep
)

try:

    seed_all(SEED)

    preflight_labels = np.repeat(
        np.eye(10, dtype=np.float32)[0:1],
        8,
        axis=0,
    )

    _ = model.generate(
        labels=preflight_labels
    )

finally:

    hook.remove()

assert observed_sampling_t

sampling_t_min = min(
    r["min"]
    for r in observed_sampling_t
)

sampling_t_max = max(
    r["max"]
    for r in observed_sampling_t
)

print("\n" + "=" * 80)
print("OBSERVED SAMPLING NETWORK TIMESTEPS")
print("=" * 80)

print("Network evaluations:", len(observed_sampling_t))
print("Minimum:", sampling_t_min)
print("Maximum:", sampling_t_max)

# Confirm the suspected mismatch before modifying
# anything in the forward-pass experiment.

mismatch_confirmed = bool(
    train_t.max() > 2.0
    and sampling_t_max <= 1.00001
    and train_t.max() <= model.timesteps + 1e-4
)

audit = {
    "training_t_min": float(train_t.min()),
    "training_t_max": float(train_t.max()),
    "training_t_mean": float(train_t.mean()),
    "sampling_t_min": sampling_t_min,
    "sampling_t_max": sampling_t_max,
    "mismatch_confirmed": mismatch_confirmed,
    "checkpoint_sha256": EXPECTED_SHA256,
}

(OUT / "TIMESTEP_PREFLIGHT.json").write_text(
    json.dumps(audit, indent=2)
)

print("\nTimestep mismatch confirmed:", mismatch_confirmed)

if not mismatch_confirmed:

    model.guide_scale = original_guidance

    raise RuntimeError(
        "The suspected training/sampling timestep "
        "mismatch was not confirmed. No corrected "
        "sampling experiment will be performed."
    )

# ============================================================
# 7. Define isolated timestep correction
# ============================================================

corrected_t_trace = []


def consistent_timestep_hook(module, args):

    noisy = args[0]

    assert isinstance(noisy, dict)
    assert "t" in noisy

    # Copy only the network input dictionary.
    # Do not modify the diffusion transition schedule.

    corrected = dict(noisy)

    t_original = noisy["t"]

    corrected["t"] = (
        t_original * model.timesteps
    )

    # Record occasional values without introducing
    # a synchronization at every denoising step.

    if len(corrected_t_trace) < 10:

        corrected_t_trace.append({
            "original_min": float(
                t_original.min().detach().cpu()
            ),
            "original_max": float(
                t_original.max().detach().cpu()
            ),
            "corrected_min": float(
                corrected["t"].min().detach().cpu()
            ),
            "corrected_max": float(
                corrected["t"].max().detach().cpu()
            ),
        })

    return (
        corrected,
        *args[1:],
    )


# ============================================================
# 8. Matched graph-size requests
# ============================================================

node_counts = {}

for i, motif in enumerate(MOTIFS):

    seed_all(SEED + i)

    counts = (
        model.dataset_info["num_nodes_dist"]
        .sample_n(N_PER_MOTIF, model.device)
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(np.int64)
    )

    assert len(counts) == N_PER_MOTIF
    assert counts.min() > 0
    assert counts.max() <= model.max_node

    node_counts[motif] = counts

# ============================================================
# 9. Frozen-weight matched sampling comparison
# ============================================================

ARMS = [
    "original_package",
    "timestep_consistent",
]

records = []

for arm in ARMS:

    print("\n" + "=" * 80)
    print("SAMPLING ARM:", arm)
    print("=" * 80)

    correction_hook = None

    if arm == "timestep_consistent":

        correction_hook = (
            model.model.register_forward_pre_hook(
                consistent_timestep_hook
            )
        )

    try:

        for target_idx, motif in enumerate(MOTIFS):

            rows = []
            target_start = time.perf_counter()

            for start in range(
                0,
                N_PER_MOTIF,
                GENERATION_BATCH,
            ):

                end = min(
                    start + GENERATION_BATCH,
                    N_PER_MOTIF,
                )

                batch_n = end - start

                # Exactly the same seed and graph sizes
                # for the original and corrected arms.

                seed_all(
                    SEED
                    + 1000
                    + target_idx * 100
                    + start
                )

                labels = np.repeat(
                    np.eye(10, dtype=np.float32)[
                        target_idx:target_idx+1
                    ],
                    batch_n,
                    axis=0,
                )

                counts = node_counts[motif][start:end]

                generated = list(
                    model.generate(
                        labels=labels,
                        num_nodes=counts,
                    )
                )

                assert len(generated) == batch_n

                for j, raw in enumerate(generated):

                    nonempty = bool(
                        isinstance(raw, str)
                        and raw.strip()
                    )

                    mol = None

                    if nonempty:

                        try:
                            mol = Chem.MolFromSmiles(raw)
                        except Exception:
                            mol = None

                    valid = bool(
                        mol is not None
                        and mol.GetNumAtoms() > 0
                    )

                    connected = False
                    canonical = ""

                    predicate_flags = {
                        name: False
                        for name in MOTIFS
                    }

                    if valid:

                        canonical = Chem.MolToSmiles(
                            mol,
                            canonical=True,
                        )

                        connected = (
                            len(Chem.GetMolFrags(mol)) == 1
                        )

                        evaluated = (
                            motif_labels_from_summary(
                                motif_summary_from_mol(mol)
                            )
                        )

                        predicate_flags = {
                            name: bool(
                                evaluated.get(name, False)
                            )
                            for name in MOTIFS
                        }

                    hit = predicate_flags[motif]

                    row = {
                        "arm": arm,
                        "requested_motif": motif,
                        "attempt": start + j,
                        "requested_nodes": int(counts[j]),
                        "raw_smiles": (
                            raw if nonempty else ""
                        ),
                        "raw_output_type":
                            type(raw).__name__,
                        "nonempty": nonempty,
                        "valid": valid,
                        "connected": connected,
                        "canonical_smiles": canonical,
                        "motif_hit": hit,
                    }

                    for name in MOTIFS:

                        row[f"predicate_{name}"] = (
                            predicate_flags[name]
                        )

                    rows.append(row)

            torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - target_start
            )

            for row in rows:

                row["target_wall_seconds"] = elapsed

            records.extend(rows)

            df = pd.DataFrame(rows)

            print(
                f"{motif:20s} | "
                f"valid={df.valid.sum():3d}/"
                f"{N_PER_MOTIF} | "
                f"connected={df.connected.sum():3d} | "
                f"hit={df.motif_hit.sum():3d} | "
                f"nonempty={df.nonempty.sum():3d} | "
                f"seconds={elapsed:.3f}",
                flush=True,
            )

            pd.DataFrame(records).to_csv(
                OUT / "ATTEMPTS_PARTIAL.csv.gz",
                index=False,
                compression="gzip",
            )

    finally:

        if correction_hook is not None:

            correction_hook.remove()

        model.guide_scale = original_guidance

    # Restore planned guidance for next arm.

    model.guide_scale = GUIDANCE

model.guide_scale = original_guidance

# ============================================================
# 10. Scientific summary
# ============================================================

attempts = pd.DataFrame(records)

assert len(attempts) == 2000

summaries = []
per_motif = []

for arm in ARMS:

    sub = attempts[
        attempts["arm"] == arm
    ]

    aromatic_sub = sub[
        sub["requested_motif"] != "n_rich"
    ]

    matrix = np.zeros((10, 10))

    distinct_valid_total = 0
    distinct_matched_total = 0

    for i, motif in enumerate(MOTIFS):

        group = sub[
            sub["requested_motif"] == motif
        ]

        good = group[group["valid"]]

        matched = group[group["motif_hit"]]

        distinct_valid = int(
            good["canonical_smiles"].nunique()
        )

        distinct_matched = int(
            matched["canonical_smiles"].nunique()
        )

        distinct_valid_total += distinct_valid
        distinct_matched_total += distinct_matched

        per_motif.append({
            "arm": arm,
            "requested_motif": motif,
            "attempts": len(group),
            "validity_pct":
                float(100 * group.valid.mean()),
            "connected_pct":
                float(100 * group.connected.mean()),
            "motif_compliance_pct":
                float(100 * group.motif_hit.mean()),
            "distinct_valid": distinct_valid,
            "distinct_motif_matched":
                distinct_matched,
        })

        for j, predicate in enumerate(MOTIFS):

            matrix[i, j] = group[
                f"predicate_{predicate}"
            ].mean()

    H = float(np.trace(matrix) / 10)
    R = float(matrix.mean())

    summaries.append({
        "arm": arm,
        "attempts": len(sub),
        "none_output_pct": float(
            100 * (
                sub.raw_output_type == "NoneType"
            ).mean()
        ),
        "nonempty_pct":
            float(100 * sub.nonempty.mean()),
        "validity_pct":
            float(100 * sub.valid.mean()),
        "connected_valid_pct":
            float(100 * sub.connected.mean()),
        "motif_compliance_pct":
            float(100 * sub.motif_hit.mean()),
        "aromatic_N_request_compliance_pct":
            float(
                100 * aromatic_sub.motif_hit.mean()
            ),
        "random_request_reference_pct": 100 * R,
        "conditional_gain_pp": 100 * (H - R),
        "within_request_distinct_valid":
            distinct_valid_total,
        "within_request_distinct_motif_matched":
            distinct_matched_total,
    })

    pd.DataFrame(
        matrix * 100,
        index=MOTIFS,
        columns=MOTIFS,
    ).to_csv(
        OUT / f"CROSS_MOTIF_{arm}.csv"
    )

summary = pd.DataFrame(summaries)
per_motif = pd.DataFrame(per_motif)

print("\n" + "=" * 80)
print("FINAL TIMESTEP CONSISTENCY COMPARISON")
print("=" * 80)

print(summary.to_string(index=False))

print("\nPER-MOTIF RESULTS")

print(per_motif.to_string(index=False))

# ============================================================
# 11. Paired differences
# ============================================================

original = attempts[
    attempts.arm == "original_package"
]

corrected = attempts[
    attempts.arm == "timestep_consistent"
]

paired = original.merge(
    corrected,
    on=["requested_motif", "attempt"],
    suffixes=("_original", "_corrected"),
    validate="one_to_one",
)

assert len(paired) == 1000

assert (
    paired.requested_nodes_original
    == paired.requested_nodes_corrected
).all()

paired_outcomes = {}

for metric in ["valid", "connected", "motif_hit"]:

    a = paired[
        f"{metric}_original"
    ].astype(bool)

    b = paired[
        f"{metric}_corrected"
    ].astype(bool)

    paired_outcomes[metric] = {
        "both_successful": int((a & b).sum()),
        "original_only": int((a & ~b).sum()),
        "corrected_only": int((~a & b).sum()),
        "both_failed": int((~a & ~b).sum()),
        "corrected_minus_original_pp": float(
            100 * (b.mean() - a.mean())
        ),
    }

print("\nPAIRED DIFFERENCES")

print(json.dumps(
    paired_outcomes,
    indent=2
))

# ============================================================
# 12. Verify checkpoint remains unchanged
# ============================================================

assert sha256_file(CHECKPOINT) == EXPECTED_SHA256

# ============================================================
# 13. Save results
# ============================================================

attempts.to_csv(
    OUT / "ALL_ATTEMPTS.csv.gz",
    index=False,
    compression="gzip",
)

summary.to_csv(
    OUT / "TIMESTEP_COMPARISON.csv",
    index=False,
)

per_motif.to_csv(
    OUT / "PER_MOTIF_COMPARISON.csv",
    index=False,
)

paired.to_csv(
    OUT / "PAIRED_ATTEMPTS.csv.gz",
    index=False,
    compression="gzip",
)

report = {
    "module": "29D",
    "status": "TIMESTEP_DIAGNOSTIC_COMPLETE",
    "package_version": version("torch-molecule"),
    "checkpoint_sha256": EXPECTED_SHA256,
    "parameter_count": parameter_count,
    "diffusion_steps": model.timesteps,
    "guidance_scale": GUIDANCE,
    "seed": SEED,
    "attempts_per_arm": 1000,
    "timestep_preflight": audit,
    "corrected_timestep_trace":
        corrected_t_trace,
    "summary": summary.to_dict(
        orient="records"
    ),
    "per_motif": per_motif.to_dict(
        orient="records"
    ),
    "paired_outcomes": paired_outcomes,
    "correction_scope":
        "Network timestep input only",
    "diffusion_schedule_modified": False,
    "model_retrained": False,
    "checkpoint_file_modified": False,
    "original_package_modified": False,
    "publication_benchmark": False,
}

REPORT = OUT / "MODULE29D_REPORT.json"

REPORT.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 80)
print("MODULE 29D COMPLETE")
print("=" * 80)

print("Report:", REPORT)
print("Checkpoint SHA-256 unchanged: PASS")
print("Temporary inference hooks removed.")
print("Original package files unchanged.")
print("No retraining performed.")
print("Original guidance restored:", model.guide_scale)

from google.colab import files

files.download(str(REPORT))
