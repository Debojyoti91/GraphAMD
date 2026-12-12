
# ================================================================
# MODULE 29C — GRAPH DiT SAMPLING SENSITIVITY
# Frozen Module 29B model
# No retraining | No test-set access | No rejection sampling
# ================================================================

import json
import time
import random
import inspect
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

assert ROOT.is_dir()
assert torch.cuda.is_available()

# ------------------------------------------------
# 1. Verify the trained Module 29B model
# ------------------------------------------------

assert "model" in globals(), (
    "The trained Module 29B model is not in memory. "
    "Do not rerun training; reload the saved model."
)

assert model.is_fitted_

assert model.hidden_size == 256
assert model.num_layer == 4
assert model.timesteps == 100
assert len(model.task_type) == 10

n_params = sum(
    p.numel() for p in model.model.parameters()
)

assert n_params == 5466691

print("=" * 80)
print("MODULE 29C — FROZEN SAMPLING DIAGNOSTIC")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("Model parameters:", n_params)
print("Diffusion steps:", model.timesteps)
print("Maximum graph nodes:", model.max_node)
print("Generation signature:", inspect.signature(model.generate))

# ------------------------------------------------
# 2. Original chemical predicates
# ------------------------------------------------

import sys

PACKAGE = ROOT / "MULTIMOTIF_GENERATOR_PACKAGE" / "src"

sys.path.insert(0, str(PACKAGE))

from multimotif_generator.preprocessing import (
    motif_labels_from_summary,
    motif_summary_from_mol,
)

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

test_labels = motif_labels_from_summary(
    motif_summary_from_mol(
        Chem.MolFromSmiles("c1ccncc1")
    )
)

assert test_labels["pyridine"]

# ------------------------------------------------
# 3. Diagnostic configuration
# ------------------------------------------------

GUIDANCE_SCALES = [0.0, 1.0, 2.0, 3.0]

N_PER_MOTIF = 50

SEED = 20261210

original_guidance = model.guide_scale

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUT = (
    ROOT
    / "MULTIMOTIF_MODULE29C_GRAPHDIT_SAMPLING_V1"
    / f"run_{STAMP}"
)

OUT.mkdir(parents=True, exist_ok=False)

print("Output directory:", OUT)

print("Guidance scales:", GUIDANCE_SCALES)

print(
    "Total planned attempts:",
    len(GUIDANCE_SCALES)
    * len(MOTIFS)
    * N_PER_MOTIF
)

def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Generate common graph-size requests for each motif,
# reused across all guidance configurations.

node_counts = {}

for idx, motif in enumerate(MOTIFS):

    seed_all(SEED + idx)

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

# ------------------------------------------------
# 4. Matched sampling diagnostics
# ------------------------------------------------

records = []

model.model.eval()

try:

    for scale in GUIDANCE_SCALES:

        model.guide_scale = scale

        print("\n" + "=" * 80)
        print(f"GUIDANCE SCALE = {scale}")
        print("=" * 80)

        for idx, motif in enumerate(MOTIFS):

            # Common random initialization across
            # guidance configurations.

            seed_all(SEED + 1000 + idx)

            labels = np.repeat(
                np.eye(10, dtype=np.float32)[
                    idx:idx+1
                ],
                N_PER_MOTIF,
                axis=0,
            )

            counts = node_counts[motif]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            generated = list(
                model.generate(
                    labels=labels,
                    num_nodes=counts,
                )
            )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - t0

            assert len(generated) == N_PER_MOTIF, (
                "Generation attempt count mismatch."
            )

            group = []

            for j, raw in enumerate(generated):

                mol = None

                raw_type = type(raw).__name__

                nonempty = (
                    isinstance(raw, str)
                    and bool(raw.strip())
                )

                if nonempty:

                    try:
                        mol = Chem.MolFromSmiles(raw)
                    except Exception:
                        mol = None

                valid = (
                    mol is not None
                    and mol.GetNumAtoms() > 0
                )

                canonical = ""
                hit = False
                connected = False
                actual_atoms = 0

                labels_found = {
                    name: False
                    for name in MOTIFS
                }

                if valid:

                    canonical = Chem.MolToSmiles(
                        mol, canonical=True
                    )

                    actual_atoms = mol.GetNumAtoms()

                    connected = (
                        len(Chem.GetMolFrags(mol)) == 1
                    )

                    evaluated = motif_labels_from_summary(
                        motif_summary_from_mol(mol)
                    )

                    labels_found = {
                        name: bool(
                            evaluated.get(name, False)
                        )
                        for name in MOTIFS
                    }

                    hit = labels_found[motif]

                row = {
                    "guide_scale": scale,
                    "requested_motif": motif,
                    "attempt": j,
                    "requested_nodes": int(counts[j]),
                    "returned_atoms": actual_atoms,
                    "raw_output_type": raw_type,
                    "raw_output": str(raw),
                    "nonempty_smiles": nonempty,
                    "canonical_smiles": canonical,
                    "valid": valid,
                    "connected": connected,
                    "motif_hit": hit,
                    "wall_seconds": elapsed,
                }

                for name in MOTIFS:

                    row[f"predicate_{name}"] = (
                        labels_found[name]
                    )

                group.append(row)

            records.extend(group)

            df = pd.DataFrame(group)

            print(
                f"{motif:20s} | "
                f"valid={df.valid.sum():2d}/"
                f"{N_PER_MOTIF} | "
                f"hit={df.motif_hit.sum():2d} | "
                f"nonempty={df.nonempty_smiles.sum():2d} | "
                f"seconds={elapsed:.3f}",
                flush=True,
            )

            pd.DataFrame(records).to_csv(
                OUT / "ATTEMPTS_PARTIAL.csv.gz",
                index=False,
                compression="gzip",
            )

finally:

    # Restore original sampling configuration.
    model.guide_scale = original_guidance

# ------------------------------------------------
# 5. Summarize each guidance configuration
# ------------------------------------------------

attempts = pd.DataFrame(records)

expected = (
    len(GUIDANCE_SCALES)
    * len(MOTIFS)
    * N_PER_MOTIF
)

assert len(attempts) == expected

summaries = []
per_motif = []

for scale in GUIDANCE_SCALES:

    sub = attempts[
        attempts["guide_scale"] == scale
    ]

    aromatic_requests = sub[
        sub["requested_motif"] != "n_rich"
    ]

    matrix = np.zeros((10, 10))

    total_unique = 0
    total_time = 0.0

    for i, motif in enumerate(MOTIFS):

        group = sub[
            sub["requested_motif"] == motif
        ]

        valid = group[group["valid"]]

        matched = group[group["motif_hit"]]

        unique_valid = (
            valid["canonical_smiles"].nunique()
        )

        unique_matched = (
            matched["canonical_smiles"].nunique()
        )

        total_unique += unique_valid

        total_time += float(
            group["wall_seconds"].iloc[0]
        )

        per_motif.append({
            "guide_scale": scale,
            "requested_motif": motif,
            "attempts": len(group),
            "validity_pct":
                float(100 * group.valid.mean()),
            "motif_hit_pct":
                float(100 * group.motif_hit.mean()),
            "distinct_valid": int(unique_valid),
            "distinct_matched": int(unique_matched),
        })

        for j, evaluated in enumerate(MOTIFS):

            matrix[i, j] = group[
                f"predicate_{evaluated}"
            ].mean()

    H = float(np.trace(matrix) / 10)
    R = float(matrix.mean())

    summaries.append({
        "guide_scale": scale,
        "attempts": len(sub),
        "nonempty_smiles_pct":
            float(100 * sub.nonempty_smiles.mean()),
        "validity_pct":
            float(100 * sub.valid.mean()),
        "connected_valid_pct":
            float(100 * sub.connected.mean()),
        "motif_compliance_pct":
            float(100 * sub.motif_hit.mean()),
        "aromatic_N_request_compliance_pct":
            float(
                100 * aromatic_requests.motif_hit.mean()
            ),
        "random_request_reference_pct": 100 * R,
        "conditional_gain_pp": 100 * (H - R),
        "within_request_distinct_valid": total_unique,
        "generation_seconds": total_time,
    })

    pd.DataFrame(
        matrix * 100,
        index=MOTIFS,
        columns=MOTIFS,
    ).to_csv(
        OUT / f"CROSS_MOTIF_SCALE_{scale}.csv"
    )

summary = pd.DataFrame(summaries)
per_motif = pd.DataFrame(per_motif)

print("\n" + "=" * 80)
print("FINAL GUIDANCE COMPARISON")
print("=" * 80)

print(summary.to_string(index=False))

print("\nPER-MOTIF COMPARISON")

print(per_motif.to_string(index=False))

print("\nRAW OUTPUT TYPE DISTRIBUTION")

print(
    attempts.groupby(
        ["guide_scale", "raw_output_type"]
    ).size().to_string()
)

# ------------------------------------------------
# 6. Save final results
# ------------------------------------------------

attempts.to_csv(
    OUT / "ALL_ATTEMPTS.csv.gz",
    index=False,
    compression="gzip",
)

summary.to_csv(
    OUT / "GUIDANCE_SUMMARY.csv",
    index=False,
)

per_motif.to_csv(
    OUT / "PER_MOTIF_SUMMARY.csv",
    index=False,
)

report = {
    "module": "29C",
    "status": "SAMPLING_DIAGNOSTIC_COMPLETE",
    "model_parameters": n_params,
    "diffusion_steps": model.timesteps,
    "guidance_scales": GUIDANCE_SCALES,
    "attempts_per_motif_per_scale": N_PER_MOTIF,
    "total_attempts": len(attempts),
    "seed": SEED,
    "common_graph_size_requests": True,
    "training_performed": False,
    "rejection_sampling": False,
    "publication_benchmark": False,
    "summary": summary.to_dict(orient="records"),
    "per_motif": per_motif.to_dict(orient="records"),
}

REPORT = OUT / "MODULE29C_REPORT.json"

REPORT.write_text(
    json.dumps(report, indent=2)
)

print("\nSaved report:", REPORT)
print("Original trained weights unchanged.")
print("Original guidance scale restored:", model.guide_scale)
print("No training performed.")

from google.colab import files

files.download(str(REPORT))
