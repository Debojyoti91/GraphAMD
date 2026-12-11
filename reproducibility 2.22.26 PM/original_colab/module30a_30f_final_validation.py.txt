
# ================================================================
# FINAL MANUSCRIPT VALIDATION
# MODULES 30A–30F
#
# 30A: Canonicalization and exact-novelty audit
# 30B: Drug-likeness, SA, PAINS, Brenk, Tanimoto, diversity
# 30C: Graph DiT failure-mode decomposition
# 30D: Final Graph DiT guidance-scale sweep
# 30E: Matched CVAE decoder ablation
# 30F: Training-bank versus held-out initialization
#
# Frozen models only.
# No retraining.
# No modification of original scientific archives.
# Persistent batch-level outputs.
# ================================================================

import sys
import os
import gc
import json
import time
import math
import random
import hashlib
import inspect
import zipfile
import platform
import subprocess
import importlib.util

from pathlib import Path
from functools import lru_cache
from collections import Counter
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from google.colab import drive

drive.mount("/content/drive")

# ================================================================
# 1. CONFIGURATION
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

OUT = ROOT / "MULTIMOTIF_MODULE30_FINAL_VALIDATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

RUN_30A = True
RUN_30B = True
RUN_30C = True
RUN_30D = True
RUN_30E = True
RUN_30F = True

# Preserve the completed publication benchmark.
BENCHMARK_BUDGET = 2500

# Development-only diagnostic settings.
GUIDANCE_SCALES = [0.0, 1.0, 2.0, 3.0]
GUIDANCE_PER_MOTIF = 50

DECODER_PER_MOTIF = 500
INITIALIZATION_PER_MOTIF = 500

BATCH_SIZE = 100

SEED = 20261230

# Secondary chemistry criteria.
# These DO NOT replace the original Tier-3 definition.
SA_THRESHOLD = 6.0

FP_RADIUS = 2
FP_BITS = 2048

# Exact nearest-source similarity is calculated for
# every distinct originally or newly audited qualified molecule.
SIMILARITY_CHUNK = 100

# Internal diversity: all molecules when possible,
# otherwise a deterministic sample of at most this size.
DIVERSITY_MAX_MOLECULES = 1000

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

METHODS = ["CVAE_MLP", "Graph_DiT"]

assert ROOT.is_dir(), ROOT

assert DECODER_PER_MOTIF % BATCH_SIZE == 0
assert INITIALIZATION_PER_MOTIF % BATCH_SIZE == 0

print("=" * 80)
print("MODULES 30A–30F: FINAL VALIDATION")
print("=" * 80)
print("Output directory:", OUT)

# ================================================================
# 2. DEPENDENCIES
# ================================================================

if importlib.util.find_spec("rdkit") is None:
    subprocess.check_call([
        sys.executable, "-m", "pip",
        "install", "-q", "rdkit"
    ])

from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import QED, Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.FilterCatalog import (
    FilterCatalog,
    FilterCatalogParams,
)

from rdkit.Contrib.SA_Score import sascorer

RDLogger.DisableLog("rdApp.*")

# Do not silently substitute a different SA implementation.
print("RDKit:", rdBase.rdkitVersion)
print("PyTorch:", torch.__version__)
print("SA implementation:", inspect.getfile(sascorer))

# ================================================================
# 3. GENERAL UTILITIES
# ================================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(
            lambda: handle.read(8 * 1024 * 1024),
            b"",
        ):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(path.name + ".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            default=json_default,
            allow_nan=False,
        )
    )

    temp.replace(path)


def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(path.name + ".tmp")

    frame.to_csv(
        temp,
        index=False,
        compression=(
            "gzip"
            if str(path).endswith(".gz")
            else None
        ),
    )

    temp.replace(path)


def read_csv(path):
    return pd.read_csv(
        path,
        keep_default_na=False,
        low_memory=False,
    )


def bool_series(series):
    result = (
        series.astype(str)
        .str.lower()
        .str.strip()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "1.0": True,
            "0.0": False,
        })
    )

    assert result.notna().all(), (
        f"Invalid Boolean column: {series.name}"
    )

    return result.astype(bool)


def pct(numerator, denominator):
    return (
        100.0 * float(numerator) / denominator
        if denominator else 0.0
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def require_file(path):
    path = Path(path)
    assert path.is_file(), f"Missing required file: {path}"
    return path


# ================================================================
# 4. LOAD THE EXACT ORIGINAL SCIENTIFIC PIPELINE
# ================================================================

BENCH = (
    ROOT
    / "MULTIMOTIF_MODULE29G_A100_SCALING_V1"
    / "seed_20261215"
)

BENCH_REPORT_PATH = require_file(
    BENCH / "MODULE29G_SCALING_REPORT.json"
)

BENCH_REPORT = read_json(BENCH_REPORT_PATH)
BENCH_DESIGN = BENCH_REPORT["design"]

assert BENCHMARK_BUDGET in (
    BENCH_REPORT["completed_budgets"]
)

assert BENCH_DESIGN["motifs"] == MOTIFS
assert BENCH_DESIGN["batch_size"] == 100

MODULE25 = require_file(
    ROOT
    / "MULTIMOTIF_REINVENT4_RESIDUAL_MLP_SCALING_V2"
    / "_runtime"
    / "MODULE25_PATCHED_V4_EQUAL_BUDGET_BENCHMARK.py"
)

assert sha256_file(MODULE25) == (
    BENCH_DESIGN["module25_sha256"]
)

spec = importlib.util.spec_from_file_location(
    "module25_frozen_validation",
    MODULE25,
)

m25 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m25
spec.loader.exec_module(m25)

m25.import_scientific_stack()

paths = m25.make_paths(
    ROOT,
    seed=BENCH_DESIGN["seed"],
    adaptation_budget=4000,
    evaluation_budget=1000,
    benchmark_seeds=(BENCH_DESIGN["seed"],),
)

frozen = m25.verify_final_pipeline(paths)

(
    interface,
    model_module,
    decoder_module,
    calibration_module,
    preprocessing_module,
    motif_prior_module,
    anchor_sampling_module,
) = m25.load_package_modules(paths)

assert list(m25.MOTIF_NAMES) == MOTIFS

GRAPH_FILE = require_file(paths.graph_npz)

assert sha256_file(GRAPH_FILE) == (
    BENCH_DESIGN["source_reference_sha256"]
)

with np.load(
    GRAPH_FILE,
    allow_pickle=False,
) as data:

    SOURCE_RAW = (
        data["graph_key_smiles"]
        .astype(str)
        .tolist()
    )

    assert (
        data["motif_names"].astype(str).tolist()
        == MOTIFS
    )

SOURCE_SET = set(SOURCE_RAW)

assert len(SOURCE_RAW) == 93814
assert len(SOURCE_SET) == 93814

print("\nOriginal source inventory: PASS")
print("Original Module 25 source hash: PASS")
print("Frozen production pipeline: PASS")

# ================================================================
# 5. BENCHMARK ARCHIVE INTEGRITY
# ================================================================

RAW_ARCHIVE = BENCH / "completed_batches"

ARCHIVE_FILES = []

for method in METHODS:

    for motif in MOTIFS:

        for start in range(
            0,
            BENCHMARK_BUDGET,
            100,
        ):

            path = require_file(
                RAW_ARCHIVE
                / method
                / motif
                / f"batch_{start:06d}.json"
            )

            ARCHIVE_FILES.append({
                "method": method,
                "motif": motif,
                "start": start,
                "path": str(path),
                "sha256": sha256_file(path),
            })

assert len(ARCHIVE_FILES) == 500

archive_signature = hashlib.sha256(
    json.dumps(
        ARCHIVE_FILES,
        sort_keys=True,
    ).encode()
).hexdigest()

# ================================================================
# 6. LOCK THE NEW ANALYSIS CONFIGURATION
# ================================================================

GRAPHDIT_CHECKPOINT = require_file(
    ROOT
    / "MULTIMOTIF_MODULE29E_GRAPHDIT_STRONG_V1"
    / "seed_42"
    / "epoch_060"
    / "GRAPHDIT_MODEL.pt"
)

HELDOUT_FILE = require_file(
    paths.module21_dir
    / "MODULE21_FINAL_HELDOUT_LATENTS.npz"
)

assert sha256_file(GRAPHDIT_CHECKPOINT) == (
    BENCH_DESIGN["graphdit_checkpoint_sha256"]
)

assert sha256_file(paths.checkpoint) == (
    BENCH_DESIGN["cvae_checkpoint_sha256"]
)

assert sha256_file(paths.module21_checkpoint) == (
    BENCH_DESIGN["mlp_checkpoint_sha256"]
)

assert frozen["train_bank_sha256"] == (
    BENCH_DESIGN["train_bank_sha256"]
)

# Verify preprocessing and generation source code.

source_hashes = {}

for module in [
    model_module,
    preprocessing_module,
    decoder_module,
    calibration_module,
    motif_prior_module,
    anchor_sampling_module,
]:

    path = Path(inspect.getfile(module))

    source_hashes[module.__name__] = (
        sha256_file(path)
    )

assert source_hashes[model_module.__name__] == (
    BENCH_DESIGN[
        "cvae_architecture_verification"
    ]["source_sha256"]
)

# Check whether a genuine held-out latent bank exists
# in the original baseline-generation manifest.

baseline_manifest = read_json(
    paths.baseline_freeze
)

test_bank_info = (
    baseline_manifest
    .get("latent_banks", {})
    .get("test")
)

TEST_BANK_PATH = None

if isinstance(test_bank_info, dict):

    candidate = Path(
        test_bank_info.get("path", "")
    )

    if (
        candidate.is_file()
        and test_bank_info.get("sha256")
    ):

        assert sha256_file(candidate) == (
            test_bank_info["sha256"]
        )

        TEST_BANK_PATH = candidate

# If a verified test bank is unavailable, use the
# historical held-out starting-coordinate archive.
# Do not falsely claim a pure bank-membership ablation
# in that fallback case.

INITIALIZATION_DESIGN = (
    "matched_train_and_test_bank_sampling"
    if TEST_BANK_PATH is not None
    else "training_bank_vs_historical_heldout_starts"
)

config = {
    "module": "30A–30F",
    "pipeline_revision": "1.0",
    "benchmark_budget_per_motif":
        BENCHMARK_BUDGET,
    "archive_signature":
        archive_signature,
    "source_reference_sha256":
        sha256_file(GRAPH_FILE),
    "cvae_checkpoint_sha256":
        BENCH_DESIGN["cvae_checkpoint_sha256"],
    "mlp_checkpoint_sha256":
        BENCH_DESIGN["mlp_checkpoint_sha256"],
    "graphdit_checkpoint_sha256":
        BENCH_DESIGN["graphdit_checkpoint_sha256"],
    "heldout_archive_sha256":
        sha256_file(HELDOUT_FILE),
    "train_bank_sha256":
        frozen["train_bank_sha256"],
    "test_bank_sha256": (
        sha256_file(TEST_BANK_PATH)
        if TEST_BANK_PATH is not None
        else None
    ),
    "initialization_design":
        INITIALIZATION_DESIGN,
    "source_hashes":
        source_hashes,
    "seed":
        SEED,
    "motifs":
        MOTIFS,
    "guidance_scales":
        GUIDANCE_SCALES,
    "guidance_per_motif":
        GUIDANCE_PER_MOTIF,
    "decoder_per_motif":
        DECODER_PER_MOTIF,
    "initialization_per_motif":
        INITIALIZATION_PER_MOTIF,
    "batch_size":
        BATCH_SIZE,
    "sa_threshold":
        SA_THRESHOLD,
    "sa_source_sha256":
        sha256_file(
            inspect.getfile(sascorer)
        ),
    "fingerprint_radius":
        FP_RADIUS,
    "fingerprint_bits":
        FP_BITS,
    "similarity_chunk":
        SIMILARITY_CHUNK,
    "diversity_max_molecules":
        DIVERSITY_MAX_MOLECULES,
    "rdkit":
        rdBase.rdkitVersion,
    "torch":
        torch.__version__,
    "numpy":
        np.__version__,
    "original_qualification_modified":
        False,
}

LOCK = OUT / "LOCKED_CONFIG.json"

if LOCK.is_file():

    assert read_json(LOCK) == config, (
        "Configuration changed. Preserve the original "
        "analysis and use a new output directory."
    )

else:

    save_json(LOCK, config)

save_json(
    OUT / "ORIGINAL_BATCH_INVENTORY.json",
    ARCHIVE_FILES,
)

print("\nAnalysis provenance: PASS")
print("Initialization design:", INITIALIZATION_DESIGN)

# ================================================================
# 7. LOAD ALL ORIGINAL BENCHMARK ATTEMPTS
# ================================================================

ARCHIVED_ATTEMPTS_PATH = (
    OUT / "ORIGINAL_BENCHMARK_ATTEMPTS.csv.gz"
)

if ARCHIVED_ATTEMPTS_PATH.is_file():

    attempts = read_csv(
        ARCHIVED_ATTEMPTS_PATH
    )

else:

    frames = []

    for item in ARCHIVE_FILES:

        batch = read_json(
            item["path"]
        )

        assert batch["method"] == item["method"]
        assert batch["motif"] == item["motif"]
        assert batch["start"] == item["start"]
        assert batch["n"] == 100

        frame = pd.DataFrame(
            batch["rows"]
        )

        assert len(frame) == 100

        assert (
            frame.attempt_index.tolist()
            == list(range(
                item["start"],
                item["start"] + 100,
            ))
        )

        frame["method"] = item["method"]
        frame["requested_motif"] = item["motif"]

        frames.append(frame)

    attempts = pd.concat(
        frames,
        ignore_index=True,
    )

    save_csv(
        attempts,
        ARCHIVED_ATTEMPTS_PATH,
    )

required_columns = {
    "method",
    "requested_motif",
    "attempt_index",
    "raw_smiles",
    "standardized_smiles",
    "scaffold",
    "valid",
    "target_motif_hit",
    "exact_smiles_novel_vs_source",
    "ro5_ok",
    "quality_ok",
    "tier3_final_passing_exact_novel",
    "failure_reason",
    "qed",
}

assert required_columns <= set(
    attempts.columns
)

for col in [
    "valid",
    "target_motif_hit",
    "exact_smiles_novel_vs_source",
    "ro5_ok",
    "quality_ok",
    "tier3_final_passing_exact_novel",
]:

    attempts[col] = bool_series(
        attempts[col]
    )

assert len(attempts) == 50000

assert not attempts.duplicated([
    "method",
    "requested_motif",
    "attempt_index",
]).any()

assert (
    attempts.groupby([
        "method",
        "requested_motif",
    ]).size() == BENCHMARK_BUDGET
).all()

# Independently reproduce the published benchmark.

original_summary = []

for method, group in attempts.groupby(
    "method"
):

    qualified = group[
        group.tier3_final_passing_exact_novel
    ]

    distinct = qualified.drop_duplicates([
        "requested_motif",
        "standardized_smiles",
    ])

    original_summary.append({
        "method": method,
        "attempts": len(group),
        "valid": int(group.valid.sum()),
        "motif_hits": int(
            group.target_motif_hit.sum()
        ),
        "distinct_qualified":
            len(distinct),
        "qualified_yield_pct":
            pct(len(distinct), len(group)),
    })

original_summary = pd.DataFrame(
    original_summary
)

assert original_summary.set_index(
    "method"
).loc[
    "CVAE_MLP",
    "distinct_qualified"
] == 6737

assert original_summary.set_index(
    "method"
).loc[
    "Graph_DiT",
    "distinct_qualified"
] == 6744

save_csv(
    original_summary,
    OUT / "ORIGINAL_BENCHMARK_REPRODUCTION.csv",
)

print("\nOriginal manuscript benchmark: PASS")
print(original_summary.to_string(index=False))

# ================================================================
# 30A — CANONICALIZATION AND EXACT-NOVELTY AUDIT
# ================================================================

banner("MODULE 30A — CANONICALIZATION AND NOVELTY")

A_DIR = OUT / "30A_CANONICALIZATION"
A_DIR.mkdir(exist_ok=True)

SOURCE_AUDIT_PATH = (
    A_DIR / "SOURCE_CANONICALIZATION.csv.gz"
)

AUDITED_ATTEMPTS_PATH = (
    A_DIR / "AUDITED_BENCHMARK_ATTEMPTS.csv.gz"
)


@lru_cache(maxsize=180000)
def normalize_smiles(smiles):

    if not isinstance(smiles, str):
        return ""

    smiles = smiles.strip()

    if not smiles:
        return ""

    mol = Chem.MolFromSmiles(
        smiles,
        sanitize=True,
    )

    if mol is None:
        return ""

    standardized, status, _ = (
        preprocessing_module.standardize_mol(
            mol,
            "cleanup_parent_uncharge",
        )
    )

    if standardized is None or status != "ok":
        return ""

    return Chem.MolToSmiles(
        standardized,
        canonical=True,
        isomericSmiles=False,
        kekuleSmiles=False,
    )


def scaffold_identity(mol):

    scaffold = (
        MurckoScaffold.GetScaffoldForMol(mol)
    )

    if scaffold.GetNumAtoms() == 0:
        return ""

    return Chem.MolToSmiles(
        scaffold,
        canonical=True,
        isomericSmiles=False,
    )


if RUN_30A:

    # ------------------------------------------------------------
    # 30A.1 Recanonicalize every original source molecule.
    # ------------------------------------------------------------

    if not SOURCE_AUDIT_PATH.is_file():

        records = []

        for i, raw in enumerate(SOURCE_RAW):

            canonical = normalize_smiles(raw)

            mol = (
                Chem.MolFromSmiles(canonical)
                if canonical else None
            )

            records.append({
                "graph_index": i,
                "original_graph_key": raw,
                "audited_graph_key": canonical,
                "parse_and_standardization_ok":
                    bool(canonical),
                "identity_unchanged":
                    canonical == raw,
                "scaffold": (
                    scaffold_identity(mol)
                    if mol is not None else ""
                ),
            })

            if (i + 1) % 10000 == 0:

                print(
                    "Source molecules audited:",
                    i + 1,
                    "/",
                    len(SOURCE_RAW),
                    flush=True,
                )

        save_csv(
            pd.DataFrame(records),
            SOURCE_AUDIT_PATH,
        )

    source_audit = read_csv(
        SOURCE_AUDIT_PATH
    )

    assert len(source_audit) == 93814

    assert (
        source_audit.original_graph_key.tolist()
        == SOURCE_RAW
    )

    SOURCE_NORMALIZED = set(
        source_audit.audited_graph_key
    ) - {""}

    source_failed = int(
        (
            source_audit.audited_graph_key == ""
        ).sum()
    )

    assert source_failed == 0, (
        "Source recanonicalization failed. "
        "Novelty analysis must not use an incomplete reference."
    )

    source_changed = int(
        (
            source_audit.original_graph_key
            != source_audit.audited_graph_key
        ).sum()
    )

    print("\nOriginal source size:", len(SOURCE_SET))
    print(
        "Recanonicalized source size:",
        len(SOURCE_NORMALIZED),
    )
    print(
        "Source identities changed:",
        source_changed,
    )

    # ------------------------------------------------------------
    # 30A.2 Re-evaluate every original raw output using the
    # frozen Module 25 chemical-scoring implementation.
    #
    # Save one checkpoint per method/request.
    # ------------------------------------------------------------

    audited_groups = []

    for method in METHODS:

        for idx, motif in enumerate(MOTIFS):

            checkpoint = (
                A_DIR
                / "attempt_groups"
                / f"{method}_{motif}.csv.gz"
            )

            g = attempts[
                (attempts.method == method)
                & (
                    attempts.requested_motif
                    == motif
                )
            ].sort_values("attempt_index").copy()

            if checkpoint.is_file():

                audited = read_csv(
                    checkpoint
                )

                assert len(audited) == len(g)

                assert (
                    audited.attempt_index.tolist()
                    == g.attempt_index.tolist()
                )

                audited_groups.append(
                    audited
                )

                print(
                    "Reused:",
                    method,
                    motif,
                )

                continue

            m25.TARGET = motif
            m25.TARGET_INDEX = idx

            rescored = m25.evaluate_attempt_frame(
                pd.DataFrame({
                    "raw_smiles":
                        g.raw_smiles.tolist()
                }),
                source_smiles=SOURCE_NORMALIZED,
                preprocessing_module=
                    preprocessing_module,
                method=method,
            ).reset_index(drop=True)

            g = g.reset_index(drop=True)

            assert len(rescored) == len(g)

            g["audited_smiles"] = (
                rescored.standardized_smiles
                .map(normalize_smiles)
            )

            g["audited_valid"] = (
                rescored.valid.astype(bool)
            )

            g["audited_motif_hit"] = (
                rescored.target_motif_hit
                .astype(bool)
            )

            g["audited_quality_ok"] = (
                rescored.quality_ok.astype(bool)
            )

            g["audited_novel"] = (
                g.audited_valid
                & g.audited_smiles.ne("")
                & ~g.audited_smiles.isin(
                    SOURCE_NORMALIZED
                )
            )

            g["audited_qualified"] = (
                g.audited_valid
                & g.audited_motif_hit
                & g.audited_quality_ok
                & g.audited_novel
            )

            g["audited_failure_reason"] = (
                rescored.failure_reason
            )

            g["audited_scaffold"] = (
                rescored.scaffold
            )

            g["canonical_identity_changed"] = (
                g.valid
                & (
                    g.standardized_smiles
                    != g.audited_smiles
                )
            )

            save_csv(g, checkpoint)

            audited_groups.append(g)

            print(
                "Audited:",
                method,
                motif,
                len(g),
                flush=True,
            )

    audited = pd.concat(
        audited_groups,
        ignore_index=True,
    )

    for col in [
        "valid",
        "target_motif_hit",
        "exact_smiles_novel_vs_source",
        "quality_ok",
        "tier3_final_passing_exact_novel",
        "audited_valid",
        "audited_motif_hit",
        "audited_quality_ok",
        "audited_novel",
        "audited_qualified",
        "canonical_identity_changed",
    ]:

        audited[col] = bool_series(
            audited[col]
        )

    assert len(audited) == 50000

    save_csv(
        audited,
        AUDITED_ATTEMPTS_PATH,
    )

    # ------------------------------------------------------------
    # 30A.3 Original versus audited novelty.
    # ------------------------------------------------------------

    audit_rows = []

    for method, group in audited.groupby(
        "method"
    ):

        old_q = group[
            group.tier3_final_passing_exact_novel
        ]

        new_q = group[
            group.audited_qualified
        ]

        old_unique = len(
            old_q.drop_duplicates([
                "requested_motif",
                "standardized_smiles",
            ])
        )

        new_unique = len(
            new_q.drop_duplicates([
                "requested_motif",
                "audited_smiles",
            ])
        )

        audit_rows.append({
            "method": method,
            "attempts": len(group),

            "original_valid":
                int(group.valid.sum()),

            "audited_valid":
                int(group.audited_valid.sum()),

            "validity_disagreements":
                int((
                    group.valid
                    != group.audited_valid
                ).sum()),

            "motif_disagreements":
                int((
                    group.target_motif_hit
                    != group.audited_motif_hit
                ).sum()),

            "quality_disagreements":
                int((
                    group.quality_ok
                    != group.audited_quality_ok
                ).sum()),

            "canonical_identity_changes":
                int(
                    group
                    .canonical_identity_changed
                    .sum()
                ),

            "original_novel_attempts":
                int(
                    group
                    .exact_smiles_novel_vs_source
                    .sum()
                ),

            "audited_novel_attempts":
                int(group.audited_novel.sum()),

            "original_novel_now_source_match":
                int((
                    group
                    .exact_smiles_novel_vs_source
                    & group.audited_valid
                    & ~group.audited_novel
                ).sum()),

            "original_distinct_qualified":
                old_unique,

            "audited_distinct_qualified":
                new_unique,

            "qualified_count_difference":
                new_unique - old_unique,

            "original_yield_pct":
                pct(old_unique, len(group)),

            "audited_yield_pct":
                pct(new_unique, len(group)),
        })

    audit_summary = pd.DataFrame(
        audit_rows
    )

    save_csv(
        audit_summary,
        A_DIR / "NOVELTY_AUDIT_SUMMARY.csv",
    )

    print("\nCanonicalization audit:")
    print(
        audit_summary.to_string(index=False)
    )

    # ------------------------------------------------------------
    # 30A.4 Independently audit historical Module 21 novelty.
    #
    # Preserve its original qualification and report only
    # the effect of canonical source-membership changes.
    # ------------------------------------------------------------

    module21_attempt_path = (
        paths.module21_dir
        / "MODULE21_TEST_DIRECT_RESIDUAL_MLP_ATTEMPTS.csv.gz"
    )

    historical_audit = {}

    if module21_attempt_path.is_file():

        historical = read_csv(
            module21_attempt_path
        )

        assert len(historical) == 50000

        assert {
            "smiles",
            "target",
            "valid",
            "novel",
            "tier3",
            "tier1",
            "quality",
        } <= set(historical.columns)

        for col in [
            "valid",
            "novel",
            "tier3",
            "tier1",
            "quality",
        ]:

            historical[col] = bool_series(
                historical[col]
            )

        historical["audited_smiles"] = (
            historical.smiles
            .map(normalize_smiles)
        )

        historical["audited_novel"] = (
            historical.valid
            & historical.audited_smiles.ne("")
            & ~historical.audited_smiles.isin(
                SOURCE_NORMALIZED
            )
        )

        historical["novelty_only_requalified"] = (
            historical.valid
            & historical.tier1
            & historical.quality
            & historical.audited_novel
        )

        old_count = len(
            historical[
                historical.tier3
            ].drop_duplicates([
                "target", "smiles"
            ])
        )

        new_count = len(
            historical[
                historical.novelty_only_requalified
            ].drop_duplicates([
                "target", "audited_smiles"
            ])
        )

        historical_audit = {
            "original_distinct_qualified":
                old_count,
            "novelty_only_audited_distinct_qualified":
                new_count,
            "original_novel_now_source_match":
                int((
                    historical.novel
                    & historical.valid
                    & ~historical.audited_novel
                ).sum()),
            "qualification_scope":
                "Canonicalization and novelty only; "
                "historical motif and quality flags retained.",
        }

        assert old_count == 9331

        save_csv(
            historical,
            A_DIR / "MODULE21_NOVELTY_AUDIT.csv.gz",
        )

        save_json(
            A_DIR / "MODULE21_NOVELTY_SUMMARY.json",
            historical_audit,
        )

        print(
            "\nHistorical Module 21 novelty audit:",
            historical_audit,
        )

    # ------------------------------------------------------------
    # 30A.5 Verify the actual Figure 5 source structure
    # against the original graph dataset and raw source record.
    # ------------------------------------------------------------

    figure5_file = (
        ROOT
        / "MANUSCRIPT_FIGURES_SIMPLIFIED"
        / "Figure5_actual_molecular_structures.csv"
    )

    figure5_source_audit = {}

    if figure5_file.is_file():

        figure5 = read_csv(
            figure5_file
        )

        assert len(figure5) == 10

        assert (
            figure5.source_smiles.nunique()
            == 1
        )

        figure_source = (
            figure5.source_smiles.iloc[0]
        )

        canonical_source = normalize_smiles(
            figure_source
        )

        matches = source_audit[
            source_audit.audited_graph_key
            == canonical_source
        ]

        figure5_source_audit = {
            "archived_source_smiles":
                figure_source,
            "audited_source_smiles":
                canonical_source,
            "exact_original_source_member":
                figure_source in SOURCE_SET,
            "canonicalized_source_member":
                canonical_source in SOURCE_NORMALIZED,
            "matching_source_graph_indices":
                matches.graph_index.tolist(),
        }

        graph_csv = (
            GRAPH_FILE.parent
            / "PREPROCESSING_graph_dataset.csv"
        )

        if graph_csv.is_file():

            graph_table = read_csv(
                graph_csv
            )

            if (
                "graph_key_smiles"
                in graph_table.columns
            ):

                matched_records = graph_table[
                    graph_table.graph_key_smiles
                    .isin(
                        matches.original_graph_key
                    )
                ]

                save_csv(
                    matched_records,
                    A_DIR
                    / "FIGURE5_SOURCE_ORIGINAL_RECORD.csv",
                )

                figure5_source_audit[
                    "raw_source_record_available"
                ] = (
                    "smiles_raw"
                    in matched_records.columns
                    and len(matched_records) > 0
                )

                # Independently reproduce the
                # archived source identity from raw SMILES.

                if (
                    "smiles_raw"
                    in matched_records.columns
                    and len(matched_records) > 0
                ):

                    raw_recanonicalized = (
                        matched_records.smiles_raw
                        .map(normalize_smiles)
                    )

                    figure5_source_audit[
                        "raw_source_reproduces_identity"
                    ] = bool(
                        raw_recanonicalized
                        .eq(canonical_source)
                        .any()
                    )

        save_json(
            A_DIR / "FIGURE5_SOURCE_AUDIT.json",
            figure5_source_audit,
        )

        print(
            "\nFigure 5 source audit:",
            figure5_source_audit,
        )

    # ------------------------------------------------------------
    # 30A.6 Final audit report.
    # ------------------------------------------------------------

    save_json(
        A_DIR / "MODULE30A_REPORT.json",
        {
            "status": "COMPLETE",
            "original_source_size":
                len(SOURCE_SET),
            "audited_source_size":
                len(SOURCE_NORMALIZED),
            "source_parse_failures":
                source_failed,
            "source_identity_changes":
                source_changed,
            "benchmark_attempts":
                len(audited),
            "benchmark_audit":
                audit_summary.to_dict(
                    orient="records"
                ),
            "historical_module21":
                historical_audit,
            "figure5_source":
                figure5_source_audit,
            "stereochemistry_convention":
                "Non-isomeric canonical SMILES",
            "standardization":
                "cleanup_parent_uncharge",
            "original_results_modified":
                False,
        },
    )

    print("\nMODULE 30A COMPLETE")

# Load persistent audited data for downstream stages.

assert SOURCE_AUDIT_PATH.is_file()
assert AUDITED_ATTEMPTS_PATH.is_file()

source_audit = read_csv(
    SOURCE_AUDIT_PATH
)

SOURCE_NORMALIZED = set(
    source_audit.audited_graph_key
) - {""}

audited = read_csv(
    AUDITED_ATTEMPTS_PATH
)

for col in [
    "valid",
    "audited_valid",
    "audited_motif_hit",
    "audited_quality_ok",
    "audited_novel",
    "audited_qualified",
    "tier3_final_passing_exact_novel",
]:

    audited[col] = bool_series(
        audited[col]
    )

SOURCE_SCAFFOLDS = set(
    source_audit.scaffold
) - {""}

# ================================================================
# 30B — DRUG-LIKENESS AND CHEMICAL NOVELTY
# ================================================================

banner(
    "MODULE 30B — SA, PAINS, BRENK, TANIMOTO AND DIVERSITY"
)

B_DIR = OUT / "30B_CHEMICAL_QUALITY"
B_DIR.mkdir(exist_ok=True)

FPGEN = (
    rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS,
        fpSize=FP_BITS,
        includeChirality=False,
    )
)


def make_catalog(catalog_name):

    params = FilterCatalogParams()

    params.AddCatalog(
        getattr(
            FilterCatalogParams.FilterCatalogs,
            catalog_name,
        )
    )

    return FilterCatalog(params)


PAINS = make_catalog("PAINS")
BRENK = make_catalog("BRENK")

print("PAINS entries:", PAINS.GetNumEntries())
print("Brenk entries:", BRENK.GetNumEntries())


def fingerprint(smiles):

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None, smiles

    return FPGEN.GetFingerprint(mol)


def molecular_quality(smiles):

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None, smiles

    pains_matches = PAINS.GetMatches(mol)
    brenk_matches = BRENK.GetMatches(mol)

    pains_names = sorted({
        entry.GetDescription()
        for entry in pains_matches
    })

    brenk_names = sorted({
        entry.GetDescription()
        for entry in brenk_matches
    })

    scaffold = scaffold_identity(mol)

    sa = float(
        sascorer.calculateScore(mol)
    )

    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))

    hbd = int(
        rdMolDescriptors.CalcNumHBD(mol)
    )

    hba = int(
        rdMolDescriptors.CalcNumHBA(mol)
    )

    qed = float(QED.qed(mol))

    ro5 = (
        mw <= 500
        and logp <= 5
        and hbd <= 5
        and hba <= 10
    )

    return {
        "smiles": smiles,
        "qed": qed,
        "MW": mw,
        "LogP": logp,
        "HBD": hbd,
        "HBA": hba,
        "ro5_ok": ro5,
        "drug_like_original_gate":
            bool(ro5 and qed >= 0.25),
        "SA_score": sa,
        "SA_pass":
            bool(sa <= SA_THRESHOLD),
        "PAINS_alert_count":
            len(pains_matches),
        "Brenk_alert_count":
            len(brenk_matches),
        "PAINS_free":
            not bool(pains_matches),
        "Brenk_free":
            not bool(brenk_matches),
        "PAINS_alerts":
            "|".join(pains_names),
        "Brenk_alerts":
            "|".join(brenk_names),
        "secondary_chemistry_pass":
            bool(
                sa <= SA_THRESHOLD
                and not pains_matches
                and not brenk_matches
            ),
        "scaffold":
            scaffold,
        "source_scaffold_novel":
            bool(
                scaffold
                and scaffold not in SOURCE_SCAFFOLDS
            ),
    }


if RUN_30B:

    # ------------------------------------------------------------
    # 30B.1 Chemical descriptors for distinct valid structures.
    # ------------------------------------------------------------

    valid_products = sorted(
        set(
            audited.loc[
                audited.audited_valid,
                "audited_smiles",
            ]
        ) - {""}
    )

    # Include all originally qualified identities in the
    # similarity analysis, even if a canonicalization
    # discrepancy is detected in Module 30A.

    old_qualified = set(
        audited.loc[
            audited.tier3_final_passing_exact_novel,
            "standardized_smiles",
        ].map(normalize_smiles)
    ) - {""}

    new_qualified = set(
        audited.loc[
            audited.audited_qualified,
            "audited_smiles",
        ]
    ) - {""}

    qualified_products = sorted(
        old_qualified | new_qualified
    )

    valid_products = sorted(
        set(valid_products)
        | set(qualified_products)
    )

    QUALITY_PATH = (
        B_DIR / "DISTINCT_PRODUCT_CHEMISTRY.csv.gz"
    )

    if QUALITY_PATH.is_file():

        quality = read_csv(
            QUALITY_PATH
        )

        assert quality.smiles.tolist() == (
            valid_products
        )

    else:

        chunks = []

        chunk_size = 250

        for start in range(
            0,
            len(valid_products),
            chunk_size,
        ):

            batch_smiles = valid_products[
                start:start + chunk_size
            ]

            checkpoint = (
                B_DIR / "chemistry_chunks"
                / f"chunk_{start:07d}.csv.gz"
            )

            if checkpoint.is_file():

                chunk = read_csv(
                    checkpoint
                )

                assert (
                    chunk.smiles.tolist()
                    == batch_smiles
                )

            else:

                chunk = pd.DataFrame([
                    molecular_quality(s)
                    for s in batch_smiles
                ])

                save_csv(
                    chunk,
                    checkpoint,
                )

            chunks.append(chunk)

            if (
                start % 2000 == 0
                or start + chunk_size
                >= len(valid_products)
            ):

                print(
                    "Chemical characterization:",
                    min(
                        start + chunk_size,
                        len(valid_products),
                    ),
                    "/",
                    len(valid_products),
                    flush=True,
                )

        quality = pd.concat(
            chunks,
            ignore_index=True,
        )

        save_csv(
            quality,
            QUALITY_PATH,
        )

    # ------------------------------------------------------------
    # 30B.2 EXACT maximum Tanimoto similarity.
    #
    # No approximate nearest-neighbor search.
    # No source subsampling.
    # Every qualified molecular identity is compared
    # against every successfully audited source identity.
    # ------------------------------------------------------------

    SIMILARITY_PATH = (
        B_DIR / "EXACT_MAX_SOURCE_TANIMOTO.csv.gz"
    )

    if SIMILARITY_PATH.is_file():

        similarity = read_csv(
            SIMILARITY_PATH
        )

        assert (
            similarity.smiles.tolist()
            == qualified_products
        )

    else:

        source_list = sorted(
            SOURCE_NORMALIZED
        )

        expected_chunks = [
            (
                start,
                B_DIR
                / "similarity_chunks"
                / f"chunk_{start:07d}.csv.gz",
            )
            for start in range(
                0,
                len(qualified_products),
                SIMILARITY_CHUNK,
            )
        ]

        missing_chunks = [
            (start, path)
            for start, path in expected_chunks
            if not path.is_file()
        ]

        source_fps = None

        if missing_chunks:

            print(
                "\nBuilding fingerprints for "
                "complete source inventory:",
                len(source_list),
            )

            source_fps = [
                fingerprint(s)
                for s in source_list
            ]

            print(
                "Exact fingerprint reference ready."
            )

        started = time.perf_counter()

        for start, checkpoint in missing_chunks:

            batch_smiles = qualified_products[
                start:start + SIMILARITY_CHUNK
            ]

            records = []

            for smiles in batch_smiles:

                fp = fingerprint(smiles)

                scores = np.asarray(
                    DataStructs
                    .BulkTanimotoSimilarity(
                        fp,
                        source_fps,
                    ),
                    dtype=np.float64,
                )

                j = int(
                    np.argmax(scores)
                )

                max_sim = float(scores[j])

                records.append({
                    "smiles": smiles,
                    "max_source_tanimoto":
                        max_sim,
                    "nearest_source_smiles":
                        source_list[j],
                    "source_reference_size":
                        len(source_list),
                    "nearest_source_ties":
                        int(
                            np.sum(
                                scores == max_sim
                            )
                        ),
                })

            save_csv(
                pd.DataFrame(records),
                checkpoint,
            )

            print(
                "Exact Tanimoto:",
                min(
                    start + SIMILARITY_CHUNK,
                    len(qualified_products),
                ),
                "/",
                len(qualified_products),
                "| elapsed in current session:",
                round(
                    (
                        time.perf_counter()
                        - started
                    ) / 60,
                    2,
                ),
                "min",
                flush=True,
            )

        chunks = []

        for start, checkpoint in expected_chunks:

            chunk = read_csv(
                checkpoint
            )

            assert (
                chunk.smiles.tolist()
                == qualified_products[
                    start:start + SIMILARITY_CHUNK
                ]
            )

            chunks.append(chunk)

        similarity = pd.concat(
            chunks,
            ignore_index=True,
        )

        assert len(similarity) == len(
            qualified_products
        )

        assert similarity.smiles.is_unique

        assert (
            similarity.max_source_tanimoto
            .between(0, 1)
            .all()
        )

        save_csv(
            similarity,
            SIMILARITY_PATH,
        )

        del source_fps
        gc.collect()

    # ------------------------------------------------------------
    # 30B.3 Merge chemical results with original attempts.
    # ------------------------------------------------------------

    chemistry = quality.merge(
        similarity,
        on="smiles",
        how="left",
        validate="one_to_one",
    )

    for col in [
        "SA_pass",
        "PAINS_free",
        "Brenk_free",
        "secondary_chemistry_pass",
        "source_scaffold_novel",
        "drug_like_original_gate",
    ]:

        chemistry[col] = bool_series(
            chemistry[col]
        )

    save_csv(
        chemistry,
        B_DIR / "ALL_DISTINCT_CHEMISTRY.csv.gz",
    )

    # ------------------------------------------------------------
    # 30B.4 Calculate exact or sampled internal diversity.
    # ------------------------------------------------------------

    def internal_diversity(
        smiles_list,
        seed,
    ):

        smiles_list = sorted(
            set(smiles_list)
        )

        original_n = len(smiles_list)

        rng = np.random.RandomState(seed)

        if original_n > DIVERSITY_MAX_MOLECULES:

            indices = rng.choice(
                original_n,
                DIVERSITY_MAX_MOLECULES,
                replace=False,
            )

            smiles_list = [
                smiles_list[i]
                for i in sorted(indices)
            ]

        fps = [
            fingerprint(s)
            for s in smiles_list
        ]

        total_similarity = 0.0
        n_pairs = 0

        for i in range(1, len(fps)):

            scores = (
                DataStructs.BulkTanimotoSimilarity(
                    fps[i],
                    fps[:i],
                )
            )

            total_similarity += sum(scores)
            n_pairs += len(scores)

        return {
            "internal_diversity": (
                1.0 - total_similarity / n_pairs
                if n_pairs else None
            ),
            "diversity_sample_size":
                len(fps),
            "diversity_total_inventory":
                original_n,
            "diversity_pairs":
                n_pairs,
        }

    # ------------------------------------------------------------
    # 30B.5 Qualified molecular quality by method and motif.
    #
    # Both original and audited qualification retained.
    # Secondary screening evaluated as a sensitivity test.
    # ------------------------------------------------------------

    chemical_summary = []
    qualified_tables = []

    for definition in [
        "original",
        "audited",
    ]:

        for method in METHODS:

            for idx, motif in enumerate(MOTIFS):

                g = audited[
                    (audited.method == method)
                    & (
                        audited.requested_motif
                        == motif
                    )
                ]

                if definition == "original":

                    q = g[
                        g.tier3_final_passing_exact_novel
                    ].copy()

                    q["chemistry_smiles"] = (
                        q.standardized_smiles
                        .map(normalize_smiles)
                    )

                    q = q.drop_duplicates(
                        "standardized_smiles"
                    )

                else:

                    q = g[
                        g.audited_qualified
                    ].copy()

                    q["chemistry_smiles"] = (
                        q.audited_smiles
                    )

                    q = q.drop_duplicates(
                        "audited_smiles"
                    )

                assert q.chemistry_smiles.ne(
                    ""
                ).all()

                q = q[[
                    "method",
                    "requested_motif",
                    "attempt_index",
                    "chemistry_smiles",
                ]].merge(
                    chemistry,
                    left_on="chemistry_smiles",
                    right_on="smiles",
                    how="left",
                    validate="many_to_one",
                )

                assert q.SA_score.notna().all()

                assert (
                    q.max_source_tanimoto
                    .notna()
                    .all()
                )

                q["qualification_definition"] = (
                    definition
                )

                qualified_tables.append(q)

                n = len(q)

                strict_n = int(
                    q.secondary_chemistry_pass.sum()
                )

                # Preserve distinct canonical identity counting
                # within each requested condition.

                nonempty_scaffolds = (
                    q.scaffold.replace("", np.nan)
                )

                n_scaffolds = int(
                    nonempty_scaffolds.nunique()
                )

                diversity = internal_diversity(
                    q.chemistry_smiles.tolist(),
                    SEED + idx,
                )

                sim = q.max_source_tanimoto

                record = {
                    "definition":
                        definition,
                    "method":
                        method,
                    "motif":
                        motif,
                    "attempts":
                        len(g),
                    "distinct_qualified":
                        n,
                    "qualified_yield_pct":
                        pct(n, len(g)),
                    "secondary_pass_count":
                        strict_n,
                    "secondary_yield_pct":
                        pct(strict_n, len(g)),
                    "secondary_pass_pct_qualified":
                        pct(strict_n, n),
                    "SA_pass_pct":
                        pct(q.SA_pass.sum(), n),
                    "PAINS_free_pct":
                        pct(q.PAINS_free.sum(), n),
                    "Brenk_free_pct":
                        pct(q.Brenk_free.sum(), n),
                    "mean_QED": (
                        float(q.qed.mean())
                        if n else None
                    ),
                    "median_QED": (
                        float(q.qed.median())
                        if n else None
                    ),
                    "mean_SA": (
                        float(q.SA_score.mean())
                        if n else None
                    ),
                    "median_SA": (
                        float(q.SA_score.median())
                        if n else None
                    ),
                    "mean_max_source_tanimoto": (
                        float(sim.mean())
                        if n else None
                    ),
                    "median_max_source_tanimoto": (
                        float(sim.median())
                        if n else None
                    ),
                    "source_tanimoto_q25": (
                        float(sim.quantile(0.25))
                        if n else None
                    ),
                    "source_tanimoto_q75": (
                        float(sim.quantile(0.75))
                        if n else None
                    ),
                    "source_tanimoto_ge_0_8_pct":
                        pct((sim >= 0.8).sum(), n),
                    "source_tanimoto_ge_0_9_pct":
                        pct((sim >= 0.9).sum(), n),
                    "distinct_qualified_scaffolds":
                        n_scaffolds,
                    "molecules_per_scaffold": (
                        n / n_scaffolds
                        if n_scaffolds else None
                    ),
                    "source_scaffold_novel_pct":
                        pct(
                            q.source_scaffold_novel.sum(),
                            n,
                        ),
                }

                record.update(diversity)

                chemical_summary.append(record)

    qualified_detail = pd.concat(
        qualified_tables,
        ignore_index=True,
    )

    chemical_summary = pd.DataFrame(
        chemical_summary
    )

    save_csv(
        qualified_detail,
        B_DIR / "QUALIFIED_MOLECULE_CHEMISTRY.csv.gz",
    )

    save_csv(
        chemical_summary,
        B_DIR / "PER_MOTIF_CHEMICAL_SUMMARY.csv",
    )

    # ------------------------------------------------------------
    # 30B.6 Overall chemistry.
    #
    # Report all ten requests and the nine aromatic-N requests.
    # Deduplication remains within requested condition.
    # ------------------------------------------------------------

    overall = []

    for definition in [
        "original",
        "audited",
    ]:

        for method in METHODS:

            for scope in [
                "all_ten",
                "nine_aromatic_N",
            ]:

                q = qualified_detail[
                    (
                        qualified_detail
                        .qualification_definition
                        == definition
                    )
                    & (
                        qualified_detail.method
                        == method
                    )
                ].copy()

                if scope == "nine_aromatic_N":

                    q = q[
                        q.requested_motif
                        != "n_rich"
                    ]

                denominator = (
                    BENCHMARK_BUDGET
                    * (
                        10
                        if scope == "all_ten"
                        else 9
                    )
                )

                n = len(q)

                strict_n = int(
                    q.secondary_chemistry_pass.sum()
                )

                unique_scaffolds = len(
                    q[
                        q.scaffold.ne("")
                    ].drop_duplicates([
                        "requested_motif",
                        "scaffold",
                    ])
                )

                overall.append({
                    "definition":
                        definition,
                    "method":
                        method,
                    "scope":
                        scope,
                    "attempts":
                        denominator,
                    "distinct_qualified":
                        n,
                    "qualified_yield_pct":
                        pct(n, denominator),
                    "secondary_pass":
                        strict_n,
                    "secondary_yield_pct":
                        pct(
                            strict_n,
                            denominator,
                        ),
                    "secondary_pass_pct_qualified":
                        pct(strict_n, n),
                    "mean_QED":
                        float(q.qed.mean()),
                    "median_QED":
                        float(q.qed.median()),
                    "mean_SA":
                        float(q.SA_score.mean()),
                    "median_SA":
                        float(q.SA_score.median()),
                    "SA_pass_pct":
                        pct(q.SA_pass.sum(), n),
                    "PAINS_free_pct":
                        pct(q.PAINS_free.sum(), n),
                    "Brenk_free_pct":
                        pct(q.Brenk_free.sum(), n),
                    "median_max_source_tanimoto":
                        float(
                            q.max_source_tanimoto
                            .median()
                        ),
                    "mean_max_source_tanimoto":
                        float(
                            q.max_source_tanimoto
                            .mean()
                        ),
                    "max_source_tanimoto_q25":
                        float(
                            q.max_source_tanimoto
                            .quantile(0.25)
                        ),
                    "max_source_tanimoto_q75":
                        float(
                            q.max_source_tanimoto
                            .quantile(0.75)
                        ),
                    "source_similarity_ge_0_8_pct":
                        pct(
                            (
                                q.max_source_tanimoto
                                >= 0.8
                            ).sum(),
                            n,
                        ),
                    "source_similarity_ge_0_9_pct":
                        pct(
                            (
                                q.max_source_tanimoto
                                >= 0.9
                            ).sum(),
                            n,
                        ),
                    "distinct_qualified_scaffolds":
                        unique_scaffolds,
                    "source_scaffold_novel_pct":
                        pct(
                            q.source_scaffold_novel.sum(),
                            n,
                        ),
                    "globally_distinct_molecules":
                        q.chemistry_smiles.nunique(),
                })

    overall = pd.DataFrame(overall)

    # Report secondary-qualified productivity using
    # the ORIGINAL measured generation + screening time.
    #
    # This excludes the extra retrospective SA/alert/
    # similarity calculation time and is explicitly labeled.

    benchmark_summary = pd.DataFrame(
        BENCH_REPORT["summary"]
    )

    time_reference = (
        benchmark_summary[
            benchmark_summary.attempts_per_motif
            == BENCHMARK_BUDGET
        ].set_index("method")
    )

    overall[
        "secondary_products_per_original_online_min"
    ] = np.nan

    for i, row in overall.iterrows():

        if row["scope"] != "all_ten":
            continue

        total_online_seconds = (
            10 * time_reference.loc[
                row["method"],
                "mean_online_seconds_per_motif",
            ]
        )

        overall.loc[
            i,
            "secondary_products_per_original_online_min",
        ] = (
            60 * row["secondary_pass"]
            / total_online_seconds
        )

    save_csv(
        overall,
        B_DIR / "OVERALL_CHEMICAL_SUMMARY.csv",
    )

    print("\nOverall chemical characterization:")
    print(overall.to_string(index=False))

    # ------------------------------------------------------------
    # 30B.7 Audit Figure 5 chemistry.
    #
    # The original donor-novel label is preserved.
    # Source novelty and drug-likeness are added separately.
    # ------------------------------------------------------------

    figure5_file = (
        ROOT
        / "MANUSCRIPT_FIGURES_SIMPLIFIED"
        / "Figure5_actual_molecular_structures.csv"
    )

    if figure5_file.is_file():

        figure5 = read_csv(
            figure5_file
        )

        figure5_results = []

        for row in figure5.itertuples():

            smiles = normalize_smiles(
                row.smiles
            )

            assert smiles

            record = molecular_quality(
                smiles
            )

            record.update({
                "motif":
                    row.motif,
                "anchor_id":
                    row.anchor_id,
                "archived_smiles":
                    row.smiles,
                "donor_bank_novel":
                    row.donor_bank_novel,
                "original_source_novel":
                    smiles not in SOURCE_NORMALIZED,
            })

            figure5_results.append(record)

        figure5_results = pd.DataFrame(
            figure5_results
        )

        save_csv(
            figure5_results,
            B_DIR / "FIGURE5_CHEMISTRY_AUDIT.csv",
        )

        print("\nFigure 5 chemistry:")

        print(
            figure5_results[[
                "motif",
                "qed",
                "SA_score",
                "PAINS_alert_count",
                "Brenk_alert_count",
                "drug_like_original_gate",
                "secondary_chemistry_pass",
            ]].to_string(index=False)
        )

    # ------------------------------------------------------------
    # 30B.8 Clean publication-style supplementary plots.
    # ------------------------------------------------------------

    import matplotlib.pyplot as plt

    COLORS = {
        "CVAE_MLP": "#55475F",
        "Graph_DiT": "#C1B6CB",
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    q = qualified_detail[
        qualified_detail.qualification_definition
        == "audited"
    ]

    fig, axs = plt.subplots(
        2, 2,
        figsize=(7.2, 5.5),
        layout="constrained",
    )

    a, b, c, d = axs.ravel()

    for ax, column, title, xlabel, bins in [

        (
            a,
            "max_source_tanimoto",
            "a   Source similarity",
            "Maximum Tanimoto similarity",
            np.linspace(0, 1, 31),
        ),

        (
            b,
            "SA_score",
            "b   Synthetic accessibility",
            "SA score",
            np.linspace(1, 10, 31),
        ),

        (
            c,
            "qed",
            "c   Drug-likeness",
            "QED",
            np.linspace(0, 1, 31),
        ),

    ]:

        for method in METHODS:

            values = q.loc[
                q.method == method,
                column,
            ]

            ax.hist(
                values,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.5,
                color=COLORS[method],
                label=(
                    "CVAE–MLP"
                    if method == "CVAE_MLP"
                    else "Graph DiT"
                ),
            )

        ax.set_title(
            title,
            loc="left",
            fontweight="normal",
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")

    a.legend()

    summary_plot = overall[
        (overall.definition == "audited")
        & (overall.scope == "all_ten")
    ].set_index("method")

    x = np.arange(4)

    plot_columns = [
        "SA_pass_pct",
        "PAINS_free_pct",
        "Brenk_free_pct",
        "secondary_pass_pct_qualified",
    ]

    for method, offset in zip(
        METHODS,
        [-0.18, 0.18],
    ):

        d.bar(
            x + offset,
            summary_plot.loc[
                method,
                plot_columns,
            ].astype(float).to_numpy(),
            width=0.34,
            color=COLORS[method],
        )

    d.set_title(
        "d   Secondary chemistry screening",
        loc="left",
        fontweight="normal",
    )

    d.set_xticks(
        x,
        [
            "SA",
            "PAINS-free",
            "Brenk-free",
            "Combined",
        ],
        rotation=20,
        ha="right",
    )

    d.set_ylabel("Qualified molecules (%)")
    d.set_ylim(0, 105)

    for ext in [
        "png", "pdf", "svg"
    ]:

        fig.savefig(
            B_DIR / f"SI_Chemical_Quality.{ext}",
            dpi=600,
            facecolor="white",
        )

    plt.close(fig)

    save_json(
        B_DIR / "MODULE30B_REPORT.json",
        {
            "status": "COMPLETE",
            "distinct_valid_product_inventory":
                len(valid_products),
            "distinct_similarity_queries":
                len(qualified_products),
            "source_reference_size":
                len(SOURCE_NORMALIZED),
            "similarity_exact":
                True,
            "source_subsampling":
                False,
            "fingerprint":
                "Morgan radius 2, 2048 bits, "
                "without chirality",
            "secondary_SA_threshold":
                SA_THRESHOLD,
            "secondary_alert_catalogs":
                ["PAINS", "Brenk"],
            "original_qualification_modified":
                False,
            "diversity_sample_limit":
                DIVERSITY_MAX_MOLECULES,
        },
    )

    print("\nMODULE 30B COMPLETE")

# ================================================================
# 30C — GRAPH DiT FAILURE-MODE DECOMPOSITION
# ================================================================

banner("MODULE 30C — FAILURE-MODE DECOMPOSITION")

C_DIR = OUT / "30C_FAILURE_MODES"
C_DIR.mkdir(exist_ok=True)


def diagnose_raw_smiles(raw):

    if not isinstance(raw, str):
        return "empty_or_none_return"

    raw = raw.strip()

    if not raw:
        return "empty_or_none_return"

    mol = Chem.MolFromSmiles(
        raw,
        sanitize=False,
    )

    if mol is None:
        return "unparseable_nonempty_string"

    try:

        status = Chem.SanitizeMol(
            mol,
            catchErrors=True,
        )

        if int(status) != 0:

            return (
                "sanitization_failure:"
                + str(status)
            )

        fragments = len(
            Chem.GetMolFrags(mol)
        )

        if fragments > 1:

            return (
                "sanitizable_disconnected"
            )

        return "sanitizable_connected"

    except Exception as exc:

        return (
            "sanitization_exception:"
            + type(exc).__name__
        )


if RUN_30C:

    failure_detail = audited[[
        "method",
        "requested_motif",
        "attempt_index",
        "raw_smiles",
        "valid",
        "failure_reason",
        "audited_valid",
        "audited_failure_reason",
    ]].copy()

    raw_diagnostics = {
        raw: diagnose_raw_smiles(raw)
        for raw in sorted(
            set(
                failure_detail.raw_smiles
            )
        )
    }

    failure_detail[
        "raw_output_diagnostic"
    ] = (
        failure_detail.raw_smiles
        .map(raw_diagnostics)
    )

    failure_detail[
        "empty_return"
    ] = (
        failure_detail.raw_output_diagnostic
        == "empty_or_none_return"
    )

    failure_detail[
        "raw_sanitizable"
    ] = (
        failure_detail.raw_output_diagnostic
        .str.startswith("sanitizable_")
    )

    failure_detail[
        "nonempty_unsanitizable"
    ] = (
        ~failure_detail.empty_return
        & ~failure_detail.raw_sanitizable
    )

    failure_detail[
        "sanitizable_but_screen_rejected"
    ] = (
        failure_detail.raw_sanitizable
        & ~failure_detail.valid
    )

    save_csv(
        failure_detail,
        C_DIR / "ATTEMPT_FAILURE_DETAIL.csv.gz",
    )

    failure_summary = (
        failure_detail
        .groupby([
            "method",
            "raw_output_diagnostic",
            "failure_reason",
        ])
        .size()
        .rename("count")
        .reset_index()
    )

    save_csv(
        failure_summary,
        C_DIR / "FAILURE_REASON_COUNTS.csv",
    )

    rows = []

    for method, g in failure_detail.groupby(
        "method"
    ):

        rows.append({
            "method":
                method,
            "attempts":
                len(g),
            "empty_returns":
                int(g.empty_return.sum()),
            "nonempty_unsanitizable":
                int(
                    g.nonempty_unsanitizable.sum()
                ),
            "raw_sanitizable":
                int(g.raw_sanitizable.sum()),
            "sanitizable_but_screen_rejected":
                int(
                    g.sanitizable_but_screen_rejected
                    .sum()
                ),
            "original_screen_valid":
                int(g.valid.sum()),
            "empty_return_pct":
                pct(g.empty_return.sum(), len(g)),
            "nonempty_unsanitizable_pct":
                pct(
                    g.nonempty_unsanitizable.sum(),
                    len(g),
                ),
            "screened_validity_pct":
                pct(g.valid.sum(), len(g)),
        })

    failure_overall = pd.DataFrame(rows)

    save_csv(
        failure_overall,
        C_DIR / "OVERALL_FAILURE_SUMMARY.csv",
    )

    print(
        failure_overall.to_string(index=False)
    )

    # Preserve the original denominator distinction.

    conditional_rows = []

    for method in METHODS:

        for motif in MOTIFS:

            g = attempts[
                (attempts.method == method)
                & (
                    attempts.requested_motif
                    == motif
                )
            ]

            n_valid = int(
                g.valid.sum()
            )

            n_hit = int(
                g.target_motif_hit.sum()
            )

            qualified = g[
                g.tier3_final_passing_exact_novel
            ]

            n_unique = (
                qualified
                .standardized_smiles
                .nunique()
            )

            conditional_rows.append({
                "method":
                    method,
                "motif":
                    motif,
                "attempts":
                    len(g),
                "valid":
                    n_valid,
                "motif_hits":
                    n_hit,
                "validity_pct":
                    pct(n_valid, len(g)),
                "motif_compliance_per_attempt_pct":
                    pct(n_hit, len(g)),
                "motif_compliance_given_valid_pct":
                    pct(n_hit, n_valid),
                "raw_qualified_given_valid_pct":
                    pct(len(qualified), n_valid),
                "distinct_qualified_per_valid_attempt":
                    pct(n_unique, n_valid),
                "distinct_qualified":
                    n_unique,
            })

    conditional_summary = pd.DataFrame(
        conditional_rows
    )

    save_csv(
        conditional_summary,
        C_DIR / "CONDITIONAL_COMPLIANCE.csv",
    )

    print("\nConditional motif compliance:")
    print(
        conditional_summary.to_string(
            index=False
        )
    )

    save_json(
        C_DIR / "MODULE30C_REPORT.json",
        {
            "status":
                "COMPLETE",
            "attempts":
                len(failure_detail),
            "scope":
                "Returned molecular strings and "
                "shared screening failure categories",
            "empty_return_limitation":
                "Internal package graphs discarded before "
                "SMILES return are not recoverable "
                "from the archived output strings.",
            "repairability_claimed":
                False,
        },
    )

    print("\nMODULE 30C COMPLETE")

# ================================================================
# 8. GPU DIAGNOSTIC SETUP
#
# Modules 30A–30C are saved before GPU initialization.
# ================================================================

GPU_REQUIRED = (
    RUN_30D
    or RUN_30E
    or RUN_30F
)

if GPU_REQUIRED:

    assert torch.cuda.is_available(), (
        "Modules 30A–30C are persistent. "
        "Reconnect with a GPU runtime and rerun this cell "
        "to complete 30D–30F."
    )

    DEVICE = torch.device("cuda")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print("\nDiagnostic GPU:")
    print(torch.cuda.get_device_name(0))

    print(
        "These new inference diagnostics are "
        "not pooled with the original A100 timing results."
    )


def screen_raw(
    raw,
    motif,
    idx,
    method,
):

    m25.TARGET = motif
    m25.TARGET_INDEX = idx

    result = m25.evaluate_attempt_frame(
        pd.DataFrame({
            "raw_smiles": raw
        }),
        source_smiles=SOURCE_NORMALIZED,
        preprocessing_module=
            preprocessing_module,
        method=method,
    )

    assert len(result) == len(raw)

    result["requested_motif"] = motif

    return result


def summarize_attempts(frame, arm_column):

    results = []

    for keys, g in frame.groupby([
        arm_column,
        "requested_motif",
    ]):

        arm, motif = keys

        valid = bool_series(
            g.valid
        )

        hit = bool_series(
            g.target_motif_hit
        )

        qualified_flag = bool_series(
            g.tier3_final_passing_exact_novel
        )

        q = g[
            qualified_flag
        ].drop_duplicates(
            "standardized_smiles"
        )

        results.append({
            arm_column:
                arm,
            "motif":
                motif,
            "attempts":
                len(g),
            "valid_attempts":
                int(valid.sum()),
            "motif_hits":
                int(hit.sum()),
            "validity_pct":
                pct(valid.sum(), len(g)),
            "motif_compliance_pct":
                pct(hit.sum(), len(g)),
            "motif_given_valid_pct":
                pct(hit.sum(), valid.sum()),
            "raw_qualified":
                int(qualified_flag.sum()),
            "distinct_qualified":
                len(q),
            "distinct_qualified_yield_pct":
                pct(len(q), len(g)),
            "distinct_qualified_scaffolds":
                q.scaffold.replace(
                    "", np.nan
                ).nunique(),
        })

    return pd.DataFrame(results)


def pooled_summary(frame, arm_column):

    rows = []

    for arm, g in frame.groupby(
        arm_column
    ):

        for scope in [
            "all_ten",
            "nine_aromatic_N",
        ]:

            h = g.copy()

            if scope == "nine_aromatic_N":

                h = h[
                    h.motif != "n_rich"
                ]

            n = int(
                h.attempts.sum()
            )

            valid = int(
                h.valid_attempts.sum()
            )

            hits = int(
                h.motif_hits.sum()
            )

            qualified = int(
                h.distinct_qualified.sum()
            )

            rows.append({
                arm_column:
                    arm,
                "scope":
                    scope,
                "attempts":
                    n,
                "validity_pct":
                    pct(valid, n),
                "motif_compliance_pct":
                    pct(hits, n),
                "motif_given_valid_pct":
                    pct(hits, valid),
                "distinct_qualified":
                    qualified,
                "distinct_qualified_yield_pct":
                    pct(qualified, n),
                "distinct_qualified_scaffolds":
                    int(
                        h.distinct_qualified_scaffolds
                        .sum()
                    ),
            })

    return pd.DataFrame(rows)

# ================================================================
# 30D — GUIDANCE SWEEP ON FINAL GRAPH DiT CHECKPOINT
# ================================================================

banner("MODULE 30D — FINAL GRAPH DiT GUIDANCE SWEEP")

D_DIR = OUT / "30D_GRAPHDIT_GUIDANCE"
D_DIR.mkdir(exist_ok=True)

if RUN_30D:

    if importlib.util.find_spec(
        "torch_molecule"
    ) is None:

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "torch-molecule==0.2.1",
        ])

    assert version(
        "torch-molecule"
    ) == "0.2.1"

    from torch_molecule import (
        GraphDITMolecularGenerator,
    )

    graphdit = GraphDITMolecularGenerator(
        device="cuda"
    )

    graphdit.load_from_local(
        str(GRAPHDIT_CHECKPOINT)
    )

    assert graphdit.is_fitted_
    assert graphdit.timesteps == 500
    assert graphdit.hidden_size == 512
    assert graphdit.num_layer == 6
    assert graphdit.max_node == 37

    if hasattr(
        graphdit,
        "fitting_epoch",
    ):

        assert int(
            graphdit.fitting_epoch
        ) == 59

    assert sum(
        p.numel()
        for p in graphdit.model.parameters()
    ) == 31265859

    graphdit.model.eval()

    # Verify the actual installed timestep expressions.
    # Do not blindly apply a hook to a newer implementation.

    training_source = inspect.getsource(
        graphdit.apply_noise
    )

    sampling_source = inspect.getsource(
        graphdit.sample_p_zs_given_zt
    )

    assert (
        "t_float * self.timesteps"
        in training_source
    )

    assert (
        '"t": t'
        in sampling_source
        or "'t': t" in sampling_source
    )

    (
        D_DIR
        / "INSTALLED_TIMESTEP_SOURCE.txt"
    ).write_text(
        training_source
        + "\n\n"
        + sampling_source
    )

    timestep_trace = {
        "calls": 0,
        "before_min": float("inf"),
        "before_max": -float("inf"),
    }

    def timestep_hook(module, args):

        data = dict(args[0])

        t = data["t"]

        # Trace once rather than synchronizing CUDA
        # on every diffusion step.

        if timestep_trace["calls"] == 0:

            lo = float(
                t.min().detach().cpu()
            )

            hi = float(
                t.max().detach().cpu()
            )

            assert lo >= -1e-6
            assert hi <= 1.000001

            timestep_trace["before_min"] = lo
            timestep_trace["before_max"] = hi

        timestep_trace["calls"] += 1

        data["t"] = (
            t * graphdit.timesteps
        )

        return (
            data,
            *args[1:],
        )

    hook = (
        graphdit.model
        .register_forward_pre_hook(
            timestep_hook
        )
    )

    guidance_frames = []

    try:

        for idx, motif in enumerate(MOTIFS):

            # Same seeds and molecular node counts
            # across all four guidance scales.

            diagnostic_seed = (
                SEED
                + 1000000
                + idx * 1000
            )

            seed_all(diagnostic_seed)

            counts = (
                graphdit.dataset_info[
                    "num_nodes_dist"
                ]
                .sample_n(
                    GUIDANCE_PER_MOTIF,
                    graphdit.device,
                )
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
                .astype(np.int64)
            )

            assert len(counts) == (
                GUIDANCE_PER_MOTIF
            )

            assert counts.min() > 0
            assert counts.max() <= 37

            labels = np.repeat(
                np.eye(
                    len(MOTIFS),
                    dtype=np.float32,
                )[idx:idx + 1],
                GUIDANCE_PER_MOTIF,
                axis=0,
            )

            for scale in GUIDANCE_SCALES:

                checkpoint = (
                    D_DIR
                    / "batches"
                    / (
                        f"{motif}_"
                        f"guidance_{scale:.1f}.csv.gz"
                    )
                )

                if checkpoint.is_file():

                    result = read_csv(
                        checkpoint
                    )

                    assert len(result) == (
                        GUIDANCE_PER_MOTIF
                    )

                    assert (
                        result.sampled_nodes.tolist()
                        == counts.tolist()
                    )

                    assert np.allclose(
                        result.guidance,
                        scale,
                    )

                else:

                    graphdit.guide_scale = (
                        float(scale)
                    )

                    seed_all(
                        diagnostic_seed + 1
                    )

                    with torch.inference_mode():

                        generated = list(
                            graphdit.generate(
                                labels=labels,
                                num_nodes=counts,
                                batch_size=
                                    GUIDANCE_PER_MOTIF,
                            )
                        )

                    assert len(generated) == (
                        GUIDANCE_PER_MOTIF
                    )

                    raw = [
                        s if isinstance(s, str)
                        else ""
                        for s in generated
                    ]

                    result = screen_raw(
                        raw,
                        motif,
                        idx,
                        "Graph_DiT",
                    )

                    result["guidance"] = (
                        float(scale)
                    )

                    result["diagnostic_seed"] = (
                        diagnostic_seed
                    )

                    result["sampled_nodes"] = counts

                    result["attempt_index"] = (
                        np.arange(len(result))
                    )

                    result["raw_output_diagnostic"] = [
                        diagnose_raw_smiles(s)
                        for s in raw
                    ]

                    save_csv(
                        result,
                        checkpoint,
                    )

                guidance_frames.append(
                    result
                )

                print(
                    "Guidance:",
                    scale,
                    "| motif:",
                    motif,
                    "| valid:",
                    int(
                        bool_series(
                            result.valid
                        ).sum()
                    ),
                    "| motif hits:",
                    int(
                        bool_series(
                            result.target_motif_hit
                        ).sum()
                    ),
                    flush=True,
                )

    finally:

        hook.remove()

    guidance_attempts = pd.concat(
        guidance_frames,
        ignore_index=True,
    )

    assert len(guidance_attempts) == (
        len(GUIDANCE_SCALES)
        * len(MOTIFS)
        * GUIDANCE_PER_MOTIF
    )

    guidance_per_motif = summarize_attempts(
        guidance_attempts,
        "guidance",
    )

    guidance_overall = pooled_summary(
        guidance_per_motif,
        "guidance",
    )

    save_csv(
        guidance_attempts,
        D_DIR / "ALL_GUIDANCE_ATTEMPTS.csv.gz",
    )

    save_csv(
        guidance_per_motif,
        D_DIR / "PER_MOTIF_GUIDANCE.csv",
    )

    save_csv(
        guidance_overall,
        D_DIR / "GUIDANCE_SUMMARY.csv",
    )

    # Matched initial seeds and node counts support
    # a paired diagnostic, although different guidance
    # trajectories need not consume identical random draws.

    paired_guidance = []

    for scale in GUIDANCE_SCALES:

        if scale == 2.0:
            continue

        ref = guidance_attempts[
            guidance_attempts.guidance == 2.0
        ]

        alt = guidance_attempts[
            guidance_attempts.guidance == scale
        ]

        pair = ref.merge(
            alt,
            on=[
                "requested_motif",
                "attempt_index",
                "sampled_nodes",
                "diagnostic_seed",
            ],
            suffixes=("_ref", "_alt"),
            validate="one_to_one",
        )

        assert len(pair) == (
            GUIDANCE_PER_MOTIF * 10
        )

        for metric in [
            "valid",
            "target_motif_hit",
            "tier3_final_passing_exact_novel",
        ]:

            a = bool_series(
                pair[metric + "_ref"]
            )

            b = bool_series(
                pair[metric + "_alt"]
            )

            paired_guidance.append({
                "reference_guidance": 2.0,
                "alternative_guidance": scale,
                "metric": metric,
                "both":
                    int((a & b).sum()),
                "reference_only":
                    int((a & ~b).sum()),
                "alternative_only":
                    int((~a & b).sum()),
                "neither":
                    int((~a & ~b).sum()),
                "alternative_minus_reference_pp":
                    100 * float(
                        b.mean() - a.mean()
                    ),
            })

    save_csv(
        pd.DataFrame(paired_guidance),
        D_DIR / "PAIRED_GUIDANCE_COMPARISONS.csv",
    )

    print("\nFinal-model guidance sweep:")
    print(
        guidance_overall.to_string(
            index=False
        )
    )

    save_json(
        D_DIR / "MODULE30D_REPORT.json",
        {
            "status": "COMPLETE",
            "checkpoint_epoch": 60,
            "parameters": 31265859,
            "diffusion_steps": 500,
            "guidance_scales":
                GUIDANCE_SCALES,
            "attempts":
                len(guidance_attempts),
            "matched_node_counts":
                True,
            "matched_initial_seeds":
                True,
            "timestep_correction":
                True,
            "timestep_hook_calls_current_session":
                timestep_trace["calls"],
            "original_benchmark_guidance":
                2.0,
            "original_benchmark_reselected":
                False,
            "model_retrained":
                False,
        },
    )

    del graphdit
    gc.collect()
    torch.cuda.empty_cache()

    print("\nMODULE 30D COMPLETE")

# ================================================================
# 9. RESTORE THE VERIFIED FROZEN CVAE AND RESIDUAL MLP
# ================================================================

if RUN_30E or RUN_30F:

    banner(
        "RESTORING FROZEN CVAE–MLP"
    )

    cvae_checkpoint = m25.torch_load(
        paths.checkpoint,
        map_location="cpu",
    )

    cvae_config = (
        model_module.CVAEConfig()
    )

    cvae = (
        model_module.OriginalCVAEOnlyBundle(
            cvae_config
        )
    )

    cvae_state = (
        cvae_checkpoint[
            "model_state_dict"
        ]
    )

    assert set(
        cvae.state_dict()
    ) == set(cvae_state)

    for name, tensor in cvae.state_dict().items():

        assert tensor.shape == (
            cvae_state[name].shape
        )

        assert tensor.dtype == (
            cvae_state[name].dtype
        )

    cvae.load_state_dict(
        cvae_state,
        strict=True,
    )

    # Exact checkpoint tensor equality.
    # This avoids the historical PyTorch repr-only
    # architecture hash incompatibility.

    for name, tensor in cvae.state_dict().items():

        assert torch.equal(
            tensor.detach().cpu(),
            cvae_state[name].detach().cpu(),
        ), name

    assert sum(
        p.numel()
        for p in cvae.parameters()
    ) == 8865769

    cvae.to(DEVICE)
    cvae.eval()

    mlp_checkpoint = m25.torch_load(
        paths.module21_checkpoint,
        map_location="cpu",
    )

    mlp, mlp_config, mlp_params = (
        m25.instantiate_locked_direct_residual_mlp(
            mlp_checkpoint,
            DEVICE,
        )
    )

    assert mlp_params == 2243200

    mlp.eval()

    means = np.asarray(
        mlp_checkpoint[
            "target_z_base_means"
        ],
        dtype=np.float32,
    )

    scales = np.asarray(
        mlp_checkpoint[
            "target_z_base_scales"
        ],
        dtype=np.float32,
    )

    alpha = float(
        frozen["module21"]["blend_alpha"]
    )

    assert means.shape == (10, 128)
    assert scales.shape == (10, 128)
    assert np.all(scales > 0)

    train_bank = m25.load_npz(
        Path(
            frozen["train_bank_path"]
        )
    )

    anchor_config = (
        anchor_sampling_module
        .load_selected_anchor_config(
            paths.anchor_config
        )
    )

    anchor_setting = (
        anchor_sampling_module
        .resolve_selected_setting(
            anchor_config,
            use_target_specific=False,
        )
    )

    assert anchor_setting.label == (
        "bank_std_jitter_s0p15"
    )

    selected_decoder = (
        frozen["selected_decoder"]
    )

    decoder_config = (
        decoder_module.PatchedDecoderConfig(
            threshold=float(
                selected_decoder["threshold"]
            )
        )
    )

    unknown_index = (
        m25.ATOM_TYPES.index("UNK")
    )

    train_target_banks = {}

    for i, motif in enumerate(MOTIFS):

        train_target_banks[motif] = (
            motif_prior_module.select_target_bank(
                train_bank,
                target_index=i,
                seed=SEED,
                max_rows=12000,
                unique_graphs=True,
            )
        )

    print("CVAE strict checkpoint loading: PASS")
    print("Exact checkpoint tensor equality: PASS")
    print("Frozen residual MLP: PASS")
    print("Frozen decoder configuration: PASS")

# ================================================================
# 10. SHARED CVAE GENERATION FUNCTIONS
# ================================================================

def sample_training_starts(
    motif,
    n,
    seed,
):

    rng = np.random.RandomState(seed)

    z = (
        anchor_sampling_module
        .sample_anchor_latents(
            setting=anchor_setting,
            bank=train_target_banks[motif],
            count=n,
            rng=rng,
        )
    )

    z = np.asarray(
        z,
        dtype=np.float32,
    )

    assert z.shape == (n, 128)
    assert np.isfinite(z).all()

    return z


def corrected_latents(
    z_base,
    idx,
):

    z_final, _, _ = (
        m25.apply_locked_direct_residual_mlp(
            mlp,
            z_base,
            idx,
            means,
            scales,
            alpha,
            DEVICE,
            batch_size=BATCH_SIZE,
        )
    )

    assert z_final.shape == (
        z_base.shape
    )

    assert np.isfinite(z_final).all()

    return z_final


def probability_tensors(
    z_final,
    idx,
):

    n = len(z_final)

    conditions = np.zeros(
        (n, len(MOTIFS)),
        dtype=np.float32,
    )

    conditions[:, idx] = 1.0

    with torch.inference_mode():

        adj_logits, feat_logits = (
            cvae.decoder(
                torch.from_numpy(
                    z_final.astype(np.float32)
                ).to(DEVICE),
                torch.from_numpy(
                    conditions
                ).to(DEVICE),
            )
        )

        adj = torch.softmax(
            adj_logits,
            dim=-1,
        ).cpu().numpy()

        feat = torch.softmax(
            feat_logits,
            dim=-1,
        ).cpu().numpy()

    assert adj.shape == (
        n, 37, 37, 5
    )

    assert feat.shape == (
        n, 37, 13
    )

    assert np.isfinite(adj).all()
    assert np.isfinite(feat).all()

    return adj, feat


def decode_ringfirst(
    adj,
    feat,
):

    budget = (
        calibration_module.estimate_bond_budget(
            mode=str(
                selected_decoder["budget_mode"]
            ),
            multiplier=float(
                selected_decoder[
                    "budget_multiplier"
                ]
            ),
            adjacency_probability=adj,
            feature_probability=feat,
            threshold=float(
                selected_decoder["threshold"]
            ),
            pad_index=0,
            unknown_index=unknown_index,
        )
    )

    mol, _, _, _ = (
        calibration_module
        .decode_graph_probabilities_with_budget(
            adj,
            feat,
            mode=str(
                selected_decoder["decode_mode"]
            ),
            atom_types=m25.ATOM_TYPES,
            bond_budget_k=budget,
            pad_index=0,
            unknown_index=unknown_index,
            true_edges=None,
            config=decoder_config,
        )
    )

    if mol is None:

        return "", "ringfirst_failed"

    smiles = (
        decoder_module
        .canonical_decoded_smiles(mol)
        or ""
    )

    return (
        smiles,
        "ringfirst_output"
        if smiles
        else "ringfirst_empty",
    )


def decode_plain_argmax(
    adj,
    feat,
):

    # No bond-budget constraint.
    # No ring-first ordering.
    # No valence-based bond rejection.
    # No aromatic bond demotion.
    # No largest-fragment rescue before sanitization.
    #
    # Atom and bond labels are direct argmax predictions.

    atom_indices = np.argmax(
        feat,
        axis=-1,
    )

    # Decoder predictions are symmetric; averaging
    # also ensures a unique unordered-pair decision.

    symmetric_adj = (
        adj
        + np.swapaxes(adj, 0, 1)
    ) / 2.0

    bond_indices = np.argmax(
        symmetric_adj,
        axis=-1,
    )

    used = [
        i
        for i, atom_type in enumerate(
            atom_indices
        )
        if int(atom_type) != 0
    ]

    if len(used) < 3:

        return "", "too_few_atoms"

    if any(
        atom_indices[i] == unknown_index
        for i in used
    ):

        return "", "unknown_atom_prediction"

    rw = Chem.RWMol()

    old_to_new = {}

    try:

        for old_idx in used:

            symbol = m25.ATOM_TYPES[
                int(atom_indices[old_idx])
            ]

            new_idx = rw.AddAtom(
                Chem.Atom(symbol)
            )

            old_to_new[old_idx] = new_idx

        for position, i in enumerate(used):

            for j in used[position + 1:]:

                channel = int(
                    bond_indices[i, j]
                )

                if channel == 0:
                    continue

                bond_type = (
                    decoder_module
                    .channel_to_bond_type(
                        channel
                    )
                )

                ni = old_to_new[i]
                nj = old_to_new[j]

                rw.AddBond(
                    ni,
                    nj,
                    bond_type,
                )

                # Interpret aromatic channel directly.
                # Do not repair aromatic connectivity.

                if channel == 4:

                    rw.GetAtomWithIdx(
                        ni
                    ).SetIsAromatic(True)

                    rw.GetAtomWithIdx(
                        nj
                    ).SetIsAromatic(True)

                    rw.GetBondBetweenAtoms(
                        ni, nj
                    ).SetIsAromatic(True)

        mol = rw.GetMol()

        status = Chem.SanitizeMol(
            mol,
            catchErrors=True,
        )

        if int(status) != 0:

            return (
                "",
                "plain_sanitize_failure:"
                + str(status),
            )

        smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=False,
        )

        n_fragments = len(
            Chem.GetMolFrags(mol)
        )

        return (
            smiles,
            (
                "plain_sanitizable_connected"
                if n_fragments == 1
                else "plain_sanitizable_disconnected"
            ),
        )

    except Exception as exc:

        return (
            "",
            "plain_exception:"
            + type(exc).__name__,
        )


def array_hash(array):

    array = np.ascontiguousarray(
        array
    )

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


# ================================================================
# 30E — MATCHED CVAE DECODER ABLATION
# ================================================================

banner("MODULE 30E — MATCHED DECODER ABLATION")

E_DIR = OUT / "30E_DECODER_ABLATION"
E_DIR.mkdir(exist_ok=True)

if RUN_30E:

    decoder_frames = []

    for idx, motif in enumerate(MOTIFS):

        for start in range(
            0,
            DECODER_PER_MOTIF,
            BATCH_SIZE,
        ):

            checkpoint = (
                E_DIR
                / "batches"
                / (
                    f"{motif}_"
                    f"{start:06d}.csv.gz"
                )
            )

            batch_seed = (
                SEED
                + 2000000
                + idx * 100000
                + start
            )

            if checkpoint.is_file():

                result = read_csv(
                    checkpoint
                )

                assert len(result) == (
                    2 * BATCH_SIZE
                )

                assert set(
                    result.decoder_arm
                ) == {
                    "ringfirst",
                    "plain_argmax",
                }

            else:

                seed_all(batch_seed)

                z_base = sample_training_starts(
                    motif,
                    BATCH_SIZE,
                    batch_seed,
                )

                z_final = corrected_latents(
                    z_base,
                    idx,
                )

                adj, feat = probability_tensors(
                    z_final,
                    idx,
                )

                # Both decoders receive exactly the
                # same arrays. No independent generation.

                tensor_hash = (
                    array_hash(adj)
                    + ":"
                    + array_hash(feat)
                )

                pair_frames = []

                for arm, decoder in [

                    (
                        "ringfirst",
                        decode_ringfirst,
                    ),

                    (
                        "plain_argmax",
                        decode_plain_argmax,
                    ),

                ]:

                    outputs = [
                        decoder(adj[j], feat[j])
                        for j in range(BATCH_SIZE)
                    ]

                    raw = [
                        output[0]
                        for output in outputs
                    ]

                    statuses = [
                        output[1]
                        for output in outputs
                    ]

                    scored = screen_raw(
                        raw,
                        motif,
                        idx,
                        "CVAE_MLP",
                    )

                    scored["decoder_arm"] = arm

                    scored["attempt_index"] = (
                        np.arange(
                            start,
                            start + BATCH_SIZE,
                        )
                    )

                    scored[
                        "pre_screen_decoder_status"
                    ] = statuses

                    scored[
                        "probability_tensor_hash"
                    ] = tensor_hash

                    scored[
                        "z_base_sha256"
                    ] = array_hash(z_base)

                    scored[
                        "z_final_sha256"
                    ] = array_hash(z_final)

                    scored["batch_seed"] = (
                        batch_seed
                    )

                    scored[
                        "raw_output_diagnostic"
                    ] = [
                        diagnose_raw_smiles(s)
                        for s in raw
                    ]

                    pair_frames.append(
                        scored
                    )

                result = pd.concat(
                    pair_frames,
                    ignore_index=True,
                )

                save_csv(
                    result,
                    checkpoint,
                )

            decoder_frames.append(
                result
            )

            print(
                motif,
                "| decoder attempts:",
                start + BATCH_SIZE,
                "/",
                DECODER_PER_MOTIF,
                flush=True,
            )

    decoder_attempts = pd.concat(
        decoder_frames,
        ignore_index=True,
    )

    assert len(decoder_attempts) == (
        2 * 10 * DECODER_PER_MOTIF
    )

    ring = decoder_attempts[
        decoder_attempts.decoder_arm
        == "ringfirst"
    ]

    plain = decoder_attempts[
        decoder_attempts.decoder_arm
        == "plain_argmax"
    ]

    paired = ring.merge(
        plain,
        on=[
            "requested_motif",
            "attempt_index",
            "probability_tensor_hash",
            "z_base_sha256",
            "z_final_sha256",
            "batch_seed",
        ],
        suffixes=("_ring", "_plain"),
        validate="one_to_one",
    )

    assert len(paired) == (
        10 * DECODER_PER_MOTIF
    )

    decoder_summary = summarize_attempts(
        decoder_attempts,
        "decoder_arm",
    )

    decoder_overall = pooled_summary(
        decoder_summary,
        "decoder_arm",
    )

    paired_rows = []

    for metric in [
        "valid",
        "target_motif_hit",
        "tier3_final_passing_exact_novel",
    ]:

        a = bool_series(
            paired[metric + "_ring"]
        )

        b = bool_series(
            paired[metric + "_plain"]
        )

        paired_rows.append({
            "metric":
                metric,
            "both_successful":
                int((a & b).sum()),
            "ringfirst_only":
                int((a & ~b).sum()),
            "plain_only":
                int((~a & b).sum()),
            "neither":
                int((~a & ~b).sum()),
            "ringfirst_minus_plain_pp":
                100 * float(
                    a.mean() - b.mean()
                ),
        })

    save_csv(
        decoder_attempts,
        E_DIR / "ALL_DECODER_ATTEMPTS.csv.gz",
    )

    save_csv(
        decoder_summary,
        E_DIR / "PER_MOTIF_DECODER_SUMMARY.csv",
    )

    save_csv(
        decoder_overall,
        E_DIR / "DECODER_SUMMARY.csv",
    )

    save_csv(
        pd.DataFrame(paired_rows),
        E_DIR / "PAIRED_DECODER_OUTCOMES.csv",
    )

    rejection_summary = (
        decoder_attempts
        .groupby([
            "decoder_arm",
            "pre_screen_decoder_status",
        ])
        .size()
        .rename("count")
        .reset_index()
    )

    save_csv(
        rejection_summary,
        E_DIR / "DECODER_FAILURE_REASONS.csv",
    )

    print("\nMatched decoder ablation:")
    print(
        decoder_overall.to_string(
            index=False
        )
    )

    print("\nPaired decoder outcomes:")
    print(
        pd.DataFrame(
            paired_rows
        ).to_string(index=False)
    )

    save_json(
        E_DIR / "MODULE30E_REPORT.json",
        {
            "status":
                "COMPLETE",
            "paired_probability_tensors":
                len(paired),
            "total_scored_attempts":
                len(decoder_attempts),
            "matched_z_base":
                True,
            "matched_z_final":
                True,
            "matched_probability_tensors":
                True,
            "plain_decoder":
                "Atom/bond argmax and strict sanitization; "
                "no budget, valence-prefilter, aromatic "
                "demotion or fragment rescue before screening.",
            "shared_screening":
                True,
            "qualification_reference":
                "Audited complete source inventory",
            "interpretation":
                "Decoder contribution within frozen CVAE; "
                "not a matched internal-decoder ablation "
                "of Graph DiT.",
        },
    )

    print("\nMODULE 30E COMPLETE")

# ================================================================
# 30F — TRAINING-BANK VS HELD-OUT INITIALIZATION
# ================================================================

banner(
    "MODULE 30F — INITIALIZATION CONTROL"
)

F_DIR = OUT / "30F_INITIALIZATION_CONTROL"
F_DIR.mkdir(exist_ok=True)

if RUN_30F:

    # ------------------------------------------------------------
    # 30F.1 Restore the historical held-out archive.
    # ------------------------------------------------------------

    with np.load(
        HELDOUT_FILE,
        allow_pickle=False,
    ) as archive:

        required = {
            "z_base",
            "z_direct_residual_mlp",
            "target_idx",
            "anchor_graph_index",
            "anchor_smiles",
            "motif_names",
            "original_test_row_index",
        }

        assert required <= set(
            archive.files
        )

        heldout_z = np.asarray(
            archive["z_base"],
            dtype=np.float32,
        )

        heldout_final = np.asarray(
            archive["z_direct_residual_mlp"],
            dtype=np.float32,
        )

        heldout_targets = np.asarray(
            archive["target_idx"]
        ).reshape(-1)

        heldout_graph_indices = np.asarray(
            archive["anchor_graph_index"]
        ).reshape(-1)

        heldout_smiles = (
            archive["anchor_smiles"]
            .astype(str)
            .reshape(-1)
        )

        original_test_rows = np.asarray(
            archive["original_test_row_index"]
        ).reshape(-1)

        assert (
            archive["motif_names"]
            .astype(str)
            .tolist()
            == MOTIFS
        )

    assert heldout_z.shape == (50000, 128)
    assert heldout_final.shape == (50000, 128)

    assert len(
        np.unique(original_test_rows)
    ) == 50000

    for idx in range(10):

        assert int(
            (heldout_targets == idx).sum()
        ) == 5000

    # Confirm the currently loaded student reproduces
    # the archived historical held-out endpoints.

    replay_errors = []

    for idx in range(10):

        indices = np.flatnonzero(
            heldout_targets == idx
        )[:100]

        replayed = corrected_latents(
            heldout_z[indices],
            idx,
        )

        difference = (
            replayed
            - heldout_final[indices]
        )

        replay_errors.append({
            "motif":
                MOTIFS[idx],
            "max_absolute_error":
                float(
                    np.abs(difference).max()
                ),
            "rmse":
                float(
                    np.sqrt(
                        np.mean(
                            difference ** 2
                        )
                    )
                ),
        })

        assert np.allclose(
            replayed,
            heldout_final[indices],
            atol=2e-5,
            rtol=1e-5,
        ), (
            "Historical student endpoint replay "
            "failed. Do not continue with a "
            "non-equivalent student."
        )

    save_csv(
        pd.DataFrame(replay_errors),
        F_DIR / "HELDOUT_ENDPOINT_REPLAY.csv",
    )

    print(
        "Historical held-out endpoint replay: PASS"
    )

    # ------------------------------------------------------------
    # 30F.2 Use the same bank-sampling procedure for
    # both partitions when an authenticated test bank exists.
    # ------------------------------------------------------------

    test_target_banks = {}

    if TEST_BANK_PATH is not None:

        test_bank = m25.load_npz(
            TEST_BANK_PATH
        )

        for idx, motif in enumerate(MOTIFS):

            test_target_banks[motif] = (
                motif_prior_module
                .select_target_bank(
                    test_bank,
                    target_index=idx,
                    seed=SEED,
                    max_rows=12000,
                    unique_graphs=True,
                )
            )

        print(
            "Verified test latent bank:",
            TEST_BANK_PATH,
        )

    else:

        print(
            "No independently verified test bank "
            "found in the original freeze manifest."
        )

        print(
            "Using randomly selected historical "
            "held-out starting coordinates instead."
        )

        print(
            "This is a comparison of initialization "
            "protocols, not a pure causal isolation "
            "of training-versus-test membership."
        )

    # ------------------------------------------------------------
    # 30F.3 Prepare fixed initialization samples.
    # ------------------------------------------------------------

    fixed_starts = {}

    selection_records = []

    for idx, motif in enumerate(MOTIFS):

        seed = (
            SEED
            + 3000000
            + idx * 100000
        )

        train_z_parts = []

        # Reuse the Module 30E training-bank starts
        # for directly comparable batches when possible.

        for start in range(
            0,
            INITIALIZATION_PER_MOTIF,
            BATCH_SIZE,
        ):

            batch_seed = (
                SEED
                + 2000000
                + idx * 100000
                + start
            )

            train_z_parts.append(
                sample_training_starts(
                    motif,
                    BATCH_SIZE,
                    batch_seed,
                )
            )

        z_train = np.concatenate(
            train_z_parts,
            axis=0,
        )

        if TEST_BANK_PATH is not None:

            test_z_parts = []

            for start in range(
                0,
                INITIALIZATION_PER_MOTIF,
                BATCH_SIZE,
            ):

                batch_seed = (
                    SEED
                    + 2000000
                    + idx * 100000
                    + start
                )

                rng = np.random.RandomState(
                    batch_seed
                )

                test_z_parts.append(
                    anchor_sampling_module
                    .sample_anchor_latents(
                        setting=anchor_setting,
                        bank=test_target_banks[motif],
                        count=BATCH_SIZE,
                        rng=rng,
                    )
                )

            z_test = np.concatenate(
                test_z_parts,
                axis=0,
            ).astype(np.float32)

        else:

            rng = np.random.RandomState(
                seed
            )

            eligible_indices = np.flatnonzero(
                heldout_targets == idx
            )

            selected_indices = rng.choice(
                eligible_indices,
                INITIALIZATION_PER_MOTIF,
                replace=False,
            )

            z_test = heldout_z[
                selected_indices
            ].copy()

            for attempt_index, j in enumerate(
                selected_indices
            ):

                selection_records.append({
                    "motif":
                        motif,
                    "attempt_index":
                        attempt_index,
                    "heldout_archive_index":
                        int(j),
                    "original_test_row_index":
                        int(
                            original_test_rows[j]
                        ),
                    "anchor_graph_index":
                        int(
                            heldout_graph_indices[j]
                        ),
                    "anchor_smiles":
                        heldout_smiles[j],
                })

        assert z_train.shape == (
            INITIALIZATION_PER_MOTIF,
            128,
        )

        assert z_test.shape == z_train.shape

        fixed_starts[
            ("training_bank", motif)
        ] = z_train

        fixed_starts[
            ("heldout", motif)
        ] = z_test

    if selection_records:

        save_csv(
            pd.DataFrame(selection_records),
            F_DIR
            / "HISTORICAL_HELDOUT_SELECTION.csv",
        )

    # Persist exact starting-coordinate arrays.

    fixed_path = (
        F_DIR / "FIXED_INITIALIZATION_STARTS.npz"
    )

    fixed_arrays = {
        f"{arm}__{motif}":
            z
        for (arm, motif), z in fixed_starts.items()
    }

    if fixed_path.is_file():

        with np.load(
            fixed_path,
            allow_pickle=False,
        ) as old:

            assert set(old.files) == set(
                fixed_arrays
            )

            for key, values in fixed_arrays.items():

                assert np.array_equal(
                    old[key],
                    values,
                )

    else:

        temp = fixed_path.with_name(
            "FIXED_INITIALIZATION_STARTS.tmp.npz"
        )

        np.savez_compressed(
            temp,
            **fixed_arrays,
        )

        temp.replace(fixed_path)

    # ------------------------------------------------------------
    # 30F.4 Identical frozen student, decoder and scoring.
    #
    # Only the starting-coordinate protocol differs.
    # ------------------------------------------------------------

    initialization_frames = []

    for idx, motif in enumerate(MOTIFS):

        for arm in [
            "training_bank",
            "heldout",
        ]:

            z_all = fixed_starts[
                (arm, motif)
            ]

            for start in range(
                0,
                INITIALIZATION_PER_MOTIF,
                BATCH_SIZE,
            ):

                checkpoint = (
                    F_DIR
                    / "batches"
                    / (
                        f"{arm}_{motif}_"
                        f"{start:06d}.csv.gz"
                    )
                )

                z_base = z_all[
                    start:start + BATCH_SIZE
                ]

                z_hash = array_hash(
                    z_base
                )

                if checkpoint.is_file():

                    result = read_csv(
                        checkpoint
                    )

                    assert len(result) == (
                        BATCH_SIZE
                    )

                    assert set(
                        result.z_base_sha256
                    ) == {z_hash}

                else:

                    # Reuse the existing ring-first arm
                    # from 30E if the exact initial
                    # coordinates match.

                    e_checkpoint = (
                        E_DIR
                        / "batches"
                        / (
                            f"{motif}_"
                            f"{start:06d}.csv.gz"
                        )
                    )

                    result = None

                    if (
                        arm == "training_bank"
                        and e_checkpoint.is_file()
                    ):

                        previous = read_csv(
                            e_checkpoint
                        )

                        previous = previous[
                            previous.decoder_arm
                            == "ringfirst"
                        ].copy()

                        if (
                            len(previous)
                            == BATCH_SIZE
                            and set(
                                previous.z_base_sha256
                            ) == {z_hash}
                        ):

                            result = previous

                            result[
                                "reused_module30E"
                            ] = True

                    if result is None:

                        z_final = (
                            corrected_latents(
                                z_base,
                                idx,
                            )
                        )

                        adj, feat = (
                            probability_tensors(
                                z_final,
                                idx,
                            )
                        )

                        outputs = [
                            decode_ringfirst(
                                adj[j],
                                feat[j],
                            )
                            for j in range(
                                BATCH_SIZE
                            )
                        ]

                        raw = [
                            output[0]
                            for output in outputs
                        ]

                        result = screen_raw(
                            raw,
                            motif,
                            idx,
                            "CVAE_MLP",
                        )

                        result[
                            "pre_screen_decoder_status"
                        ] = [
                            output[1]
                            for output in outputs
                        ]

                        result[
                            "z_final_sha256"
                        ] = array_hash(
                            z_final
                        )

                        result[
                            "reused_module30E"
                        ] = False

                    result[
                        "initialization_arm"
                    ] = arm

                    result[
                        "z_base_sha256"
                    ] = z_hash

                    result[
                        "attempt_index"
                    ] = np.arange(
                        start,
                        start + BATCH_SIZE,
                    )

                    save_csv(
                        result,
                        checkpoint,
                    )

                initialization_frames.append(
                    result
                )

                print(
                    arm,
                    "|",
                    motif,
                    "|",
                    start + BATCH_SIZE,
                    "/",
                    INITIALIZATION_PER_MOTIF,
                    flush=True,
                )

    initialization_attempts = pd.concat(
        initialization_frames,
        ignore_index=True,
    )

    assert len(
        initialization_attempts
    ) == (
        2 * 10 * INITIALIZATION_PER_MOTIF
    )

    init_summary = summarize_attempts(
        initialization_attempts,
        "initialization_arm",
    )

    init_overall = pooled_summary(
        init_summary,
        "initialization_arm",
    )

    save_csv(
        initialization_attempts,
        F_DIR
        / "ALL_INITIALIZATION_ATTEMPTS.csv.gz",
    )

    save_csv(
        init_summary,
        F_DIR
        / "PER_MOTIF_INITIALIZATION_SUMMARY.csv",
    )

    save_csv(
        init_overall,
        F_DIR
        / "INITIALIZATION_SUMMARY.csv",
    )

    comparison = (
        init_summary[
            init_summary.initialization_arm
            == "training_bank"
        ].merge(
            init_summary[
                init_summary.initialization_arm
                == "heldout"
            ],
            on="motif",
            suffixes=(
                "_training",
                "_heldout",
            ),
            validate="one_to_one",
        )
    )

    for metric in [
        "validity_pct",
        "motif_compliance_pct",
        "distinct_qualified_yield_pct",
    ]:

        comparison[
            metric + "_training_minus_heldout"
        ] = (
            comparison[
                metric + "_training"
            ]
            - comparison[
                metric + "_heldout"
            ]
        )

    save_csv(
        comparison,
        F_DIR / "INITIALIZATION_COMPARISON.csv",
    )

    print("\nInitialization-control results:")
    print(
        init_overall.to_string(
            index=False
        )
    )

    save_json(
        F_DIR / "MODULE30F_REPORT.json",
        {
            "status":
                "COMPLETE",
            "initialization_design":
                INITIALIZATION_DESIGN,
            "attempts_per_arm":
                INITIALIZATION_PER_MOTIF * 10,
            "historical_endpoint_replay":
                "PASS",
            "same_student":
                True,
            "same_decoder":
                True,
            "same_scoring":
                True,
            "same_bank_sampler":
                TEST_BANK_PATH is not None,
            "pure_initialization_membership_isolation":
                False,
            "interpretation":
                (
                    "Matched train/test bank sampling "
                    "with partition-specific anchor "
                    "distributions."
                    if TEST_BANK_PATH is not None
                    else
                    "Training-bank deployment starts "
                    "versus historical held-out starts; "
                    "sampling-distribution effects are "
                    "not independently isolated."
                ),
            "historical_18_662_pct":
                18.662,
            "historical_26_204667_pct":
                26.204667,
            "historical_results_replaced":
                False,
        },
    )

    print("\nMODULE 30F COMPLETE")

# ================================================================
# 11. COLLECT EXISTING DIAGNOSTIC EVIDENCE
#
# Preserve the original Module 29C/29D results so
# they can be incorporated into the final SI.
# ================================================================

banner(
    "COLLECTING EXISTING GRAPH DiT CONTROL EVIDENCE"
)

EVIDENCE_DIR = OUT / "EXISTING_CONTROL_EVIDENCE"
EVIDENCE_DIR.mkdir(exist_ok=True)

existing_reports = {

    "MODULE29C_REPORT.json": (
        ROOT
        / "MULTIMOTIF_MODULE29C_GRAPHDIT_SAMPLING_V1"
        / "run_20261209_055249"
        / "MODULE29C_REPORT.json"
    ),

    "MODULE29D_REPORT.json": (
        ROOT
        / "MULTIMOTIF_MODULE29D_GRAPHDIT_TIMESTEP_AUDIT_V1"
        / "run_20261209_055759"
        / "MODULE29D_REPORT.json"
    ),

    "TIMESTEP_PREFLIGHT.json": (
        ROOT
        / "MULTIMOTIF_MODULE29D_GRAPHDIT_TIMESTEP_AUDIT_V1"
        / "run_20261209_055759"
        / "TIMESTEP_PREFLIGHT.json"
    ),

    "MODULE29E_REPORT.json": (
        ROOT
        / "MULTIMOTIF_MODULE29E_GRAPHDIT_STRONG_V1"
        / "seed_42"
        / "MODULE29E_REPORT.json"
    ),

    "MODULE28_SOURCE_REFERENCE_AUDIT.json": (
        ROOT
        / "MULTIMOTIF_MODULE28_FINAL_REWARD_EXTENSION"
        / "run_20261208_093732"
        / "SOURCE_REFERENCE_AUDIT.json"
    ),

    "MODULE29G_SCALING_REPORT.json":
        BENCH_REPORT_PATH,

}

evidence_inventory = []

for name, path in existing_reports.items():

    if path.is_file():

        payload = read_json(path)

        save_json(
            EVIDENCE_DIR / name,
            payload,
        )

        evidence_inventory.append({
            "name":
                name,
            "source":
                str(path),
            "sha256":
                sha256_file(path),
        })

    else:

        print(
            "Existing evidence not located:",
            path,
        )

save_json(
    EVIDENCE_DIR / "EVIDENCE_INVENTORY.json",
    evidence_inventory,
)

# ================================================================
# 12. FINAL SCIENTIFIC REPORT
# ================================================================

banner(
    "MODULE 30 — FINAL SCIENTIFIC REPORT"
)

stage_reports = {

    "30A": (
        A_DIR / "MODULE30A_REPORT.json"
    ),

    "30B": (
        B_DIR / "MODULE30B_REPORT.json"
    ),

    "30C": (
        C_DIR / "MODULE30C_REPORT.json"
    ),

    "30D": (
        D_DIR / "MODULE30D_REPORT.json"
    ),

    "30E": (
        E_DIR / "MODULE30E_REPORT.json"
    ),

    "30F": (
        F_DIR / "MODULE30F_REPORT.json"
    ),

}

final_report = {
    "module":
        "30A–30F",
    "original_benchmark_budget":
        BENCHMARK_BUDGET,
    "original_benchmark_attempts":
        50000,
    "original_qualification_modified":
        False,
    "model_retraining_performed":
        False,
    "original_archives_modified":
        False,
    "completed_modules": {},
    "missing_modules": [],
}

for module_name, path in stage_reports.items():

    if path.is_file():

        report = read_json(path)

        assert report["status"] == "COMPLETE"

        final_report[
            "completed_modules"
        ][module_name] = report

        print(
            module_name,
            ": COMPLETE",
        )

    else:

        final_report[
            "missing_modules"
        ].append(
            module_name
        )

        print(
            module_name,
            ": NOT COMPLETED",
        )

final_report["status"] = (

    "COMPLETE"

    if not final_report["missing_modules"]

    else "PARTIAL"

)

save_json(
    OUT / "MODULE30_FINAL_SCIENTIFIC_REPORT.json",
    final_report,
)

# ================================================================
# 13. PRINT ALL MANUSCRIPT-RELEVANT SUMMARY TABLES
# ================================================================

summary_paths = [

    (
        "30A — Canonicalization and exact novelty",
        A_DIR / "NOVELTY_AUDIT_SUMMARY.csv",
    ),

    (
        "30A — Historical Module 21",
        A_DIR / "MODULE21_NOVELTY_SUMMARY.json",
    ),

    (
        "30B — Chemical quality",
        B_DIR / "OVERALL_CHEMICAL_SUMMARY.csv",
    ),

    (
        "30B — Figure 5 chemical audit",
        B_DIR / "FIGURE5_CHEMISTRY_AUDIT.csv",
    ),

    (
        "30C — Graph DiT failure modes",
        C_DIR / "OVERALL_FAILURE_SUMMARY.csv",
    ),

    (
        "30D — Final-model guidance",
        D_DIR / "GUIDANCE_SUMMARY.csv",
    ),

    (
        "30E — Decoder ablation",
        E_DIR / "DECODER_SUMMARY.csv",
    ),

    (
        "30F — Initialization control",
        F_DIR / "INITIALIZATION_SUMMARY.csv",
    ),

]

report_lines = []

for title, path in summary_paths:

    if not path.is_file():
        continue

    banner(title)

    if path.suffix == ".json":

        content = json.dumps(
            read_json(path),
            indent=2,
        )

    else:

        content = read_csv(
            path
        ).to_string(index=False)

    print(content)

    report_lines.extend([
        "=" * 80,
        title,
        "=" * 80,
        content,
        "",
    ])

REPORT_TEXT = (
    OUT / "MANUSCRIPT_RESULTS_SUMMARY.txt"
)

REPORT_TEXT.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

# ================================================================
# 14. CREATE A COMPACT MANUSCRIPT EVIDENCE PACKAGE
#
# All attempt-level archives remain on Drive.
# Exclude duplicated intermediate chunks from ZIP.
# ================================================================

ZIP_PATH = (
    ROOT / "MODULE30A_30F_FINAL_RESULTS.zip"
)

excluded_directories = {

    "batches",
    "attempt_groups",
    "chemistry_chunks",
    "similarity_chunks",

}

package_files = []

for path in sorted(OUT.rglob("*")):

    if not path.is_file():
        continue

    relative = path.relative_to(OUT)

    if any(
        component in excluded_directories
        for component in relative.parts
    ):

        continue

    if path.name.endswith(".tmp"):
        continue

    package_files.append(path)

inventory = []

for path in package_files:

    inventory.append({
        "file":
            str(path.relative_to(OUT)),
        "size_bytes":
            path.stat().st_size,
        "sha256":
            sha256_file(path),
    })

save_json(
    OUT / "FINAL_ARTIFACT_MANIFEST.json",
    inventory,
)

package_files.append(
    OUT / "FINAL_ARTIFACT_MANIFEST.json"
)

temporary_zip = ZIP_PATH.with_name(
    ZIP_PATH.name + ".tmp"
)

with zipfile.ZipFile(
    temporary_zip,
    "w",
    compression=zipfile.ZIP_DEFLATED,
) as archive:

    for path in package_files:

        archive.write(
            path,
            arcname=str(
                path.relative_to(OUT)
            ),
        )

temporary_zip.replace(
    ZIP_PATH
)

with zipfile.ZipFile(
    ZIP_PATH,
    "r",
) as archive:

    assert archive.testzip() is None

# ================================================================
# 15. FINAL STATUS
# ================================================================

banner("FINAL VALIDATION STATUS")

print(
    "Overall status:",
    final_report["status"],
)

print(
    "Completed modules:",
    list(
        final_report[
            "completed_modules"
        ]
    ),
)

print(
    "Missing modules:",
    final_report[
        "missing_modules"
    ],
)

print("\nScientific results:")
print(OUT)

print("\nCompact text report:")
print(REPORT_TEXT)

print("\nFinal evidence package:")
print(ZIP_PATH)

print(
    "\nZIP size:",
    round(
        ZIP_PATH.stat().st_size / 1024**2,
        2,
    ),
    "MB",
)

print("\nOriginal manuscript results preserved.")
print("No model retraining.")
print("No original experimental files modified.")
print("No retrospective selection of the best benchmark.")
print("Secondary chemical screening reported separately.")

from google.colab import files

files.download(
    str(ZIP_PATH)
)
