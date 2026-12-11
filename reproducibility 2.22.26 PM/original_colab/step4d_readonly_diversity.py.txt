
# ============================================================================
# STEP 4D V2 — READ-ONLY HELD-OUT DIVERSITY / AMORTIZATION AUDIT
# SINGLE GOOGLE COLAB CELL
# No model training, new decoding, retuning, or ChEMBL access.
# ============================================================================

from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd

from google.colab import drive
from IPython.display import display


# ============================================================================
# 1. PATHS AND ORIGINAL LOCKS
# ============================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

if not ROOT.is_dir():
    drive.mount("/content/drive")

D = ROOT / "MULTIMOTIF_STEP4D_OXO_THIO_MODULE21_ALIGNED_V2"
C = ROOT / "MULTIMOTIF_STEP4C_OXO_THIO_MODULE14_ALIGNED_V2"

OUT = ROOT / "MULTIMOTIF_STEP4D_V2_READONLY_DIVERSITY_AUDIT_V1"
OUT.mkdir(parents=True, exist_ok=True)

RAW = D / "STEP4D_ZINC_HELDOUT_MATCHED_ATTEMPTS.csv.gz"
PER = D / "STEP4D_ZINC_HELDOUT_METHOD_TARGET.csv"
OVER = D / "STEP4D_ZINC_HELDOUT_METHOD_OVERALL.csv"
LOCK = D / "STEP4D_STUDENT_PRETEST_LOCK.json"
TLOCK = C / "STEP4C_TEACHER_PRETEST_LOCK.json"
SUMMARY = D / "STEP4D_FINAL_SUMMARY.json"

for path in [RAW, PER, OVER, LOCK, TLOCK, SUMMARY]:
    assert path.is_file(), f"Missing frozen source: {path}"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**22), b""):
            h.update(block)
    return h.hexdigest()


def atomic_csv(frame, path):
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(
            obj, indent=2, sort_keys=True, allow_nan=False
        ) + "\n"
    )
    os.replace(tmp, path)


summary = json.loads(SUMMARY.read_text())
assert summary["status"] == "COMPLETE_ZINC_HELDOUT_TEST"

pretest = json.loads(LOCK.read_text())

assert pretest["4C_teacher_lock_sha256"] == sha(TLOCK)
assert summary["student_pretest_lock_sha"] == sha(LOCK)


# ============================================================================
# 2. REQUIRED METHODS AND TARGETS
# ============================================================================

METHODS = (
    "baseline_bank_std_jitter",
    "surrogate_optimized_teacher",
    "direct_residual_mlp",
    "within_target_shuffled_mlp",
    "target_mean_residual_control",
    "random_norm_matched_7101",
    "random_norm_matched_7102",
    "random_norm_matched_7103",
)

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


# ============================================================================
# 3. READ ORIGINAL HELD-OUT OUTPUTS
# ============================================================================

raw = pd.read_csv(
    RAW,
    compression="gzip",
    keep_default_na=False,
    dtype={
        "smiles": str,
        "scaffold": str,
        "method": str,
        "target": str,
    },
)

per_saved = pd.read_csv(PER)
over_saved = pd.read_csv(OVER)

required = {
    "method",
    "target",
    "target_idx",
    "anchor_graph_index",
    "attempt_idx",
    "smiles",
    "scaffold",
    "valid",
    "tier1",
    "tier3",
}

assert required.issubset(raw.columns), (
    f"Missing columns: {required - set(raw.columns)}"
)

assert len(raw) == 8 * 10 * 5000
assert set(raw.method) == set(METHODS)

for column in (
    "valid",
    "tier1",
    "tier3",
    "target_idx",
    "anchor_graph_index",
    "attempt_idx",
):
    raw[column] = pd.to_numeric(
        raw[column], errors="raise"
    ).astype(np.int64)

assert (raw.tier3 <= raw.tier1).all()
assert (raw.tier1 <= raw.valid).all()

assert raw.groupby(
    ["method", "target_idx"]
).size().eq(5000).all()

assert raw.groupby(
    "target_idx"
).target.nunique().eq(1).all()

assert all(
    raw.loc[
        raw.target_idx == j, "target"
    ].iloc[0] == TARGETS[j]
    for j in range(10)
)


# ============================================================================
# 4. VERIFY IDENTICAL MATCHED ANCHORS
# ============================================================================

reference = (
    raw.loc[raw.method == METHODS[0]]
    .sort_values("attempt_idx")[
        ["attempt_idx", "target_idx", "anchor_graph_index"]
    ]
    .reset_index(drop=True)
)

assert np.array_equal(
    reference.attempt_idx.to_numpy(),
    np.arange(50000),
)

for method in METHODS:
    block = (
        raw.loc[raw.method == method]
        .sort_values("attempt_idx")
        .reset_index(drop=True)
    )

    assert block[
        ["attempt_idx", "target_idx", "anchor_graph_index"]
    ].equals(reference), method

print("Matched-anchor identities verified for all eight methods.")


# ============================================================================
# 5. RECOMPUTE RAW AND UNIQUE TIER-3, PER TARGET
# ============================================================================

rows = []
sets = {}

for (method, target), frame in raw.groupby(
    ["method", "target"], sort=False
):
    strict = frame.loc[frame.tier3 == 1]

    assert strict.smiles.ne("").all(), (
        f"Empty successful SMILES: {method}/{target}"
    )

    unique = strict.smiles.nunique()

    typed_scaffolds = strict.loc[
        strict.scaffold.ne(""), "scaffold"
    ].nunique()

    n = len(frame)
    anchor_n = frame.anchor_graph_index.nunique()

    sets[(method, target)] = set(strict.smiles)

    rows.append({
        "method": method,
        "target": target,
        "n_attempts": n,
        "independent_anchor_n": int(anchor_n),
        "valid_pct": 100 * frame.valid.mean(),
        "requested_motif_pct": 100 * frame.tier1.mean(),
        "raw_tier3_n": int(len(strict)),
        "raw_tier3_pct": 100 * len(strict) / n,
        "unique_tier3_n": int(unique),
        "unique_tier3_pct": 100 * unique / n,
        "repeated_success_n": int(len(strict) - unique),
        "distinct_per_success_pct": (
            100 * unique / len(strict) if len(strict) else 0.0
        ),
        "typed_tier3_scaffolds_n": int(typed_scaffolds),
    })


per = pd.DataFrame(rows)

per["target_idx"] = per.target.map(
    {t: j for j, t in enumerate(TARGETS)}
)

per = per.sort_values(
    ["method", "target_idx"]
).reset_index(drop=True)


# ============================================================================
# 6. RECONCILE AGAINST ORIGINAL STEP 4D RESULTS
# ============================================================================

for _, p in per.iterrows():
    s = per_saved[
        (per_saved.method == p["method"])
        & (per_saved.target == p["target"])
    ]

    assert len(s) == 1

    assert int(s.unique_tier3.iloc[0]) == p.unique_tier3_n
    assert int(s.raw_tier3.iloc[0]) == p.raw_tier3_n

print("Per-target Tier-3 results independently reconciled.")


# ============================================================================
# 7. RAW SUCCESS, DISTINCT-MOLECULE AND SCAFFOLD ANALYSIS
# ============================================================================

combined = []

for method, frame in per.groupby("method"):
    hits = raw[
        (raw.method == method)
        & (raw.tier3 == 1)
    ]

    combined.append({
        "method": method,
        "attempts": int(frame.n_attempts.sum()),
        "raw_tier3_n": int(frame.raw_tier3_n.sum()),
        "unique_tier3_target_sum": int(
            frame.unique_tier3_n.sum()
        ),
        "unique_tier3_target_macro_pct": float(
            frame.unique_tier3_pct.mean()
        ),
        "distinct_per_raw_success_pct": (
            100 * frame.unique_tier3_n.sum()
            / max(1, frame.raw_tier3_n.sum())
        ),
        "global_unique_tier3_smiles_n": int(
            hits.smiles.nunique()
        ),
        "global_unique_tier3_typed_scaffolds_n": int(
            hits.loc[
                hits.scaffold.ne(""), "scaffold"
            ].nunique()
        ),
    })

overall = pd.DataFrame(combined).sort_values(
    "unique_tier3_target_sum",
    ascending=False,
)

for _, p in overall.iterrows():
    s = over_saved[
        over_saved.method == p.method
    ]

    assert len(s) == 1
    assert int(s.unique_tier3.iloc[0]) == p.unique_tier3_target_sum
    assert int(s.raw_tier3.iloc[0]) == p.raw_tier3_n


# ============================================================================
# 8. EXCLUSIVE UNIQUE MOLECULES: STUDENT VS NEGATIVE CONTROLS
# ============================================================================

comparisons = [
    ("direct_residual_mlp", "baseline_bank_std_jitter"),
    ("direct_residual_mlp", "within_target_shuffled_mlp"),
    ("direct_residual_mlp", "target_mean_residual_control"),
    ("direct_residual_mlp", "surrogate_optimized_teacher"),
    ("direct_residual_mlp", "random_norm_matched_7101"),
    ("direct_residual_mlp", "random_norm_matched_7102"),
    ("direct_residual_mlp", "random_norm_matched_7103"),
    ("surrogate_optimized_teacher", "random_norm_matched_7101"),
    ("surrogate_optimized_teacher", "random_norm_matched_7102"),
    ("surrogate_optimized_teacher", "random_norm_matched_7103"),
]

exclusive = []

for a, b in comparisons:
    for target in TARGETS:
        aa = sets[(a, target)]
        bb = sets[(b, target)]

        exclusive.append({
            "method": a,
            "reference": b,
            "target": target,
            "method_unique_n": len(aa),
            "reference_unique_n": len(bb),
            "both_unique_n": len(aa & bb),
            "only_method_n": len(aa - bb),
            "only_reference_n": len(bb - aa),
            "difference_unique_pp": (
                100 * (len(aa) - len(bb)) / 5000
            ),
        })

exclusive = pd.DataFrame(exclusive)


# ============================================================================
# 9. EXACT STUDENT / TEACHER VS RANDOM DIFFERENCE
# ============================================================================

random_names = [
    "random_norm_matched_7101",
    "random_norm_matched_7102",
    "random_norm_matched_7103",
]

indexed = overall.set_index("method")

mean_random = indexed.loc[
    random_names,
    "unique_tier3_target_sum",
].mean()

student_minus_random = (
    100
    * (
        indexed.loc[
            "direct_residual_mlp",
            "unique_tier3_target_sum",
        ]
        - mean_random
    )
    / 50000
)

teacher_minus_random = (
    100
    * (
        indexed.loc[
            "surrogate_optimized_teacher",
            "unique_tier3_target_sum",
        ]
        - mean_random
    )
    / 50000
)


# ============================================================================
# 10. SAVE READ-ONLY POST-HOC REPORT
# ============================================================================

atomic_csv(
    per.drop(columns="target_idx"),
    OUT / "READONLY_PER_TARGET_DIVERSITY.csv",
)

atomic_csv(
    overall,
    OUT / "READONLY_OVERALL_DIVERSITY.csv",
)

atomic_csv(
    exclusive,
    OUT / "READONLY_EXCLUSIVE_MOLECULE_COMPARISONS.csv",
)

report = {
    "status": "COMPLETE_READONLY_POST_HOC_AUDIT",
    "raw_data_sha256": sha(RAW),
    "student_pretest_lock_sha256": sha(LOCK),
    "test_summary_sha256": sha(SUMMARY),
    "heldout_test_reused_only_for_descriptive_reporting": True,
    "training_or_model_selection_performed": False,
    "new_decode_performed": False,
    "chembl_accessed": False,
    "n_methods": 8,
    "attempts_per_method": 50000,
    "student_minus_random_mean_unique_tier3_pp": float(
        student_minus_random
    ),
    "teacher_minus_random_mean_unique_tier3_pp": float(
        teacher_minus_random
    ),
    "interpretation_limitations": [
        "Unique Tier-3 is deduplicated per method and motif.",
        "Global unique molecules are a separate endpoint.",
        "The ten motif targets are related.",
        "This is descriptive analysis of an already-opened ZINC test.",
        "Three random seeds are not a precise null distribution.",
        "Repeated source anchors reduce effective independence.",
        "No post-hoc model retuning is permitted.",
    ],
}

atomic_json(
    report,
    OUT / "READONLY_REPORT.json",
)


# ============================================================================
# 11. DISPLAY RESULTS
# ============================================================================

print("\n=== PRIMARY ENDPOINT RECONCILED ===")

display(
    overall[
        [
            "method",
            "attempts",
            "raw_tier3_n",
            "unique_tier3_target_sum",
            "unique_tier3_target_macro_pct",
            "distinct_per_raw_success_pct",
            "global_unique_tier3_smiles_n",
            "global_unique_tier3_typed_scaffolds_n",
        ]
    ]
)

print("\n=== PER-TARGET DIVERSITY ===")

display(
    per[
        [
            "method",
            "target",
            "independent_anchor_n",
            "raw_tier3_pct",
            "unique_tier3_pct",
            "distinct_per_success_pct",
            "typed_tier3_scaffolds_n",
        ]
    ]
)

print("\n=== EXCLUSIVE SUCCESSFUL MOLECULES ===")

display(
    exclusive.groupby(
        ["method", "reference"],
        as_index=False,
    )[
        [
            "only_method_n",
            "only_reference_n",
            "difference_unique_pp",
        ]
    ].sum()
)

print(
    "\nStudent - mean random unique Tier-3 (pp):",
    round(student_minus_random, 5),
)

print(
    "Teacher - mean random unique Tier-3 (pp):",
    round(teacher_minus_random, 5),
)

print(
    "\nFrozen inputs untouched. "
    "No retraining, model selection, or ChEMBL use."
)

print("REPORT DIRECTORY:", OUT)
