
# ============================================================================
# STEP 3 — OPTIMIZER-DISTILLATION CHEMICAL ABLATION
# Complete Google Colab cell
#
# Frozen components:
#   - Original CVAE checkpoint
#   - Original ring-first decoder
#   - Original molecular scoring definitions
#   - Original 50,000 held-out latent anchors
#
# New chemical evaluations:
#   1. Shuffled-label residual MLP
#   2. Target-mean residual control
#
# Existing locked chemical evaluations:
#   3. Unoptimized bank jitter
#   4. Original direct residual MLP
#   5. Optimization teacher
#   6. Residual CFM
#
# All new experimental logic executes in this cell.
# Existing project modules provide the frozen decoder implementation.
# ============================================================================

import os
import sys
import json
import gzip
import hashlib
import itertools
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from IPython.display import display
from google.colab import drive


# ============================================================================
# 1. GOOGLE DRIVE AND EXPERIMENT CONFIGURATION
# ============================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

if not ROOT.is_dir():
    drive.mount("/content/drive")

assert ROOT.is_dir(), f"Project unavailable: {ROOT}"

assert torch.cuda.is_available(), (
    "Enable GPU in Colab runtime settings."
)

DEVICE = torch.device("cuda")

OUT = ROOT / (
    "MULTIMOTIF_STEP3_SHUFFLED_DECODER_"
    "CHEMICAL_ABLATION_V1"
)

OUT.mkdir(parents=True, exist_ok=True)

MOD21 = (
    ROOT
    / "MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1"
    / "seed_42"
)

STEP2 = (
    ROOT
    / "MULTIMOTIF_STEP2_OPTIMIZER_DISTILLATION_ABLATION_V1"
)

ORIGINAL = (
    MOD21 / "MODULE21_TEST_ALL_METHODS_MATCHED_ATTEMPTS.csv.gz"
)

ORIGINAL_LAT = (
    MOD21 / "MODULE21_FINAL_HELDOUT_LATENTS.npz"
)

SHUFFLED_LAT = (
    STEP2 / "STEP2_SHUFFLED_CONTROL_TEST_LATENTS.npz"
)

MANIFEST = MOD21 / "MODULE21_MANIFEST.json"

CHECKPOINT = (
    ROOT
    / "MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1"
    / "seed_42"
    / "model_checkpoints"
    / "cvae_only_best_validation_checkpoint.pt"
)

# Use original frozen scientific decoder library.
# No separate experimental Python script is executed.

PKGSRC = ROOT / "MULTIMOTIF_GENERATOR_PACKAGE" / "src"

assert PKGSRC.is_dir(), (
    f"Frozen decoder package missing: {PKGSRC}"
)

sys.path.insert(0, str(PKGSRC))

try:
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import Descriptors, QED, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "rdkit"
    ])

    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import Descriptors, QED, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

from multimotif_generator import (
    cvae_model,
    patched_decoder,
    decoder_calibration,
    preprocessing,
)

RDLogger.DisableLog("rdApp.*")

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

ATOMS = (
    "PAD", "C", "N", "O", "S", "F",
    "Cl", "Br", "I", "P", "B", "Si", "UNK"
)

BASE = "baseline_bank_std_jitter"
MLP = "direct_residual_mlp"
TEACH = "optimized_bank_jitter_teacher"
CFM = "residual_cfm_student"

SHUFF = "within_target_shuffled_mlp"
MEAN = "target_mean_residual_control"

NEW_METHODS = (SHUFF, MEAN)

ROWS_PER_TARGET = 5000

# Each completed 250-row chunk is separately saved.
CHUNK_SIZE = 250
DECODE_BATCH = 125

BOOTSTRAPS = 20000

EXPECTED_CHEM = {
    BASE: 8719,
    MLP: 9331,
    TEACH: 9296,
    CFM: 9089,
}


# ============================================================================
# 2. SAFE FILE OPERATIONS AND SOURCE INTEGRITY
# ============================================================================

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(4 * 1024 * 1024), b""
        ):
            h.update(b)

    return h.hexdigest()


def atomic_json(data, path):
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            data, indent=2, allow_nan=False
        ) + "\n"
    )

    os.replace(tmp, path)


def atomic_csv(df, path, compress=False):
    tmp = path.with_name(path.name + ".tmp")

    df.to_csv(
        tmp,
        index=False,
        compression="gzip" if compress else None,
    )

    os.replace(tmp, path)


man = json.loads(MANIFEST.read_text())

assert man["status"] == "PASS"

SRC_GRAPH = Path(
    man["input_files"]["graph_npz"]["path"]
)

DECODER_JSON = Path(
    man["input_files"]["decoder_config"]["path"]
)

for path in (
    ORIGINAL,
    ORIGINAL_LAT,
    SHUFFLED_LAT,
    CHECKPOINT,
    SRC_GRAPH,
    DECODER_JSON,
    MANIFEST,
):
    assert path.is_file(), f"Missing source file: {path}"

# Original scientific identities must remain unchanged.

for path, expected in [
    (
        ORIGINAL,
        man["outputs"][
            "MODULE21_TEST_ALL_METHODS_MATCHED_ATTEMPTS.csv.gz"
        ],
    ),
    (
        ORIGINAL_LAT,
        man["outputs"][
            "MODULE21_FINAL_HELDOUT_LATENTS.npz"
        ],
    ),
    (
        SRC_GRAPH,
        man["input_files"]["graph_npz"]["sha256"],
    ),
    (
        DECODER_JSON,
        man["input_files"]["decoder_config"]["sha256"],
    ),
    (
        CHECKPOINT,
        "9964de394e84b996718c18e7c1105c4c8c0a64de59d8d381715278559075202c",
    ),
]:
    assert sha256(path) == expected, (
        f"FROZEN FILE HASH MISMATCH: {path}"
    )

selected = json.loads(
    DECODER_JSON.read_text()
)["selected_setting"]

assert selected == {
    "threshold": 0.5,
    "decode_mode": "patched_arom1_ringfirst",
    "budget_mode": "atom_count",
    "budget_multiplier": 1.0,
}

assert tuple(preprocessing.MOTIF_NAMES) == MOTIFS
assert tuple(patched_decoder.MOTIF_NAMES) == MOTIFS


# ============================================================================
# 3. LOCK THE NEW EXPERIMENTAL PROTOCOL
# ============================================================================

provenance = {
    "protocol": "Step3 matched-anchors chemical negative control v1",
    "original_module21_attempts_sha256": sha256(ORIGINAL),
    "original_module21_latents_sha256": sha256(ORIGINAL_LAT),
    "step2_shuffled_latents_sha256": sha256(SHUFFLED_LAT),
    "cvae_checkpoint_sha256": sha256(CHECKPOINT),
    "source_graph_sha256": sha256(SRC_GRAPH),
    "selected_decoder_config_sha256": sha256(DECODER_JSON),

    "frozen_library_sha256": {
        name: sha256(Path(module.__file__))
        for name, module in [
            ("cvae_model", cvae_model),
            ("patched_decoder", patched_decoder),
            ("decoder_calibration", decoder_calibration),
            ("preprocessing", preprocessing),
        ]
    },

    "motifs": list(MOTIFS),
    "attempts_per_target": ROWS_PER_TARGET,
    "chunk_size": CHUNK_SIZE,
    "decode_batch": DECODE_BATCH,

    "methods_to_decode": list(NEW_METHODS),

    "existing_original_methods": [
        BASE, MLP, TEACH, CFM
    ],

    "uniqueness": (
        "Within method and motif, exact canonical SMILES"
    ),

    "strict_tier3": (
        "Requested motif AND novel vs source AND "
        "Rule-of-Five AND QED >= 0.25"
    ),

    "note": (
        "Single frozen CVAE and original MLP; "
        "new shuffled-label student is seed 42 only."
    ),
}

fingerprint = hashlib.sha256(
    json.dumps(
        provenance, sort_keys=True
    ).encode()
).hexdigest()

protocol_path = OUT / "PROTOCOL_LOCK.json"

if protocol_path.is_file():

    previous = json.loads(
        protocol_path.read_text()
    )

    assert previous == {
        "fingerprint": fingerprint,
        **provenance,
    }, "Protocol/source drift: choose a NEW output directory."

else:

    atomic_json(
        {
            "fingerprint": fingerprint,
            **provenance,
        },
        protocol_path,
    )


# ============================================================================
# 4. LOAD MATCHED HELD-OUT LATENT ARRAYS
# ============================================================================

with np.load(
    ORIGINAL_LAT,
    allow_pickle=False
) as d:

    ref = {
        key: d[key].copy()
        for key in (
            "original_test_row_index",
            "z_base",
            "z_teacher",
            "z_target_mean_residual",
            "z_direct_residual_mlp",
            "target_idx",
            "anchor_graph_index",
            "anchor_molecule_id",
            "anchor_smiles",
            "motif_names",
        )
    }

with np.load(
    SHUFFLED_LAT,
    allow_pickle=False
) as d:

    shuf = {
        key: d[key].copy()
        for key in (
            "z_base",
            "z_teacher",
            "target_idx",
            "predicted_z_optimized",
            "anchor_graph_index",
            "motif_names",
        )
    }

for key in (
    "z_base",
    "z_teacher",
    "target_idx",
    "anchor_graph_index",
):

    assert np.array_equal(
        ref[key],
        shuf[key],
    ), f"UNMATCHED TEST ANCHORS: {key}"

assert tuple(
    ref["motif_names"].astype(str)
) == MOTIFS

assert tuple(
    shuf["motif_names"].astype(str)
) == MOTIFS

assert np.array_equal(
    ref["original_test_row_index"],
    np.arange(50000),
)

assert len(ref["z_base"]) == 50000
assert len(shuf["predicted_z_optimized"]) == 50000

assert ref["z_base"].shape == (50000, 128)

for target_idx in range(10):

    assert (
        ref["target_idx"] == target_idx
    ).sum() == ROWS_PER_TARGET

Z = {
    SHUFF: shuf["predicted_z_optimized"],
    MEAN: ref["z_target_mean_residual"],
}

assert all(
    np.isfinite(z).all() and z.shape == (50000, 128)
    for z in Z.values()
)

print("PASS: 50,000 original locked-test anchors")
print("PASS: shuffled and original anchor identity")
print("PASS: ten motifs, 5,000 matched attempts each")


# ============================================================================
# 5. LOAD THE ORIGINAL FROZEN CVAE
# ============================================================================

ck = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

cfg = cvae_model.CVAEConfig()

cvae = (
    cvae_model.OriginalCVAEOnlyBundle(cfg)
    .to(DEVICE)
    .eval()
)

cvae.load_state_dict(
    ck["model_state_dict"],
    strict=True,
)

expected_architecture = (
    "8931d4cf7bd4fb8ed2727e22e9760e52c5353056caa179f9004f3a8c89bffd2d"
)

assert (
    cvae_model.architecture_sha256(cvae, cfg)
    == expected_architecture
)

assert sum(
    p.numel() for p in cvae.parameters()
) == 8865769

for parameter in cvae.parameters():
    parameter.requires_grad_(False)

print("Frozen CVAE verified.")
print("GPU:", torch.cuda.get_device_name(0))
print("RDKit:", rdBase.rdkitVersion)


# ============================================================================
# 6. ORIGINAL SOURCE-NOVELTY REFERENCE
# ============================================================================

with np.load(
    SRC_GRAPH,
    allow_pickle=False
) as d:

    assert tuple(
        d["motif_names"].astype(str)
    ) == MOTIFS

    assert tuple(
        d["atom_types"].astype(str)
    ) == ATOMS

    source_smiles = set(
        d["graph_key_smiles"].astype(str).tolist()
    )

scaf_cache = OUT / "SOURCE_SCAFFOLDS.txt.gz"
scaf_meta = OUT / "SOURCE_SCAFFOLDS.meta.json"

cache_valid = (
    scaf_cache.is_file()
    and scaf_meta.is_file()
    and json.loads(
        scaf_meta.read_text()
    ).get("source_graph_sha256") == sha256(SRC_GRAPH)
)

if cache_valid:

    with gzip.open(scaf_cache, "rt") as f:
        source_scaf = set(
            line.strip()
            for line in f
            if line.strip()
        )

else:

    source_scaf = set()

    for n, smiles in enumerate(source_smiles):

        molecule = Chem.MolFromSmiles(smiles)

        if molecule is None:
            continue

        scaffold = MurckoScaffold.GetScaffoldForMol(
            molecule
        )

        if (
            scaffold is not None
            and scaffold.GetNumAtoms()
        ):

            source_scaf.add(
                Chem.MolToSmiles(
                    scaffold,
                    canonical=True,
                    isomericSmiles=False,
                )
            )

        if n and n % 20000 == 0:

            print(
                "Source scaffolds:",
                n,
                "/",
                len(source_smiles),
                flush=True,
            )

    temp = scaf_cache.with_name(
        scaf_cache.name + ".tmp"
    )

    with gzip.open(temp, "wt") as f:

        for smiles in sorted(source_scaf):
            f.write(smiles + "\n")

    os.replace(temp, scaf_cache)

    atomic_json(
        {
            "source_graph_sha256": sha256(SRC_GRAPH),
            "source_n": len(source_smiles),
            "scaffold_n": len(source_scaf),
        },
        scaf_meta,
    )

print(
    "Frozen novelty reference:",
    len(source_smiles),
    "molecules;",
    len(source_scaf),
    "scaffolds",
)


# ============================================================================
# 7. ORIGINAL MOLECULAR SCORING DEFINITIONS
# ============================================================================

def scaffold_smiles(molecule):

    try:

        scaffold = MurckoScaffold.GetScaffoldForMol(
            molecule
        )

        if (
            scaffold is not None
            and scaffold.GetNumAtoms()
        ):

            return Chem.MolToSmiles(
                scaffold,
                canonical=True,
                isomericSmiles=False,
            )

    except Exception:
        pass

    return ""


def invalid(reason):

    return {
        "decode_reason": str(reason),
        "smiles": "",
        "scaffold": "",
        "valid": 0.0,
        "tier1": 0.0,
        "novel": 0.0,
        "quality": 0.0,
        "scaffold_novel": 0.0,
        "tier3": 0.0,
        "MW": np.nan,
        "LogP": np.nan,
        "HBD": np.nan,
        "HBA": np.nan,
        "qed": 0.0,
    }


def score(molecule, reason, target):

    if molecule is None:
        return invalid(reason)

    smiles = patched_decoder.canonical_decoded_smiles(
        molecule
    )

    if not smiles:
        return invalid("canonicalization_failed")

    parsed = Chem.MolFromSmiles(smiles)

    if parsed is None:
        return invalid("canonical_parse_failed")

    standardized, status, _ = (
        preprocessing.standardize_mol(
            parsed,
            "cleanup_parent_uncharge",
        )
    )

    if standardized is None or status != "ok":

        return invalid(
            "standardization_" + str(status)
        )

    try:

        descriptors = {
            "MW": float(Descriptors.MolWt(standardized)),
            "LogP": float(Descriptors.MolLogP(standardized)),
            "HBD": float(
                rdMolDescriptors.CalcNumHBD(standardized)
            ),
            "HBA": float(
                rdMolDescriptors.CalcNumHBA(standardized)
            ),
            "qed": float(QED.qed(standardized)),
        }

        labels = preprocessing.motif_labels_from_summary(
            preprocessing.motif_summary_from_mol(
                standardized
            )
        )

        target_hit = bool(labels[target])

    except Exception:
        return invalid("descriptor_or_motif_error")

    scaffold = scaffold_smiles(standardized)

    novel = smiles not in source_smiles

    quality = (
        descriptors["MW"] <= 500
        and descriptors["LogP"] <= 5
        and descriptors["HBD"] <= 5
        and descriptors["HBA"] <= 10
        and descriptors["qed"] >= 0.25
    )

    tier3 = target_hit and novel and quality

    return {
        "decode_reason": str(reason),
        "smiles": smiles,
        "scaffold": scaffold,
        "valid": 1.0,
        "tier1": float(target_hit),
        "novel": float(novel),
        "quality": float(quality),
        "scaffold_novel": float(
            bool(scaffold)
            and scaffold not in source_scaf
        ),
        "tier3": float(tier3),
        **descriptors,
    }


# ============================================================================
# 8. FROZEN CVAE INFERENCE AND DECODING
# ============================================================================

patch_cfg = patched_decoder.PatchedDecoderConfig(
    threshold=0.5
)


def decode_block(z, indices, method):

    assert len(z) == len(indices)

    rows = []

    for start in range(
        0, len(indices), DECODE_BATCH
    ):

        end = min(
            len(indices),
            start + DECODE_BATCH,
        )

        batch_indices = indices[start:end]

        target_ids = ref["target_idx"][
            batch_indices
        ]

        conditions = np.zeros(
            (len(target_ids), 10),
            dtype=np.float32,
        )

        conditions[
            np.arange(len(target_ids)),
            target_ids,
        ] = 1.0

        with torch.inference_mode():

            adjacency_logits, feature_logits = (
                cvae.decoder(
                    torch.from_numpy(
                        np.ascontiguousarray(z[start:end])
                    ).to(DEVICE),

                    torch.from_numpy(
                        conditions
                    ).to(DEVICE),
                )
            )

            adjacency_probability = torch.softmax(
                adjacency_logits,
                dim=-1,
            ).cpu().numpy()

            feature_probability = torch.softmax(
                feature_logits,
                dim=-1,
            ).cpu().numpy()

        for i, global_i in enumerate(batch_indices):

            budget = decoder_calibration.estimate_bond_budget(
                mode="atom_count",
                multiplier=1.0,
                adjacency_probability=adjacency_probability[i],
                feature_probability=feature_probability[i],
                threshold=0.5,
                pad_index=0,
                unknown_index=12,
            )

            molecule, reason, _, stats = (
                decoder_calibration.decode_graph_probabilities_with_budget(
                    adjacency_probability[i],
                    feature_probability[i],
                    mode="patched_arom1_ringfirst",
                    atom_types=ATOMS,
                    bond_budget_k=budget,
                    pad_index=0,
                    unknown_index=12,
                    true_edges=None,
                    config=patch_cfg,
                )
            )

            target_name = MOTIFS[
                int(target_ids[i])
            ]

            result = score(
                molecule,
                reason,
                target_name,
            )

            rows.append({
                "row_index": int(
                    ref["original_test_row_index"][global_i]
                ),
                "split": "test",
                "method": method,
                "target": target_name,
                "target_idx": int(target_ids[i]),

                "anchor_graph_index": int(
                    ref["anchor_graph_index"][global_i]
                ),

                "anchor_molecule_id": str(
                    ref["anchor_molecule_id"][global_i]
                ),

                "anchor_smiles": str(
                    ref["anchor_smiles"][global_i]
                ),

                "decode_budget_k": int(
                    stats.get("budget_k", -1)
                ),

                "decode_selected_bond_count": int(
                    stats.get(
                        "selected_bond_count", 0
                    )
                ),

                **result,
            })

    return pd.DataFrame(rows)


# ============================================================================
# 9. VERIFY ORIGINAL CHEMICAL RECORDS AND DECODER CONSISTENCY
# ============================================================================

original = pd.read_csv(ORIGINAL)

assert len(original) == 200000

assert set(original.method) == set(
    EXPECTED_CHEM
)

for method, expected_count in EXPECTED_CHEM.items():

    subset = original[
        original.method == method
    ]

    assert len(subset) == 50000

    assert int(
        subset["unique_tier3"].sum()
    ) == expected_count

original["row_index"] = original[
    "row_index"
].astype(int)

# Reproduce 200 original baseline molecules before accepting
# the new decoder run. Differences across RDKit versions
# are reported; major decoder drift causes a hard failure.

audit_indices = np.arange(
    200, dtype=np.int64
)

audit = decode_block(
    ref["z_base"][audit_indices],
    audit_indices,
    "audit_baseline",
)

saved = (
    original.loc[
        (original.method == BASE)
        & (
            original.row_index.isin(
                audit_indices
            )
        ),
        ["row_index", "smiles", "tier3"],
    ]
    .set_index("row_index")
    .reindex(audit_indices)
)

matches = np.asarray([
    a == b

    for a, b in zip(
        audit.smiles.fillna("").astype(str),
        saved.smiles.fillna("").astype(str),
    )
])

identity_rate = float(matches.mean())

print(
    "Original decoder SMILES reproduction:",
    f"{matches.sum()}/200",
    f"({identity_rate:.1%})",
)

assert identity_rate >= 0.95, (
    "Decoder failed original-protocol reproduction audit."
)

atomic_json(
    {
        "n_audited": 200,
        "smiles_reproduction_fraction": identity_rate,
        "rdkit": rdBase.rdkitVersion,
        "differing_rows": audit_indices[
            ~matches
        ].astype(int).tolist(),
    },
    OUT / "DECODER_REPRODUCTION_AUDIT.json",
)


# ============================================================================
# 10. NEW CHEMICAL DECODING — DISCONNECT-SAFE
# ============================================================================

chunk_paths = []

for method in NEW_METHODS:

    for target_i, target_name in enumerate(MOTIFS):

        indices = np.flatnonzero(
            ref["target_idx"] == target_i
        )

        assert len(indices) == ROWS_PER_TARGET

        folder = (
            OUT
            / "DECODED_CHUNKS"
            / method
            / target_name
        )

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        for start in range(
            0,
            len(indices),
            CHUNK_SIZE,
        ):

            batch_indices = indices[
                start:start + CHUNK_SIZE
            ]

            path = folder / (
                f"rows_{start:05d}_"
                f"{start + len(batch_indices):05d}.csv.gz"
            )

            chunk_paths.append(path)

            if path.is_file():

                try:

                    existing = pd.read_csv(
                        path,
                        compression="gzip",
                    )

                    assert len(existing) == len(
                        batch_indices
                    )

                    assert np.array_equal(
                        existing.row_index.to_numpy(),
                        batch_indices,
                    )

                    assert (
                        existing.method == method
                    ).all()

                    print(
                        "REUSED",
                        method,
                        target_name,
                        start,
                        "/",
                        ROWS_PER_TARGET,
                    )

                    continue

                except Exception:

                    path.rename(
                        path.with_name(
                            path.name + ".interrupted"
                        )
                    )

            part = decode_block(
                Z[method][batch_indices],
                batch_indices,
                method,
            )

            assert len(part) == len(
                batch_indices
            )

            atomic_csv(
                part,
                path,
                compress=True,
            )

            print(
                "SAVED",
                method,
                target_name,
                start + len(part),
                "/",
                ROWS_PER_TARGET,
                flush=True,
            )


# ============================================================================
# 11. MERGE EXISTING AND NEW EXPERIMENTAL RECORDS
# ============================================================================

new = pd.concat(
    [
        pd.read_csv(
            path,
            compression="gzip",
        )
        for path in chunk_paths
    ],
    ignore_index=True,
)

assert len(new) == 100000

assert not new.duplicated(
    ["method", "row_index"]
).any()

for method in NEW_METHODS:

    subset = new[
        new.method == method
    ].sort_values("row_index")

    assert np.array_equal(
        subset.row_index.to_numpy(),
        np.arange(50000),
    )

# Existing original four-method records are reused,
# not regenerated or retuned.

all_attempts = pd.concat(
    [original, new],
    ignore_index=True,
    sort=False,
)

assert len(all_attempts) == 300000

all_attempts["smiles"] = (
    all_attempts["smiles"]
    .fillna("")
    .astype(str)
)

all_attempts = (
    all_attempts
    .sort_values(
        ["method", "target_idx", "row_index"],
        kind="stable",
    )
    .reset_index(drop=True)
)

# Original Module 21 definition:
# uniqueness is within each method and requested motif.

unique = (
    (all_attempts.valid > 0.5)
    & (
        ~all_attempts.duplicated(
            ["method", "target", "smiles"]
        )
    )
)

all_attempts[
    "is_unique_within_method_target"
] = unique

all_attempts["unique_tier1"] = (
    (all_attempts.tier1 > 0.5)
    & unique
).astype(float)

all_attempts["unique_tier2"] = (
    (all_attempts.tier1 > 0.5)
    & (all_attempts.novel > 0.5)
    & unique
).astype(float)

all_attempts["unique_tier3"] = (
    (all_attempts.tier3 > 0.5)
    & unique
).astype(float)

# Confirm original published counts remain identical.

for method, expected_count in EXPECTED_CHEM.items():

    assert int(
        all_attempts.loc[
            all_attempts.method == method,
            "unique_tier3",
        ].sum()
    ) == expected_count

atomic_csv(
    new,
    OUT / "NEW_CONTROLS_RAW_ATTEMPTS.csv.gz",
    compress=True,
)

atomic_csv(
    all_attempts,
    OUT / "SIX_METHODS_MATCHED_ATTEMPTS.csv.gz",
    compress=True,
)


# ============================================================================
# 12. PER-MOTIF AND OVERALL CHEMICAL STATISTICS
# ============================================================================

rows = []

for (method, target), table in all_attempts.groupby(
    ["method", "target"],
    sort=False,
):

    n = len(table)

    valid = table[
        table.valid > 0.5
    ]

    strict = table[
        table.unique_tier3 > 0.5
    ]

    rows.append({
        "method": method,
        "target": target,
        "attempts": n,

        "valid_pct": (
            100 * (table.valid > 0.5).sum() / n
        ),

        "requested_hit_pct": (
            100 * (table.tier1 > 0.5).sum() / n
        ),

        "unique_tier3_n": int(
            (table.unique_tier3 > 0.5).sum()
        ),

        "unique_tier3_pct": (
            100
            * (table.unique_tier3 > 0.5).sum()
            / n
        ),

        "strict_unique_scaffolds": (
            strict.scaffold
            .replace("", np.nan)
            .nunique()
        ),

        "mean_qed_valid": (
            float(valid.qed.mean())
            if len(valid)
            else np.nan
        ),
    })

target_summary = pd.DataFrame(rows)

assert all(
    (target_summary.method == method).sum() == 10

    for method in (
        list(EXPECTED_CHEM)
        + list(NEW_METHODS)
    )
)

overall = (
    target_summary
    .groupby("method", as_index=False)
    .agg(
        attempts=("attempts", "sum"),
        unique_tier3_n=("unique_tier3_n", "sum"),
        validity_pct=("valid_pct", "mean"),
        requested_hit_pct=("requested_hit_pct", "mean"),
        unique_tier3_pct=("unique_tier3_pct", "mean"),
    )
)

atomic_csv(
    target_summary,
    OUT / "SIX_METHODS_PER_TARGET.csv",
)

atomic_csv(
    overall,
    OUT / "SIX_METHODS_OVERALL.csv",
)


# ============================================================================
# 13. PAIRED MOTIF-LEVEL STATISTICAL COMPARISONS
# ============================================================================

comparisons = [
    (MLP, SHUFF),
    (MLP, MEAN),
    (MLP, BASE),
    (TEACH, SHUFF),
    (SHUFF, MEAN),
    (SHUFF, BASE),
    (MEAN, BASE),
    (MLP, TEACH),
]

pivot = (
    target_summary
    .pivot(
        index="target",
        columns="method",
        values="unique_tier3_pct",
    )
    .reindex(MOTIFS)
)

# Exact two-sided sign-flip test across ten paired motifs.

signs = np.array(
    list(
        itertools.product(
            (-1.0, 1.0),
            repeat=10,
        )
    )
)

statistics = []

for method, reference in comparisons:

    differences = (
        pivot[method]
        - pivot[reference]
    ).to_numpy(float)

    rng = np.random.default_rng(
        20261019
    )

    bootstrap = differences[
        rng.integers(
            0,
            10,
            size=(BOOTSTRAPS, 10),
        )
    ].mean(axis=1)

    p = float(
        np.mean(
            np.abs(
                signs @ differences / 10
            )
            >= abs(differences.mean()) - 1e-12
        )
    )

    statistics.append({
        "metric": "target_condition_unique_strict_tier3_pct",
        "method": method,
        "reference": reference,

        "mean_delta_pp": float(
            differences.mean()
        ),

        "median_delta_pp": float(
            np.median(differences)
        ),

        "ci95_low_pp": float(
            np.quantile(
                bootstrap, 0.025
            )
        ),

        "ci95_high_pp": float(
            np.quantile(
                bootstrap, 0.975
            )
        ),

        "exact_two_sided_signflip_p": p,
        "n_motifs": 10,

        "motifs_improved": int(
            (differences > 0).sum()
        ),

        "motifs_worse": int(
            (differences < 0).sum()
        ),

        "motifs_tied": int(
            (differences == 0).sum()
        ),
    })

stats_df = pd.DataFrame(
    statistics
)

atomic_csv(
    stats_df,
    OUT / "STEP3_PAIRED_MOTIF_STATISTICS.csv",
)


# ============================================================================
# 14. PUBLICATION-RESOLUTION FIGURES
# ============================================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

order = [
    BASE,
    MEAN,
    SHUFF,
    CFM,
    TEACH,
    MLP,
]

labels = [
    "Unoptimized",
    "Target mean",
    "Shuffled MLP",
    "Residual CFM",
    "Optimizer teacher",
    "Original MLP",
]

plotdf = (
    overall
    .set_index("method")
    .loc[order]
)

# Figure 1: six-method strict Tier-3 yields

fig, ax = plt.subplots(
    figsize=(10, 5)
)

ax.bar(
    np.arange(len(order)),
    plotdf.unique_tier3_pct.to_numpy(),
)

ax.set_xticks(
    np.arange(len(order)),
    labels,
    rotation=22,
    ha="right",
)

ax.set_ylabel(
    "Target-condition unique strict Tier-3 / attempts (%)"
)

ax.set_title(
    "Optimizer-signal ablation on identical locked-test anchors"
)

ax.grid(
    axis="y",
    alpha=0.18,
)

for i, value in enumerate(
    plotdf.unique_tier3_pct
):

    ax.text(
        i,
        value + 0.06,
        f"{value:.2f}%",
        ha="center",
        fontsize=9,
    )

fig.tight_layout()

for extension in (
    "png",
    "pdf",
    "svg",
):

    fig.savefig(
        OUT / (
            f"FIG1_STRICT_TIER3_CHEMICAL_ABLATION.{extension}"
        ),
        dpi=350,
        bbox_inches="tight",
    )

plt.show()
plt.close(fig)


# Figure 2: matched per-motif comparisons

fig, ax = plt.subplots(
    figsize=(11, 5.6)
)

x = np.arange(
    len(MOTIFS)
)

ax.plot(
    x,
    pivot[MLP],
    "-o",
    label="Original MLP",
)

ax.plot(
    x,
    pivot[SHUFF],
    "-o",
    label="Shuffled-label MLP",
)

ax.plot(
    x,
    pivot[MEAN],
    "-o",
    label="Target-mean residual",
)

ax.plot(
    x,
    pivot[BASE],
    "-o",
    label="Unoptimized anchor",
)

ax.set_xticks(
    x,
    MOTIFS,
    rotation=40,
    ha="right",
)

ax.set_ylabel(
    "Unique strict Tier-3 / attempts (%)"
)

ax.set_title(
    "Paired per-motif molecular-generation performance"
)

ax.grid(alpha=0.18)
ax.legend()

fig.tight_layout()

for extension in (
    "png",
    "pdf",
    "svg",
):

    fig.savefig(
        OUT / f"FIG2_MOTIF_PAIRED_YIELD.{extension}",
        dpi=350,
        bbox_inches="tight",
    )

plt.show()
plt.close(fig)


# ============================================================================
# 15. FINAL NUMERICAL REPORT AND PROVENANCE
# ============================================================================

reported = {
    "status": "COMPLETE",
    "protocol_fingerprint": fingerprint,

    "frozen_decoder_reproduction_fraction": identity_rate,

    "original_chemical_counts_verified": EXPECTED_CHEM,

    "overall": overall.to_dict(
        orient="records"
    ),

    "paired_statistics": statistics,

    "scientific_boundary": [
        (
            "All six methods share the same 50,000 "
            "locked-test base anchors and ten conditions."
        ),
        (
            "New shuffled and target-mean controls "
            "are chemically decoded in this run."
        ),
        (
            "Original four-method records are reused "
            "from the locked Module21 test."
        ),
        (
            "One shuffled student checkpoint: "
            "student-training-seed variation not measured."
        ),
        (
            "Fixed pretrained CVAE, decoder, source-novelty "
            "reference, and locked molecular scoring."
        ),
        (
            "Per-target paired statistics describe ten "
            "related motif tasks, not independent domains."
        ),
        (
            "Original training and label-generation costs "
            "are not included in per-candidate throughput."
        ),
    ],
}

atomic_json(
    reported,
    OUT / "STEP3_FINAL_SUMMARY.json",
)

markdown = [
    "# Step 3 — Optimizer-distillation chemical negative control",
    "",
    "All methods use the original 50,000 locked-test anchors.",
    "Each motif contains 5,000 attempts per method.",
    "",
    "## Original methods plus newly decoded controls",
    "",
    overall.to_markdown(index=False),
    "",
    "## Paired ten-motif comparisons",
    "",
    stats_df.to_markdown(index=False),
    "",
    "## Decoder consistency",
    "",
    (
        "Original-baseline SMILES reproduction "
        f"across 200 rows: {identity_rate:.1%}."
    ),
    "",
    "## Interpretation limits",
    "",
]

markdown.extend(
    "- " + item
    for item in reported["scientific_boundary"]
)

(
    OUT / "STEP3_COMPLETE_RESULTS.md"
).write_text(
    "\n".join(markdown) + "\n"
)


# ============================================================================
# 16. DISPLAY RESULTS INSIDE THE NOTEBOOK
# ============================================================================

print("\n" + "=" * 75)
print("STEP 3 COMPLETE — NEW CHEMICAL DECODING RECORDED")
print("=" * 75)

print("\nSIX-METHOD CHEMICAL PERFORMANCE")

display(
    overall.sort_values(
        "unique_tier3_pct",
        ascending=False,
    ).round(4)
)

print("\nPAIRED MOTIF-LEVEL STATISTICS")

display(
    stats_df.round(5)
)

print("\nSAVED GOOGLE DRIVE DIRECTORY:")
print(OUT)

print(
    "\nIf Colab disconnects, rerun this same cell. "
    "Completed decoding chunks will be reused."
)
