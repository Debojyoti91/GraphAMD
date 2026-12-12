# -*- coding: utf-8 -*-
"""Structural controllability and molecular novelty in motif-directed latent optimization.

Fresh-runtime reproduction of exploratory Modules 26–28, using the original
project dataset, graph-decoding source modules, and verified pretrained weights.
Run this entire file in one Colab cell with the original project on Drive, or set
STRUCTURAL_CONTROL_ROOT to the corresponding local project directory.
No previously generated Module 26–28 data or live notebook variables are needed.
The fixed experiment and architecture/reward experiments have different cohorts.
The latter remain exploratory, not independent confirmatory validation.
"""

# =====================================================================
# MODULE 26 — FINAL FIXED-LATENT MOTIF SWITCHING AND LATENT TRANSPORT
#
# A: Fixed raw latent coordinate + frozen CVAE
# B: Fixed raw latent coordinate + frozen residual MLP + CVAE
# C: Condition-dependent latent transport + residual MLP + CVAE
#
# 5,000 held-out latent coordinates
# 10 requested motifs per coordinate
# 50,000 attempts per method
# 150,000 total experimental generation attempts
#
# NO RETRAINING
# NO HYPERPARAMETER SEARCH
# NO MODIFICATION OF ORIGINAL CHECKPOINTS
# =====================================================================

import os
import sys
import subprocess
import importlib.util
import time
import json
import shutil
import hashlib
import tempfile
from pathlib import Path
from datetime import datetime, timezone

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

# Fresh Colab or local Python. A local run sets STRUCTURAL_CONTROL_ROOT.
try:
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
except ModuleNotFoundError:
    IN_COLAB = False
if IN_COLAB:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")

for module, package in {
    "numpy": "numpy", "pandas": "pandas", "torch": "torch",
    "rdkit": "rdkit", "matplotlib": "matplotlib", "sklearn": "scikit-learn",
    "IPython": "ipython", "PIL": "Pillow",
}.items():
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.nn import functional as F
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors, QED, Lipinski, Draw
from IPython.display import display

RDLogger.DisableLog("rdApp.*")

# =====================================================================
# 1. CONFIGURATION
# =====================================================================

ROOT = Path(os.environ.get("STRUCTURAL_CONTROL_ROOT",
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL")).expanduser().resolve()
assert ROOT.is_dir(), f"Original project directory not found: {ROOT}"

MODULE21 = ROOT / 'MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1' / 'seed_42'

CVAE_DIR = (
    ROOT
    / "MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1"
    / "seed_42"
    / "model_checkpoints"
    / "best_validation_components"
)

PACKAGE_DIR = ROOT / 'MULTIMOTIF_GENERATOR_PACKAGE' / 'src' / 'multimotif_generator'

OUTPUT = (
    ROOT
    / "MULTIMOTIF_MODULE26_FIXED_LATENT_TRANSPORT_V1"
    / datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
)

OUTPUT.mkdir(parents=True, exist_ok=False)

SEED = 20261207
BOOTSTRAP_SEED = 20261209

N_PER_SOURCE = 500
N_BOOTSTRAP = 3000

BATCH_SIZE = 128

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.set_num_threads(2)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

torch.set_float32_matmul_precision("highest")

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

ATOMS = ['PAD', 'C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'B', 'Si', 'UNK']

METHODS = ['A_fixed_CVAE', 'B_fixed_MLP', 'C_transport_MLP']

K = len(MOTIFS)

print("=" * 75)
print("MODULE 26 — FINAL FROZEN-MODEL EXPERIMENT")
print("=" * 75)

print("Device:", DEVICE)
print("Output:", OUTPUT)
print("PyTorch:", torch.__version__)
print("RDKit:", rdBase.rdkitVersion)

# =====================================================================
# 2. ORIGINAL FILES
# =====================================================================

FILES = {
    "mlp":
        MODULE21 / "MODULE21_DIRECT_RESIDUAL_MLP_BEST.pt",
    "normalization":
        MODULE21 / "MODULE21_TARGET_NORMALIZATION.npz",
    "latents":
        MODULE21 / "MODULE21_FINAL_HELDOUT_LATENTS.npz",
    "lock":
        MODULE21 / "MODULE21_PRETEST_LOCK.json",
    "decoder":
        CVAE_DIR / "cvae_only_decoder.pt",
    "source_dataset":
        ROOT / "MULTIMOTIF_PACKAGE_PREPROCESSING_V1"
        / "PREPROCESSING_graph_dataset.csv",
    "archived_attempts":
        MODULE21 / "MODULE21_TEST_DIRECT_RESIDUAL_MLP_ATTEMPTS.csv.gz",
}

for key, path in FILES.items():
    assert path.is_file(), f"Missing {key}: {path}"
    print("[FOUND]", key, path.name)

# Copy only the required original Python modules into a temporary
# local package. Original Google Drive source code remains untouched.

TEMP_PACKAGE = Path(tempfile.mkdtemp())
LOCAL_PACKAGE = TEMP_PACKAGE / "multimotif_generator"

LOCAL_PACKAGE.mkdir()
(LOCAL_PACKAGE / "__init__.py").write_text("")

SOURCE_MODULES = ['cvae_model.py', 'patched_decoder.py', 'decoder_calibration.py', 'preprocessing.py']

for name in SOURCE_MODULES:

    assert (PACKAGE_DIR / name).is_file()

    shutil.copy2(PACKAGE_DIR / name, LOCAL_PACKAGE / name)

# Avoid accidentally using stale imports from an earlier notebook cell.

for key in list(sys.modules):
    if (
        key == "multimotif_generator"
        or key.startswith("multimotif_generator.")
    ):
        del sys.modules[key]

sys.path.insert(0, str(TEMP_PACKAGE))

from multimotif_generator.cvae_model import (
    CVAEConfig,
    OriginalConditionedDecoder,
)

from multimotif_generator.patched_decoder import (
    PatchedDecoderConfig,
    canonical_decoded_smiles,
)

from multimotif_generator.decoder_calibration import (
    estimate_bond_budget,
    decode_graph_probabilities_with_budget,
)

from multimotif_generator.preprocessing import (
    motif_labels_from_summary,
    motif_summary_from_mol,
)

# =====================================================================
# 3. CHECKPOINT INTEGRITY
# =====================================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

LOCK = json.loads(FILES["lock"].read_text())

HASHES = {key: sha256_file(FILES[key]) for key in FILES}

SOURCE_HASHES = {name: sha256_file(LOCAL_PACKAGE / name) for name in SOURCE_MODULES}

assert HASHES["mlp"] == LOCK["mlp_checkpoint_sha256"]

assert HASHES['normalization'] == LOCK['normalization_sha256']

assert HASHES['decoder'] == '2161fef489d32f103383cb81877cba7c4126ed8bdd1f63c6e0f522aa76df4f14'

assert HASHES['latents'] == 'd9a4c292794fa54819b5f11bd38a0a39378dc3563a7984621dceefb79741fde0'

print("\n[PASS] Original frozen-file integrity")

# =====================================================================
# 4. EXACT MODULE 21 STUDENT ARCHITECTURE
# =====================================================================

class ResidualBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.norm = nn.LayerNorm(512)
        self.fc1 = nn.Linear(512, 512)
        self.fc2 = nn.Linear(512, 512)
        self.dropout = nn.Dropout(0.05)

    def forward(self, x):

        h = self.norm(x)
        h = self.fc1(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.fc2(h)

        return x + h

class DirectResidualMLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.input = nn.Sequential(nn.Linear(138, 512), nn.SiLU(), nn.LayerNorm(512))

        self.blocks = nn.Sequential(*[ResidualBlock() for _ in range(4)])

        self.output = nn.Linear(512, 128)

    def forward(self, z, c):

        h = torch.cat([z, c], dim=1)
        h = self.input(h)
        h = self.blocks(h)

        return self.output(h)

# Load the original verified checkpoint with restricted deserialization.

try:
    from numpy._core.multiarray import _reconstruct
except ImportError:
    from numpy.core.multiarray import _reconstruct

SAFE_GLOBALS = [
    _reconstruct,
    np.ndarray,
    np.dtype,
    type(np.dtype("float32")),
    type(np.dtype("float64")),
    type(np.dtype("int64")),
]

with torch.serialization.safe_globals(SAFE_GLOBALS):

    checkpoint = torch.load(FILES['mlp'], map_location='cpu', weights_only=True)

student = DirectResidualMLP()

student.load_state_dict(checkpoint['model_state_dict'], strict=True)

student = student.to(DEVICE).eval()

decoder = OriginalConditionedDecoder(CVAEConfig())

decoder_ckpt = torch.load(FILES['decoder'], map_location='cpu', weights_only=True)

decoder.load_state_dict(decoder_ckpt['state_dict'], strict=True)

decoder = decoder.to(DEVICE).eval()

for model in [student, decoder]:
    for p in model.parameters():
        p.requires_grad_(False)

assert sum((p.numel() for p in student.parameters())) == 2243200

print("[PASS] Original models loaded and frozen")

# =====================================================================
# 5. HELD-OUT LATENTS AND ORIGINAL NORMALIZATION
# =====================================================================

data = np.load(FILES['latents'], allow_pickle=False)

norm = np.load(FILES['normalization'], allow_pickle=False)

assert list(data["motif_names"]) == MOTIFS
assert list(norm["motif_names"]) == MOTIFS
assert list(checkpoint["motif_names"]) == MOTIFS

Z = data["z_base"]

SOURCE = data["target_idx"]
GRAPHS = data["anchor_graph_index"]

ANCHOR_SMILES = data["anchor_smiles"]
ORIGINAL_ROWS = data["original_test_row_index"]

Z_ARCHIVED = data["z_direct_residual_mlp"]

assert Z.shape == (50000, 128)
assert len(SOURCE) == len(Z)

MU = torch.as_tensor(norm['target_z_base_means'], dtype=torch.float32, device=DEVICE)

SIGMA = torch.as_tensor(norm['target_z_base_scales'], dtype=torch.float32, device=DEVICE).clamp_min(0.0001)

EYE = torch.eye(K, dtype=torch.float32, device=DEVICE)

ALPHA = float(LOCK['selected_inference']['direct_residual_mlp']['blend_alpha'])

assert ALPHA == 1.0

assert MU.shape == (K, 128)
assert SIGMA.shape == (K, 128)

print("\nOriginal latent archive:", Z.shape)

for i, name in enumerate(MOTIFS):

    print(
        name,
        "| coordinates:", int((SOURCE == i).sum()),
        "| distinct graphs:", len(
            np.unique(GRAPHS[SOURCE == i])
        ),
    )

# =====================================================================
# 6. FROZEN TRANSFORMATIONS
# =====================================================================

@torch.inference_mode()
def refine(z_raw, target_idx):

    standardized = (z_raw - MU[target_idx]) / SIGMA[target_idx]

    delta_standardized = student(standardized, EYE[target_idx])

    return z_raw + ALPHA * SIGMA[target_idx] * delta_standardized

@torch.inference_mode()
def transport(z_raw, source_idx, target_idx):

    # Preserve the standardized coordinate in the original bank.
    #
    # u = (z - mu_source) / sigma_source
    #
    # Map into the destination class distribution:
    #
    # z_transport = mu_target + sigma_target * u
    #
    # All means/scales were learned from the original TRAIN data.

    standardized_source = (z_raw - MU[source_idx]) / SIGMA[source_idx]

    z_transport = MU[target_idx] + SIGMA[target_idx] * standardized_source

    # Preserve exact identity for same-condition requests.

    same = source_idx == target_idx

    return torch.where(same[:, None], z_raw, z_transport)

@torch.inference_mode()
def transform(method, z, source_idx, target_idx):

    if method == "A_fixed_CVAE":
        return z

    if method == "B_fixed_MLP":
        return refine(z, target_idx)

    if method == "C_transport_MLP":

        z_transported = transport(z, source_idx, target_idx)

        return refine(z_transported, target_idx)

    raise ValueError(method)

# =====================================================================
# 7. REPRODUCE ALL 50,000 ORIGINAL MLP ENDPOINTS
# =====================================================================

errors = []

with torch.inference_mode():

    for begin in range(0, len(Z), 2048):

        end = min(begin + 2048, len(Z))

        zz = torch.as_tensor(Z[begin:end], dtype=torch.float32, device=DEVICE)

        cc = torch.as_tensor(SOURCE[begin:end], dtype=torch.long, device=DEVICE)

        reconstructed = refine(zz, cc).cpu().numpy()

        errors.append(reconstructed - Z_ARCHIVED[begin:end])

errors = np.concatenate(errors)

ENDPOINT_RMSE = float(np.sqrt(np.mean(errors ** 2)))

ENDPOINT_MAX_ERROR = float(np.max(np.abs(errors)))

print("\nOriginal endpoint RMSE:", ENDPOINT_RMSE)
print("Maximum absolute error:", ENDPOINT_MAX_ERROR)

assert ENDPOINT_MAX_ERROR < 0.0001, 'Original latent transformation was not reproduced.'

del errors

print("[PASS] All archived latent endpoints reproduced")

# =====================================================================
# 8. ORIGINAL CHEMICAL EVALUATION PROTOCOL
# =====================================================================

NOVELTY_REFERENCE = set(
    pd.read_csv(
        FILES["source_dataset"],
        usecols=["graph_key_smiles"],
    )["graph_key_smiles"].dropna()
)

assert len(NOVELTY_REFERENCE) == 93814

DECODER_CONFIG = PatchedDecoderConfig(threshold=0.5)

def evaluate_molecule(a, f):

    bond_budget = estimate_bond_budget(
        mode="atom_count",
        multiplier=1.0,
        adjacency_probability=a,
        feature_probability=f,
        threshold=0.5,
        unknown_index=12,
    )

    mol, reason, _, _ = (
        decode_graph_probabilities_with_budget(
            a,
            f,
            mode="patched_arom1_ringfirst",
            atom_types=ATOMS,
            bond_budget_k=bond_budget,
            unknown_index=12,
            config=DECODER_CONFIG,
        )
    )

    smiles = canonical_decoded_smiles(mol)

    if not smiles:

        return ('', reason, False, False, False, *[False] * K)

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:

        return ('', 'canonical_parse_failed', False, False, False, *[False] * K)

    labels = motif_labels_from_summary(motif_summary_from_mol(mol))

    quality = (
        Descriptors.MolWt(mol) <= 500
        and Descriptors.MolLogP(mol) <= 5
        and Lipinski.NumHDonors(mol) <= 5
        and Lipinski.NumHAcceptors(mol) <= 10
        and QED.qed(mol) >= 0.25
    )

    novel = smiles not in NOVELTY_REFERENCE

    return (smiles, reason, True, bool(quality), bool(novel), *[bool(labels[m]) for m in MOTIFS])

@torch.inference_mode()
def generate_batch(
    method,
    anchor_rows,
    requested_conditions,
):

    z = torch.as_tensor(Z[anchor_rows], dtype=torch.float32, device=DEVICE)

    source = torch.as_tensor(SOURCE[anchor_rows], dtype=torch.long, device=DEVICE)

    target = torch.as_tensor(requested_conditions, dtype=torch.long, device=DEVICE)

    z_final = transform(method, z, source, target)

    adj_logits, atom_logits = decoder(z_final, EYE[target])

    adjacency = adj_logits.softmax(-1).cpu().numpy()

    features = atom_logits.softmax(-1).cpu().numpy()

    return [evaluate_molecule(a, f) for a, f in zip(adjacency, features)]

COLUMNS = ['smiles', 'decode_reason', 'valid', 'quality', 'novel'] + MOTIFS

# =====================================================================
# 9. SELECT 5,000 HELD-OUT LATENT COORDINATES
# =====================================================================

rng = np.random.default_rng(SEED)

selected = []

for c in range(K):

    eligible = np.flatnonzero(SOURCE == c)

    assert len(eligible) >= N_PER_SOURCE

    sampled = rng.choice(eligible, size=N_PER_SOURCE, replace=False)

    selected.extend(sampled.tolist())

SELECTED = np.array(sorted(selected), dtype=np.int64)

N_ANCHORS = len(SELECTED)
N_ATTEMPTS = N_ANCHORS * K

assert len(np.unique(SELECTED)) == N_ANCHORS

anchors = pd.DataFrame({
    "anchor_row": SELECTED,
    "original_test_row_index": ORIGINAL_ROWS[SELECTED],
    "source_idx": SOURCE[SELECTED],
    "source_motif": [
        MOTIFS[i] for i in SOURCE[SELECTED]
    ],
    "graph_index": GRAPHS[SELECTED],
    "anchor_smiles": ANCHOR_SMILES[SELECTED],
})

# The same source graph may have several latent coordinates.
# This is allowed and accounted for in graph-clustered statistics.

source_labels = {}

for smiles in anchors.anchor_smiles.unique():

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None

    source_labels[smiles] = motif_labels_from_summary(motif_summary_from_mol(mol))

for motif in MOTIFS:

    anchors[f'anchor_{motif}'] = [bool(source_labels[s][motif]) for s in anchors.anchor_smiles]

ANCHOR_TRUTH = anchors[[f'anchor_{m}' for m in MOTIFS]].to_numpy(dtype=bool)

ABSENT = ~ANCHOR_TRUTH

anchors.to_csv(OUTPUT / 'selected_anchors.csv', index=False)

print("\nSelected coordinates:", N_ANCHORS)
print('Distinct source graphs:', anchors.graph_index.nunique())

print("Attempts per method:", N_ATTEMPTS)
print("Total attempts:", N_ATTEMPTS * len(METHODS))

display(
    anchors.groupby("source_motif").agg(
        latent_coordinates=("anchor_row", "size"),
        distinct_graphs=("graph_index", "nunique"),
    )
)

# =====================================================================
# 10. LOCK THE EXPERIMENTAL DESIGN BEFORE GENERATION
# =====================================================================

DESIGN = {
    "seed": SEED,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "coordinates_per_source_class": N_PER_SOURCE,
    "n_coordinates": N_ANCHORS,
    "n_distinct_source_graphs": int(
        anchors.graph_index.nunique()
    ),
    "attempts_per_method": N_ATTEMPTS,
    "total_experimental_attempts":
        N_ATTEMPTS * len(METHODS),
    "methods": METHODS,
    "motifs": MOTIFS,
    "same_raw_latent_A_and_B": True,
    "same_source_standardized_coordinate_C": True,
    "normalization_source": "original training pairs",
    "retraining": False,
    "teacher_search": False,
    "hyperparameter_search": False,
    "randomized_reference":
        "Uniform reassignment of request labels, "
        "including the original request, within each anchor.",
    "conditional_selectivity":
        "Requested motif frequency minus frequency "
        "under the other nine requests.",
    "bootstrap_unit": "source molecular graph",
    "decision_thresholds_pp": [2.0, 5.0, 10.0],
    "checkpoint_hashes": HASHES,
    "source_code_hashes": SOURCE_HASHES,
}

(OUTPUT / 'PREGENERATION_DESIGN.json').write_text(json.dumps(DESIGN, indent=2))

print("[PASS] Experimental design saved")

# =====================================================================
# 11. PREFLIGHT CHEMICAL REPRODUCTION
# =====================================================================

# Check 100 original same-condition generations before running
# the full 150,000-attempt experiment.

archived = pd.read_csv(
    FILES["archived_attempts"],
    usecols=[
        "row_index",
        "target_idx",
        "anchor_graph_index",
        "smiles",
        "tier1",
        "tier3",
    ],
)

preflight_rows = []

for c in range(K):

    rows = SELECTED[SOURCE[SELECTED] == c]

    preflight_rows.extend(rows[:min(10, len(rows))].tolist())

preflight_rows = np.array(preflight_rows, dtype=np.int64)

preflight_records = []

for c in range(K):

    rows = preflight_rows[SOURCE[preflight_rows] == c]

    if not len(rows):
        continue

    generated = generate_batch('B_fixed_MLP', rows, np.full(len(rows), c, dtype=np.int64))

    df = pd.DataFrame(generated, columns=COLUMNS)

    df["row_index"] = ORIGINAL_ROWS[rows]
    df["graph_index"] = GRAPHS[rows]
    df["hit"] = df[MOTIFS[c]]

    df['qualified'] = df.valid & df.hit & df.quality & df.novel

    preflight_records.append(df)

preflight = pd.concat(preflight_records, ignore_index=True)

matched = preflight.merge(archived, on='row_index', suffixes=('', '_archived'), validate='one_to_one')

assert len(matched) == len(preflight_rows)

assert (matched.graph_index == matched.anchor_graph_index).all()

PREFLIGHT_CHECK = {
    "n": len(matched),
    "same_smiles_pct": float(
        100 * (
            matched.smiles.fillna("")
            == matched.smiles_archived.fillna("")
        ).mean()
    ),
    "same_motif_pct": float(
        100 * (
            matched.hit == matched.tier1
        ).mean()
    ),
    "same_qualified_pct": float(
        100 * (
            matched.qualified == matched.tier3
        ).mean()
    ),
}

matched.to_csv(OUTPUT / 'preflight_archive_check.csv', index=False)

(OUTPUT / 'PREFLIGHT_CHECK.json').write_text(json.dumps(PREFLIGHT_CHECK, indent=2))

print("\nPreflight molecular reproduction:")
print(json.dumps(PREFLIGHT_CHECK, indent=2))

# These are practical environment-reproduction guards,
# not scientific hypothesis-testing thresholds.

if PREFLIGHT_CHECK["same_smiles_pct"] < 98.0:
    diagnostics = []

    for _, row in matched.iterrows():

        current = str(row.smiles)
        archived_smiles = str(row.smiles_archived)

        current_mol = Chem.MolFromSmiles(current)
        archived_mol = Chem.MolFromSmiles(archived_smiles)

        assert current_mol is not None
        assert archived_mol is not None

        current_canonical = Chem.MolToSmiles(current_mol, canonical=True, isomericSmiles=True)

        archived_canonical = Chem.MolToSmiles(archived_mol, canonical=True, isomericSmiles=True)

        current_labels = motif_labels_from_summary(motif_summary_from_mol(current_mol))

        archived_labels = motif_labels_from_summary(motif_summary_from_mol(archived_mol))

        changed_motifs = [
            motif for motif in MOTIFS
            if bool(current_labels[motif])
            != bool(archived_labels[motif])
        ]

        diagnostics.append({
            "row_index": int(row.row_index),
            "exact_smiles_match":
                current == archived_smiles,
            "recanonicalized_match":
                current_canonical == archived_canonical,
            "all_10_motifs_match":
                len(changed_motifs) == 0,
            "changed_motifs":
                ",".join(changed_motifs),
            "requested_motif_match":
                bool(row.hit == row.tier1),
            "qualification_match":
                bool(row.qualified == row.tier3),
            "current_smiles": current,
            "archived_smiles": archived_smiles,
            "current_MW":
                Descriptors.MolWt(current_mol),
            "archived_MW":
                Descriptors.MolWt(archived_mol),
            "current_QED": QED.qed(current_mol),
            "archived_QED": QED.qed(archived_mol),
        })

    diagnostic_df = pd.DataFrame(diagnostics)

    mismatches = diagnostic_df[~diagnostic_df.exact_smiles_match]

    print("\nDiscrepant molecules:")
    display(mismatches)

    diagnostic_df.to_csv(OUTPUT / 'PREFLIGHT_EXTENDED_DIAGNOSTICS.csv', index=False)

    # ------------------------------------------------
    # 2. Extended reproducibility assessment
    # ------------------------------------------------

    EXTENDED_CHECK = {
        "n": len(diagnostic_df),
        "exact_smiles_match_pct": float(
            100 * diagnostic_df.exact_smiles_match.mean()
        ),
        "recanonicalized_match_pct": float(
            100 * diagnostic_df.recanonicalized_match.mean()
        ),
        "all_10_motifs_match_pct": float(
            100 * diagnostic_df.all_10_motifs_match.mean()
        ),
        "requested_motif_match_pct": float(
            100 * diagnostic_df.requested_motif_match.mean()
        ),
        "qualification_match_pct": float(
            100 * diagnostic_df.qualification_match.mean()
        ),
    }

    print("\nEXTENDED PREFLIGHT RESULTS:")
    print(json.dumps(EXTENDED_CHECK, indent=2))

    # ------------------------------------------------
    # 3. Transparent protocol amendment
    # ------------------------------------------------

    AMENDMENT = {
        "original_exact_smiles_threshold_pct": 98.0,
        "original_observed_exact_smiles_pct":
            PREFLIGHT_CHECK["same_smiles_pct"],
        "original_gate_passed": False,
        "reason": (
            "The original exact molecular identity threshold "
            "was not met, despite numerical endpoint recovery "
            "and complete agreement in requested-motif and "
            "qualification outcomes. Additional checks evaluate "
            "all ten molecular motif predicates."
        ),
        "extended_diagnostics": EXTENDED_CHECK,
        "exploratory_continuation_criteria": {
            "all_10_motifs_match_pct": 100.0,
            "requested_motif_match_pct": 100.0,
            "qualification_match_pct": 100.0,
        },
    }

    CONTINUE = (
        EXTENDED_CHECK["all_10_motifs_match_pct"] == 100.0
        and EXTENDED_CHECK["requested_motif_match_pct"] == 100.0
        and EXTENDED_CHECK["qualification_match_pct"] == 100.0
    )

    AMENDMENT["exploratory_continuation_allowed"] = CONTINUE

    (OUTPUT / 'PREFLIGHT_PROTOCOL_AMENDMENT.json').write_text(json.dumps(AMENDMENT, indent=2))

    DESIGN["preflight_protocol_amendment"] = AMENDMENT

    if not CONTINUE:

        raise RuntimeError(
            "Extended motif-level reproducibility check failed. "
            "Inspect PREFLIGHT_EXTENDED_DIAGNOSTICS.csv "
            "before proceeding."
        )

    print("\n[PASS] Extended motif-level preflight")

    print('[NOTE] Exact molecular reproduction remains below the original threshold.')

    print('[NOTE] Continuing as an exploratory experiment.')


assert PREFLIGHT_CHECK["same_motif_pct"] >= 99.0

assert PREFLIGHT_CHECK["same_qualified_pct"] >= 99.0

print("[PASS] Requested-motif and qualification reproducibility checks")
if PREFLIGHT_CHECK["same_smiles_pct"] >= 98.0:
    print("[PASS] Original exact-SMILES reproduction gate")
else:
    print("[NOTE] Original exact-SMILES gate failed; exploratory amendment applied")

# =====================================================================
# 12. MAIN GENERATION LOOP
# =====================================================================

# Process one requested condition at a time, preserving the
# original homogeneous-condition decoding convention.
#
# Each request uses exactly the same selected anchor coordinates.

start_time = time.time()

all_frames = []

for method in METHODS:

    method_start = time.time()
    method_frames = []

    print("\n" + "=" * 75)
    print("RUNNING:", method)
    print("=" * 75)

    for request_idx, motif in enumerate(MOTIFS):

        records = []

        for begin in range(
            0, N_ANCHORS, BATCH_SIZE
        ):

            end = min(begin + BATCH_SIZE, N_ANCHORS)

            rows = SELECTED[begin:end]

            conditions = np.full(len(rows), request_idx, dtype=np.int64)

            records.extend(generate_batch(method, rows, conditions))

        df = pd.DataFrame(records, columns=COLUMNS)

        df.insert(0, "method", method)

        df["anchor_row"] = SELECTED
        df["graph_index"] = GRAPHS[SELECTED]
        df["source_idx"] = SOURCE[SELECTED]
        df["source_motif"] = anchors.source_motif

        df["request_idx"] = request_idx
        df["request"] = motif

        df["hit"] = df[motif].astype(bool)

        df['anchor_has_requested_motif'] = ANCHOR_TRUTH[:, request_idx]

        df['qualified'] = df.valid & df.hit & df.quality & df.novel

        assert len(df) == N_ANCHORS

        # Save individual conditions so completed outputs survive
        # an interruption of the notebook runtime.

        df.to_csv(OUTPUT / f'{method}_{request_idx:02d}_{motif}.csv.gz', index=False)

        method_frames.append(df)

        print(
            f"{motif:20s}"
            f" | valid: {100 * df.valid.mean():6.2f}%"
            f" | hit: {100 * df.hit.mean():6.2f}%"
            f" | qualified: {100 * df.qualified.mean():6.2f}%"
            f" | elapsed: {time.time() - method_start:.1f}s",
            flush=True,
        )

    method_df = pd.concat(method_frames, ignore_index=True).sort_values(['anchor_row', 'request_idx'])

    assert len(method_df) == N_ATTEMPTS

    method_df.to_csv(OUTPUT / f'{method}_all_attempts.csv.gz', index=False)

    all_frames.append(method_df)

    print('Completed', method, '| seconds:', time.time() - method_start)

results = pd.concat(all_frames, ignore_index=True)

assert len(results) == 3 * N_ATTEMPTS

results.to_csv(OUTPUT / 'ALL_150000_ATTEMPTS.csv.gz', index=False)

GENERATION_SECONDS = time.time() - start_time

print("\nGeneration completed.")
print("Total experimental attempts:", len(results))
print("Elapsed seconds:", GENERATION_SECONDS)

# =====================================================================
# 13. CHECK SAME-CONDITION CONSISTENCY
# =====================================================================

# Transport must reduce exactly to the original starting point
# when the source and requested conditions coincide.

diagonal_B = results[
    (results.method == "B_fixed_MLP")
    & (results.source_idx == results.request_idx)
].sort_values("anchor_row").reset_index(drop=True)

diagonal_C = results[
    (results.method == "C_transport_MLP")
    & (results.source_idx == results.request_idx)
].sort_values("anchor_row").reset_index(drop=True)

assert len(diagonal_B) == N_ANCHORS
assert len(diagonal_C) == N_ANCHORS

assert np.array_equal(diagonal_B.anchor_row, diagonal_C.anchor_row)

SAME_CONDITION_CHECK = {
    "same_smiles_pct": float(
        100 * (
            diagonal_B.smiles == diagonal_C.smiles
        ).mean()
    ),
    "same_motif_pct": float(
        100 * (
            diagonal_B.hit == diagonal_C.hit
        ).mean()
    ),
}

print("\nSame-condition B versus C:")
print(json.dumps(SAME_CONDITION_CHECK, indent=2))

assert SAME_CONDITION_CHECK["same_smiles_pct"] == 100.0

# Also compare the complete B diagonal against the archived
# original Module 21 molecular outputs.

diagonal_B['row_index'] = ORIGINAL_ROWS[diagonal_B.anchor_row.to_numpy(dtype=int)]

archive_comparison = diagonal_B.merge(
    archived,
    on="row_index",
    suffixes=("", "_archived"),
    validate="one_to_one",
)

assert len(archive_comparison) == N_ANCHORS

assert (archive_comparison.graph_index == archive_comparison.anchor_graph_index).all()

ARCHIVE_CHECK = {
    "n": len(archive_comparison),
    "same_smiles_pct": float(
        100 * (
            archive_comparison.smiles.fillna("")
            == archive_comparison.smiles_archived.fillna("")
        ).mean()
    ),
    "same_motif_pct": float(
        100 * (
            archive_comparison.hit
            == archive_comparison.tier1
        ).mean()
    ),
    "same_qualification_pct": float(
        100 * (
            archive_comparison.qualified
            == archive_comparison.tier3
        ).mean()
    ),
}

archive_comparison.to_csv(OUTPUT / 'FULL_ARCHIVED_DIAGONAL_CHECK.csv', index=False)

print("\nComplete archived chemistry comparison:")
print(json.dumps(ARCHIVE_CHECK, indent=2))

# =====================================================================
# 14. EMPIRICAL DEGENERATE REFERENCE
# =====================================================================

# For each fixed starting coordinate, define:
#
# Y[a, r, m] = 1 if the molecule generated from anchor a,
#              under request r, contains observed motif m.
#
# Actual requested-motif success:
#
#   H = mean(Y[a, m, m])
#
# Randomized reference:
#
#   R = mean(Y[a, r, m])
#
# This is the exact expectation of uniformly random reassignment
# of requested motif labels within each anchor.
#
# No additional molecular generation is required.
#
# Selectivity against the other nine requests:
#
#   S = mean(
#       Y[a, m, m]
#       - sum_{r != m} Y[a, r, m] / 9
#   )
#
# Note: H-R = 0.9*S for ten conditions.
#
# Overlapping motif definitions are retained.

summary = {}
per_motif_records = []
per_anchor_records = []

anchor_metrics = {}
motif_matrices = {}
source_matrices = {}

for method in METHODS:

    df = results[results.method == method].sort_values(['anchor_row', 'request_idx'])

    assert len(df) == N_ATTEMPTS

    assert np.array_equal(df.anchor_row.to_numpy(), np.repeat(SELECTED, K))

    assert np.array_equal(df.request_idx.to_numpy(), np.tile(np.arange(K), N_ANCHORS))

    truth = df[MOTIFS].to_numpy(dtype=bool).reshape(N_ANCHORS, K, K)

    hits = np.diagonal(truth, axis1=1, axis2=2)

    assert np.array_equal(hits.ravel(), df.hit.to_numpy(dtype=bool))

    # Frequency of each motif across all ten requests.

    random_reference = truth.mean(axis=1)

    other_reference = (truth.sum(axis=1) - hits.astype(int)) / (K - 1)

    gain_random = hits.astype(float) - random_reference

    selectivity = hits.astype(float) - other_reference

    valid = df.valid.to_numpy(dtype=bool).reshape(N_ANCHORS, K)

    qualified = df.qualified.to_numpy(dtype=bool).reshape(N_ANCHORS, K)

    distinct = df[df.valid].groupby('anchor_row').smiles.nunique().reindex(SELECTED, fill_value=0).to_numpy()

    distinct_hits = df[df.hit].groupby('anchor_row').smiles.nunique().reindex(SELECTED, fill_value=0).to_numpy()

    distinct_qualified = (
        df[df.qualified]
        .groupby("request_idx")
        .smiles.nunique()
        .reindex(range(K), fill_value=0)
    )

    successes = hits.sum(axis=1)

    absent_n = int(ABSENT.sum())

    absent_successes = int(hits[ABSENT].sum())

    absent_random = float(random_reference[ABSENT].mean())

    absent_selectivity = float(selectivity[ABSENT].mean())

    cross = df.source_idx != df.request_idx

    same = ~cross

    summary[method] = {
        "attempts": int(len(df)),
        "validity_pct":
            float(100 * valid.mean()),
        "requested_motif_success_pct":
            float(100 * hits.mean()),
        "randomized_reference_pct":
            float(100 * random_reference.mean()),
        "gain_over_randomized_reference_pp":
            float(100 * gain_random.mean()),
        "conditional_selectivity_pp":
            float(100 * selectivity.mean()),
        "same_source_hit_pct":
            float(100 * df[same].hit.mean()),
        "cross_source_hit_pct":
            float(100 * df[cross].hit.mean()),
        "source_absent_attempts": absent_n,
        "source_absent_successes": absent_successes,
        "source_absent_hit_pct":
            float(
                100 * absent_successes / absent_n
            ),
        "source_absent_random_reference_pct":
            float(100 * absent_random),
        "source_absent_gain_over_random_pp":
            float(
                100 * gain_random[ABSENT].mean()
            ),
        "source_absent_selectivity_pp":
            float(100 * absent_selectivity),
        "raw_qualified_yield_pct":
            float(100 * qualified.mean()),
        "distinct_qualified_within_requests":
            int(distinct_qualified.sum()),
        "mean_distinct_molecules_per_anchor":
            float(distinct.mean()),
        "mean_successful_requests_per_anchor":
            float(successes.mean()),
        "anchors_with_all_10_hits":
            int((successes == K).sum()),
        "anchors_with_at_least_5_hits":
            int((successes >= 5).sum()),
        "anchors_with_10_distinct_molecules":
            int((distinct == K).sum()),
        "anchors_with_10_distinct_successful_molecules":
            int(
                (
                    (successes == K)
                    & (distinct_hits == K)
                ).sum()
            ),
    }

    # Store per-anchor numerator/denominator pairs for
    # graph-clustered statistical inference.

    anchor_metrics[method] = {
        "hit_pct": (
            100 * hits.sum(axis=1),
            np.full(N_ANCHORS, K),
        ),
        "gain_random_pp": (
            100 * gain_random.sum(axis=1),
            np.full(N_ANCHORS, K),
        ),
        "selectivity_pp": (
            100 * selectivity.sum(axis=1),
            np.full(N_ANCHORS, K),
        ),
        "absent_hit_pct": (
            100 * (hits * ABSENT).sum(axis=1),
            ABSENT.sum(axis=1),
        ),
        "absent_gain_random_pp": (
            100 * (gain_random * ABSENT).sum(axis=1),
            ABSENT.sum(axis=1),
        ),
        "qualified_pct": (
            100 * qualified.sum(axis=1),
            np.full(N_ANCHORS, K),
        ),
        "distinct_per_anchor": (
            distinct.astype(float),
            np.ones(N_ANCHORS),
        ),
    }

    for j, motif in enumerate(MOTIFS):

        absent_j = ABSENT[:, j]

        per_motif_records.append({
            "method": method,
            "motif": motif,
            "requested_hit_pct":
                float(100 * hits[:, j].mean()),
            "randomized_reference_pct":
                float(
                    100 * random_reference[:, j].mean()
                ),
            "gain_random_pp":
                float(100 * gain_random[:, j].mean()),
            "other_requests_hit_pct":
                float(
                    100 * other_reference[:, j].mean()
                ),
            "selectivity_pp":
                float(100 * selectivity[:, j].mean()),
            "originally_absent_n":
                int(absent_j.sum()),
            "originally_absent_hit_pct":
                float(100 * hits[absent_j, j].mean())
                if absent_j.any() else np.nan,
            "originally_absent_random_pct":
                float(
                    100 * random_reference[absent_j, j].mean()
                ) if absent_j.any() else np.nan,
            "originally_absent_gain_pp":
                float(
                    100 * gain_random[absent_j, j].mean()
                ) if absent_j.any() else np.nan,
            "distinct_qualified":
                int(distinct_qualified[j]),
        })

    for i, anchor_row in enumerate(SELECTED):

        per_anchor_records.append({
            "method": method,
            "anchor_row": int(anchor_row),
            "graph_index": int(GRAPHS[anchor_row]),
            "successful_requests":
                int(successes[i]),
            "distinct_molecules":
                int(distinct[i]),
            "distinct_successful_molecules":
                int(distinct_hits[i]),
            "conditional_selectivity_pp":
                float(100 * selectivity[i].mean()),
            "gain_over_random_pp":
                float(100 * gain_random[i].mean()),
        })

    motif_matrix = pd.DataFrame(100 * truth.mean(axis=0), index=MOTIFS, columns=MOTIFS)

    motif_matrices[method] = motif_matrix

    motif_matrix.to_csv(OUTPUT / f'{method}_request_output_matrix.csv')

    source_matrix = (
        df.groupby(["source_idx", "request_idx"])
        .hit.mean()
        .unstack()
        .reindex(
            index=range(K),
            columns=range(K),
        ) * 100
    )

    source_matrix.index = MOTIFS
    source_matrix.columns = MOTIFS

    source_matrices[method] = source_matrix

    source_matrix.to_csv(OUTPUT / f'{method}_source_request_matrix.csv')

motif_df = pd.DataFrame(per_motif_records)
anchor_df = pd.DataFrame(per_anchor_records)

motif_df.to_csv(OUTPUT / 'PER_MOTIF_SUMMARY.csv', index=False)

anchor_df.to_csv(OUTPUT / 'PER_ANCHOR_SUMMARY.csv', index=False)

# =====================================================================
# 15. SOURCE-GRAPH-CLUSTERED BOOTSTRAP
# =====================================================================

# All coordinates belonging to a given source molecular graph
# are resampled as one cluster, including coordinates appearing
# under different source-condition labels.
#
# Identical bootstrap draws are used for all three methods.

unique_graphs, group_index = np.unique(GRAPHS[SELECTED], return_inverse=True)

N_GROUPS = len(unique_graphs)

print("\nBootstrap source-graph clusters:", N_GROUPS)

METRIC_NAMES = list(anchor_metrics[METHODS[0]].keys())

pairs = [(method, metric) for method in METHODS for metric in METRIC_NAMES]

group_numerators = []
group_denominators = []

for method, metric in pairs:

    numerator, denominator = anchor_metrics[method][metric]

    group_numerators.append(np.bincount(group_index, weights=numerator, minlength=N_GROUPS))

    group_denominators.append(np.bincount(group_index, weights=denominator, minlength=N_GROUPS))

GN = np.stack(group_numerators, axis=1)

GD = np.stack(group_denominators, axis=1)

point_estimates = GN.sum(axis=0) / GD.sum(axis=0)

rng_boot = np.random.default_rng(BOOTSTRAP_SEED)

bootstrap = []

for begin in range(
    0, N_BOOTSTRAP, 50
):

    n_batch = min(50, N_BOOTSTRAP - begin)

    weights = rng_boot.multinomial(N_GROUPS, np.full(N_GROUPS, 1.0 / N_GROUPS), size=n_batch)

    numerator = weights @ GN
    denominator = weights @ GD

    boot = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)

    bootstrap.append(boot)

bootstrap = np.concatenate(bootstrap, axis=0)

bootstrap_index = {pair: i for i, pair in enumerate(pairs)}

ci_records = []

for i, (method, metric) in enumerate(pairs):

    lo, hi = np.nanquantile(bootstrap[:, i], [0.025, 0.975])

    ci_records.append({
        "method": method,
        "metric": metric,
        "estimate": float(point_estimates[i]),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    })

ci_df = pd.DataFrame(ci_records)

ci_df.to_csv(OUTPUT / 'GRAPH_CLUSTER_BOOTSTRAP_CI.csv', index=False)

# =====================================================================
# 16. PAIRED METHOD COMPARISONS
# =====================================================================

COMPARISONS = [
    ("B_minus_A", METHODS[1], METHODS[0]),
    ("C_minus_B", METHODS[2], METHODS[1]),
    ("C_minus_A", METHODS[2], METHODS[0]),
]

paired_records = []

for label, lhs, rhs in COMPARISONS:

    for metric in METRIC_NAMES:

        i = bootstrap_index[(lhs, metric)]
        j = bootstrap_index[(rhs, metric)]

        difference = bootstrap[:, i] - bootstrap[:, j]

        lo, hi = np.nanquantile(difference, [0.025, 0.975])

        paired_records.append({
            "comparison": label,
            "metric": metric,
            "difference":
                float(
                    point_estimates[i]
                    - point_estimates[j]
                ),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        })

paired_df = pd.DataFrame(paired_records)

paired_df.to_csv(OUTPUT / 'PAIRED_METHOD_COMPARISONS.csv', index=False)

# =====================================================================
# 17. DISPLAY PRINCIPAL RESULTS
# =====================================================================

summary_df = pd.DataFrame(summary).T

summary_df.to_csv(OUTPUT / 'OVERALL_SUMMARY.csv')

MAIN_METRICS = [
    "validity_pct",
    "requested_motif_success_pct",
    "randomized_reference_pct",
    "gain_over_randomized_reference_pp",
    "conditional_selectivity_pp",
    "source_absent_hit_pct",
    "source_absent_random_reference_pct",
    "source_absent_gain_over_random_pp",
    "raw_qualified_yield_pct",
    "distinct_qualified_within_requests",
    "mean_distinct_molecules_per_anchor",
    "anchors_with_all_10_hits",
]

print("\n" + "=" * 75)
print("FINAL SCIENTIFIC RESULTS")
print("=" * 75)

display(summary_df[MAIN_METRICS].T.round(4))

print("\nGRAPH-CLUSTERED CONFIDENCE INTERVALS")

display(ci_df.round(4))

print("\nPAIRED METHOD COMPARISONS")

display(paired_df.round(4))

print("\nPER-MOTIF RESULTS")

display(
    motif_df[
        [
            "method",
            "motif",
            "requested_hit_pct",
            "randomized_reference_pct",
            "gain_random_pp",
            "originally_absent_hit_pct",
            "originally_absent_gain_pp",
            "distinct_qualified",
        ]
    ].round(4)
)

# =====================================================================
# 25. PRESPECIFIED PRACTICAL DECISION GATE
# =====================================================================

# These thresholds are exploratory practical criteria,
# not universal standards for chemical generative models.
#
# The primary effect is measured against the exact empirical
# condition-randomized reference, NOT against zero raw hit rate.

DECISIONS = {}

for method in METHODS:

    gain = summary[method]['gain_over_randomized_reference_pp']

    row = ci_df[(ci_df.method == method) & (ci_df.metric == 'gain_random_pp')].iloc[0]

    absent_row = ci_df[(ci_df.method == method) & (ci_df.metric == 'absent_gain_random_pp')].iloc[0]

    if gain < 2:

        classification = "WEAK_EFFECT"

    elif gain < 5:

        classification = "MODEST_EFFECT"

    elif gain < 10:

        classification = "MEANINGFUL_EFFECT"

    else:

        classification = "SUBSTANTIAL_EFFECT"

    DECISIONS[method] = {
        "gain_over_random_pp": float(gain),
        "gain_ci95": [
            float(row.ci95_low),
            float(row.ci95_high),
        ],
        "effect_classification": classification,
        "absent_motif_gain_pp":
            float(absent_row.estimate),
        "absent_motif_gain_ci95": [
            float(absent_row.ci95_low),
            float(absent_row.ci95_high),
        ],
        "positive_gain_statistically_supported":
            bool(row.ci95_low > 0),
        "absent_motif_control_supported":
            bool(absent_row.ci95_low > 0),
    }

transport_vs_fixed = paired_df[
    (paired_df.comparison == "C_minus_B")
    & (paired_df.metric == "absent_hit_pct")
].iloc[0]

b = DECISIONS["B_fixed_MLP"]
c = DECISIONS["C_transport_MLP"]

# Strict fixed-coordinate motif switching and transported
# coordinates are different scientific claims.

if (
    b["gain_over_random_pp"] >= 5
    and b["gain_ci95"][0] > 0
    and b["absent_motif_control_supported"]
):

    FINAL_DECISION = (
        "GO: meaningful fixed-coordinate motif control. "
        "Inspect per-motif performance before making a general claim."
    )

elif (
    c["gain_over_random_pp"] >= 5
    and c["gain_ci95"][0] > 0
    and c["absent_motif_control_supported"]
    and transport_vs_fixed.ci95_low > 0
):

    FINAL_DECISION = (
        "GO: latent transport provides meaningful motif control. "
        "This is transport of a standardized coordinate, "
        "not strict fixed-raw-coordinate switching."
    )

elif (
    b["gain_over_random_pp"] >= 2
    or c["gain_over_random_pp"] >= 2
):

    FINAL_DECISION = (
        "LIMITED RESULT: report cautiously in the SI if supported. "
        "Do not initiate further model development."
    )

else:

    FINAL_DECISION = (
        "NO-GO: abandon further motif-switching development. "
        "Finalize the original amortized latent optimization "
        "manuscript and report the relevant limitation."
    )

# =====================================================================
# 26. SAVE COMPLETE FINAL REPORT
# =====================================================================

FINAL_REPORT = {
    "scientific_question": (
        "Can frozen condition-dependent molecular generation "
        "redirect identical raw latent coordinates, or can "
        "diagonal latent distribution transport overcome "
        "limitations of direct motif switching?"
    ),
    "design": DESIGN,
    "software": {
        "torch": str(torch.__version__),
        "rdkit": rdBase.rdkitVersion,
        "numpy": np.__version__,
        "device": str(DEVICE),
    },
    "archived_endpoint_reproduction": {
        "rmse": ENDPOINT_RMSE,
        "maximum_absolute_error": ENDPOINT_MAX_ERROR,
    },
    "preflight_chemistry_check": PREFLIGHT_CHECK,
    "full_archive_chemistry_check": ARCHIVE_CHECK,
    "same_condition_transport_check":
        SAME_CONDITION_CHECK,
    "results": summary,
    "confidence_intervals":
        ci_df.to_dict(orient="records"),
    "paired_comparisons":
        paired_df.to_dict(orient="records"),
    "decisions": DECISIONS,
    "transport_vs_fixed_absent_hit_effect": {
        "difference_pp":
            float(transport_vs_fixed.difference),
        "ci95_low":
            float(transport_vs_fixed.ci95_low),
        "ci95_high":
            float(transport_vs_fixed.ci95_high),
    },
    "final_decision": FINAL_DECISION,
    "generation_seconds_including_screening_and_output":
        GENERATION_SECONDS,
    "limitations": [
        "One frozen CVAE and one frozen student checkpoint.",
        "The 5000 latent coordinates include repeated source graphs.",
        "Graph-clustered intervals account for repeated source graphs.",
        "Bootstrap inference is exploratory.",
        "Motif predicates overlap.",
        "One decoded output per anchor-request-method combination.",
        "The randomized reference is an empirical label-reassignment null.",
        "Transport matches marginal means and variances, not full covariance.",
        "Method C changes the raw latent coordinate.",
        "Method C does not isolate transport from residual refinement.",
        "No simultaneous multi-motif conjunctions were evaluated.",
        "No new model training was performed.",
    ],
}

(OUTPUT / 'FINAL_SCIENTIFIC_REPORT.json').write_text(json.dumps(FINAL_REPORT, indent=2, allow_nan=False))

print("\n" + "=" * 75)
print("FINAL EXPERIMENT COMPLETE")
print("=" * 75)

print("\nDECISION:")
print(FINAL_DECISION)

print("\nDETAILED DECISION METRICS:")

print(json.dumps(DECISIONS, indent=2))

print("\nOUTPUT DIRECTORY:")
print(OUTPUT)

print("\nPrincipal output files:")
print("  FINAL_SCIENTIFIC_REPORT.json")
print("  OVERALL_SUMMARY.csv")
print("  PER_MOTIF_SUMMARY.csv")
print("  GRAPH_CLUSTER_BOOTSTRAP_CI.csv")
print("  PAIRED_METHOD_COMPARISONS.csv")
print("  ALL_150000_ATTEMPTS.csv.gz")

print("\nOriginal models and source data remain unchanged.")

CI26_FINAL = ci_df.copy()
RUN26 = OUTPUT

# =====================================================================
# MODULE 27 — DECODER-AWARE MOTIF-CONDITIONED LATENT TRANSPORT
# =====================================================================
#
# Executed immediately after the frozen-model experiment.
#
# NEW EXPLORATORY EXPERIMENT
#
# Architectures:
#   A: Frozen CVAE baseline
#   B: Motif-conditioned residual transport + FiLM decoder
#   C: Nearest motif-positive latent prototype baseline
#   D: Prototype-assisted residual transport + FiLM decoder
#
# Objectives:
#   1. Target >=80% raw success for EACH of the ten motifs.
#   2. Maintain >=98% molecular validity.
#   3. Introduce motifs absent from the original molecule.
#   4. Generate different molecules from identical initial latent points.
#   5. Maintain molecular novelty, quality, and diversity.
#
# Important:
#   - No original checkpoints are overwritten.
#   - No explicit motif insertion.
#   - No rejection sampling during evaluation.
#   - No RDKit-guided optimization during inference.
#   - Prototype-assisted generation is evaluated separately.
#   - Development and evaluation source graphs are separated.
#   - Because Module 26 data have already been examined, this is
#     exploratory development, not independent confirmatory testing.
#   - The source retains the original exploratory design.
#
# =====================================================================

import os
import gc
import copy
import time
import json
import random
import hashlib
import warnings
import itertools

from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, Lipinski, QED, rdFingerprintGenerator

from sklearn.model_selection import GroupShuffleSplit

from IPython.display import display

import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================================
# 1. CONFIGURATION
# =====================================================================

M27_SEED = 42

M27_CONFIG = {
    "seed": M27_SEED,
    # Development data
    "development_fraction": 0.80,
    "max_donor_candidates_per_motif": 2500,
    "max_positive_donors_per_motif": 1000,
    "min_positive_donors_per_motif": 20,
    "training_anchors_per_motif": 1500,
    # Architecture
    "hidden_dim": 512,
    "motif_embedding_dim": 64,
    "residual_blocks": 4,
    "dropout": 0.05,
    "film_scale": 0.30,
    # Prototype-assisted transport
    "prototype_anchor_fraction": 0.15,
    "prototype_residual_scale": 0.25,
    # Training
    "epochs": 40,
    "batch_size": 64,
    "learning_rate": 3e-4,
    "weight_decay": 1e-5,
    "gradient_clip": 1.0,
    # Loss weights
    "lambda_atom": 2.0,
    "lambda_bond": 3.0,
    "lambda_latent": 1.0,
    "lambda_anchor": 0.02,
    "lambda_film": 0.001,
    # Evaluation
    "evaluation_anchors": 500,
    "decode_batch_size": 128,
    # Original frozen decoder configuration
    "threshold": 0.50,
    "decode_mode": "patched_arom1_ringfirst",
    "budget_mode": "atom_count",
    "budget_multiplier": 1.10,
    # Scientific targets
    "target_per_motif_pct": 80.0,
    "target_mean_motif_pct": 85.0,
    "target_validity_pct": 98.0,
    "target_absent_motif_pct": 80.0,
    "target_qualified_pct": 70.0,
}

random.seed(M27_SEED)
np.random.seed(M27_SEED)
torch.manual_seed(M27_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(M27_SEED)

M27_RNG = np.random.default_rng(M27_SEED)

M27_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if M27_DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

M27_START_TIME = time.time()

# =====================================================================
# 2. VERIFY MODULE 26 RUNTIME
# =====================================================================

print("=" * 78)
print("MODULE 27 — DECODER-AWARE MOTIF-CONDITIONED LATENT TRANSPORT")
print("=" * 78)

def m27_numpy(x):

    if torch.is_tensor(x):
        return x.detach().cpu().numpy()

    return np.asarray(x)

M27_Z = m27_numpy(Z).astype(np.float32)

M27_Z_ARCHIVED = m27_numpy(Z_ARCHIVED).astype(np.float32)

M27_SOURCE = m27_numpy(SOURCE)

if M27_SOURCE.ndim == 2:
    M27_SOURCE = M27_SOURCE.argmax(axis=1)

M27_SOURCE = M27_SOURCE.astype(np.int64).reshape(-1)

M27_GRAPHS = m27_numpy(GRAPHS).reshape(-1)

M27_ANCHOR_SMILES = np.asarray(ANCHOR_SMILES).reshape(-1)

M27_MOTIFS = list(MOTIFS)

M27_N = len(M27_Z)

M27_LATENT_DIM = M27_Z.shape[1]

M27_N_MOTIFS = len(M27_MOTIFS)

assert M27_Z.ndim == 2
assert M27_Z_ARCHIVED.shape == M27_Z.shape

assert len(M27_SOURCE) == len(M27_GRAPHS) == len(M27_ANCHOR_SMILES) == M27_N

assert M27_N_MOTIFS == 10

assert np.isfinite(M27_Z).all()
assert np.isfinite(M27_Z_ARCHIVED).all()

assert M27_SOURCE.min() >= 0
assert M27_SOURCE.max() < M27_N_MOTIFS

print("Device:", M27_DEVICE)

if M27_DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Available latent rows:", M27_N)
print("Latent dimension:", M27_LATENT_DIM)
print("Motifs:", M27_MOTIFS)

# =====================================================================
# 3. CREATE INDEPENDENT OUTPUT DIRECTORY
# =====================================================================

M27_BASE = ROOT

assert M27_BASE.exists(), 'Project directory not found. Verify Google Drive is mounted.'

M27_TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')

M27_OUTPUT = M27_BASE / 'MULTIMOTIF_MODULE27_DECODER_AWARE_TRANSPORT_V1' / f'run_{M27_TIMESTAMP}'

M27_OUTPUT.mkdir(parents=True, exist_ok=False)

(M27_OUTPUT / "CHECKPOINTS").mkdir()
(M27_OUTPUT / "FIGURES").mkdir()
(M27_OUTPUT / "DONOR_BANKS").mkdir()

(M27_OUTPUT / 'CONFIG.json').write_text(json.dumps(M27_CONFIG, indent=2))

print("Output:", M27_OUTPUT)

# =====================================================================
# 4. RECOVER ORIGINAL DECODER UTILITIES
# =====================================================================

# Explicitly reuse the verified Module 26 interfaces.
M27_ESTIMATE_BUDGET = estimate_bond_budget
M27_DECODE_GRAPH = decode_graph_probabilities_with_budget
M27_ATOM_TYPES = list(ATOMS)
assert tuple(M27_ATOM_TYPES) == ("PAD", "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "UNK")
M27_UNKNOWN_INDEX = M27_ATOM_TYPES.index("UNK")
assert M27_UNKNOWN_INDEX == 12 and M27_ATOM_TYPES.index("PAD") == 0
M27_DECODER_CONFIG = copy.deepcopy(DECODER_CONFIG)
M27_CONFIG["threshold"] = float(M27_DECODER_CONFIG.threshold)
# Preserve the historical Module 27 budget multiplier (1.10).
# This differs from the original Module 26 setting (1.0).
with torch.inference_mode():
    probe_z = torch.as_tensor(M27_Z[:4], dtype=torch.float32, device=M27_DEVICE)
    probe_c = torch.zeros((4, M27_N_MOTIFS), dtype=torch.float32, device=M27_DEVICE)
    probe_c[:, 0] = 1.0
    probe_adj, probe_atoms = decoder(probe_z, probe_c)
    assert probe_atoms.shape[-1] == len(M27_ATOM_TYPES)
    assert torch.isfinite(probe_adj).all() and torch.isfinite(probe_atoms).all()
print("[PASS] Original vocabulary and decoder compatibility")

print("\nRecovered decoder settings:")

print(json.dumps({
    key: M27_CONFIG[key]
    for key in [
        "threshold",
        "decode_mode",
        "budget_mode",
        "budget_multiplier",
    ]
}, indent=2))

(M27_OUTPUT / 'CONFIG.json').write_text(json.dumps(M27_CONFIG, indent=2))

# =====================================================================
# 5. PROTECT ORIGINAL MODEL
# =====================================================================

def m27_model_hash(model):

    hasher = hashlib.sha256()

    for name, value in sorted(
        model.state_dict().items()
    ):

        hasher.update(name.encode())

        tensor = value.detach().cpu().contiguous()

        hasher.update(
            tensor.view(torch.uint8).numpy().tobytes()
            if tensor.ndim > 0
            else tensor.reshape(1).view(
                torch.uint8
            ).numpy().tobytes()
        )

    return hasher.hexdigest()

M27_ORIGINAL_HASH = m27_model_hash(decoder)

M27_FROZEN_DECODER = copy.deepcopy(decoder).to(M27_DEVICE)

M27_FROZEN_DECODER.eval()

for parameter in M27_FROZEN_DECODER.parameters():

    parameter.requires_grad_(False)

M27_EYE = torch.eye(M27_N_MOTIFS, dtype=torch.float32, device=M27_DEVICE)

print("\nOriginal decoder SHA256:")
print(M27_ORIGINAL_HASH)

# =====================================================================
# 6. CHEMISTRY AND HARD MOTIF EVALUATION
# =====================================================================

def m27_canonical_smiles(value):

    if value is None:
        return None

    if isinstance(value, Chem.Mol):

        mol = value

    else:

        mol = Chem.MolFromSmiles(str(value))

    if mol is None:
        return None

    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

def m27_motif_vector(mol):

    labels = motif_labels_from_summary(motif_summary_from_mol(mol))

    return np.asarray([bool(labels[motif]) for motif in M27_MOTIFS], dtype=np.int8)

M27_FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def m27_fingerprint(mol):

    return M27_FP_GENERATOR.GetFingerprint(mol)

def m27_quality(mol):

    mw = float(Descriptors.MolWt(mol))

    logp = float(Descriptors.MolLogP(mol))

    hbd = int(Lipinski.NumHDonors(mol))

    hba = int(Lipinski.NumHAcceptors(mol))

    qed = float(QED.qed(mol))

    qualified = bool(mw <= 500.0 and logp <= 5.0 and (hbd <= 5) and (hba <= 10) and (qed >= 0.25))

    return {'MW': mw, 'LogP': logp, 'HBD': hbd, 'HBA': hba, 'QED': qed, 'quality': qualified}

def m27_decode_single(
    adjacency_probability,
    feature_probability,
):

    budget = M27_ESTIMATE_BUDGET(
        mode=str(
            M27_CONFIG["budget_mode"]
        ),
        multiplier=float(
            M27_CONFIG["budget_multiplier"]
        ),
        adjacency_probability=adjacency_probability,
        feature_probability=feature_probability,
        threshold=float(
            M27_CONFIG["threshold"]
        ),
        pad_index=0,
        unknown_index=M27_UNKNOWN_INDEX,
    )

    result = M27_DECODE_GRAPH(
        adjacency_probability,
        feature_probability,
        mode=str(
            M27_CONFIG["decode_mode"]
        ),
        atom_types=M27_ATOM_TYPES,
        bond_budget_k=budget,
        pad_index=0,
        unknown_index=M27_UNKNOWN_INDEX,
        true_edges=None,
        config=M27_DECODER_CONFIG,
    )

    mol = result[0] if isinstance(result, (tuple, list)) else result

    if mol is None:
        return None

    try:

        Chem.SanitizeMol(mol)

    except Exception:

        return None

    return mol

@torch.inference_mode()
def m27_decode_batch(
    latent_tensor,
    condition_tensor,
    decoder_model,
):

    adjacency_logits, feature_logits = decoder_model(latent_tensor, condition_tensor)

    adjacency_probability = torch.softmax(adjacency_logits.float(), dim=-1).cpu().numpy()

    feature_probability = torch.softmax(feature_logits.float(), dim=-1).cpu().numpy()

    return [
        m27_decode_single(
            adjacency_probability[i],
            feature_probability[i],
        )
        for i in range(
            len(latent_tensor)
        )
    ]

# =====================================================================
# 7. DECODER COMPATIBILITY SMOKE TEST
# =====================================================================

print("\nRunning frozen decoder compatibility test...")

m27_test_z = torch.as_tensor(M27_Z[:8], device=M27_DEVICE)

m27_test_c = M27_EYE[torch.as_tensor(M27_SOURCE[:8], device=M27_DEVICE, dtype=torch.long)]

m27_smoke_molecules = m27_decode_batch(m27_test_z, m27_test_c, M27_FROZEN_DECODER)

m27_smoke_valid = sum((mol is not None for mol in m27_smoke_molecules))

assert m27_smoke_valid > 0, 'Decoder compatibility test failed.'

print(f'Compatibility test: {m27_smoke_valid}/8 valid molecules')

# =====================================================================
# 8. SOURCE CHEMISTRY AND GRAPH-GROUPED DATA SPLIT
# =====================================================================

print("\nPreparing source molecular identities...")

M27_SOURCE_CACHE = {}

M27_SOURCE_CANONICAL = []

M27_SOURCE_LABELS = []

for raw_smiles in M27_ANCHOR_SMILES:

    raw_smiles = str(raw_smiles)

    if raw_smiles not in M27_SOURCE_CACHE:

        mol = Chem.MolFromSmiles(raw_smiles)

        if mol is None:

            raise RuntimeError(
                "Invalid source molecule: "
                + raw_smiles
            )

        M27_SOURCE_CACHE[raw_smiles] = (m27_canonical_smiles(mol), m27_motif_vector(mol))

    canonical, labels = M27_SOURCE_CACHE[raw_smiles]

    M27_SOURCE_CANONICAL.append(canonical)

    M27_SOURCE_LABELS.append(labels)

M27_SOURCE_CANONICAL = np.asarray(M27_SOURCE_CANONICAL, dtype=object)

M27_SOURCE_LABELS = np.stack(M27_SOURCE_LABELS)

# Group identical graph identities and identical canonical
# molecules together using union-find.

M27_PARENT = np.arange(M27_N, dtype=np.int64)

def m27_find(i):

    while M27_PARENT[i] != i:

        M27_PARENT[i] = M27_PARENT[M27_PARENT[i]]

        i = M27_PARENT[i]

    return i

def m27_union(i, j):

    a = m27_find(i)

    b = m27_find(j)

    if a != b:
        M27_PARENT[b] = a

m27_graph_lookup = {}
m27_smiles_lookup = {}

for i in range(M27_N):

    graph = str(M27_GRAPHS[i])

    smiles = M27_SOURCE_CANONICAL[i]

    if graph in m27_graph_lookup:

        m27_union(i, m27_graph_lookup[graph])

    else:

        m27_graph_lookup[graph] = i

    if smiles in m27_smiles_lookup:

        m27_union(i, m27_smiles_lookup[smiles])

    else:

        m27_smiles_lookup[smiles] = i

M27_GROUPS = np.asarray([m27_find(i) for i in range(M27_N)])

M27_SPLITTER = GroupShuffleSplit(
    n_splits=1,
    train_size=M27_CONFIG[
        "development_fraction"
    ],
    random_state=M27_SEED,
)

M27_DEV_IDX, M27_EVAL_IDX = next(M27_SPLITTER.split(M27_Z, groups=M27_GROUPS))

M27_DEV_GRAPHS = set(M27_GRAPHS[M27_DEV_IDX].tolist())

M27_EVAL_GRAPHS = set(M27_GRAPHS[M27_EVAL_IDX].tolist())

M27_DEV_SMILES = set(M27_SOURCE_CANONICAL[M27_DEV_IDX].tolist())

M27_EVAL_SMILES = set(M27_SOURCE_CANONICAL[M27_EVAL_IDX].tolist())

assert not M27_DEV_GRAPHS & M27_EVAL_GRAPHS

assert not M27_DEV_SMILES & M27_EVAL_SMILES

def m27_unique_source_rows(indices):

    indices = M27_RNG.permutation(indices)

    selected = []

    seen = set()

    for idx in indices:

        group = M27_GROUPS[idx]

        if group not in seen:

            seen.add(group)

            selected.append(idx)

    return np.asarray(selected, dtype=np.int64)

M27_DEV_UNIQUE = m27_unique_source_rows(M27_DEV_IDX)

M27_EVAL_UNIQUE = m27_unique_source_rows(M27_EVAL_IDX)

M27_EVAL_ANCHORS = M27_EVAL_UNIQUE[:M27_CONFIG['evaluation_anchors']]

assert len(M27_EVAL_ANCHORS) > 0

np.savez_compressed(
    M27_OUTPUT / "GRAPH_GROUPED_SPLIT.npz",
    development_indices=M27_DEV_IDX,
    evaluation_indices=M27_EVAL_IDX,
    evaluation_anchors=M27_EVAL_ANCHORS,
    groups=M27_GROUPS,
)

print("\nGraph-grouped split:")

print("Development rows:", len(M27_DEV_IDX))

print("Evaluation rows:", len(M27_EVAL_IDX))

print('Unique development sources:', len(M27_DEV_UNIQUE))

print('Evaluation anchors:', len(M27_EVAL_ANCHORS))

print("Source graph overlap: 0")
print("Source molecular identity overlap: 0")

# =====================================================================
# 9. LATENT STANDARDIZATION
# =====================================================================

M27_MEAN = M27_Z[M27_DEV_IDX].mean(axis=0)

M27_STD = M27_Z[M27_DEV_IDX].std(axis=0)

M27_STD = np.maximum(M27_STD, 1e-05)

M27_MEAN_T = torch.as_tensor(M27_MEAN, device=M27_DEVICE)

M27_STD_T = torch.as_tensor(M27_STD, device=M27_DEVICE)

def m27_normalize(z):

    return (z - M27_MEAN_T) / M27_STD_T

def m27_denormalize(z):

    return z * M27_STD_T + M27_MEAN_T

# =====================================================================
# 10. CONSTRUCT MOTIF-POSITIVE LATENT DONOR BANKS
# =====================================================================
#
# Donors come exclusively from the development partition.
#
# A latent point enters a bank only when the original decoder
# produces an RDKit-valid molecule satisfying the exact target
# motif predicate.
#
# These banks are training resources, not evaluation outputs.
# =====================================================================

print("\n" + "=" * 78)
print("CONSTRUCTING MOTIF-POSITIVE LATENT DONOR BANKS")
print("=" * 78)

M27_DONOR_BANKS = {}

M27_DONOR_SMILES = {}

M27_DONOR_METADATA = []

M27_BANK_BATCH = M27_CONFIG['decode_batch_size']

for motif_idx, motif in enumerate(
    M27_MOTIFS
):

    motif_start = time.time()

    # Archived optimized endpoints associated with this condition.

    archive_candidates = M27_DEV_IDX[M27_SOURCE[M27_DEV_IDX] == motif_idx]

    archive_candidates = M27_RNG.permutation(archive_candidates)

    archive_candidates = archive_candidates[:M27_CONFIG['max_donor_candidates_per_motif']]

    candidate_z = M27_Z_ARCHIVED[archive_candidates]

    candidate_rows = archive_candidates.copy()

    candidate_kind = np.full(len(candidate_z), 'archived_endpoint', dtype=object)

    # Add latent points whose original source contains the motif.
    # This helps recover sufficient rare-motif training examples.

    source_positive = M27_DEV_IDX[M27_SOURCE_LABELS[M27_DEV_IDX, motif_idx] == 1]

    source_positive = M27_RNG.permutation(source_positive)

    source_positive = source_positive[:M27_CONFIG['max_donor_candidates_per_motif']]

    if len(source_positive):

        candidate_z = np.concatenate([candidate_z, M27_Z[source_positive]], axis=0)

        candidate_rows = np.concatenate([candidate_rows, source_positive])

        candidate_kind = np.concatenate([
            candidate_kind,
            np.full(
                len(source_positive),
                "motif_positive_source",
                dtype=object,
            )
        ])

    accepted = []

    seen_smiles = set()

    n_examined = 0

    for begin in range(
        0,
        len(candidate_z),
        M27_BANK_BATCH,
    ):

        end = min(begin + M27_BANK_BATCH, len(candidate_z))

        z_batch = torch.as_tensor(candidate_z[begin:end], device=M27_DEVICE)

        c_batch = M27_EYE[motif_idx].expand(len(z_batch), -1)

        molecules = m27_decode_batch(z_batch, c_batch, M27_FROZEN_DECODER)

        for local, mol in enumerate(
            molecules
        ):

            n_examined += 1

            if mol is None:
                continue

            labels = m27_motif_vector(mol)

            if not labels[motif_idx]:
                continue

            smiles = m27_canonical_smiles(mol)

            if smiles in seen_smiles:
                continue

            # Exclude evaluation source identities from donor products.

            if smiles in M27_EVAL_SMILES:
                continue

            seen_smiles.add(smiles)

            global_idx = begin + local

            quality = m27_quality(mol)

            accepted.append({
                "z": candidate_z[
                    global_idx
                ].copy(),
                "smiles": smiles,
                "source_row": int(
                    candidate_rows[
                        global_idx
                    ]
                ),
                "kind": str(
                    candidate_kind[
                        global_idx
                    ]
                ),
                "quality": quality[
                    "quality"
                ],
                "QED": quality["QED"],
            })

            if len(accepted) >= M27_CONFIG[
                "max_positive_donors_per_motif"
            ]:

                break

        if len(accepted) >= M27_CONFIG[
            "max_positive_donors_per_motif"
        ]:

            break

    if len(accepted) < M27_CONFIG[
        "min_positive_donors_per_motif"
    ]:

        raise RuntimeError(
            f"Insufficient confirmed positive donors "
            f"for {motif}: {len(accepted)}. "
            "Do not proceed with an inadequately "
            "represented motif."
        )

    bank = np.stack([entry['z'] for entry in accepted]).astype(np.float32)

    M27_DONOR_BANKS[motif_idx] = bank

    M27_DONOR_SMILES[motif_idx] = [entry['smiles'] for entry in accepted]

    for donor_idx, entry in enumerate(
        accepted
    ):

        M27_DONOR_METADATA.append({
            "motif": motif,
            "motif_idx": motif_idx,
            "donor_idx": donor_idx,
            "smiles": entry["smiles"],
            "source_row": entry[
                "source_row"
            ],
            "source_kind": entry[
                "kind"
            ],
            "quality": entry[
                "quality"
            ],
            "QED": entry["QED"],
        })

    np.savez_compressed(
        M27_OUTPUT
        / "DONOR_BANKS"
        / f"{motif}.npz",
        z=bank,
        smiles=np.asarray(
            M27_DONOR_SMILES[motif_idx],
            dtype=str,
        ),
    )

    print(
        f"{motif:22s} | "
        f"positive donors: "
        f"{len(bank):4d} | "
        f"examined: "
        f"{n_examined:5d} | "
        f"elapsed: "
        f"{time.time() - motif_start:.1f}s"
    )

M27_DONOR_DF = pd.DataFrame(M27_DONOR_METADATA)

M27_DONOR_DF.to_csv(M27_OUTPUT / 'DONOR_METADATA.csv', index=False)

M27_ALL_DONOR_SMILES = set(M27_DONOR_DF.smiles.tolist())

M27_DONOR_TENSORS = {
    idx: torch.as_tensor(
        bank,
        device=M27_DEVICE,
        dtype=torch.float32,
    )
    for idx, bank in M27_DONOR_BANKS.items()
}

M27_NORMALIZED_BANKS = {idx: m27_normalize(bank) for idx, bank in M27_DONOR_TENSORS.items()}

display(
    M27_DONOR_DF.groupby("motif")
    .agg(
        donors=("smiles", "size"),
        quality_fraction=(
            "quality",
            "mean",
        ),
        mean_QED=("QED", "mean"),
    )
)

# =====================================================================
# 11. MOTIF-CONDITIONED NEAREST POSITIVE LATENT TARGETS
# =====================================================================

@torch.inference_mode()
def m27_find_prototypes(
    source_z,
    motif_indices,
    chunk_size=256,
):

    source_z = source_z.to(M27_DEVICE)

    motif_indices = motif_indices.to(M27_DEVICE).long()

    normalized_source = m27_normalize(source_z)

    result = torch.empty_like(source_z)

    donor_indices = torch.full((len(source_z),), -1, device=M27_DEVICE, dtype=torch.long)

    for motif_idx in range(
        M27_N_MOTIFS
    ):

        positions = torch.where(motif_indices == motif_idx)[0]

        if len(positions) == 0:
            continue

        bank = M27_NORMALIZED_BANKS[motif_idx]

        for begin in range(
            0,
            len(positions),
            chunk_size,
        ):

            selected = positions[begin:begin + chunk_size]

            distances = torch.cdist(normalized_source[selected], bank)

            nearest = distances.argmin(dim=1)

            result[selected] = M27_DONOR_TENSORS[motif_idx][nearest]

            donor_indices[selected] = nearest

    assert (donor_indices >= 0).all()

    return result, donor_indices

# =====================================================================
# 12. BUILD MOTIF-BALANCED COUNTERFACTUAL TRAINING PAIRS
# =====================================================================

print("\nConstructing counterfactual training pairs...")

M27_TRAIN_ROWS = []

M27_TRAIN_TARGETS = []

for motif_idx, motif in enumerate(
    M27_MOTIFS
):

    absent = M27_DEV_UNIQUE[M27_SOURCE_LABELS[M27_DEV_UNIQUE, motif_idx] == 0]

    present = M27_DEV_UNIQUE[M27_SOURCE_LABELS[M27_DEV_UNIQUE, motif_idx] == 1]

    n_total = min(M27_CONFIG['training_anchors_per_motif'], len(M27_DEV_UNIQUE))

    n_absent = min(int(0.8 * n_total), len(absent))

    n_present = min(n_total - n_absent, len(present))

    chosen_absent = M27_RNG.choice(absent, size=n_absent, replace=False)

    chosen_present = M27_RNG.choice(present, size=n_present, replace=False)

    selected = np.concatenate([chosen_absent, chosen_present])

    # Fill any remaining quota without duplicate sources.

    if len(selected) < n_total:

        remaining = np.setdiff1d(M27_DEV_UNIQUE, selected)

        extra = M27_RNG.choice(remaining, size=min(n_total - len(selected), len(remaining)), replace=False)

        selected = np.concatenate([selected, extra])

    M27_TRAIN_ROWS.extend(selected.tolist())

    M27_TRAIN_TARGETS.extend([motif_idx] * len(selected))

    absent_fraction = 100.0 * np.mean(M27_SOURCE_LABELS[selected, motif_idx] == 0)

    print(f'{motif:22s} | training pairs: {len(selected):4d} | originally absent: {absent_fraction:6.2f}%')

M27_TRAIN_ROWS = np.asarray(M27_TRAIN_ROWS, dtype=np.int64)

M27_TRAIN_TARGETS = np.asarray(M27_TRAIN_TARGETS, dtype=np.int64)

M27_TRAIN_Z = torch.as_tensor(M27_Z[M27_TRAIN_ROWS], device=M27_DEVICE)

M27_TRAIN_C = torch.as_tensor(M27_TRAIN_TARGETS, device=M27_DEVICE, dtype=torch.long)

M27_TRAIN_DONORS, M27_TRAIN_DONOR_IDX = m27_find_prototypes(M27_TRAIN_Z, M27_TRAIN_C)

print('\nTotal training pairs:', len(M27_TRAIN_ROWS))

# =====================================================================
# 13. FEATURE-WISE CONDITIONING LAYER
# =====================================================================

class M27FiLM(nn.Module):

    def __init__(
        self,
        condition_dim,
        feature_dim,
    ):

        super().__init__()

        self.projection = nn.Linear(condition_dim, 2 * feature_dim)

        nn.init.zeros_(self.projection.weight)

        nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        h,
        condition,
    ):

        gamma, beta = self.projection(condition).chunk(2, dim=-1)

        scale = M27_CONFIG['film_scale']

        gamma = scale * torch.tanh(gamma)

        beta = scale * torch.tanh(beta)

        return h * (1.0 + gamma) + beta

# =====================================================================
# 14. MOTIF-CONDITIONED RESIDUAL BLOCK
# =====================================================================

class M27ResidualBlock(nn.Module):

    def __init__(
        self,
        hidden_dim,
        condition_dim,
        dropout,
    ):

        super().__init__()

        self.norm = nn.LayerNorm(hidden_dim)

        self.film = M27FiLM(condition_dim, hidden_dim)

        self.net = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
        )

    def forward(
        self,
        x,
        condition,
    ):

        h = self.norm(x)

        h = self.film(h, condition)

        h = self.net(h)

        return x + h

# =====================================================================
# 15. MOTIF-CONDITIONED LATENT TRANSPORT NETWORK
# =====================================================================

class M27TransportNetwork(nn.Module):

    def __init__(
        self,
        prototype_assisted=False,
    ):

        super().__init__()

        self.prototype_assisted = prototype_assisted

        latent_dim = M27_LATENT_DIM

        hidden_dim = M27_CONFIG['hidden_dim']

        condition_dim = M27_CONFIG['motif_embedding_dim']

        self.embedding = nn.Embedding(M27_N_MOTIFS, condition_dim)

        input_dim = latent_dim

        if prototype_assisted:

            input_dim += latent_dim

        input_dim += condition_dim

        self.input_layer = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.blocks = nn.ModuleList([
            M27ResidualBlock(
                hidden_dim,
                condition_dim,
                M27_CONFIG["dropout"],
            )
            for _ in range(
                M27_CONFIG[
                    "residual_blocks"
                ]
            )
        ])

        self.shared_head = nn.Linear(hidden_dim, latent_dim)

        self.motif_heads = nn.ModuleList([nn.Linear(hidden_dim, latent_dim) for _ in range(M27_N_MOTIFS)])

        nn.init.zeros_(self.shared_head.weight)

        nn.init.zeros_(self.shared_head.bias)

        for head in self.motif_heads:

            nn.init.zeros_(head.weight)

            nn.init.zeros_(head.bias)

    def forward(
        self,
        z_raw,
        motif_indices,
        donor_z=None,
    ):

        z = m27_normalize(z_raw)

        condition = self.embedding(motif_indices)

        if self.prototype_assisted:

            if donor_z is None:

                raise ValueError(
                    "Prototype-assisted transport "
                    "requires a donor latent vector."
                )

            donor = m27_normalize(donor_z)

            model_input = torch.cat([z, donor - z, condition], dim=-1)

        else:

            model_input = torch.cat([z, condition], dim=-1)

        h = self.input_layer(model_input)

        for block in self.blocks:

            h = block(h, condition)

        shared_delta = self.shared_head(h)

        motif_delta = torch.zeros_like(shared_delta)

        for motif_idx, head in enumerate(
            self.motif_heads
        ):

            positions = torch.where(motif_indices == motif_idx)[0]

            if len(positions):

                motif_delta[positions] = head(h[positions])

        delta = shared_delta + motif_delta

        if self.prototype_assisted:

            alpha = M27_CONFIG['prototype_anchor_fraction']

            correction_scale = M27_CONFIG['prototype_residual_scale']

            endpoint = donor + alpha * (z - donor) + correction_scale * torch.tanh(delta)

        else:

            endpoint = z + delta

        return m27_denormalize(endpoint)

# =====================================================================
# 16. FiLM-ADAPTED ORIGINAL CVAE DECODER
# =====================================================================
#
# Original decoder weights remain frozen.
#
# Trainable conditioning adapters modify hidden features after
# bn1, bn2 and dense3.
#
# Zero initialization preserves the original decoder exactly
# before training.
# =====================================================================

class M27AdaptedDecoder(nn.Module):

    def __init__(self, original_decoder):

        super().__init__()

        self.base = copy.deepcopy(original_decoder)

        self.base.eval()

        for parameter in self.base.parameters():

            parameter.requires_grad_(False)

        required = ['bn1', 'bn2', 'dense3']

        for name in required:

            if not hasattr(
                self.base,
                name,
            ):

                raise RuntimeError(
                    "Original decoder architecture "
                    f"does not expose {name}."
                )

        self.adapters = nn.ModuleDict({
            "bn1": M27FiLM(
                M27_N_MOTIFS,
                self.base.bn1.num_features,
            ),
            "bn2": M27FiLM(
                M27_N_MOTIFS,
                self.base.bn2.num_features,
            ),
            "dense3": M27FiLM(
                M27_N_MOTIFS,
                self.base.dense3.out_features,
            ),
        })

        self._condition = None

        self._handles = []

        for name in required:

            module = getattr(self.base, name)

            self._handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(
        self,
        name,
    ):

        def hook(
            module,
            inputs,
            output,
        ):

            if self._condition is None:

                raise RuntimeError(
                    "Missing FiLM condition."
                )

            return self.adapters[name](output, self._condition)

        return hook

    def train(
        self,
        mode=True,
    ):

        super().train(mode)

        # Preserve frozen batch normalization statistics.

        self.base.eval()

        return self

    def forward(
        self,
        z,
        condition,
    ):

        self._condition = condition

        try:

            return self.base(z, condition)

        finally:

            self._condition = None

# =====================================================================
# 17. DECODER ADAPTER IDENTITY CERTIFICATION
# =====================================================================

print("\nCertifying zero-initialized FiLM identity...")

m27_identity_model = M27AdaptedDecoder(M27_FROZEN_DECODER).to(M27_DEVICE)

m27_identity_model.eval()

with torch.inference_mode():

    original_adj, original_atom = M27_FROZEN_DECODER(m27_test_z, m27_test_c)

    adapted_adj, adapted_atom = m27_identity_model(m27_test_z, m27_test_c)

    M27_IDENTITY_CHECK = {
        "adjacency_max_abs_error": float(
            (
                original_adj
                - adapted_adj
            ).abs().max().item()
        ),
        "atom_max_abs_error": float(
            (
                original_atom
                - adapted_atom
            ).abs().max().item()
        ),
    }

assert M27_IDENTITY_CHECK['adjacency_max_abs_error'] < 1e-05

assert M27_IDENTITY_CHECK['atom_max_abs_error'] < 1e-05

print(M27_IDENTITY_CHECK)

del m27_identity_model

gc.collect()

if torch.cuda.is_available():

    torch.cuda.empty_cache()

# =====================================================================
# 18. DECODER-AWARE GRAPH DISTILLATION LOSS
# =====================================================================
#
# Instead of relying solely on latent endpoint regression,
# the training objective explicitly matches molecular atom
# and bond distributions from verified motif-positive donors.
#
# This is differentiable graph distillation, NOT a claim that
# RDKit motif predicates are differentiable.
#
# Hard motif success is always evaluated separately using RDKit.
# =====================================================================

def m27_graph_distillation_loss(
    student_adj,
    student_atom,
    teacher_adj,
    teacher_atom,
):

    teacher_atom_prob = torch.softmax(teacher_atom.float(), dim=-1)

    teacher_adj_prob = torch.softmax(teacher_adj.float(), dim=-1)

    atom_log_prob = F.log_softmax(student_atom.float(), dim=-1)

    bond_log_prob = F.log_softmax(student_adj.float(), dim=-1)

    # Give greater weight to real atoms than padding.

    active = (1.0 - teacher_atom_prob[..., 0]).detach()

    atom_weight = 0.2 + 0.8 * active

    atom_kl = F.kl_div(atom_log_prob, teacher_atom_prob, reduction='none').sum(dim=-1)

    atom_loss = (atom_kl * atom_weight).sum() / atom_weight.sum().clamp_min(1.0)

    # Focus on pairs of active atoms.

    pair_weight = active.unsqueeze(1) * active.unsqueeze(2)

    n_atoms = student_adj.shape[1]

    off_diagonal = 1.0 - torch.eye(n_atoms, device=student_adj.device)

    pair_weight = (0.05 + 0.95 * pair_weight) * off_diagonal

    bond_kl = F.kl_div(bond_log_prob, teacher_adj_prob, reduction='none').sum(dim=-1)

    bond_loss = (bond_kl * pair_weight).sum() / pair_weight.sum().clamp_min(1.0)

    return atom_loss, bond_loss

# =====================================================================
# 19. TRAINING FUNCTION
# =====================================================================

def m27_train_model(
    model_name,
    prototype_assisted,
):

    print("\n" + "=" * 78)

    print("TRAINING:", model_name)

    print("=" * 78)

    model_start = time.time()

    torch.manual_seed(M27_SEED + int(prototype_assisted))

    transport = M27TransportNetwork(prototype_assisted=prototype_assisted).to(M27_DEVICE)

    adapted_decoder = M27AdaptedDecoder(M27_FROZEN_DECODER).to(M27_DEVICE)

    parameters = [
        p
        for p in itertools.chain(
            transport.parameters(),
            adapted_decoder.adapters.parameters(),
        )
        if p.requires_grad
    ]

    n_parameters = sum((p.numel() for p in parameters))

    print('Trainable parameters:', f'{n_parameters:,}')

    optimizer = torch.optim.AdamW(
        parameters,
        lr=M27_CONFIG[
            "learning_rate"
        ],
        weight_decay=M27_CONFIG[
            "weight_decay"
        ],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=M27_CONFIG['epochs'], eta_min=1e-05)

    history = []

    n_train = len(M27_TRAIN_Z)

    batch_size = M27_CONFIG['batch_size']

    for epoch in range(
        1,
        M27_CONFIG["epochs"] + 1,
    ):

        epoch_start = time.time()

        transport.train()

        adapted_decoder.train()

        order = torch.randperm(n_train, device=M27_DEVICE)

        sums = defaultdict(float)

        total_samples = 0

        for begin in range(
            0,
            n_train,
            batch_size,
        ):

            selected = order[begin:begin + batch_size]

            z0 = M27_TRAIN_Z[selected]

            motif_idx = M27_TRAIN_C[selected]

            donor_z = M27_TRAIN_DONORS[selected]

            condition = M27_EYE[motif_idx]

            with torch.no_grad():

                teacher_adj, teacher_atom = M27_FROZEN_DECODER(donor_z, condition)

            endpoint = transport(z0, motif_idx, donor_z=donor_z if prototype_assisted else None)

            student_adj, student_atom = adapted_decoder(endpoint, condition)

            atom_loss, bond_loss = (
                m27_graph_distillation_loss(
                    student_adj,
                    student_atom,
                    teacher_adj,
                    teacher_atom,
                )
            )

            latent_loss = F.smooth_l1_loss(m27_normalize(endpoint), m27_normalize(donor_z))

            anchor_loss = (m27_normalize(endpoint) - m27_normalize(z0)).square().mean()

            film_loss = torch.stack([
                parameter.square().mean()
                for parameter in (
                    adapted_decoder
                    .adapters
                    .parameters()
                )
            ]).mean()

            loss = (
                M27_CONFIG["lambda_atom"]
                * atom_loss
                + M27_CONFIG["lambda_bond"]
                * bond_loss
                + M27_CONFIG["lambda_latent"]
                * latent_loss
                + M27_CONFIG["lambda_anchor"]
                * anchor_loss
                + M27_CONFIG["lambda_film"]
                * film_loss
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    f"Nonfinite loss in "
                    f"{model_name}, epoch {epoch}."
                )

            optimizer.zero_grad(set_to_none=True)

            loss.backward()

            nn.utils.clip_grad_norm_(parameters, M27_CONFIG['gradient_clip'])

            optimizer.step()

            n_batch = len(selected)

            total_samples += n_batch

            for name, value in {
                "loss": loss,
                "atom_loss": atom_loss,
                "bond_loss": bond_loss,
                "latent_loss": latent_loss,
                "anchor_loss": anchor_loss,
                "film_loss": film_loss,
            }.items():

                sums[name] += float(value.detach().item()) * n_batch

        scheduler.step()

        row = {
            "epoch": epoch,
            **{
                name: value / total_samples
                for name, value in sums.items()
            },
            "learning_rate": float(
                optimizer.param_groups[0]["lr"]
            ),
            "elapsed_seconds": (
                time.time() - epoch_start
            ),
        }

        history.append(row)

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == M27_CONFIG["epochs"]
        ):

            print(
                f"Epoch {epoch:03d}/"
                f"{M27_CONFIG['epochs']} | "
                f"loss={row['loss']:.5f} | "
                f"atom={row['atom_loss']:.5f} | "
                f"bond={row['bond_loss']:.5f} | "
                f"latent={row['latent_loss']:.5f} | "
                f"time={row['elapsed_seconds']:.1f}s"
            )

        pd.DataFrame(history).to_csv(M27_OUTPUT / f'{model_name}_TRAINING.csv', index=False)

        if (
            epoch % 10 == 0
            or epoch == M27_CONFIG["epochs"]
        ):

            torch.save({
                "model_name": model_name,
                "epoch": epoch,
                "prototype_assisted": (
                    prototype_assisted
                ),
                "transport_state_dict": (
                    transport.state_dict()
                ),
                "decoder_adapter_state_dict": (
                    adapted_decoder
                    .adapters
                    .state_dict()
                ),
                "latent_mean": M27_MEAN,
                "latent_std": M27_STD,
                "motifs": M27_MOTIFS,
                "config": M27_CONFIG,
                "original_decoder_sha256": (
                    M27_ORIGINAL_HASH
                ),
            },
                M27_OUTPUT
                / "CHECKPOINTS"
                / f"{model_name}_LATEST.pt"
            )

    transport.eval()

    adapted_decoder.eval()

    print('Training completed in', round(time.time() - model_start, 2), 'seconds.')

    return (transport, adapted_decoder, pd.DataFrame(history))

# =====================================================================
# 20. TRAIN PURE AMORTIZED RESIDUAL TRANSPORT
# =====================================================================

(
    M27_PURE_TRANSPORT,
    M27_PURE_DECODER,
    M27_PURE_HISTORY,
) = m27_train_model(
    "B_residual_FiLM",
    prototype_assisted=False,
)

# =====================================================================
# 21. TRAIN PROTOTYPE-ASSISTED RESIDUAL TRANSPORT
# =====================================================================

(
    M27_PROTO_TRANSPORT,
    M27_PROTO_DECODER,
    M27_PROTO_HISTORY,
) = m27_train_model(
    "D_prototype_residual_FiLM",
    prototype_assisted=True,
)

# =====================================================================
# 22. PAIRED EVALUATION SETUP
# =====================================================================
#
# Identical initial latent vector for every motif request.
#
# One generation per source/motif/method.
#
# No filtering, retries, or acceptance-based denominators.
# =====================================================================

M27_METHODS = ['A_frozen_CVAE', 'B_residual_FiLM', 'C_nearest_prototype', 'D_prototype_residual_FiLM']

M27_EVAL_Z = torch.as_tensor(M27_Z[M27_EVAL_ANCHORS], device=M27_DEVICE)

M27_SOURCE_FINGERPRINTS = {}

for idx in M27_EVAL_ANCHORS:

    source_smiles = M27_SOURCE_CANONICAL[idx]

    source_mol = Chem.MolFromSmiles(source_smiles)

    M27_SOURCE_FINGERPRINTS[int(idx)] = m27_fingerprint(source_mol)

# =====================================================================
# 23. INFERENCE FUNCTION
# =====================================================================

@torch.inference_mode()
def m27_inference(
    method,
    source_z,
    motif_indices,
):

    condition = M27_EYE[motif_indices]

    donor_z = None

    donor_idx = None

    if method == "A_frozen_CVAE":

        endpoint = source_z

        current_decoder = M27_FROZEN_DECODER

    elif method == "B_residual_FiLM":

        endpoint = M27_PURE_TRANSPORT(source_z, motif_indices)

        current_decoder = M27_PURE_DECODER

    elif method == "C_nearest_prototype":

        donor_z, donor_idx = m27_find_prototypes(source_z, motif_indices)

        endpoint = donor_z

        current_decoder = M27_FROZEN_DECODER

    elif method == "D_prototype_residual_FiLM":

        donor_z, donor_idx = m27_find_prototypes(source_z, motif_indices)

        endpoint = M27_PROTO_TRANSPORT(source_z, motif_indices, donor_z=donor_z)

        current_decoder = M27_PROTO_DECODER

    else:

        raise ValueError(
            f"Unknown method: {method}"
        )

    molecules = m27_decode_batch(endpoint, condition, current_decoder)

    displacement = (m27_normalize(endpoint) - m27_normalize(source_z)).norm(dim=-1).cpu().numpy()

    if donor_idx is not None:

        donor_idx = donor_idx.cpu().numpy()

    return (molecules, displacement, donor_idx)

# =====================================================================
# 24. FULL CHEMICAL EVALUATION
# =====================================================================

print("\n" + "=" * 78)
print("PAIRED MOLECULAR GENERATION BENCHMARK")
print("=" * 78)

M27_RESULTS = []

M27_METHOD_TIMES = {}

for method in M27_METHODS:

    method_start = time.time()

    print("\nMETHOD:", method)

    for motif_idx, motif in enumerate(
        M27_MOTIFS
    ):

        motif_start = time.time()

        motif_results = []

        batch_size = M27_CONFIG['decode_batch_size']

        for begin in range(
            0,
            len(M27_EVAL_Z),
            batch_size,
        ):

            end = min(begin + batch_size, len(M27_EVAL_Z))

            z0 = M27_EVAL_Z[begin:end]

            condition_indices = torch.full((len(z0),), motif_idx, device=M27_DEVICE, dtype=torch.long)

            molecules, displacement, donor_indices = m27_inference(method, z0, condition_indices)

            for local, mol in enumerate(
                molecules
            ):

                source_row = int(M27_EVAL_ANCHORS[begin + local])

                source_smiles = M27_SOURCE_CANONICAL[source_row]

                source_has_motif = bool(M27_SOURCE_LABELS[source_row, motif_idx])

                selected_donor_smiles = None

                if donor_indices is not None:

                    selected_donor_smiles = M27_DONOR_SMILES[motif_idx][int(donor_indices[local])]

                record = {
                    "method": method,
                    "anchor_id": source_row,
                    "source_graph": str(
                        M27_GRAPHS[source_row]
                    ),
                    "motif": motif,
                    "motif_idx": motif_idx,
                    "source_smiles": source_smiles,
                    "source_has_motif": (
                        source_has_motif
                    ),
                    "source_absent": (
                        not source_has_motif
                    ),
                    "valid": False,
                    "hit": False,
                    "qualified": False,
                    "quality": False,
                    "source_novel": False,
                    "donor_bank_novel": False,
                    "selected_donor_match": False,
                    "development_source_novel": False,
                    "smiles": None,
                    "selected_donor_smiles": (
                        selected_donor_smiles
                    ),
                    "MW": np.nan,
                    "LogP": np.nan,
                    "HBD": np.nan,
                    "HBA": np.nan,
                    "QED": np.nan,
                    "source_tanimoto": np.nan,
                    "latent_displacement": float(
                        displacement[local]
                    ),
                    **{
                        f"observed_{name}": False
                        for name in M27_MOTIFS
                    },
                }

                if mol is not None:

                    smiles = m27_canonical_smiles(mol)

                    labels = m27_motif_vector(mol)

                    quality = m27_quality(mol)

                    hit = bool(labels[motif_idx])

                    source_novel = bool(smiles != source_smiles)

                    donor_bank_novel = bool(smiles not in M27_ALL_DONOR_SMILES)

                    development_source_novel = bool(smiles not in M27_DEV_SMILES)

                    source_fp = M27_SOURCE_FINGERPRINTS[source_row]

                    product_fp = m27_fingerprint(mol)

                    similarity = float(DataStructs.TanimotoSimilarity(source_fp, product_fp))

                    record.update({
                        "valid": True,
                        "smiles": smiles,
                        "hit": hit,
                        "qualified": bool(
                            hit
                            and source_novel
                            and quality["quality"]
                        ),
                        "source_novel": (
                            source_novel
                        ),
                        "donor_bank_novel": (
                            donor_bank_novel
                        ),
                        "development_source_novel": (
                            development_source_novel
                        ),
                        "selected_donor_match": bool(
                            selected_donor_smiles
                            is not None
                            and smiles
                            == selected_donor_smiles
                        ),
                        "source_tanimoto": similarity,
                        **quality,
                        **{
                            f"observed_{name}": bool(
                                labels[i]
                            )
                            for i, name in enumerate(
                                M27_MOTIFS
                            )
                        },
                    })

                motif_results.append(record)

        M27_RESULTS.extend(motif_results)

        df_motif = pd.DataFrame(motif_results)

        absent_df = df_motif[df_motif.source_absent]

        absent_hit = 100.0 * absent_df.hit.mean() if len(absent_df) else np.nan

        print(
            f"{motif:22s} | "
            f"valid: "
            f"{100 * df_motif.valid.mean():6.2f}% | "
            f"hit: "
            f"{100 * df_motif.hit.mean():6.2f}% | "
            f"absent hit: "
            f"{absent_hit:6.2f}% | "
            f"qualified: "
            f"{100 * df_motif.qualified.mean():6.2f}% | "
            f"elapsed: "
            f"{time.time() - motif_start:.1f}s"
        )

        pd.DataFrame(M27_RESULTS).to_csv(M27_OUTPUT / 'ALL_ATTEMPTS.csv.gz', index=False, compression='gzip')

    M27_METHOD_TIMES[method] = time.time() - method_start

M27_RESULTS_DF = pd.DataFrame(M27_RESULTS)

M27_EXPECTED_ATTEMPTS = len(M27_METHODS) * M27_N_MOTIFS * len(M27_EVAL_ANCHORS)

assert len(M27_RESULTS_DF) == M27_EXPECTED_ATTEMPTS

print('\nTotal completed attempts:', len(M27_RESULTS_DF))

# =====================================================================
# 25. PER-MOTIF SCIENTIFIC METRICS
# =====================================================================

M27_PER_MOTIF = []

for (method, motif), subset in (
    M27_RESULTS_DF.groupby(
        ["method", "motif"],
        sort=False,
    )
):

    absent = subset[subset.source_absent]

    hits = subset[subset.hit]

    qualified = subset[subset.qualified]

    novel_hits = subset[subset.hit & subset.donor_bank_novel]

    M27_PER_MOTIF.append({
        "method": method,
        "motif": motif,
        "attempts": len(subset),
        "validity_pct": (
            100.0 * subset.valid.mean()
        ),
        "hit_pct": (
            100.0 * subset.hit.mean()
        ),
        "absent_attempts": len(absent),
        "absent_hit_pct": (
            100.0 * absent.hit.mean()
            if len(absent)
            else np.nan
        ),
        "qualified_pct": (
            100.0 * subset.qualified.mean()
        ),
        "donor_novel_hit_pct": (
            100.0 * (
                subset.hit
                & subset.donor_bank_novel
            ).mean()
        ),
        "development_novel_hit_pct": (
            100.0 * (
                subset.hit
                & subset.development_source_novel
            ).mean()
        ),
        "selected_donor_copy_pct": (
            100.0
            * subset.selected_donor_match.mean()
        ),
        "distinct_hit_molecules": (
            hits.smiles.nunique()
        ),
        "distinct_qualified_molecules": (
            qualified.smiles.nunique()
        ),
        "distinct_donor_novel_hits": (
            novel_hits.smiles.nunique()
        ),
        "hit_uniqueness_pct": (
            100.0
            * hits.smiles.nunique()
            / len(hits)
            if len(hits)
            else 0.0
        ),
        "mean_QED": subset.QED.mean(),
        "mean_source_tanimoto": (
            subset.source_tanimoto.mean()
        ),
        "mean_latent_displacement": (
            subset.latent_displacement.mean()
        ),
    })

M27_PER_MOTIF_DF = pd.DataFrame(M27_PER_MOTIF)

M27_PER_MOTIF_DF.to_csv(M27_OUTPUT / 'PER_MOTIF_SUMMARY.csv', index=False)

print("\nRAW MOTIF SUCCESS (%)")

M27_HIT_TABLE = (
    M27_PER_MOTIF_DF.pivot(
        index="motif",
        columns="method",
        values="hit_pct",
    )
    .reindex(M27_MOTIFS)
    .reindex(columns=M27_METHODS)
)

display(M27_HIT_TABLE.round(2))

# =====================================================================
# 26. CONDITIONING SELECTIVITY AGAINST RANDOMIZED REQUESTS
# =====================================================================
#
# Permute motif labels within each fixed source anchor.
# The generated molecules are unchanged.
#
# This measures enrichment for the actually requested motif
# relative to a different randomly assigned motif request.
# =====================================================================

M27_RANDOMIZED_RESULTS = []

M27_RANDOMIZED_REPEATS = 50

for method in M27_METHODS:

    subset = M27_RESULTS_DF[M27_RESULTS_DF.method == method].sort_values(['anchor_id', 'motif_idx'])

    observed = subset[[f'observed_{motif}' for motif in M27_MOTIFS]].to_numpy(dtype=bool)

    n_anchors = len(M27_EVAL_ANCHORS)

    observed = observed.reshape(n_anchors, M27_N_MOTIFS, M27_N_MOTIFS)

    actual = np.diagonal(observed, axis1=1, axis2=2).mean()

    references = []

    for repeat in range(
        M27_RANDOMIZED_REPEATS
    ):

        # Independent random motif assignments per anchor.

        permutations = np.stack([M27_RNG.permutation(M27_N_MOTIFS) for _ in range(n_anchors)])

        reference = observed[
            np.arange(n_anchors)[:, None],
            np.arange(M27_N_MOTIFS)[None, :],
            permutations,
        ].mean()

        references.append(reference)

    randomized = float(np.mean(references))

    M27_RANDOMIZED_RESULTS.append({
        "method": method,
        "actual_hit_pct": 100.0 * actual,
        "randomized_reference_pct": (
            100.0 * randomized
        ),
        "gain_over_randomized_pp": (
            100.0 * (actual - randomized)
        ),
    })

M27_RANDOMIZED_DF = pd.DataFrame(M27_RANDOMIZED_RESULTS)

M27_RANDOMIZED_DF.to_csv(M27_OUTPUT / 'RANDOMIZED_CONDITION_CONTROL.csv', index=False)

# =====================================================================
# 27. ONE-TO-MANY GENERATION FROM IDENTICAL LATENT ANCHORS
# =====================================================================

M27_ANCHOR_RESULTS = []

for (method, anchor_id), subset in (
    M27_RESULTS_DF.groupby(
        ["method", "anchor_id"]
    )
):

    successful = subset[subset.hit]

    qualified = subset[subset.qualified]

    donor_novel_successful = subset[subset.hit & subset.donor_bank_novel]

    n_successful = int(successful.motif_idx.nunique())

    n_distinct = int(successful.smiles.nunique())

    M27_ANCHOR_RESULTS.append({
        "method": method,
        "anchor_id": anchor_id,
        "successful_requests": n_successful,
        "distinct_successful_products": n_distinct,
        "qualified_requests": int(
            qualified.motif_idx.nunique()
        ),
        "distinct_qualified_products": int(
            qualified.smiles.nunique()
        ),
        "donor_novel_successful_requests": int(
            donor_novel_successful
            .motif_idx
            .nunique()
        ),
        "all_10_hits": bool(
            n_successful == 10
        ),
        "all_10_distinct_hits": bool(
            n_successful == 10
            and n_distinct == 10
        ),
        "all_10_donor_novel_hits": bool(
            donor_novel_successful
            .motif_idx
            .nunique() == 10
        ),
    })

M27_ANCHOR_DF = pd.DataFrame(M27_ANCHOR_RESULTS)

M27_ANCHOR_DF.to_csv(M27_OUTPUT / 'PER_ANCHOR_SUMMARY.csv', index=False)

# =====================================================================
# 28. OVERALL SCIENTIFIC SUMMARY
# =====================================================================

M27_OVERALL = []

for method in M27_METHODS:

    subset = M27_RESULTS_DF[M27_RESULTS_DF.method == method]

    motif_df = M27_PER_MOTIF_DF[M27_PER_MOTIF_DF.method == method]

    anchor_df = M27_ANCHOR_DF[M27_ANCHOR_DF.method == method]

    absent = subset[subset.source_absent]

    hit_df = subset[subset.hit]

    qualified = subset[subset.qualified]

    random_row = M27_RANDOMIZED_DF[M27_RANDOMIZED_DF.method == method].iloc[0]

    M27_OVERALL.append({
        "method": method,
        "attempts": len(subset),
        "validity_pct": (
            100.0 * subset.valid.mean()
        ),
        "mean_motif_hit_pct": (
            motif_df.hit_pct.mean()
        ),
        "minimum_motif_hit_pct": (
            motif_df.hit_pct.min()
        ),
        "motifs_above_80_pct": int(
            (
                motif_df.hit_pct >= 80.0
            ).sum()
        ),
        "motifs_above_90_pct": int(
            (
                motif_df.hit_pct >= 90.0
            ).sum()
        ),
        "absent_motif_hit_pct": (
            100.0 * absent.hit.mean()
            if len(absent)
            else np.nan
        ),
        "qualified_pct": (
            100.0 * subset.qualified.mean()
        ),
        "donor_novel_hit_pct": (
            100.0 * (
                subset.hit
                & subset.donor_bank_novel
            ).mean()
        ),
        "donor_novel_qualified_pct": (
            100.0 * (
                subset.qualified
                & subset.donor_bank_novel
            ).mean()
        ),
        "selected_donor_copy_pct": (
            100.0
            * subset.selected_donor_match.mean()
        ),
        "distinct_successful_molecules": (
            hit_df.smiles.nunique()
        ),
        "distinct_qualified_molecules": (
            qualified.smiles.nunique()
        ),
        "mean_successful_requests_per_anchor": (
            anchor_df.successful_requests.mean()
        ),
        "mean_distinct_products_per_anchor": (
            anchor_df
            .distinct_successful_products
            .mean()
        ),
        "all_10_anchor_success_pct": (
            100.0
            * anchor_df.all_10_hits.mean()
        ),
        "all_10_distinct_anchor_pct": (
            100.0
            * anchor_df
            .all_10_distinct_hits
            .mean()
        ),
        "all_10_donor_novel_anchor_pct": (
            100.0
            * anchor_df
            .all_10_donor_novel_hits
            .mean()
        ),
        "randomized_reference_pct": float(
            random_row[
                "randomized_reference_pct"
            ]
        ),
        "gain_over_randomized_pp": float(
            random_row[
                "gain_over_randomized_pp"
            ]
        ),
        "mean_source_tanimoto": (
            subset.source_tanimoto.mean()
        ),
        "mean_QED": subset.QED.mean(),
        "generation_seconds": (
            M27_METHOD_TIMES[method]
        ),
        "attempts_per_second": (
            len(subset)
            / M27_METHOD_TIMES[method]
        ),
    })

M27_OVERALL_DF = pd.DataFrame(M27_OVERALL)

M27_OVERALL_DF.to_csv(M27_OUTPUT / 'OVERALL_SUMMARY.csv', index=False)

print("\n" + "=" * 78)
print("OVERALL SCIENTIFIC RESULTS")
print("=" * 78)

display(M27_OVERALL_DF.set_index('method').T.round(4))

# =====================================================================
# 29. SOURCE-GROUPED PAIRED BOOTSTRAP CONFIDENCE INTERVALS
# =====================================================================

M27_BOOTSTRAP_REPLICATES = 1000

M27_BOOT_RNG = np.random.default_rng(M27_SEED + 100)

M27_BOOT_ANCHORS = np.sort(M27_EVAL_ANCHORS)

M27_BOOT_N = len(M27_BOOT_ANCHORS)

M27_BOOT_INDICES = M27_BOOT_RNG.integers(0, M27_BOOT_N, size=(M27_BOOTSTRAP_REPLICATES, M27_BOOT_N))

M27_BOOT_VALUES = {}

M27_BOOT_ROWS = []

for method in M27_METHODS:

    subset = M27_RESULTS_DF[M27_RESULTS_DF.method == method].copy()

    subset['donor_novel_hit'] = subset.hit & subset.donor_bank_novel

    anchor_metrics = subset.groupby(
        "anchor_id"
    ).agg(
        hit=("hit", "mean"),
        valid=("valid", "mean"),
        qualified=("qualified", "mean"),
        donor_novel_hit=(
            "donor_novel_hit",
            "mean",
        ),
    ).reindex(
        M27_BOOT_ANCHORS
    )

    for metric in anchor_metrics.columns:

        values = anchor_metrics[metric].to_numpy(dtype=float)

        bootstrap = 100.0 * values[M27_BOOT_INDICES].mean(axis=1)

        estimate = 100.0 * values.mean()

        M27_BOOT_VALUES[method, metric] = (estimate, bootstrap)

        M27_BOOT_ROWS.append({
            "method": method,
            "metric": metric,
            "estimate_pct": estimate,
            "ci95_low": np.percentile(
                bootstrap,
                2.5,
            ),
            "ci95_high": np.percentile(
                bootstrap,
                97.5,
            ),
        })

    absent_hits = subset.hit & subset.source_absent

    subset["absent_hits"] = absent_hits

    absent_group = subset.groupby(
        "anchor_id"
    ).agg(
        numerator=("absent_hits", "sum"),
        denominator=("source_absent", "sum"),
    ).reindex(
        M27_BOOT_ANCHORS
    )

    numerator = absent_group['numerator'].to_numpy(dtype=float)

    denominator = absent_group['denominator'].to_numpy(dtype=float)

    boot_num = numerator[M27_BOOT_INDICES].sum(axis=1)

    boot_den = denominator[M27_BOOT_INDICES].sum(axis=1)

    bootstrap = np.divide(100.0 * boot_num, boot_den, out=np.full_like(boot_num, np.nan), where=boot_den > 0)

    estimate = 100.0 * numerator.sum() / denominator.sum() if denominator.sum() > 0 else np.nan

    M27_BOOT_VALUES[method, 'absent_hit'] = (estimate, bootstrap)

    M27_BOOT_ROWS.append({
        "method": method,
        "metric": "absent_hit",
        "estimate_pct": estimate,
        "ci95_low": np.nanpercentile(
            bootstrap,
            2.5,
        ),
        "ci95_high": np.nanpercentile(
            bootstrap,
            97.5,
        ),
    })

M27_BOOT_DF = pd.DataFrame(M27_BOOT_ROWS)

M27_BOOT_DF.to_csv(M27_OUTPUT / 'BOOTSTRAP_CI.csv', index=False)

M27_PAIRED_ROWS = []

for method in M27_METHODS[1:]:

    for metric in [
        "hit",
        "valid",
        "qualified",
        "donor_novel_hit",
        "absent_hit",
    ]:

        estimate_a, boot_a = M27_BOOT_VALUES['A_frozen_CVAE', metric]

        estimate_b, boot_b = M27_BOOT_VALUES[method, metric]

        difference = boot_b - boot_a

        M27_PAIRED_ROWS.append({
            "comparison": (
                method
                + " minus A_frozen_CVAE"
            ),
            "metric": metric,
            "difference_pp": (
                estimate_b - estimate_a
            ),
            "ci95_low": np.nanpercentile(
                difference,
                2.5,
            ),
            "ci95_high": np.nanpercentile(
                difference,
                97.5,
            ),
        })

M27_PAIRED_DF = pd.DataFrame(M27_PAIRED_ROWS)

M27_PAIRED_DF.to_csv(M27_OUTPUT / 'PAIRED_METHOD_COMPARISONS.csv', index=False)

print("\nPAIRED BOOTSTRAP COMPARISONS")

display(M27_PAIRED_DF.round(4))

# =====================================================================
# 38. PREDEFINED EXPLORATORY PERFORMANCE GATES
# =====================================================================

M27_DECISIONS = {}

for _, row in M27_OVERALL_DF.iterrows():

    method = row.method

    gates = {
        "validity_gate": bool(
            row.validity_pct
            >= M27_CONFIG[
                "target_validity_pct"
            ]
        ),
        "mean_motif_gate": bool(
            row.mean_motif_hit_pct
            >= M27_CONFIG[
                "target_mean_motif_pct"
            ]
        ),
        "all_motifs_80_pct_gate": bool(
            row.minimum_motif_hit_pct
            >= M27_CONFIG[
                "target_per_motif_pct"
            ]
        ),
        "absent_motif_gate": bool(
            row.absent_motif_hit_pct
            >= M27_CONFIG[
                "target_absent_motif_pct"
            ]
        ),
        "qualified_yield_gate": bool(
            row.qualified_pct
            >= M27_CONFIG[
                "target_qualified_pct"
            ]
        ),
        # Prevent high performance arising entirely from
        # reproduction of motif-positive donor molecules.
        "donor_novel_hit_gate": bool(
            row.donor_novel_hit_pct >= 70.0
        ),
        "same_anchor_distinct_gate": bool(
            row.mean_distinct_products_per_anchor
            >= 8.0
        ),
    }

    passed = all(gates.values())

    M27_DECISIONS[method] = {
        "gates": gates,
        "all_gates_passed": passed,
        "minimum_motif_success_pct": float(
            row.minimum_motif_hit_pct
        ),
        "mean_motif_success_pct": float(
            row.mean_motif_hit_pct
        ),
        "donor_novel_hit_pct": float(
            row.donor_novel_hit_pct
        ),
        "all_10_distinct_anchor_pct": float(
            row.all_10_distinct_anchor_pct
        ),
    }

# =====================================================================
# 39. VERIFY ORIGINAL CHECKPOINT WAS NOT MODIFIED
# =====================================================================

M27_FINAL_ORIGINAL_HASH = m27_model_hash(decoder)

assert M27_FINAL_ORIGINAL_HASH == M27_ORIGINAL_HASH, 'Original decoder parameters were modified.'

print("\nOriginal decoder preservation: PASS")

# =====================================================================
# 40. FINAL SCIENTIFIC REPORT
# =====================================================================

def m27_json_clean(value):

    if isinstance(value, dict):

        return {str(k): m27_json_clean(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):

        return [m27_json_clean(v) for v in value]

    if isinstance(value, np.generic):

        return m27_json_clean(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    return value

M27_REPORT = {
    "module": 27,
    "title": (
        "Decoder-aware motif-conditioned "
        "amortized latent transport"
    ),
    "status": "EXPLORATORY",
    "config": M27_CONFIG,
    "development_rows": int(
        len(M27_DEV_IDX)
    ),
    "evaluation_rows": int(
        len(M27_EVAL_IDX)
    ),
    "evaluation_anchors": int(
        len(M27_EVAL_ANCHORS)
    ),
    "source_graph_overlap": 0,
    "source_smiles_overlap": 0,
    "total_attempts": int(
        len(M27_RESULTS_DF)
    ),
    "original_decoder_preserved": True,
    "original_decoder_sha256": (
        M27_ORIGINAL_HASH
    ),
    "film_initialization_identity": (
        M27_IDENTITY_CHECK
    ),
    "donor_bank_sizes": {
        motif: len(
            M27_DONOR_BANKS[idx]
        )
        for idx, motif in enumerate(
            M27_MOTIFS
        )
    },
    "overall_results": (
        M27_OVERALL_DF.to_dict(
            orient="records"
        )
    ),
    "per_motif_results": (
        M27_PER_MOTIF_DF.to_dict(
            orient="records"
        )
    ),
    "performance_gates": (
        M27_DECISIONS
    ),
    "total_elapsed_seconds": (
        time.time() - M27_START_TIME
    ),
    "scientific_limitations": [
        "Module 26 protocol remains unchanged.",
        "Module 27 is a new exploratory experiment.",
        "Module 26 data were previously examined.",
        "The graph-disjoint evaluation partition "
        "is not an untouched external test set.",
        "Prototype-assisted methods use a "
        "development-set latent donor bank.",
        "Source-relative novelty does not establish "
        "novelty against the complete CVAE "
        "training dataset.",
        "Donor-bank novelty is evaluated separately.",
        "The differentiable objective is graph "
        "distillation from verified positive donors, "
        "not direct differentiable SMARTS matching.",
        "No rejection sampling or repeated decoding "
        "is used during evaluation.",
        "All invalid outputs remain in raw "
        "success denominators.",
        "Motif predicates are overlapping "
        "rather than mutually exclusive.",
        "High individual motif success does not "
        "establish simultaneous motif conjunctions.",
        "The 80–90% target is a development "
        "objective, not a guaranteed outcome.",
    ],
}

(M27_OUTPUT / "FINAL_SCIENTIFIC_REPORT.json").write_text(
    json.dumps(
        m27_json_clean(M27_REPORT),
        indent=2,
        allow_nan=False,
    )
)

# =====================================================================
# 41. FINAL RESULTS AND SCIENTIFIC DECISION
# =====================================================================

print("\n" + "=" * 78)
print("MODULE 27 COMPLETE")
print("=" * 78)

print("\nPER-MOTIF RAW SUCCESS (%)")

display(M27_HIT_TABLE.round(2))

print("\nORIGINALLY ABSENT MOTIF SUCCESS (%)")

display(
    M27_PER_MOTIF_DF.pivot(
        index="motif",
        columns="method",
        values="absent_hit_pct",
    )
    .reindex(M27_MOTIFS)
    .reindex(columns=M27_METHODS)
    .round(2)
)

print("\nDONOR-NOVEL MOTIF SUCCESS (%)")

display(
    M27_PER_MOTIF_DF.pivot(
        index="motif",
        columns="method",
        values="donor_novel_hit_pct",
    )
    .reindex(M27_MOTIFS)
    .reindex(columns=M27_METHODS)
    .round(2)
)

print("\nOVERALL SUMMARY")

display(
    M27_OVERALL_DF[[
        "method",
        "validity_pct",
        "mean_motif_hit_pct",
        "minimum_motif_hit_pct",
        "motifs_above_80_pct",
        "absent_motif_hit_pct",
        "qualified_pct",
        "donor_novel_hit_pct",
        "all_10_anchor_success_pct",
        "all_10_distinct_anchor_pct",
        "mean_distinct_products_per_anchor",
    ]].round(3)
)

print("\nPERFORMANCE GATES")

for method, decision in (
    M27_DECISIONS.items()
):

    print("\n", method)

    for gate, passed in (
        decision["gates"].items()
    ):

        print(f"  {('PASS' if passed else 'FAIL')} | {gate}")

    print('  OVERALL:', 'PASS' if decision['all_gates_passed'] else 'NOT ALL TARGETS MET')

M27_PURE_PASSED = M27_DECISIONS['B_residual_FiLM']['all_gates_passed']

M27_PROTO_PASSED = M27_DECISIONS['D_prototype_residual_FiLM']['all_gates_passed']

print("\n" + "=" * 78)
print("SCIENTIFIC INTERPRETATION")
print("=" * 78)

if M27_PURE_PASSED:

    print(
        "STRONG EXPLORATORY RESULT: "
        "Pure amortized residual transport with "
        "decoder conditioning satisfies all "
        "development targets. Independent "
        "validation is required."
    )

elif M27_PROTO_PASSED:

    print(
        "PROTOTYPE-ASSISTED RESULT: "
        "All development targets are satisfied "
        "by prototype-assisted transport. "
        "Do not interpret this as equivalent "
        "to retrieval-free latent transport."
    )

else:

    print(
        "PARTIAL OR LIMITED RESULT: "
        "One or more development targets "
        "remain unmet. Inspect per-motif "
        "success, absent-motif introduction, "
        "donor novelty, and molecular diversity."
    )

print("\nOriginal models preserved: YES")

print("Original source data modified: NO")

print("Evaluation rejection sampling: NO")

print("Independent confirmatory validation: NOT YET")

print('Total experimental attempts:', len(M27_RESULTS_DF))

print('Total elapsed minutes:', round((time.time() - M27_START_TIME) / 60.0, 2))

print("\nOUTPUT DIRECTORY:")

print(M27_OUTPUT)

print("\nPrincipal output files:")

for filename in [
    "FINAL_SCIENTIFIC_REPORT.json",
    "CONFIG.json",
    "OVERALL_SUMMARY.csv",
    "PER_MOTIF_SUMMARY.csv",
    "PER_ANCHOR_SUMMARY.csv",
    "BOOTSTRAP_CI.csv",
    "PAIRED_METHOD_COMPARISONS.csv",
    "RANDOMIZED_CONDITION_CONTROL.csv",
    "ALL_ATTEMPTS.csv.gz",
    "GRAPH_GROUPED_SPLIT.npz",
    "DONOR_METADATA.csv",
    "CHECKPOINTS/",
    "DONOR_BANKS/",
]:

    print("  ", filename)

print("\n" + "=" * 78)
print("MODULE 27 FINISHED SUCCESSFULLY")
print("=" * 78)

# =====================================================================
# MODULE 28 — FINAL REWARD-GUIDED EXTENSION OF MODULE 27
# =====================================================================
#
# Executed immediately after decoder-aware transport training.
#
# This is the FINAL bounded exploratory extension of the existing
# manuscript, NOT a new standalone molecular-generation project.
#
# Retained:
#   - Original trained CVAE and molecular graph reconstruction
#   - Original ten overlapping motif predicates
#   - Module 27 Model B residual transport and FiLM decoder
#   - Original 128-dimensional latent representation
#   - Existing molecular quality criteria
#
# New:
#   - Lightweight stochastic residual correction
#   - Direct RDKit-based motif reward during training
#   - Explicit donor-copying penalty
#   - Molecular diversity reward
#   - Source-novelty reward when the original reference is recoverable
#
# Fixed computational budget:
#   - 400 training updates
#   - 100 decoded molecules per training update
#   - 40,000 total reward-training attempts
#   - One final matched evaluation
#
# No architecture search, automatic hyperparameter tuning,
# rejection sampling, or subsequent development cycles.
#
# IMPORTANT:
# Module 27 used a partition of the previously examined Module 21
# held-out data. This extension remains EXPLORATORY and must not
# replace the original manuscript's confirmatory benchmark.
#
# Reuses the decoder-aware transport fitted earlier in this script.
# =====================================================================

import os
import gc
import copy
import time
import json
import random
import hashlib
import inspect

from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from functools import lru_cache

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Normal

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, QED
from rdkit.Chem.Scaffolds import MurckoScaffold

from IPython.display import display

import matplotlib.pyplot as plt

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

# =====================================================================
# 1. FIXED EXPERIMENTAL CONFIGURATION
# =====================================================================

M28_CONFIG = {
    "seed": 20261208,
    # Fixed training budget
    "training_updates": 400,
    "anchors_per_motif_per_update": 2,
    "rollouts_per_anchor": 5,
    # Lightweight extension
    "hidden_dim": 256,
    "motif_embedding_dim": 32,
    "maximum_mean_correction": 0.75,
    # Stochastic latent exploration
    "initial_sigma": 0.12,
    "minimum_sigma": 0.04,
    "maximum_sigma": 0.35,
    # Optimization
    "learning_rate": 2e-4,
    "weight_decay": 1e-5,
    "gradient_clip": 1.0,
    # Regularization
    "mean_correction_penalty": 0.025,
    "latent_prior_penalty": 0.002,
    "entropy_weight": 0.002,
    "sigma_regularization": 0.01,
    # Chemistry reward
    "reward_invalid": -1.0,
    "reward_valid": 0.10,
    "reward_motif": 1.00,
    "reward_absent_motif": 0.50,
    "reward_quality": 0.50,
    "reward_donor_novel": 2.00,
    "reward_source_novel": 0.75,
    "penalty_donor_copy": 1.50,
    "penalty_source_copy": 0.75,
    "penalty_duplicate": 0.35,
    "penalty_high_donor_similarity": 0.60,
    "donor_similarity_threshold": 0.85,
    "reward_anchor_similarity": 0.10,
    # Evaluation
    "evaluation_anchors": 500,
    "decode_batch_size": 128,
    "bootstrap_replicates": 1500,
    # Final predefined scientific targets
    "target_validity_pct": 98.0,
    "target_mean_hit_pct": 85.0,
    "target_minimum_motif_pct": 80.0,
    "target_absent_hit_pct": 80.0,
    "target_donor_novel_hit_pct": 70.0,
    "target_donor_novel_qualified_pct": 65.0,
    "target_distinct_products_per_anchor": 8.0,
    "target_all_10_distinct_anchor_pct": 20.0,
}

M28_SEED = M28_CONFIG["seed"]

random.seed(M28_SEED)
np.random.seed(M28_SEED)
torch.manual_seed(M28_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(M28_SEED)

M28_RNG = np.random.default_rng(M28_SEED)

M28_START = time.time()

print("=" * 78)
print("MODULE 28 — FINAL REWARD-GUIDED EXTENSION")
print("=" * 78)

# =====================================================================
# 2. VERIFY MODULE 27 RUNTIME
# =====================================================================

M28_DEVICE = M27_DEVICE
M28_MOTIFS = list(M27_MOTIFS)
M28_K = len(M28_MOTIFS)
M28_DIM = M27_LATENT_DIM

assert M28_K == 10
assert M28_DIM == 128

M28_BASE = Path(M27_OUTPUT).parent.parent

M28_OUTPUT = (
    M28_BASE
    / "MULTIMOTIF_MODULE28_FINAL_REWARD_EXTENSION"
    / datetime.now().strftime("run_%Y%m%d_%H%M%S")
)

M28_OUTPUT.mkdir(parents=True, exist_ok=False)

(M28_OUTPUT / "FIGURES").mkdir()
(M28_OUTPUT / "CHECKPOINTS").mkdir()

(M28_OUTPUT / 'CONFIG.json').write_text(json.dumps(M28_CONFIG, indent=2))

M28_ORIGINAL_HASH = m27_model_hash(decoder)

M28_MODULE27_TRANSPORT_HASH = m27_model_hash(M27_PURE_TRANSPORT)

M28_MODULE27_DECODER_HASH = m27_model_hash(M27_PURE_DECODER)

M27_PURE_TRANSPORT.eval()
M27_PURE_DECODER.eval()
M27_FROZEN_DECODER.eval()

print("Device:", M28_DEVICE)

if M28_DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Latent dimension:", M28_DIM)
print("Motifs:", M28_MOTIFS)
print("Module 27 directory:", M27_OUTPUT)
print("Module 28 directory:", M28_OUTPUT)

print("\n[PASS] Existing architecture recovered")

# =====================================================================
# 3. RECOVER ORIGINAL SOURCE-NOVELTY REFERENCE
# =====================================================================
#
# The manuscript defines qualified molecules relative to the complete
# original 93,814-molecule graph-eligible ZINC source.
#
# Module 27 used a weaker source-anchor novelty criterion.
#
# Attempt to recover the original full reference from the current
# runtime. Never silently substitute the development anchor set for
# the complete ZINC inventory.
#
# Optional manual overrides are supported if automatic recovery fails.
# =====================================================================

# Use the exact graph-key inventory loaded from the original dataset in Module 26.
# The historical reward experiment used a canonical-SMILES fallback when no
# original preprocessing standardizer was available. Retain that fallback
# explicitly rather than searching notebook globals; qualify its limitation.
M28_EXPECTED_SOURCE_SIZE = 93814
assert len(NOVELTY_REFERENCE) == M28_EXPECTED_SOURCE_SIZE
M28_PROBE_SMILES = [str(M27_SOURCE_CANONICAL[int(i)]) for i in M27_DEV_UNIQUE[:100]]
coverage = float(np.mean([s in NOVELTY_REFERENCE for s in M28_PROBE_SMILES]))
parse_fraction = float(np.mean([Chem.MolFromSmiles(s) is not None for s in sorted(NOVELTY_REFERENCE)[:100]]))
M28_FULL_SOURCE_AVAILABLE = coverage >= 0.95 and parse_fraction >= 0.95
M28_SOURCE_REFERENCE = NOVELTY_REFERENCE if M28_FULL_SOURCE_AVAILABLE else None
M28_SOURCE_REFERENCE_NAME = "NOVELTY_REFERENCE" if M28_FULL_SOURCE_AVAILABLE else None
M28_STANDARDIZATION_RECOVERED = False
M28_STANDARDIZER = None
M28_STANDARDIZER_NAME = None
M28_STANDARDIZER_MODE = None

@lru_cache(maxsize=100000)
def m28_standardize_cached(smiles):
    return m27_canonical_smiles(smiles)

M28_REFERENCE_REPORT = {
    "full_source_available": bool(M28_FULL_SOURCE_AVAILABLE),
    "source_reference_name": M28_SOURCE_REFERENCE_NAME,
    "source_reference_path": str(FILES["source_dataset"]),
    "source_reference_column": "graph_key_smiles",
    "source_reference_candidates": [{"name": "NOVELTY_REFERENCE", "rows": len(NOVELTY_REFERENCE),
        "unique_smiles": len(NOVELTY_REFERENCE), "development_anchor_coverage": coverage,
        "sample_parse_fraction": parse_fraction, "accepted": bool(M28_FULL_SOURCE_AVAILABLE)}],
    "source_reference_unique_size": len(NOVELTY_REFERENCE) if M28_FULL_SOURCE_AVAILABLE else None,
    "standardizer_recovered": False,
    "standardizer_name": None,
    "standardizer_mode": None,
    "qualification_caveat": "RDKit canonicalization fallback; exact original preprocessing equivalence remains unverified.",
}
if M28_FULL_SOURCE_AVAILABLE:
    reference_hash = hashlib.sha256()
    for smiles in sorted(M28_SOURCE_REFERENCE):
        reference_hash.update(smiles.encode())
        reference_hash.update(b"\n")
    M28_REFERENCE_REPORT["source_reference_sha256"] = reference_hash.hexdigest()
else:
    print("[WARNING] Source-reference audit failed; original-source qualification unavailable.")
(M28_OUTPUT / "SOURCE_REFERENCE_AUDIT.json").write_text(json.dumps(M28_REFERENCE_REPORT, indent=2))
print("[NOTE] Module 28 uses explicit RDKit canonicalization fallback.")

# =====================================================================
# 5. LOCK TRAINING AND EVALUATION ANCHORS
# =====================================================================
#
# Use the existing Module 27 development partition for training.
#
# Reuse the 500 previously examined evaluation anchors for a paired
# exploratory comparison with Model B.
#
# These are NOT a new untouched test set.
# =====================================================================

M28_TRAIN_ANCHORS = np.asarray(M27_DEV_UNIQUE, dtype=np.int64)

M28_EVAL_ANCHORS = np.asarray(M27_EVAL_ANCHORS[:M28_CONFIG['evaluation_anchors']], dtype=np.int64)

assert len(M28_TRAIN_ANCHORS) > 0
assert len(M28_EVAL_ANCHORS) > 0

M28_TRAIN_GROUPS = set(M27_GROUPS[M28_TRAIN_ANCHORS].tolist())

M28_EVAL_GROUPS = set(M27_GROUPS[M28_EVAL_ANCHORS].tolist())

assert not M28_TRAIN_GROUPS & M28_EVAL_GROUPS

M28_TRAIN_SMILES = set(M27_SOURCE_CANONICAL[M28_TRAIN_ANCHORS].tolist())

M28_EVAL_SMILES = set(M27_SOURCE_CANONICAL[M28_EVAL_ANCHORS].tolist())

assert not M28_TRAIN_SMILES & M28_EVAL_SMILES

np.savez_compressed(
    M28_OUTPUT / "FIXED_EXPERIMENT_SPLIT.npz",
    training_anchors=M28_TRAIN_ANCHORS,
    evaluation_anchors=M28_EVAL_ANCHORS,
)

M28_ABSENT_POOLS = {}

M28_PRESENT_POOLS = {}

for motif_idx in range(M28_K):

    M28_ABSENT_POOLS[motif_idx] = M28_TRAIN_ANCHORS[M27_SOURCE_LABELS[M28_TRAIN_ANCHORS, motif_idx] == 0]

    M28_PRESENT_POOLS[motif_idx] = M28_TRAIN_ANCHORS[M27_SOURCE_LABELS[M28_TRAIN_ANCHORS, motif_idx] == 1]

print("\nTraining anchors:", len(M28_TRAIN_ANCHORS))
print("Evaluation anchors:", len(M28_EVAL_ANCHORS))
print("Training/evaluation graph overlap: 0")
print("Evaluation status: previously examined, exploratory")

# =====================================================================
# 6. PREPARE DONOR NOVELTY AND FINGERPRINT REFERENCES
# =====================================================================
#
# Donor molecules are used exclusively for training-time penalties
# and post-generation evaluation.
#
# They are NEVER supplied to the inference network.
# =====================================================================

M28_DONOR_SET = set()

M28_DONOR_FPS = {}

M28_ALL_DONOR_FP_LIST = []

for motif_idx in range(M28_K):

    motif_fps = []

    for smiles in M27_DONOR_SMILES[motif_idx]:

        canonical = m27_canonical_smiles(smiles)

        if canonical is None:
            continue

        standardized = m28_standardize_cached(canonical)

        if standardized is None:
            continue

        mol = Chem.MolFromSmiles(standardized)

        if mol is None:
            continue

        M28_DONOR_SET.add(standardized)

        motif_fps.append(m27_fingerprint(mol))

    M28_DONOR_FPS[motif_idx] = motif_fps

    M28_ALL_DONOR_FP_LIST.extend(motif_fps)

print("\nUnique standardized donor molecules:", len(M28_DONOR_SET))

M28_SOURCE_FPS = {}

M28_SOURCE_STD_SMILES = {}

M28_ALL_REQUIRED_ANCHORS = np.unique(np.concatenate([M28_TRAIN_ANCHORS, M28_EVAL_ANCHORS]))

for source_row in M28_ALL_REQUIRED_ANCHORS:

    source_row = int(source_row)

    smiles = str(M27_SOURCE_CANONICAL[source_row])

    standardized = m28_standardize_cached(smiles)

    if standardized is None:

        standardized = m27_canonical_smiles(smiles)

    mol = Chem.MolFromSmiles(standardized)

    if mol is None:

        raise RuntimeError(
            f"Invalid original source molecule: {source_row}"
        )

    M28_SOURCE_STD_SMILES[source_row] = standardized

    M28_SOURCE_FPS[source_row] = m27_fingerprint(mol)

# =====================================================================
# 7. EXACT MOLECULAR SCORING
# =====================================================================

@lru_cache(maxsize=100000)
def m28_cached_molecule_properties(canonical_smiles):

    mol = Chem.MolFromSmiles(canonical_smiles)

    if mol is None:
        return None

    labels = m27_motif_vector(mol)

    quality = m27_quality(mol)

    donor_novel = canonical_smiles not in M28_DONOR_SET

    full_source_novel = canonical_smiles not in M28_SOURCE_REFERENCE if M28_FULL_SOURCE_AVAILABLE else None

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

    return {
        "smiles": canonical_smiles,
        "labels": tuple(bool(x) for x in labels),
        "donor_novel": donor_novel,
        "full_source_novel": full_source_novel,
        "scaffold": scaffold,
        "fingerprint": m27_fingerprint(mol),
        "quality": bool(quality["quality"]),
        "QED": float(quality["QED"]),
        "MW": float(quality["MW"]),
        "LogP": float(quality["LogP"]),
        "HBD": int(quality["HBD"]),
        "HBA": int(quality["HBA"]),
    }

@lru_cache(maxsize=100000)
def m28_max_donor_similarity(smiles, motif_idx):

    properties = m28_cached_molecule_properties(smiles)

    if properties is None:
        return 0.0

    # Exact copying of any donor is already penalized separately.

    if not properties["donor_novel"]:
        return 1.0

    # Compare fingerprint similarity against the requested motif bank.

    fps = M28_DONOR_FPS[motif_idx]

    if not fps:
        return 0.0

    similarities = DataStructs.BulkTanimotoSimilarity(properties['fingerprint'], fps)

    return float(max(similarities))

def m28_score_molecule(mol, motif_idx, source_row):

    source_row = int(source_row)

    source_absent = not bool(M27_SOURCE_LABELS[source_row, motif_idx])

    record = {
        "valid": False,
        "hit": False,
        "source_absent": source_absent,
        "donor_novel": False,
        "anchor_novel": False,
        "full_source_novel": (
            False if M28_FULL_SOURCE_AVAILABLE else None
        ),
        "quality": False,
        "qualified": (
            False if M28_FULL_SOURCE_AVAILABLE else None
        ),
        "donor_novel_hit": False,
        "donor_novel_qualified": (
            False if M28_FULL_SOURCE_AVAILABLE else None
        ),
        "donor_novel_quality_hit": False,
        "smiles": None,
        "scaffold": None,
        "QED": np.nan,
        "MW": np.nan,
        "LogP": np.nan,
        "HBD": np.nan,
        "HBA": np.nan,
        "source_tanimoto": np.nan,
        "max_donor_tanimoto": np.nan,
        "reward": M28_CONFIG["reward_invalid"],
        **{
            f"observed_{motif}": False
            for motif in M28_MOTIFS
        },
    }

    if mol is None:
        return record

    raw_canonical = m27_canonical_smiles(mol)

    if raw_canonical is None:
        return record

    canonical = m28_standardize_cached(raw_canonical)

    if canonical is None:
        return record

    properties = m28_cached_molecule_properties(canonical)

    if properties is None:
        return record

    labels = properties["labels"]

    hit = bool(labels[motif_idx])

    donor_novel = bool(properties["donor_novel"])

    anchor_novel = canonical != M28_SOURCE_STD_SMILES[source_row]

    quality = properties["quality"]

    full_source_novel = properties["full_source_novel"]

    similarity = float(DataStructs.TanimotoSimilarity(M28_SOURCE_FPS[source_row], properties['fingerprint']))

    reward = M28_CONFIG["reward_valid"]

    donor_similarity = np.nan

    if hit:

        reward += M28_CONFIG["reward_motif"]

        if source_absent:

            reward += M28_CONFIG["reward_absent_motif"]

        if quality:

            reward += M28_CONFIG["reward_quality"]

        if donor_novel:

            reward += M28_CONFIG["reward_donor_novel"]

        else:

            reward -= M28_CONFIG["penalty_donor_copy"]

        if M28_FULL_SOURCE_AVAILABLE:

            if full_source_novel:

                reward += M28_CONFIG["reward_source_novel"]

            else:

                reward -= M28_CONFIG["penalty_source_copy"]

        if not anchor_novel:

            reward -= M28_CONFIG["penalty_source_copy"]

        donor_similarity = m28_max_donor_similarity(canonical, motif_idx)

        threshold = M28_CONFIG['donor_similarity_threshold']

        excess_similarity = max(0.0, donor_similarity - threshold) / max(1.0 - threshold, 1e-06)

        reward -= M28_CONFIG['penalty_high_donor_similarity'] * excess_similarity

        # Weakly reward retaining some source-dependent chemistry,
        # but never reward exact source copying.

        if anchor_novel and donor_novel:

            reward += M28_CONFIG['reward_anchor_similarity'] * similarity

    qualified = bool(hit and quality and full_source_novel) if M28_FULL_SOURCE_AVAILABLE else None

    donor_novel_qualified = bool(qualified and donor_novel) if M28_FULL_SOURCE_AVAILABLE else None

    record.update({
        "valid": True,
        "hit": hit,
        "donor_novel": donor_novel,
        "anchor_novel": anchor_novel,
        "full_source_novel": full_source_novel,
        "quality": quality,
        "qualified": qualified,
        "donor_novel_hit": bool(hit and donor_novel),
        "donor_novel_qualified": donor_novel_qualified,
        "donor_novel_quality_hit": bool(
            hit
            and donor_novel
            and quality
            and anchor_novel
        ),
        "smiles": canonical,
        "scaffold": properties["scaffold"],
        "QED": properties["QED"],
        "MW": properties["MW"],
        "LogP": properties["LogP"],
        "HBD": properties["HBD"],
        "HBA": properties["HBA"],
        "source_tanimoto": similarity,
        "max_donor_tanimoto": donor_similarity,
        "reward": float(reward),
        **{
            f"observed_{motif}": bool(labels[i])
            for i, motif in enumerate(M28_MOTIFS)
        },
    })

    return record

# =====================================================================
# 8. LIGHTWEIGHT STOCHASTIC EXTENSION
# =====================================================================
#
# Module 27 Model B is frozen.
#
# Its endpoint provides the initial mean:
#
#   z_B = T_B(z0, c)
#
# The extension learns:
#
#   z_new = z_B + delta(z0, z_B, c) + sigma(z0, z_B, c)*epsilon
#
# Corrections are expressed in standardized latent coordinates.
#
# Neither prototypes nor molecular graphs are retrieved at inference.
# =====================================================================

class M28RewardTransport(nn.Module):

    def __init__(self):

        super().__init__()

        hidden = M28_CONFIG["hidden_dim"]

        embedding_dim = M28_CONFIG["motif_embedding_dim"]

        self.embedding = nn.Embedding(M28_K, embedding_dim)

        self.input_projection = nn.Sequential(
            nn.Linear(
                2 * M28_DIM + embedding_dim,
                hidden,
            ),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.mean_head = nn.Linear(hidden, M28_DIM)

        self.sigma_head = nn.Linear(hidden, M28_DIM)

        nn.init.zeros_(self.mean_head.weight)

        nn.init.zeros_(self.mean_head.bias)

        nn.init.zeros_(self.sigma_head.weight)

        # Initialize sigma to the predefined starting value.

        sigma_min = M28_CONFIG["minimum_sigma"]

        sigma_max = M28_CONFIG["maximum_sigma"]

        sigma_initial = M28_CONFIG["initial_sigma"]

        ratio = (sigma_initial - sigma_min) / (sigma_max - sigma_min)

        initial_bias = np.log(ratio / (1.0 - ratio))

        nn.init.constant_(self.sigma_head.bias, float(initial_bias))

    def forward(self, source_z, baseline_z, motif_indices):

        source = m27_normalize(source_z)

        baseline = m27_normalize(baseline_z)

        condition = self.embedding(motif_indices)

        h = self.input_projection(torch.cat([source, baseline, condition], dim=-1))

        h = h + self.block1(h)

        h = h + self.block2(h)

        correction = M28_CONFIG['maximum_mean_correction'] * torch.tanh(self.mean_head(h))

        mean = baseline + correction

        sigma = (
            M28_CONFIG["minimum_sigma"]
            + (
                M28_CONFIG["maximum_sigma"]
                - M28_CONFIG["minimum_sigma"]
            )
            * torch.sigmoid(self.sigma_head(h))
        )

        return mean, sigma, correction

M28_POLICY = M28RewardTransport().to(M28_DEVICE)

print('\nNew trainable parameters:', sum((p.numel() for p in M28_POLICY.parameters() if p.requires_grad)))

# =====================================================================
# 9. FROZEN MODULE 27 BASELINE ENDPOINTS
# =====================================================================

@torch.no_grad()
def m28_baseline_endpoint(source_z, motif_indices):

    return M27_PURE_TRANSPORT(source_z, motif_indices).detach()

@torch.no_grad()
def m28_decode_endpoint(normalized_z, motif_indices):

    raw_z = m27_denormalize(normalized_z)

    conditions = M27_EYE[motif_indices]

    return m27_decode_batch(raw_z, conditions, M27_PURE_DECODER)

# =====================================================================
# 10. PREFLIGHT COMPATIBILITY AND INITIALIZATION
# =====================================================================

M28_PROBE_ROWS = M28_TRAIN_ANCHORS[:10]

M28_PROBE_Z = torch.as_tensor(M27_Z[M28_PROBE_ROWS], dtype=torch.float32, device=M28_DEVICE)

M28_PROBE_C = torch.arange(10, device=M28_DEVICE, dtype=torch.long)

M28_PROBE_BASE = m28_baseline_endpoint(M28_PROBE_Z, M28_PROBE_C)

M28_POLICY.eval()

with torch.no_grad():

    probe_mean, probe_sigma, probe_correction = M28_POLICY(M28_PROBE_Z, M28_PROBE_BASE, M28_PROBE_C)

    identity_error = float((m27_denormalize(probe_mean) - M28_PROBE_BASE).abs().max().item())

assert identity_error < 1e-5

assert torch.isfinite(probe_sigma).all()

assert torch.allclose(probe_sigma, torch.full_like(probe_sigma, M28_CONFIG['initial_sigma']), atol=1e-05)

M28_PROBE_MOLS = m28_decode_endpoint(probe_mean, M28_PROBE_C)

M28_PROBE_VALID = sum((mol is not None for mol in M28_PROBE_MOLS))

assert M28_PROBE_VALID > 0

print("\n[PASS] Zero-residual initialization")

print("Initial endpoint maximum error:", identity_error)

print("Initial exploration sigma:", float(probe_sigma.mean()))

print("Preflight decoded molecules:", M28_PROBE_VALID, "/ 10")

del probe_mean, probe_sigma, probe_correction

gc.collect()

if torch.cuda.is_available():

    torch.cuda.empty_cache()

# =====================================================================
# 11. MOTIF-BALANCED COUNTERFACTUAL TRAINING SAMPLER
# =====================================================================

def m28_sample_training_anchors():

    rows = []

    targets = []

    per_motif = M28_CONFIG['anchors_per_motif_per_update']

    for motif_idx in range(M28_K):

        absent_pool = M28_ABSENT_POOLS[motif_idx]

        present_pool = M28_PRESENT_POOLS[motif_idx]

        selected = []

        # Prioritize introduction of previously absent motifs.

        for _ in range(per_motif):

            if len(absent_pool) and M28_RNG.random() < 0.80:

                pool = absent_pool

            elif len(present_pool):

                pool = present_pool

            elif len(absent_pool):

                pool = absent_pool

            else:

                pool = M28_TRAIN_ANCHORS

            selected.append(int(M28_RNG.choice(pool)))

        rows.extend(selected)

        targets.extend([motif_idx] * per_motif)

    order = M28_RNG.permutation(len(rows))

    return (np.asarray(rows, dtype=np.int64)[order], np.asarray(targets, dtype=np.int64)[order])

# =====================================================================
# 12. DIRECT CHEMISTRY-REWARD TRAINING
# =====================================================================
#
# REINFORCE with a leave-one-out baseline within each group of
# independently sampled endpoints.
#
# No gradient through RDKit is assumed.
#
# Graph imitation is removed completely from this extension.
#
# Duplicate rollouts receive a penalty to discourage mode collapse.
#
# A fixed number of updates is executed; the evaluation set is never
# used for training decisions or checkpoint selection.
# =====================================================================

M28_OPTIMIZER = torch.optim.AdamW(
    M28_POLICY.parameters(),
    lr=M28_CONFIG["learning_rate"],
    weight_decay=M28_CONFIG["weight_decay"],
)

M28_SCHEDULER = torch.optim.lr_scheduler.CosineAnnealingLR(
    M28_OPTIMIZER,
    T_max=M28_CONFIG["training_updates"],
    eta_min=3e-5,
)

M28_HISTORY = []

M28_TRAINING_ATTEMPTS = 0

M28_TRAIN_BEGIN = time.time()

M28_ROLLOUTS = M28_CONFIG["rollouts_per_anchor"]

assert M28_ROLLOUTS >= 2

print("\n" + "=" * 78)
print("TRAINING FINAL REWARD-GUIDED CORRECTION")
print("=" * 78)

print(
    "Fixed reward-training budget:",
    M28_CONFIG["training_updates"]
    * M28_CONFIG["anchors_per_motif_per_update"]
    * M28_K
    * M28_ROLLOUTS,
)

for update in range(
    1,
    M28_CONFIG["training_updates"] + 1,
):

    M28_POLICY.train()

    source_rows, target_indices = m28_sample_training_anchors()

    n_groups = len(source_rows)

    z0 = torch.as_tensor(M27_Z[source_rows], device=M28_DEVICE, dtype=torch.float32)

    targets = torch.as_tensor(target_indices, device=M28_DEVICE, dtype=torch.long)

    baseline_z = m28_baseline_endpoint(z0, targets)

    mean, sigma, correction = M28_POLICY(z0, baseline_z, targets)

    distribution = Normal(mean, sigma)

    # Shape: groups × rollouts × latent dimension.
    #
    # Samples are detached for the score-function gradient.

    sampled = distribution.sample((M28_ROLLOUTS,)).transpose(0, 1).contiguous()

    sampled_flat = sampled.reshape(-1, M28_DIM)

    repeated_targets = targets.repeat_interleave(M28_ROLLOUTS)

    repeated_rows = np.repeat(source_rows, M28_ROLLOUTS)

    repeated_target_np = np.repeat(target_indices, M28_ROLLOUTS)

    molecules = m28_decode_endpoint(sampled_flat, repeated_targets)

    assert len(molecules) == n_groups * M28_ROLLOUTS

    scored = [
        m28_score_molecule(
            mol,
            int(motif_idx),
            int(source_row),
        )
        for mol, motif_idx, source_row in zip(
            molecules,
            repeated_target_np,
            repeated_rows,
        )
    ]

    rewards = np.asarray([
        record["reward"]
        for record in scored
    ], dtype=np.float32).reshape(
        n_groups,
        M28_ROLLOUTS,
    )

    # Penalize repeated successful molecular identities across
    # different training anchors requesting the same motif.

    batch_counts = Counter(
        (
            int(repeated_target_np[i]),
            record["smiles"],
        )
        for i, record in enumerate(scored)
        if record["hit"] and record["smiles"] is not None
    )

    for group_idx in range(n_groups):

        start = group_idx * M28_ROLLOUTS

        end = start + M28_ROLLOUTS

        group_records = scored[start:end]

        group_counts = Counter(
            record["smiles"]
            for record in group_records
            if record["hit"] and record["smiles"] is not None
        )

        for local_idx, record in enumerate(group_records):

            if not record["hit"]:
                continue

            smiles = record["smiles"]

            if smiles is None:
                continue

            group_duplicates = group_counts[smiles] - 1

            batch_duplicates = batch_counts[int(target_indices[group_idx]), smiles] - 1

            rewards[group_idx, local_idx] -= (
                M28_CONFIG["penalty_duplicate"]
                * (
                    group_duplicates
                    / max(M28_ROLLOUTS - 1, 1)
                )
            )

            rewards[group_idx, local_idx] -= 0.15 * np.log1p(batch_duplicates)

    reward_tensor = torch.as_tensor(rewards, device=M28_DEVICE, dtype=torch.float32)

    # The baseline for each rollout excludes that rollout's reward.

    loo_baseline = (reward_tensor.sum(dim=1, keepdim=True) - reward_tensor) / (M28_ROLLOUTS - 1)

    advantage = (reward_tensor - loo_baseline).detach()

    advantage_scale = advantage.std(unbiased=False).clamp_min(0.25)

    advantage = (advantage / advantage_scale).clamp(-5.0, 5.0)

    # Score-function estimator.

    log_probability = Normal(mean[:, None, :], sigma[:, None, :]).log_prob(sampled.detach()).sum(dim=-1)

    policy_loss = -(advantage * log_probability).mean() / np.sqrt(M28_DIM)

    correction_loss = correction.square().mean()

    latent_prior_loss = F.relu(mean.abs() - 4.0).square().mean()

    entropy = distribution.entropy().mean()

    sigma_regularization = torch.log(sigma / M28_CONFIG['initial_sigma']).square().mean()

    loss = (
        policy_loss
        + M28_CONFIG["mean_correction_penalty"]
        * correction_loss
        + M28_CONFIG["latent_prior_penalty"]
        * latent_prior_loss
        + M28_CONFIG["sigma_regularization"]
        * sigma_regularization
        - M28_CONFIG["entropy_weight"]
        * entropy
    )

    if not torch.isfinite(loss):

        raise RuntimeError(
            f"Nonfinite training loss at update {update}."
        )

    M28_OPTIMIZER.zero_grad(set_to_none=True)

    loss.backward()

    grad_norm = nn.utils.clip_grad_norm_(M28_POLICY.parameters(), M28_CONFIG['gradient_clip'])

    if not torch.isfinite(grad_norm):

        raise RuntimeError(
            f"Nonfinite gradient at update {update}."
        )

    M28_OPTIMIZER.step()

    M28_SCHEDULER.step()

    M28_TRAINING_ATTEMPTS += len(scored)

    valid_fraction = np.mean([r['valid'] for r in scored])

    hit_fraction = np.mean([r['hit'] for r in scored])

    donor_novel_fraction = np.mean([r['donor_novel_hit'] for r in scored])

    absent_records = [r for r in scored if r['source_absent']]

    absent_fraction = np.mean([r['hit'] for r in absent_records]) if absent_records else np.nan

    training_row = {
        "update": update,
        "cumulative_attempts": M28_TRAINING_ATTEMPTS,
        "loss": float(loss.detach()),
        "policy_loss": float(policy_loss.detach()),
        "mean_reward": float(rewards.mean()),
        "validity_pct": float(100 * valid_fraction),
        "hit_pct": float(100 * hit_fraction),
        "absent_hit_pct": float(100 * absent_fraction),
        "donor_novel_hit_pct": float(100 * donor_novel_fraction),
        "mean_sigma": float(sigma.detach().mean()),
        "mean_correction_rms": float(
            correction.detach().square().mean().sqrt()
        ),
        "gradient_norm": float(grad_norm),
        "learning_rate": float(
            M28_OPTIMIZER.param_groups[0]["lr"]
        ),
        "elapsed_seconds": time.time() - M28_TRAIN_BEGIN,
    }

    M28_HISTORY.append(training_row)

    if update == 1 or update % 20 == 0:

        recent = pd.DataFrame(M28_HISTORY[-20:])

        print(
            f"Update {update:03d}/"
            f"{M28_CONFIG['training_updates']} | "
            f"hit={recent.hit_pct.mean():6.2f}% | "
            f"absent={recent.absent_hit_pct.mean():6.2f}% | "
            f"novel={recent.donor_novel_hit_pct.mean():6.2f}% | "
            f"valid={recent.validity_pct.mean():6.2f}% | "
            f"sigma={recent.mean_sigma.mean():.4f} | "
            f"reward={recent.mean_reward.mean():.3f}"
        )

        pd.DataFrame(M28_HISTORY).to_csv(M28_OUTPUT / 'TRAINING_HISTORY.csv', index=False)

    if update % 100 == 0:

        torch.save({
            "update": update,
            "policy_state_dict": M28_POLICY.state_dict(),
            "optimizer_state_dict": M28_OPTIMIZER.state_dict(),
            "scheduler_state_dict": M28_SCHEDULER.state_dict(),
            "config": M28_CONFIG,
            "module27_transport_sha256": (
                M28_MODULE27_TRANSPORT_HASH
            ),
            "module27_decoder_sha256": (
                M28_MODULE27_DECODER_HASH
            ),
        },
            M28_OUTPUT
            / "CHECKPOINTS"
            / f"training_update_{update:04d}.pt"
        )

M28_TRAIN_SECONDS = time.time() - M28_TRAIN_BEGIN

M28_POLICY.eval()

M28_HISTORY_DF = pd.DataFrame(M28_HISTORY)

M28_HISTORY_DF.to_csv(M28_OUTPUT / 'TRAINING_HISTORY.csv', index=False)

torch.save({
    "policy_state_dict": M28_POLICY.state_dict(),
    "config": M28_CONFIG,
    "motifs": M28_MOTIFS,
    "latent_dim": M28_DIM,
    "latent_mean": np.asarray(M27_MEAN),
    "latent_std": np.asarray(M27_STD),
    "module27_transport_sha256": (
        M28_MODULE27_TRANSPORT_HASH
    ),
    "module27_decoder_sha256": (
        M28_MODULE27_DECODER_HASH
    ),
    "original_decoder_sha256": M28_ORIGINAL_HASH,
    "training_attempts": M28_TRAINING_ATTEMPTS,
    "training_updates": M28_CONFIG["training_updates"],
    "module27_parent_directory": str(M27_OUTPUT),
},
    M28_OUTPUT
    / "CHECKPOINTS"
    / "FINAL_REWARD_TRANSPORT.pt"
)

print("\n[PASS] Fixed training budget completed")

print("Training attempts:", M28_TRAINING_ATTEMPTS)

print("Training seconds:", round(M28_TRAIN_SECONDS, 2))

# =====================================================================
# 13. LOCK FINAL PAIRED EVALUATION
# =====================================================================
#
# Four informative comparisons:
#
# A: Existing Module 27 Model B
# B: Model B + untrained Gaussian exploration
# C: Reward-guided stochastic transport (proposed extension)
# D: Reward-guided stochastic transport with shuffled source anchors
#
# D assesses whether source-dependent information matters beyond
# the motif condition alone.
#
# Each method receives one generation attempt for each
# anchor × motif pair.
#
# All unsuccessful attempts remain in the denominator.
#
# No molecular filtering, retries, or endpoint search at inference.
# =====================================================================

M28_METHODS = [
    "A_module27_B",
    "B_module27_B_random_noise",
    "C_reward_guided_transport",
    "D_shuffled_anchor_control",
]

M28_EVAL_RNG = np.random.default_rng(M28_SEED + 100)

M28_N_EVAL = len(M28_EVAL_ANCHORS)

M28_EPSILON = M28_EVAL_RNG.standard_normal((M28_K, M28_N_EVAL, M28_DIM)).astype(np.float32)

# Derangement: no anchor is matched to itself in the shuffled arm.

M28_ORDER = M28_EVAL_RNG.permutation(M28_N_EVAL)

M28_SHUFFLE = np.empty(M28_N_EVAL, dtype=np.int64)

M28_SHUFFLE[M28_ORDER] = np.roll(M28_ORDER, 1)

assert np.all(M28_SHUFFLE != np.arange(M28_N_EVAL))

np.savez_compressed(
    M28_OUTPUT / "FIXED_EVALUATION_RANDOMNESS.npz",
    epsilon=M28_EPSILON,
    shuffle=M28_SHUFFLE,
    evaluation_anchors=M28_EVAL_ANCHORS,
)

@torch.no_grad()
def m28_generate(method, source_z, motif_indices, epsilon):

    base_z = m28_baseline_endpoint(source_z, motif_indices)

    base_normalized = m27_normalize(base_z)

    if method == "A_module27_B":

        endpoint = base_normalized

    elif method == "B_module27_B_random_noise":

        endpoint = base_normalized + M28_CONFIG['initial_sigma'] * epsilon

    elif method in [
        "C_reward_guided_transport",
        "D_shuffled_anchor_control",
    ]:

        mean, sigma, correction = M28_POLICY(source_z, base_z, motif_indices)

        endpoint = mean + sigma * epsilon

    else:

        raise ValueError(f"Unknown method: {method}")

    raw_endpoint = m27_denormalize(endpoint)

    molecules = m27_decode_batch(raw_endpoint, M27_EYE[motif_indices], M27_PURE_DECODER)

    displacement = (endpoint - m27_normalize(source_z)).square().mean(dim=-1).sqrt()

    return (molecules, displacement.detach().cpu().numpy())

# =====================================================================
# 14. FINAL PAIRED MOLECULAR GENERATION
# =====================================================================

print("\n" + "=" * 78)
print("FINAL MATCHED EVALUATION")
print("=" * 78)

M28_RESULTS = []

M28_METHOD_TIMES = {}

for method in M28_METHODS:

    method_start = time.time()

    print("\nMETHOD:", method)

    for motif_idx, motif in enumerate(M28_MOTIFS):

        motif_start = time.time()

        motif_records = []

        batch_size = M28_CONFIG["decode_batch_size"]

        for begin in range(
            0,
            M28_N_EVAL,
            batch_size,
        ):

            end = min(begin + batch_size, M28_N_EVAL)

            source_rows = M28_EVAL_ANCHORS[begin:end]

            if method == "D_shuffled_anchor_control":

                input_rows = M28_EVAL_ANCHORS[M28_SHUFFLE[begin:end]]

            else:

                input_rows = source_rows

            source_z = torch.as_tensor(M27_Z[input_rows], device=M28_DEVICE, dtype=torch.float32)

            targets = torch.full((len(source_z),), motif_idx, device=M28_DEVICE, dtype=torch.long)

            epsilon = torch.as_tensor(M28_EPSILON[motif_idx, begin:end], device=M28_DEVICE, dtype=torch.float32)

            molecules, displacement = m28_generate(method, source_z, targets, epsilon)

            assert len(molecules) == len(source_rows)

            for local_idx, mol in enumerate(molecules):

                source_row = int(source_rows[local_idx])

                record = m28_score_molecule(mol, motif_idx, source_row)

                record.update({
                    "method": method,
                    "anchor_id": source_row,
                    "input_anchor_id": int(
                        input_rows[local_idx]
                    ),
                    "source_graph": str(
                        M27_GRAPHS[source_row]
                    ),
                    "motif": motif,
                    "motif_idx": motif_idx,
                    "source_smiles": (
                        M28_SOURCE_STD_SMILES[source_row]
                    ),
                    "latent_displacement_rms": float(
                        displacement[local_idx]
                    ),
                })

                motif_records.append(record)

        motif_df = pd.DataFrame(motif_records)

        M28_RESULTS.extend(motif_records)

        absent_df = motif_df[motif_df.source_absent]

        absent_hit_pct = 100.0 * absent_df.hit.mean() if len(absent_df) else np.nan

        print(
            f"{motif:22s} | "
            f"valid={100 * motif_df.valid.mean():6.2f}% | "
            f"hit={100 * motif_df.hit.mean():6.2f}% | "
            f"absent={absent_hit_pct:6.2f}% | "
            f"donor-novel="
            f"{100 * motif_df.donor_novel_hit.mean():6.2f}% | "
            f"time={time.time() - motif_start:.1f}s"
        )

    M28_METHOD_TIMES[method] = time.time() - method_start

    pd.DataFrame(M28_RESULTS).to_csv(
        M28_OUTPUT / "ALL_EVALUATION_ATTEMPTS.csv.gz",
        compression="gzip",
        index=False,
    )

M28_DF = pd.DataFrame(M28_RESULTS)

M28_EXPECTED_ATTEMPTS = len(M28_METHODS) * M28_K * M28_N_EVAL

assert len(M28_DF) == M28_EXPECTED_ATTEMPTS

assert not M28_DF.duplicated(['method', 'anchor_id', 'motif_idx']).any()

print("\nEvaluation attempts:", len(M28_DF))

# =====================================================================
# 15. PER-MOTIF ANALYSIS
# =====================================================================

def m28_percentage(series):

    values = pd.to_numeric(series, errors='coerce')

    if values.notna().sum() == 0:

        return np.nan

    return float(100.0 * values.mean())

M28_PER_MOTIF_ROWS = []

for (method, motif), subset in M28_DF.groupby(
    ["method", "motif"],
    sort=False,
):

    hits = subset[subset.hit]

    absent = subset[subset.source_absent]

    donor_novel = subset[subset.donor_novel_hit]

    if M28_FULL_SOURCE_AVAILABLE:

        qualified = subset[subset.qualified.fillna(False).astype(bool)]

        donor_novel_qualified = subset[subset.donor_novel_qualified.fillna(False).astype(bool)]

        distinct_qualified = qualified.smiles.nunique()

        distinct_qualified_yield = 100.0 * distinct_qualified / len(subset)

        distinct_donor_novel_qualified = donor_novel_qualified.smiles.nunique()

        distinct_scaffolds = qualified.scaffold.replace('', np.nan).nunique()

    else:

        distinct_qualified = np.nan

        distinct_qualified_yield = np.nan

        distinct_donor_novel_qualified = np.nan

        distinct_scaffolds = np.nan

    M28_PER_MOTIF_ROWS.append({
        "method": method,
        "motif": motif,
        "attempts": len(subset),
        "validity_pct": m28_percentage(subset.valid),
        "hit_pct": m28_percentage(subset.hit),
        "absent_attempts": len(absent),
        "absent_hit_pct": m28_percentage(absent.hit),
        "donor_novel_hit_pct": m28_percentage(
            subset.donor_novel_hit
        ),
        "donor_novel_quality_hit_pct": m28_percentage(
            subset.donor_novel_quality_hit
        ),
        "qualified_pct": m28_percentage(
            subset.qualified
        ),
        "donor_novel_qualified_pct": m28_percentage(
            subset.donor_novel_qualified
        ),
        "distinct_hit_molecules": hits.smiles.nunique(),
        "distinct_donor_novel_hits": donor_novel.smiles.nunique(),
        "distinct_qualified_molecules": distinct_qualified,
        "distinct_qualified_yield_pct": (
            distinct_qualified_yield
        ),
        "distinct_donor_novel_qualified": (
            distinct_donor_novel_qualified
        ),
        "distinct_qualified_scaffolds": distinct_scaffolds,
        "hit_uniqueness_pct": (
            100.0 * hits.smiles.nunique() / len(hits)
            if len(hits)
            else 0.0
        ),
        "donor_copy_fraction_among_hits_pct": (
            100.0 * (~hits.donor_novel).mean()
            if len(hits)
            else np.nan
        ),
        "mean_source_tanimoto": (
            subset.source_tanimoto.mean()
        ),
        "mean_QED": subset.QED.mean(),
        "mean_donor_similarity_among_hits": (
            hits.max_donor_tanimoto.mean()
        ),
        "mean_latent_displacement_rms": (
            subset.latent_displacement_rms.mean()
        ),
    })

M28_PER_MOTIF_DF = pd.DataFrame(M28_PER_MOTIF_ROWS)

M28_PER_MOTIF_DF.to_csv(M28_OUTPUT / 'PER_MOTIF_SUMMARY.csv', index=False)

# =====================================================================
# 16. EXACT CONDITIONING SELECTIVITY
# =====================================================================
#
# Following Supplementary Note 22:
#
# H = mean diagonal of the request-observed motif matrix.
# R = mean of all entries in the matrix.
#
# H - R is the exact uniform label-reassignment gain.
#
# No Monte Carlo approximation is needed.
# =====================================================================

M28_SELECTIVITY = {}

M28_SELECTIVITY_ANCHOR_ROWS = []

M28_OBSERVED_COLUMNS = [f'observed_{motif}' for motif in M28_MOTIFS]

for method in M28_METHODS:

    subset = M28_DF[M28_DF.method == method].sort_values(['anchor_id', 'motif_idx'])

    Y = subset[M28_OBSERVED_COLUMNS].to_numpy(dtype=float).reshape(M28_N_EVAL, M28_K, M28_K)

    actual = np.diagonal(Y, axis1=1, axis2=2)

    anchor_H = actual.mean(axis=1)

    anchor_R = Y.mean(axis=(1, 2))

    H = float(anchor_H.mean())

    R = float(anchor_R.mean())

    source_absent = subset.source_absent.to_numpy(dtype=bool).reshape(M28_N_EVAL, M28_K)

    reference_by_observed_motif = Y.mean(axis=1)

    absent_numerator = (actual * source_absent).sum(axis=1)

    absent_reference_numerator = (reference_by_observed_motif * source_absent).sum(axis=1)

    absent_denominator = source_absent.sum(axis=1)

    M28_SELECTIVITY[method] = {
        "actual_hit_pct": 100.0 * H,
        "uniform_reference_pct": 100.0 * R,
        "gain_over_reference_pp": 100.0 * (H - R),
        "conditional_selectivity_pp": (
            100.0 * (H - R) / (1.0 - 1.0 / M28_K)
        ),
        "absent_hit_pct": (
            100.0 * absent_numerator.sum()
            / absent_denominator.sum()
            if absent_denominator.sum()
            else np.nan
        ),
        "absent_reference_pct": (
            100.0 * absent_reference_numerator.sum()
            / absent_denominator.sum()
            if absent_denominator.sum()
            else np.nan
        ),
        "absent_gain_over_reference_pp": (
            100.0
            * (
                absent_numerator.sum()
                - absent_reference_numerator.sum()
            )
            / absent_denominator.sum()
            if absent_denominator.sum()
            else np.nan
        ),
    }

    ordered_anchors = np.sort(M28_EVAL_ANCHORS)

    for i, anchor_id in enumerate(ordered_anchors):

        M28_SELECTIVITY_ANCHOR_ROWS.append({
            "method": method,
            "anchor_id": int(anchor_id),
            "gain": float(anchor_H[i] - anchor_R[i]),
            "absent_gain_numerator": float(
                absent_numerator[i]
                - absent_reference_numerator[i]
            ),
            "absent_denominator": int(absent_denominator[i]),
        })

    matrix = 100.0 * Y.mean(axis=0)

    pd.DataFrame(matrix, index=M28_MOTIFS, columns=M28_MOTIFS).to_csv(M28_OUTPUT / f'{method}_MOTIF_MATRIX.csv')

M28_SELECTIVITY_DF = pd.DataFrame(M28_SELECTIVITY_ANCHOR_ROWS)

pd.DataFrame(M28_SELECTIVITY).T.to_csv(M28_OUTPUT / 'CONDITIONING_SELECTIVITY.csv')

# =====================================================================
# 17. SAME-ANCHOR MULTI-MOTIF GENERATION
# =====================================================================

M28_ANCHOR_ROWS = []

for (method, anchor_id), subset in M28_DF.groupby(
    ["method", "anchor_id"]
):

    hits = subset[subset.hit]

    novel_hits = subset[subset.donor_novel_hit]

    n_hits = hits.motif_idx.nunique()

    n_distinct = hits.smiles.nunique()

    n_novel_requests = novel_hits.motif_idx.nunique()

    n_novel_distinct = novel_hits.smiles.nunique()

    M28_ANCHOR_ROWS.append({
        "method": method,
        "anchor_id": anchor_id,
        "successful_requests": n_hits,
        "distinct_successful_products": n_distinct,
        "donor_novel_successful_requests": (
            n_novel_requests
        ),
        "distinct_donor_novel_products": (
            n_novel_distinct
        ),
        "all_10_hits": bool(n_hits == 10),
        "all_10_distinct_hits": bool(
            n_hits == 10 and n_distinct == 10
        ),
        "all_10_distinct_donor_novel_hits": bool(
            n_novel_requests == 10
            and n_novel_distinct == 10
        ),
    })

M28_ANCHOR_DF = pd.DataFrame(M28_ANCHOR_ROWS)

M28_ANCHOR_DF.to_csv(M28_OUTPUT / 'PER_ANCHOR_SUMMARY.csv', index=False)

# =====================================================================
# 18. OVERALL SUMMARY
# =====================================================================

M28_OVERALL_ROWS = []

for method in M28_METHODS:

    subset = M28_DF[M28_DF.method == method]

    motif_df = M28_PER_MOTIF_DF[M28_PER_MOTIF_DF.method == method]

    anchor_df = M28_ANCHOR_DF[M28_ANCHOR_DF.method == method]

    absent = subset[subset.source_absent]

    hits = subset[subset.hit]

    novel_hits = subset[subset.donor_novel_hit]

    if M28_FULL_SOURCE_AVAILABLE:

        qualified = subset[subset.qualified.fillna(False).astype(bool)]

        global_qualified = qualified.smiles.nunique()

        distinct_qualified = motif_df.distinct_qualified_molecules.sum()

        distinct_qualified_yield = 100.0 * distinct_qualified / len(subset)

    else:

        global_qualified = np.nan

        distinct_qualified = np.nan

        distinct_qualified_yield = np.nan

    M28_OVERALL_ROWS.append({
        "method": method,
        "attempts": len(subset),
        "validity_pct": m28_percentage(subset.valid),
        "mean_motif_hit_pct": motif_df.hit_pct.mean(),
        "minimum_motif_hit_pct": motif_df.hit_pct.min(),
        "motifs_above_80_pct": int(
            (motif_df.hit_pct >= 80.0).sum()
        ),
        "motifs_above_90_pct": int(
            (motif_df.hit_pct >= 90.0).sum()
        ),
        "absent_motif_hit_pct": m28_percentage(absent.hit),
        "minimum_absent_motif_pct": motif_df.absent_hit_pct.min(),
        "donor_novel_hit_pct": m28_percentage(
            subset.donor_novel_hit
        ),
        "donor_novel_quality_hit_pct": m28_percentage(
            subset.donor_novel_quality_hit
        ),
        "qualified_pct": m28_percentage(subset.qualified),
        "donor_novel_qualified_pct": m28_percentage(
            subset.donor_novel_qualified
        ),
        "within_request_distinct_qualified": distinct_qualified,
        "within_request_distinct_qualified_yield_pct": (
            distinct_qualified_yield
        ),
        "global_distinct_qualified": global_qualified,
        "global_distinct_hit_molecules": hits.smiles.nunique(),
        "global_distinct_donor_novel_hits": (
            novel_hits.smiles.nunique()
        ),
        "mean_distinct_products_per_anchor": (
            anchor_df.distinct_successful_products.mean()
        ),
        "mean_distinct_donor_novel_products_per_anchor": (
            anchor_df.distinct_donor_novel_products.mean()
        ),
        "all_10_anchor_success_pct": m28_percentage(
            anchor_df.all_10_hits
        ),
        "all_10_distinct_anchor_pct": m28_percentage(
            anchor_df.all_10_distinct_hits
        ),
        "all_10_distinct_donor_novel_anchor_pct": m28_percentage(
            anchor_df.all_10_distinct_donor_novel_hits
        ),
        "mean_source_tanimoto": subset.source_tanimoto.mean(),
        "mean_QED": subset.QED.mean(),
        "generation_and_screening_seconds": (
            M28_METHOD_TIMES[method]
        ),
        **M28_SELECTIVITY[method],
    })

M28_OVERALL_DF = pd.DataFrame(M28_OVERALL_ROWS)

M28_OVERALL_DF.to_csv(M28_OUTPUT / 'OVERALL_SUMMARY.csv', index=False)

print("\n" + "=" * 78)
print("OVERALL RESULTS")
print("=" * 78)

display(M28_OVERALL_DF.set_index('method').T.round(4))

# =====================================================================
# 19. PAIRED SOURCE-ANCHOR BOOTSTRAP
# =====================================================================
#
# Each evaluation anchor represents a different Module 27 source group.
# All ten requests remain grouped within the same resampling unit.
#
# Shared bootstrap draws provide paired comparisons.
# =====================================================================

M28_BOOT_RNG = np.random.default_rng(M28_SEED + 200)

M28_BOOT_ANCHORS = np.sort(M28_EVAL_ANCHORS)

M28_BOOT_INDEX = M28_BOOT_RNG.integers(
    0,
    len(M28_BOOT_ANCHORS),
    size=(
        M28_CONFIG["bootstrap_replicates"],
        len(M28_BOOT_ANCHORS),
    ),
)

M28_BOOT_RESULTS = {}

M28_BOOT_ROWS = []

def m28_register_bootstrap(
    method,
    metric,
    numerator,
    denominator,
):

    numerator = np.asarray(numerator, dtype=float)

    denominator = np.asarray(denominator, dtype=float)

    total_denominator = denominator.sum()

    if total_denominator <= 0:
        return

    estimate = 100.0 * numerator.sum() / total_denominator

    boot_num = numerator[M28_BOOT_INDEX].sum(axis=1)

    boot_den = denominator[M28_BOOT_INDEX].sum(axis=1)

    draws = np.divide(100.0 * boot_num, boot_den, out=np.full_like(boot_num, np.nan), where=boot_den > 0)

    M28_BOOT_RESULTS[method, metric] = (estimate, draws)

    M28_BOOT_ROWS.append({
        "method": method,
        "metric": metric,
        "estimate": estimate,
        "ci95_low": np.nanpercentile(draws, 2.5),
        "ci95_high": np.nanpercentile(draws, 97.5),
    })

for method in M28_METHODS:

    subset = M28_DF[M28_DF.method == method].copy()

    subset['absent_hit'] = subset.hit & subset.source_absent

    metric_names = ['valid', 'hit', 'donor_novel_hit', 'donor_novel_quality_hit']

    if M28_FULL_SOURCE_AVAILABLE:

        metric_names.extend(['qualified', 'donor_novel_qualified'])

    for metric in metric_names:

        subset[metric] = pd.to_numeric(subset[metric], errors='coerce')

        grouped = subset.groupby("anchor_id")[metric]

        numerator = grouped.sum().reindex(M28_BOOT_ANCHORS).to_numpy()

        denominator = grouped.count().reindex(M28_BOOT_ANCHORS).to_numpy()

        m28_register_bootstrap(method, metric, numerator, denominator)

    absent_group = subset.groupby("anchor_id").agg(
        numerator=("absent_hit", "sum"),
        denominator=("source_absent", "sum"),
    ).reindex(M28_BOOT_ANCHORS)

    m28_register_bootstrap(method, 'absent_hit', absent_group.numerator, absent_group.denominator)

    selectivity_group = M28_SELECTIVITY_DF[
        M28_SELECTIVITY_DF.method == method
    ].set_index("anchor_id").reindex(
        M28_BOOT_ANCHORS
    )

    m28_register_bootstrap(
        method,
        "gain_over_reference",
        selectivity_group.gain,
        np.ones(len(M28_BOOT_ANCHORS)),
    )

    m28_register_bootstrap(
        method,
        "absent_gain_over_reference",
        selectivity_group.absent_gain_numerator,
        selectivity_group.absent_denominator,
    )

    anchor_group = M28_ANCHOR_DF[
        M28_ANCHOR_DF.method == method
    ].set_index("anchor_id").reindex(
        M28_BOOT_ANCHORS
    )

    m28_register_bootstrap(
        method,
        "all_10_distinct",
        anchor_group.all_10_distinct_hits.astype(float),
        np.ones(len(M28_BOOT_ANCHORS)),
    )

M28_BOOT_DF = pd.DataFrame(M28_BOOT_ROWS)

M28_BOOT_DF.to_csv(M28_OUTPUT / 'BOOTSTRAP_CONFIDENCE_INTERVALS.csv', index=False)

# =====================================================================
# 20. PAIRED ARCHITECTURAL COMPARISONS
# =====================================================================

M28_PAIRED_ROWS = []

M28_COMPARISONS = [
    (
        "C_reward_guided_transport",
        "A_module27_B",
    ),
    (
        "C_reward_guided_transport",
        "B_module27_B_random_noise",
    ),
    (
        "C_reward_guided_transport",
        "D_shuffled_anchor_control",
    ),
]

for proposed, reference in M28_COMPARISONS:

    for method, metric in list(M28_BOOT_RESULTS.keys()):

        if method != proposed:
            continue

        if (reference, metric) not in M28_BOOT_RESULTS:
            continue

        estimate_p, draws_p = M28_BOOT_RESULTS[proposed, metric]

        estimate_r, draws_r = M28_BOOT_RESULTS[reference, metric]

        differences = draws_p - draws_r

        M28_PAIRED_ROWS.append({
            "comparison": f"{proposed} minus {reference}",
            "metric": metric,
            "difference_pp": estimate_p - estimate_r,
            "ci95_low": np.nanpercentile(differences, 2.5),
            "ci95_high": np.nanpercentile(differences, 97.5),
            "positive_gain_supported": bool(
                np.nanpercentile(differences, 2.5) > 0.0
            ),
        })

M28_PAIRED_DF = pd.DataFrame(M28_PAIRED_ROWS)

M28_PAIRED_DF.to_csv(M28_OUTPUT / 'PAIRED_COMPARISONS.csv', index=False)

print("\nPAIRED COMPARISONS")

display(M28_PAIRED_DF.round(4))

# =====================================================================
# 21. PER-MOTIF TABLES
# =====================================================================

def m28_print_pivot(metric, title):

    print("\n" + title)

    table = M28_PER_MOTIF_DF.pivot(
        index="motif",
        columns="method",
        values=metric,
    ).reindex(
        M28_MOTIFS
    ).reindex(
        columns=M28_METHODS
    )

    display(table.round(3))

    return table

M28_HIT_TABLE = m28_print_pivot('hit_pct', 'RAW MOTIF SUCCESS (%)')

M28_ABSENT_TABLE = m28_print_pivot('absent_hit_pct', 'ORIGINALLY ABSENT MOTIF SUCCESS (%)')

M28_NOVEL_TABLE = m28_print_pivot('donor_novel_hit_pct', 'DONOR-NOVEL MOTIF SUCCESS (%)')

M28_QUALITY_TABLE = m28_print_pivot(
    "donor_novel_quality_hit_pct",
    "DONOR-NOVEL, ANCHOR-NOVEL, QUALITY-PASSING HITS (%)",
)

if M28_FULL_SOURCE_AVAILABLE:

    M28_QUALIFIED_TABLE = m28_print_pivot(
        "distinct_qualified_yield_pct",
        "WITHIN-REQUEST DISTINCT QUALIFIED YIELD (%)",
    )

else:

    print('\nOriginal-source qualification is unavailable. Donor novelty must not be substituted for it.')

# =====================================================================
# 25. FINAL PREDEFINED PERFORMANCE GATES
# =====================================================================

M28_PROPOSED_METHOD = "C_reward_guided_transport"

M28_FINAL = M28_OVERALL_DF[M28_OVERALL_DF.method == M28_PROPOSED_METHOD].iloc[0]

M28_BASELINE = M28_OVERALL_DF[M28_OVERALL_DF.method == 'A_module27_B'].iloc[0]

M28_GATES = {
    "validity": bool(
        M28_FINAL.validity_pct
        >= M28_CONFIG["target_validity_pct"]
    ),
    "mean_motif_success": bool(
        M28_FINAL.mean_motif_hit_pct
        >= M28_CONFIG["target_mean_hit_pct"]
    ),
    "every_motif_at_least_80_pct": bool(
        M28_FINAL.minimum_motif_hit_pct
        >= M28_CONFIG["target_minimum_motif_pct"]
    ),
    "absent_motif_introduction": bool(
        M28_FINAL.absent_motif_hit_pct
        >= M28_CONFIG["target_absent_hit_pct"]
    ),
    "donor_novel_motif_success": bool(
        M28_FINAL.donor_novel_hit_pct
        >= M28_CONFIG["target_donor_novel_hit_pct"]
    ),
    "donor_novel_qualified_yield": (
        bool(
            M28_FINAL.donor_novel_qualified_pct
            >= M28_CONFIG[
                "target_donor_novel_qualified_pct"
            ]
        )
        if M28_FULL_SOURCE_AVAILABLE
        else None
    ),
    "distinct_products_per_anchor": bool(
        M28_FINAL.mean_distinct_products_per_anchor
        >= M28_CONFIG["target_distinct_products_per_anchor"]
    ),
    "all_10_distinct_anchor_coverage": bool(
        M28_FINAL.all_10_distinct_anchor_pct
        >= M28_CONFIG["target_all_10_distinct_anchor_pct"]
    ),
}

M28_ALL_GATES_PASSED = all((value is True for value in M28_GATES.values()))

# =====================================================================
# 26. SCIENTIFIC DECISION
# =====================================================================
#
# A limited but statistically supported improvement may be reported
# in the SI even if ambitious development targets remain unmet.
#
# No further development is automatically initiated.
# =====================================================================

def m28_get_comparison(proposed, reference, metric):

    selected = M28_PAIRED_DF[
        (
            M28_PAIRED_DF.comparison
            == f"{proposed} minus {reference}"
        )
        & (M28_PAIRED_DF.metric == metric)
    ]

    if len(selected) != 1:

        return None

    return selected.iloc[0].to_dict()

M28_NOVEL_GAIN = m28_get_comparison(M28_PROPOSED_METHOD, 'A_module27_B', 'donor_novel_hit')

M28_RANDOM_CONTROL_GAIN = m28_get_comparison(
    M28_PROPOSED_METHOD,
    "B_module27_B_random_noise",
    "donor_novel_hit",
)

M28_ABSENT_GAIN = m28_get_comparison(M28_PROPOSED_METHOD, 'A_module27_B', 'absent_hit')

M28_ANCHOR_CONTROL_GAIN = m28_get_comparison(
    M28_PROPOSED_METHOD,
    "D_shuffled_anchor_control",
    "donor_novel_hit",
)

M28_NOVEL_GAIN_SUPPORTED = bool(M28_NOVEL_GAIN is not None and M28_NOVEL_GAIN['ci95_low'] > 0.0)

M28_RANDOM_GAIN_SUPPORTED = bool(
    M28_RANDOM_CONTROL_GAIN is not None
    and M28_RANDOM_CONTROL_GAIN["ci95_low"] > 0.0
)

M28_ABSENT_GAIN_SUPPORTED = bool(M28_ABSENT_GAIN is not None and M28_ABSENT_GAIN['ci95_low'] > 0.0)

M28_ANCHOR_GAIN_SUPPORTED = bool(
    M28_ANCHOR_CONTROL_GAIN is not None
    and M28_ANCHOR_CONTROL_GAIN["ci95_low"] > 0.0
)

if (
    M28_ALL_GATES_PASSED
    and M28_NOVEL_GAIN_SUPPORTED
    and M28_RANDOM_GAIN_SUPPORTED
    and M28_ABSENT_GAIN_SUPPORTED
):

    M28_DECISION = (
        "STRONG EXPLORATORY EXTENSION: "
        "The predefined development targets were achieved, "
        "with supported gains in novel motif generation. "
        "Include as an explicitly exploratory extension. "
        "Independent confirmatory validation remains necessary. "
        "Stop model development for the present manuscript."
    )

elif (
    M28_NOVEL_GAIN_SUPPORTED
    and M28_RANDOM_GAIN_SUPPORTED
    and M28_ABSENT_GAIN_SUPPORTED
    and M28_GATES["validity"]
):

    M28_DECISION = (
        "USEFUL LIMITED EXTENSION: "
        "Reward-guided refinement improves donor-novel "
        "motif generation and introduction of absent motifs "
        "beyond the existing model and random exploration. "
        "Report actual performance and remaining limitations "
        "in the supplementary information. "
        "Do not claim 80–90% success unless observed. "
        "Stop model development for the present manuscript."
    )

else:

    M28_DECISION = (
        "LIMITED OR NEGATIVE EXTENSION: "
        "The final reward-guided model does not establish "
        "the required combined improvement over existing "
        "controls. Preserve the original manuscript's "
        "results and claims. Report this experiment as "
        "a limitation if relevant. "
        "Stop model development for the present manuscript."
    )

# =====================================================================
# 27. ORIGINAL MODEL INTEGRITY CHECK
# =====================================================================

M28_INTEGRITY = {
    "original_decoder_preserved": bool(
        m27_model_hash(decoder)
        == M28_ORIGINAL_HASH
    ),
    "module27_transport_preserved": bool(
        m27_model_hash(M27_PURE_TRANSPORT)
        == M28_MODULE27_TRANSPORT_HASH
    ),
    "module27_decoder_preserved": bool(
        m27_model_hash(M27_PURE_DECODER)
        == M28_MODULE27_DECODER_HASH
    ),
}

assert all(M28_INTEGRITY.values())

print("\nOriginal model and Module 27 preservation: PASS")

# =====================================================================
# 28. SAVE COMPLETE FINAL SCIENTIFIC REPORT
# =====================================================================

def m28_json_clean(value):

    if isinstance(value, dict):

        return {str(k): m28_json_clean(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):

        return [m28_json_clean(v) for v in value]

    if isinstance(value, np.ndarray):

        return m28_json_clean(value.tolist())

    if isinstance(value, np.generic):

        return m28_json_clean(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    return value

M28_REPORT = {
    "module": 28,
    "title": (
        "Final reward-guided extension of motif-directed "
        "amortized latent optimization"
    ),
    "status": "EXPLORATORY_EXTENSION",
    "parent_experiment": str(M27_OUTPUT),
    "config": M28_CONFIG,
    "training_attempts": M28_TRAINING_ATTEMPTS,
    "evaluation_attempts": len(M28_DF),
    "training_anchors": len(M28_TRAIN_ANCHORS),
    "evaluation_anchors": M28_N_EVAL,
    "training_evaluation_graph_overlap": 0,
    "evaluation_previously_examined": True,
    "training_seconds": M28_TRAIN_SECONDS,
    "total_elapsed_seconds": time.time() - M28_START,
    "source_reference_audit": M28_REFERENCE_REPORT,
    "original_model_integrity": M28_INTEGRITY,
    "new_trainable_parameters": sum(
        p.numel()
        for p in M28_POLICY.parameters()
    ),
    "preflight_identity_error": identity_error,
    "overall_results": M28_OVERALL_DF.to_dict(
        orient="records"
    ),
    "per_motif_results": M28_PER_MOTIF_DF.to_dict(
        orient="records"
    ),
    "paired_comparisons": M28_PAIRED_DF.to_dict(
        orient="records"
    ),
    "conditioning_selectivity": M28_SELECTIVITY,
    "performance_gates": M28_GATES,
    "all_performance_gates_passed": M28_ALL_GATES_PASSED,
    "donor_novel_gain_over_baseline_supported": (
        M28_NOVEL_GAIN_SUPPORTED
    ),
    "donor_novel_gain_over_random_exploration_supported": (
        M28_RANDOM_GAIN_SUPPORTED
    ),
    "absent_motif_gain_supported": (
        M28_ABSENT_GAIN_SUPPORTED
    ),
    "donor_novel_gain_over_shuffled_anchor_supported": (
        M28_ANCHOR_GAIN_SUPPORTED
    ),
    "decision": M28_DECISION,
    "further_development": False,
    "scientific_limitations": [
        "This is an exploratory extension of the existing manuscript.",
        "The original CVAE, decoder and manuscript benchmarks "
        "remain unchanged.",
        "Module 27 development used previously held-out data "
        "from the original experiment.",
        "The evaluation cohort was previously examined.",
        "Training and evaluation source groups are separated, "
        "but this is not an independent confirmatory test.",
        "Donor novelty is not equivalent to novelty against "
        "the complete original source or all known chemistry.",
        "Original-source qualification is reported only when "
        "the full reference could be recovered.",
        "Exact original preprocessing equivalence requires "
        "additional provenance verification.",
        "The shuffled-anchor comparison tests dependence "
        "on the assigned source for the selected metrics; "
        "similar marginal rates do not exclude all "
        "source-dependent structural effects.",
        "Fingerprint similarity penalties are restricted "
        "to the requested motif donor bank.",
        "The model serves separate singleton motif requests, "
        "not simultaneous conjunctions within one molecule.",
        "No donor retrieval, rejection sampling or iterative "
        "optimization occurs during inference.",
        "Bootstrap intervals quantify evaluation-anchor "
        "variability, not independent training-seed variability.",
        "The 80–90% motif success target is not a guaranteed result.",
        "No further architectural development is prescribed.",
    ],
}

(M28_OUTPUT / "FINAL_SCIENTIFIC_REPORT.json").write_text(
    json.dumps(
        m28_json_clean(M28_REPORT),
        indent=2,
        allow_nan=False,
    )
)

# =====================================================================
# 29. FINAL DISPLAY
# =====================================================================

print("\n" + "=" * 78)
print("MODULE 28 — FINAL RESULTS")
print("=" * 78)

print("\nPER-MOTIF RAW SUCCESS (%)")

display(M28_HIT_TABLE.round(2))

print("\nORIGINALLY ABSENT MOTIF SUCCESS (%)")

display(M28_ABSENT_TABLE.round(2))

print("\nDONOR-NOVEL MOTIF SUCCESS (%)")

display(M28_NOVEL_TABLE.round(2))

print("\nOVERALL PERFORMANCE")

display(
    M28_OVERALL_DF[[
        "method",
        "validity_pct",
        "mean_motif_hit_pct",
        "minimum_motif_hit_pct",
        "motifs_above_80_pct",
        "absent_motif_hit_pct",
        "donor_novel_hit_pct",
        "qualified_pct",
        "donor_novel_qualified_pct",
        "within_request_distinct_qualified_yield_pct",
        "mean_distinct_products_per_anchor",
        "all_10_anchor_success_pct",
        "all_10_distinct_anchor_pct",
        "all_10_distinct_donor_novel_anchor_pct",
        "gain_over_reference_pp",
    ]].round(4)
)

print("\nCHANGE RELATIVE TO MODULE 27 MODEL B")

for metric in [
    "validity_pct",
    "mean_motif_hit_pct",
    "minimum_motif_hit_pct",
    "absent_motif_hit_pct",
    "donor_novel_hit_pct",
    "qualified_pct",
    "donor_novel_qualified_pct",
    "within_request_distinct_qualified_yield_pct",
    "all_10_distinct_anchor_pct",
    "gain_over_reference_pp",
]:

    old = float(M28_BASELINE[metric])

    new = float(M28_FINAL[metric])

    if not np.isfinite(old) or not np.isfinite(new):

        print(f"{metric:45s} | unavailable")

        continue

    print(f'{metric:45s} | {old:7.3f} -> {new:7.3f} | {new - old:+7.3f} pp')

print("\nPREDEFINED PERFORMANCE GATES")

for gate, result in M28_GATES.items():

    status = 'NOT EVALUABLE' if result is None else 'PASS' if result else 'FAIL'

    print(f"{gate:45s} | {status}")

print("\n" + "=" * 78)
print("FINAL SCIENTIFIC DECISION")
print("=" * 78)

print(M28_DECISION)

print("\nDonor-novel gain over Module 27 B:")

print(json.dumps(m28_json_clean(M28_NOVEL_GAIN), indent=2))

print("\nDonor-novel gain over random exploration:")

print(json.dumps(m28_json_clean(M28_RANDOM_CONTROL_GAIN), indent=2))

print("\nShuffled-anchor control comparison:")

print(json.dumps(m28_json_clean(M28_ANCHOR_CONTROL_GAIN), indent=2))

print("\nOriginal manuscript benchmarks preserved: YES")

print("Original CVAE preserved: YES")

print("Module 27 model preserved: YES")

print("Inference donor retrieval: NO")

print("Inference rejection sampling: NO")

print("Inference iterative optimization: NO")

print("Independent confirmatory validation: NO")

print("Further model development: STOP")

print("\nReward-training attempts:", M28_TRAINING_ATTEMPTS)

print("Final evaluation attempts:", len(M28_DF))

print('Total elapsed minutes:', round((time.time() - M28_START) / 60.0, 2))

print("\nOUTPUT DIRECTORY:")

print(M28_OUTPUT)

print("\nPrincipal output files:")

for filename in [
    "FINAL_SCIENTIFIC_REPORT.json",
    "OVERALL_SUMMARY.csv",
    "PER_MOTIF_SUMMARY.csv",
    "PER_ANCHOR_SUMMARY.csv",
    "PAIRED_COMPARISONS.csv",
    "BOOTSTRAP_CONFIDENCE_INTERVALS.csv",
    "CONDITIONING_SELECTIVITY.csv",
    "SOURCE_REFERENCE_AUDIT.json",
    "TRAINING_HISTORY.csv",
    "ALL_EVALUATION_ATTEMPTS.csv.gz",
    "CHECKPOINTS/FINAL_REWARD_TRANSPORT.pt",
    "FIGURES/Figure_Structural_Control.pdf",
]:

    print("  ", filename)

print("\n" + "=" * 78)
print("MODULE 28 COMPLETE — FINAL DEVELOPMENT STOP")
print("=" * 78)

# =====================================================================
# CONSOLIDATED MANUSCRIPT FIGURE — newly calculated results only
# =====================================================================

def plot_structural_control(ci26, per_motif27, overall27, paired28, output):
    """Four traditional scientific panels; independent cohorts are not pooled."""
    style = {"font.family": "DejaVu Sans", "font.size": 10,
             "axes.labelsize": 10, "axes.titlesize": 11,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.linewidth": 0.9, "legend.frameon": False,
             "legend.fontsize": 9, "pdf.fonttype": 42,
             "xtick.direction": "out", "ytick.direction": "out"}
    gray, blue, orange = "#B2B2B2", "#4477AA", "#CC6677"
    def ci_bars(ax, table, col, labels, colors):
        values = table[col].to_numpy(dtype=float)
        lo = table["ci95_low"].to_numpy(dtype=float)
        hi = table["ci95_high"].to_numpy(dtype=float)
        assert np.isfinite(np.r_[values, lo, hi]).all()
        assert np.all(lo <= hi)
        # Percentile intervals need not contain the point estimate in every rerun.
        ax.bar(np.arange(len(values)), values, width=0.57, color=colors,
               edgecolor="black", linewidth=0.5, zorder=3)
        ax.vlines(np.arange(len(values)), lo, hi, color="black", lw=1.1, zorder=4)
        for i, (l, h) in enumerate(zip(lo, hi)):
            ax.hlines([l, h], i-0.08, i+0.08, color="black", lw=1.1, zorder=4)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.margins(y=0.18)
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.35]})
        a,b,c,d = axes.ravel()
        m26 = ["A_fixed_CVAE", "B_fixed_MLP", "C_transport_MLP"]
        p = ci26.loc[ci26.metric.eq("gain_random_pp")].set_index("method").loc[m26]
        ci_bars(a,p,"estimate",["Frozen CVAE", "Fixed MLP", "Transport\n+ MLP"], [gray, gray, blue])
        a.set_ylabel("Gain over randomized reference (pp)")
        a.set_title("a  Fixed-coordinate selectivity", loc="left", fontweight="bold")
        motifs = ["aromatic_n", "pyridine", "pyrimidine", "diazine", "triazine", "azole", "n_rich", "strict_n_rich", "n_rich_diazine", "fused_aza"]
        labels = ["Aromatic N", "Pyridine", "Pyrimidine", "Diazine", "Triazine", "Azole", "N-rich", "Strict N-rich", "N-rich diazine", "Fused aza"]
        p = per_motif27.pivot(index="motif", columns="method", values="absent_hit_pct").loc[motifs]
        x = np.arange(len(motifs)); w = 0.38
        b.bar(x-w/2, p["A_frozen_CVAE"], w, label="Frozen CVAE", color=gray, edgecolor="black", linewidth=0.4)
        b.bar(x+w/2, p["B_residual_FiLM"], w, label="Residual + FiLM", color=blue, edgecolor="black", linewidth=0.4)
        b.set_xticks(x, labels, rotation=45, ha="right")
        b.set_ylim(0,100); b.set_ylabel("Absent-motif success (%)")
        b.legend(loc="upper left"); b.set_title("b  Decoder-aware motif introduction", loc="left", fontweight="bold")
        m27 = ["A_frozen_CVAE", "B_residual_FiLM", "C_nearest_prototype", "D_prototype_residual_FiLM"]
        p = overall27.set_index("method").loc[m27]
        raw = p.mean_motif_hit_pct.to_numpy(); novel = p.donor_novel_hit_pct.to_numpy()
        assert np.isfinite(np.r_[raw, novel]).all() and np.all(novel <= raw + 1e-9)
        x = np.arange(4); w = 0.36
        c.bar(x-w/2, raw, w, label="All motif hits", color=blue, edgecolor="black", linewidth=0.4)
        c.bar(x+w/2, novel, w, label="Donor-novel hits", color=orange, edgecolor="black", linewidth=0.4)
        c.set_xticks(x,["Frozen\nCVAE", "Residual\n+ FiLM", "Prototype\nretrieval", "Prototype\n+ FiLM"])
        c.set_ylim(0,125); c.set_ylabel("Percentage of all attempts (%)")
        c.legend(loc="upper left"); c.set_title("c  Motif compliance and donor novelty", loc="left", fontweight="bold")
        comps = ["C_reward_guided_transport minus A_module27_B", "C_reward_guided_transport minus B_module27_B_random_noise", "C_reward_guided_transport minus D_shuffled_anchor_control"]
        p = paired28.loc[paired28.metric.eq("donor_novel_hit")].set_index("comparison").loc[comps]
        ci_bars(d,p,"difference_pp",["vs. residual\n+ FiLM", "vs. random\nexploration", "vs. shuffled\nanchor"],[blue, gray, gray])
        d.set_ylabel("Donor-novel hit difference (pp)")
        d.set_title("d  Reward-guided refinement", loc="left", fontweight="bold")
        for ax in axes.ravel():
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="0.88", linewidth=0.5)
        output = Path(output)
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(output.with_suffix(".png"), bbox_inches="tight", dpi=600)
        plt.show(); plt.close(fig)

plot_structural_control(CI26_FINAL, M27_PER_MOTIF_DF, M27_OVERALL_DF, M28_PAIRED_DF,
                        M28_OUTPUT / "FIGURES" / "Figure_Structural_Control")
print("Completed all three experiments and the final manuscript figure.")
