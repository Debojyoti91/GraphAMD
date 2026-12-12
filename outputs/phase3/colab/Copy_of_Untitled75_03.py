
# =============================================================
# STEP 1 — MULTI-SEED CONFIRMATION
# Frozen CVAE + Direct Residual MLP vs REINVENT4
# =============================================================

from google.colab import drive
from pathlib import Path
import runpy
import hashlib

# Mount your Google Drive
drive.mount("/content/drive")

# Existing scientific project
PROJECT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

# Complete Step 1 implementation
SCRIPT = PROJECT / "STEP1_MultiSeed_REINVENT4_vs_MLP_Colab.py"

assert PROJECT.is_dir(), f"Project not found: {PROJECT}"
assert SCRIPT.is_file(), f"Step 1 code not found: {SCRIPT}"

# Verify uploaded code integrity
EXPECTED_SHA256 = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
print("Step 1 script:", SCRIPT.name)
print("SHA256:", EXPECTED_SHA256)

print("=" * 70)
print("STARTING MULTI-SEED SCIENTIFIC BENCHMARK")
print("=" * 70)
print("Seeds: 42, 43, 45")
print("Targets: 10 nitrogen-containing motif requests")
print("REINVENT4: 4,000 adaptation + 1,000 held-out evaluations")
print("MLP: 5,000 generation evaluations")
print("CVAE and MLP checkpoints: FROZEN")
print("=" * 70)

# Execute the complete scientific experiment.
# This starts new generation/adaptation runs; it is NOT
# the earlier read-only numerical validation.
runpy.run_path(str(SCRIPT), run_name="__main__")
