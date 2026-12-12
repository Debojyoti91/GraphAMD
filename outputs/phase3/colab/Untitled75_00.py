
# ============================================================
# FINAL MULTIMOTIF PROJECT — GOOGLE COLAB
# One-cell launcher for the complete consolidated code
# ============================================================

from google.colab import drive
from pathlib import Path
import runpy

# 1. Connect Google Drive
drive.mount("/content/drive")

# 2. Locate your final scientific project
PROJECT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

SCRIPT = PROJECT / "FINAL_MultiMotif_OneCell_Colab.py"

# 3. Verify that the code exists
assert PROJECT.is_dir(), f"Project folder not found: {PROJECT}"
assert SCRIPT.is_file(), f"Final script not found: {SCRIPT}"

print("=" * 65)
print("MULTIMOTIF FINAL SCIENTIFIC RELEASE")
print("=" * 65)
print("Project:", PROJECT)
print("Script:", SCRIPT)
print("Running source-integrity and scientific-results validation...")
print("=" * 65)

# 4. Execute the complete consolidated release
runpy.run_path(str(SCRIPT), run_name="__main__")

print("\nFINAL VALIDATION RUN COMPLETED")
