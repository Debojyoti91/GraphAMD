from google.colab import drive
from pathlib import Path

drive.mount("/content/drive")

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

assert ROOT.exists()
print("Project directory accessible:", ROOT.exists())