
import subprocess
import sys
from pathlib import Path

release = Path("/content/MultiMotif_Final_Release")
project = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

result = subprocess.run(
    [
        sys.executable,
        str(release / "master.py"),
        "--base", str(project),
        "status"
    ],
    capture_output=True,
    text=True
)

print(result.stdout)

if result.stderr:
    print("ERRORS / WARNINGS:")
    print(result.stderr)

assert result.returncode == 0, "Validation command failed"
assert "Source integrity: PASS" in result.stdout
assert "MISSING" not in result.stdout

print("\nFINAL SOURCE AND RESULT-SUMMARY CHECKS PASSED")
