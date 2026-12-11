"""Run a recovered figure or table cell with an explicit input and output path."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

ORIGINALS = Path(__file__).resolve().parents[1] / "reproducibility/original_colab"
RECOVERED_CELLS = (
    "figures_main_v2",
    "figures_main_v3",
    "figures_supplementary_s01_s12",
    "figures_4_5_29g_27",
    "figure5_simplified_correction",
    "figure4_chemical_quality",
    "figures_4_5_final_six_panel",
    "step4d_readonly_diversity",
)


def ignore_display(*args, **kwargs):
    """Skip the notebook's inline preview and browser download actions."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=RECOVERED_CELLS)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = args.archive.resolve(strict=True)
    output = args.output.resolve()
    if not archive.is_dir():
        parser.error("The input archive must be a directory")
    if output.is_relative_to(archive):
        parser.error("Choose an output directory outside the input archive")

    required = ["numpy", "pandas"]
    if args.cell != "step4d_readonly_diversity":
        required.extend(("matplotlib", "rdkit", "PIL"))
    if args.cell == "figures_4_5_final_six_panel":
        required.extend(("lxml", "cairosvg"))
    missing = [
        module for module in required if importlib.util.find_spec(module) is None
    ]
    if missing:
        parser.error(
            f"Install rendering dependencies before replay: {', '.join(missing)}"
        )

    filename = args.cell + ".py.txt"
    manifest = json.loads((ORIGINALS / "MANIFEST.json").read_text(encoding="utf-8"))
    source_path = ORIGINALS / filename
    source = source_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != manifest[filename]["cell_source_sha256"]:
        raise ValueError(f"Recovered source checksum mismatch for {filename}")

    if args.cell == "figure5_simplified_correction":
        # The original Figure 5 correction packages already-rendered Figure 4.
        prior = archive / "MANUSCRIPT_FIGURES_SIMPLIFIED"
        output.mkdir(parents=True, exist_ok=True)
        for pattern in ("Figure_4_Final.*", "Figure4_*.csv"):
            for artifact in sorted(prior.glob(pattern)):
                shutil.copyfile(artifact, output / artifact.name)

    substitutions = {
        "ROOT": "Path(replay_archive)",
        "PROJECT": "Path(replay_archive)",
        "OUT": "Path(replay_output)",
        # This cell writes its ZIP alongside the archived input by default.
        "ZIP": "Path(replay_output) / 'MANUSCRIPT_FIGURES_SIMPLIFIED_FINAL.zip'",
        "ZIP_PATH": "Path(replay_output) / 'MANUSCRIPT_FIGURES_4_5_FINAL.zip'",
    }
    tree = ast.parse(source, filename=str(source_path))
    body = []
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.module in {
            "google.colab",
            "IPython.display",
        }:
            continue
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id in substitutions:
                statement.value = ast.parse(substitutions[target.id], mode="eval").body
        body.append(statement)
    tree.body = body
    os.environ.setdefault("MPLBACKEND", "Agg")
    namespace = {
        "__name__": "__main__",
        "__file__": str(source_path),
        "replay_archive": str(archive),
        "replay_output": str(output),
        "drive": SimpleNamespace(mount=ignore_display),
        "files": SimpleNamespace(download=ignore_display),
        "display": ignore_display,
        "Image": ignore_display,
    }
    exec(compile(ast.fix_missing_locations(tree), str(source_path), "exec"), namespace)


if __name__ == "__main__":
    main()
