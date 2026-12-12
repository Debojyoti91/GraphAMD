#!/usr/bin/env python3
"""Stage explicitly selected historical artifacts by their frozen manifest digests."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from verify_artifacts import sha256

REPO = Path(__file__).resolve().parents[1]
SELECTED_CVAE = (
    "archive:MULTIMOTIF_CVAE_ONLY_PRODUCTION_V1/seed_42/model_checkpoints/"
    "cvae_only_best_validation_checkpoint.pt"
)


def stage(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    if destination.is_relative_to(REPO) or any(
        (parent / ".git").exists() for parent in (destination, *destination.parents)
    ):
        raise ValueError("Zenodo staging must be outside the Git repository")
    if destination.exists():
        raise FileExistsError(f"Choose a new staging directory: {destination}")
    manifest = REPO / "reproducibility" / "ARTIFACT_MANIFEST.json"
    entry = json.loads(manifest.read_text(encoding="utf-8"))["artifacts"][SELECTED_CVAE]
    relative = Path(entry["path"])
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or ".Encrypted" in relative.parts
    ):
        raise ValueError("Unexpected manifest path")
    source = archive / relative
    if source.stat().st_size != entry["bytes"] or sha256(source) != entry["sha256"]:
        raise ValueError(
            f"Historical artifact checksum or size mismatch: {relative.name}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".amg-stage-", dir=destination.parent
    ) as temporary:
        ready = Path(temporary) / "ready"
        target = ready / relative
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
        if sha256(target) != entry["sha256"]:
            raise ValueError("Staged checkpoint checksum mismatch")
        (ready / "ARTIFACT_MANIFEST.json").write_text(
            json.dumps(
                {
                    "source_commit": "307a039",
                    "artifacts": {SELECTED_CVAE: entry},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        ready.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", required=True, type=Path, help="Authorized historical archive root"
    )
    parser.add_argument(
        "--destination", required=True, type=Path, help="New directory outside Git"
    )
    args = parser.parse_args()
    try:
        stage(args.archive, args.destination)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.destination.resolve())


if __name__ == "__main__":
    main()
