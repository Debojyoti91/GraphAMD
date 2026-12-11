#!/usr/bin/env python3
"""Verify byte identities of authorized local reproduction inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("reproducibility/ARTIFACT_MANIFEST.json")
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--figure1", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument(
        "--raw-zinc", type=Path, help="Directory containing the original ZINC CSV"
    )
    args = parser.parse_args()
    roots = {
        name: getattr(args, name.replace("-", "_"))
        for name in ("archive", "figure1", "workspace", "raw-zinc")
    }
    if not any(roots.values()):
        parser.error("Supply at least one authorized artifact directory")
    inventory = json.loads(args.manifest.read_text())["artifacts"]
    checked, failures = 0, []
    for key, item in inventory.items():
        root = roots.get(item["root"])
        if root is None:
            continue
        relative = Path(item["path"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or ".Encrypted" in relative.parts
        ):
            raise ValueError(f"Unexpected manifest path {key}")
        path = root / relative
        checked += 1
        if not path.is_file() or sha256(path) != item["sha256"]:
            failures.append(key)
    print(f"Checked {checked} artifacts. Mismatches: {len(failures)}.")
    for key in failures:
        print(key)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
