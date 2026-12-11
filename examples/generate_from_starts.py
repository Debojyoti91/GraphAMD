"""Decode user-provided or archived coordinates with the two selected checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from amortized_molgen.evaluation.archive import csv_rows
from amortized_molgen.generation.pipeline import generate
from amortized_molgen.models.checkpoints import selected_cvae, selected_student
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvae", required=True, type=Path)
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument(
        "--starts",
        required=True,
        type=Path,
        help="NumPy .npy array of 128-dimensional starts",
    )
    parser.add_argument("--normalization", required=True, type=Path)
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Graph dataset CSV with graph_key_smiles",
    )
    parser.add_argument("--request", required=True, choices=MOTIF_NAMES)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    starts = np.load(args.starts, allow_pickle=False)
    if starts.ndim != 2 or starts.shape[1] != 128 or not np.isfinite(starts).all():
        parser.error("--starts must be a finite N-by-128 array")
    with np.load(args.normalization, allow_pickle=False) as normalization:
        means = normalization["target_z_base_means"]
        scales = normalization["target_z_base_scales"]
    source = {row["graph_key_smiles"] for row in csv_rows(args.source)}
    device = torch.device(args.device)
    cvae, student = (
        selected_cvae(args.cvae).to(device),
        selected_student(args.student).to(device),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for start in range(0, len(starts), args.batch_size):
            rows = generate(
                cvae,
                student,
                starts[start : start + args.batch_size],
                args.request,
                means,
                scales,
                source,
            )
            for attempt, row in enumerate(rows, start):
                row.update(attempt=attempt, target=args.request)
                serializable = {
                    name: None
                    if isinstance(value, float) and not math.isfinite(value)
                    else value
                    for name, value in row.items()
                }
                print(json.dumps(serializable, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
