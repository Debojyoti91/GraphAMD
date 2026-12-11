"""Command-line entry points for archive analyses and preprocessing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amortized_molgen.evaluation.archive import ANALYSES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser(
        "audit", help="Recompute scientific results from original experimental records"
    )
    audit.add_argument("archive_root", type=Path)
    audit.add_argument("--analysis", choices=tuple(ANALYSES), action="append")
    audit.add_argument("--output", type=Path)
    preprocess = subparsers.add_parser(
        "preprocess", help="Run the original ZINC graph preprocessing"
    )
    preprocess.add_argument("source_csv", type=Path)
    preprocess.add_argument("output_root", type=Path)
    preprocess.add_argument("--smiles-column", default="smiles")
    args = parser.parse_args()
    if args.command == "preprocess":
        from amortized_molgen.chemistry.preprocessing import (
            PreprocessingConfig,
            run_preprocessing,
        )

        run_preprocessing(
            PreprocessingConfig(
                data_csv=str(args.source_csv),
                out_dir=str(args.output_root),
                smiles_col=args.smiles_column,
            )
        )
        return
    results = {
        name: ANALYSES[name](args.archive_root) for name in args.analysis or ANALYSES
    }
    report = json.dumps(results, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
