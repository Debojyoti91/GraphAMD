"""Recompute the main results table or export confirmed historical DOCX tables."""

from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from amortized_molgen.chemistry.oxygen_sulfur import TARGETS
from amortized_molgen.evaluation.archive import six_methods

WORD = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
CAPTION = re.compile(r"^Table\s+(S?\d+)\b")
ORDER = (
    "baseline_bank_std_jitter",
    "target_mean_residual_control",
    "within_target_shuffled_mlp",
    "residual_cfm_student",
    "optimized_bank_jitter_teacher",
    "direct_residual_mlp",
)
STEP4A_ZINC = Path("MULTIMOTIF_STEP4A_OXO_THIO_DATASET_GATE_V1")


def _text(element: ET.Element) -> str:
    return "".join(node.text or "" for node in element.findall(".//w:t", WORD))


def docx_tables(document: Path) -> dict[str, list[list[str]]]:
    """Extract numbered scientific tables, omitting one-cell equation numbers."""
    with ZipFile(document) as docx:
        xml = ET.fromstring(docx.read("word/document.xml"))
    body = xml.find("w:body", WORD)
    if body is None:
        raise ValueError("Document has no body")
    tables = {}
    current = None
    paragraph = f"{{{WORD['w']}}}p"
    table = f"{{{WORD['w']}}}tbl"
    for element in body:
        if element.tag == paragraph:
            matched = CAPTION.match(_text(element))
            if matched:
                current = matched[1]
        elif element.tag == table and current is not None:
            rows = [
                [_text(cell) for cell in row.findall("w:tc", WORD)]
                for row in element.findall("w:tr", WORD)
            ]
            if len(rows) > 1 and len(rows[0]) > 1:
                if current in tables:
                    raise ValueError(f"Repeated historical scientific table {current}")
                tables[current] = rows
                current = None
    return tables


def main_table_rows(archive: Path) -> list[list]:
    """Recalculate counts and attempt-normalized rates from Step 3 records."""
    results = six_methods(archive)
    rows = [
        [
            "Method",
            "Attempts",
            "Validity (%)",
            "Requested motif (%)",
            "Distinct qualified",
            "Distinct qualified yield (%)",
            "Within-request distinct scaffolds",
        ]
    ]
    for method in ORDER:
        row = results[method]
        denominator = row["attempts"]
        rows.append(
            [
                method,
                denominator,
                round(100 * row["valid"] / denominator, 6),
                round(100 * row["motif_hits"] / denominator, 6),
                row["qualified"],
                round(100 * row["qualified"] / denominator, 6),
                row["scaffolds"],
            ]
        )
    return rows


def step4a_zinc_support_rows(archive: Path) -> list[list]:
    """Recompute target support from the archived eligible-molecule registry."""
    registry = pd.read_csv(
        archive / STEP4A_ZINC / "STEP4A_ELIGIBLE_MOLECULE_REGISTRY.csv.gz",
        keep_default_na=False,
    )
    splits = ("train", "validation", "test")
    pairs = tuple(combinations(splits, 2))
    rows = [
        [
            "target",
            *splits,
            "total",
            *(f"{split}_scaffolds" for split in splits),
            *(f"{left}_{right}_scaffold_overlap" for left, right in pairs),
            "lipinski_pass_pct",
            "median_qed",
            "passed_gate",
        ]
    ]
    for target in TARGETS:
        eligible = registry.loc[registry[target] == 1]
        groups = {split: eligible.loc[eligible["split"] == split] for split in splits}
        scaffolds = {split: set(group["scaffold"]) for split, group in groups.items()}
        overlaps = [len(scaffolds[left] & scaffolds[right]) for left, right in pairs]
        passed = len(groups["train"]) >= 150 and len(groups["validation"]) >= 25
        rows.append(
            [
                target,
                *(len(group) for group in groups.values()),
                len(eligible),
                *(len(keys) for keys in scaffolds.values()),
                *overlaps,
                100 * eligible["RO5_pass"].mean(),
                eligible["QED"].median(),
                passed and not any(overlaps),
            ]
        )
    return rows


def _export(output: Path, rows: list[list]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    recompute = commands.add_parser("recompute-main")
    recompute.add_argument("archive", type=Path)
    recompute.add_argument("output", type=Path)
    step4a = commands.add_parser("recompute-step4a-zinc")
    step4a.add_argument("archive", type=Path)
    step4a.add_argument("output", type=Path)
    historical = commands.add_parser("historical")
    historical.add_argument("document", type=Path)
    historical.add_argument("output_directory", type=Path)
    historical.add_argument("--table")
    args = parser.parse_args()
    if args.mode == "recompute-main":
        _export(args.output, main_table_rows(args.archive))
        return
    if args.mode == "recompute-step4a-zinc":
        _export(args.output, step4a_zinc_support_rows(args.archive))
        return
    tables = docx_tables(args.document)
    if args.table:
        if args.table not in tables:
            parser.error(
                f"Table {args.table} is absent from the supplied historical document"
            )
        tables = {args.table: tables[args.table]}
    for number, rows in tables.items():
        _export(args.output_directory / f"Table{number}.csv", rows)


if __name__ == "__main__":
    main()
