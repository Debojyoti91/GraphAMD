"""Export historical artwork or re-render main figures from verified inputs."""

from __future__ import annotations

import argparse
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from amortized_molgen.evaluation.archive import (
    FIGURES,
    SELECTED_PRODUCTS,
    common_origin,
    csv_rows,
)
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

STEP3 = Path("MULTIMOTIF_STEP3_SHUFFLED_DECODER_CHEMICAL_ABLATION_V1")
LATENT = Path(
    "NCS_CHEMISTRY_MAIN_FIGURES_V2/Fig03_amortized_latent_point_recovery_method_controls.csv"
)
FROZEN = "baseline_bank_std_jitter"
STUDENT = "direct_residual_mlp"
LABELS = {
    FROZEN: "Unoptimized",
    "target_mean_residual_control": "Target mean",
    "within_target_shuffled_mlp": "Shuffled MLP",
    "residual_cfm_student": "Residual CFM",
    "optimized_bank_jitter_teacher": "Teacher",
    STUDENT: "Direct MLP",
}
BLUE, TEAL, GOLD, GRAY = "#254A73", "#137F79", "#A76F35", "#6D7882"
SVG = "http://www.w3.org/2000/svg"


def historical_figure(root: Path, name: str, local_figure1: Path | None) -> Path:
    """Locate the historical vector export for a confirmed figure number."""
    if name == "1":
        if local_figure1 is None:
            raise ValueError("Supply --figure1-inputs for Figure 1")
        return local_figure1 / "outputs/Figure1_Final.svg"
    if name in {"2", "3"}:
        return root / f"NCS_CHEMISTRY_MAIN_FIGURES_V3_OPTION03/Fig{int(name):02}.svg"
    if name in {"4", "5"}:
        return root / FIGURES / f"Figure{name}_Final.svg"
    if name.startswith("S") and name[1:].isdigit() and 1 <= int(name[1:]) <= 12:
        return root / f"NCS_SUPPLEMENTARY_CHEMISTRY_REVISED/FigS{int(name[1:]):02}.svg"
    raise ValueError(f"No confirmed historical artwork for Figure {name}")


def _decorate(axes):
    for letter, axis in zip("abcdef", axes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.text(
            -0.12, 1.05, letter, transform=axis.transAxes, weight="bold", fontsize=12
        )


def _main_two(root: Path, output: Path) -> None:
    data = pd.read_csv(root / STEP3 / "SIX_METHODS_PER_TARGET.csv")
    baseline = data[data["method"] == FROZEN].set_index("target").loc[list(MOTIF_NAMES)]
    student = data[data["method"] == STUDENT].set_index("target").loc[list(MOTIF_NAMES)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    a, b, c, d = axes.flat
    y = np.arange(len(baseline))
    for frame, shift, color, label in (
        (baseline, -0.18, GRAY, "Unoptimized"),
        (student, 0.18, TEAL, "Direct MLP"),
    ):
        a.barh(y + shift, frame["unique_tier3_pct"], 0.34, color=color, label=label)
        c.scatter(
            frame["unique_tier3_n"],
            frame["strict_unique_scaffolds"],
            color=color,
            label=label,
        )
    a.set(xlabel="Distinct qualified yield (%)", yticks=y, yticklabels=baseline.index)
    a.invert_yaxis()
    a.legend(frameon=False)
    b.barh(
        y - 0.18,
        student["requested_hit_pct"] - baseline["requested_hit_pct"],
        0.34,
        color=BLUE,
        label="Motif",
    )
    b.barh(
        y + 0.18,
        student["unique_tier3_pct"] - baseline["unique_tier3_pct"],
        0.34,
        color=TEAL,
        label="Qualified",
    )
    b.axvline(0, color=GRAY, linewidth=0.8)
    b.set(
        xlabel="Direct MLP − unoptimized (percentage points)",
        yticks=y,
        yticklabels=baseline.index,
    )
    b.invert_yaxis()
    b.legend(frameon=False)
    c.set(
        xlabel="Qualified identities",
        ylabel="Qualified scaffolds",
        xscale="log",
        yscale="log",
    )
    d.barh(
        y,
        student["strict_unique_scaffolds"] - baseline["strict_unique_scaffolds"],
        color=TEAL,
    )
    d.set(xlabel="Change in distinct scaffolds", yticks=y, yticklabels=baseline.index)
    d.invert_yaxis()
    _decorate(axes.flat)
    fig.savefig(output)
    plt.close(fig)


def _main_three(root: Path, output: Path) -> None:
    overall = pd.read_csv(root / STEP3 / "SIX_METHODS_OVERALL.csv").set_index("method")
    targets = pd.read_csv(root / STEP3 / "SIX_METHODS_PER_TARGET.csv")
    latent = pd.read_csv(root / LATENT)
    order = list(LABELS)
    label_text = list(LABELS.values())
    overall = overall.loc[order]
    matrix = targets.pivot(
        index="method", columns="target", values="unique_tier3_pct"
    ).loc[order, list(MOTIF_NAMES)]
    difference = matrix - matrix.loc[FROZEN]
    scaffold_sum = targets.groupby("method")["strict_unique_scaffolds"].sum().loc[order]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    a, b, c, d = axes.flat
    x = np.arange(len(order))
    a.bar(x, overall["unique_tier3_pct"], color=TEAL)
    a.set(ylabel="Distinct qualified yield (%)", xticks=x, xticklabels=label_text)
    scale = np.abs(difference.to_numpy()).max()
    image = b.imshow(difference, aspect="auto", cmap="RdBu", vmin=-scale, vmax=scale)
    b.set(
        yticks=x,
        yticklabels=label_text,
        xticks=range(len(MOTIF_NAMES)),
        xticklabels=MOTIF_NAMES,
    )
    b.tick_params(axis="x", labelrotation=60)
    fig.colorbar(image, ax=b, label="Change vs unoptimized (pp)")
    names = latent["method"].str.lower()
    tokens = ["unoptimized", "target-mean", "shuffl", "cfm", "teacher", "direct"]
    for i, token in enumerate(tokens):
        row = latent[names.str.contains(token, regex=False)]
        rmse = 0.0 if token == "teacher" else float(row.iloc[0]["mean_endpoint_rmse"])
        y = float(overall.iloc[i]["unique_tier3_pct"])
        c.scatter(rmse, y, color=BLUE)
        c.annotate(
            label_text[i],
            (rmse, y),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
        )
    c.set(xlabel="Standardized endpoint RMSE", ylabel="Distinct qualified yield (%)")
    d.bar(x, scaffold_sum, color=TEAL)
    d.set(
        ylabel="Sum of distinct scaffolds within requests",
        xticks=x,
        xticklabels=label_text,
    )
    for axis in (a, d):
        axis.tick_params(axis="x", labelrotation=25)
    _decorate(axes.flat)
    fig.savefig(output)
    plt.close(fig)


def _main_four(root: Path, output: Path) -> None:
    directory = root / FIGURES
    scaling = pd.read_csv(directory / "Figure4_scaling_source.csv")
    common = pd.read_csv(directory / "Figure4_common_budget_source.csv")
    chemistry = pd.read_csv(directory / "Figure4_chemical_source.csv.gz")
    colors = {"CVAE_MLP": TEAL, "Graph_DiT": BLUE, "REINVENT4": GOLD}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    a, b, c, d, e, f = axes.flat
    x = np.arange(len(common))
    labels = [
        f"{row.method.replace('_', ' ')}\n{row.protocol}" for row in common.itertuples()
    ]
    for axis, value, label in (
        (a, "yield_pct", "Distinct qualified yield (% of attempts or calls)"),
        (b, "qualified_per_min", "Qualified per generation/readout minute"),
    ):
        axis.bar(
            x, common[value], color=[colors[method] for method in common["method"]]
        )
        axis.set(xticks=x, xticklabels=labels, ylabel=label)
        axis.tick_params(axis="x", labelrotation=25)
    for axis, field, label in (
        (c, "seconds", "Mean generation/readout time (s)"),
        (d, "qualified_per_request", "Mean within-request distinct qualified output"),
    ):
        for (protocol, method), frame in scaling.groupby(["protocol", "method"]):
            ordered = frame.sort_values("budget")
            axis.plot(
                ordered["budget"],
                ordered[field],
                "o-" if protocol == "REINVENT4" else "s--",
                color=colors[method],
                label=f"{method.replace('_', ' ')} · {protocol}",
            )
        axis.set(xlabel="Attempts or calls per request", ylabel=label)
    c.legend(frameon=False, fontsize=7)
    for axis, value, label in (
        (e, "max_source_tanimoto", "Maximum source Tanimoto"),
        (f, "SA_score", "Synthetic accessibility score"),
    ):
        for method, frame in chemistry.groupby("method"):
            ordered = np.sort(frame[value].to_numpy())
            axis.step(
                np.r_[ordered[0], ordered],
                np.arange(len(ordered) + 1) / len(ordered),
                where="post",
                color=colors[method],
                label=method.replace("_", " "),
            )
        axis.set(xlabel=label, ylabel="Cumulative fraction", ylim=(0, 1.02))
    e.legend(frameon=False, fontsize=7)
    _decorate(axes.flat)
    fig.savefig(output)
    plt.close(fig)


def _main_five(root: Path, output: Path) -> None:
    common_origin(root)
    rows = sorted(
        csv_rows(root / SELECTED_PRODUCTS), key=lambda row: int(row["motif_idx"])
    )
    stats = pd.read_csv(root / FIGURES / "Figure5_quantitative_source.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    names = ["Frozen CVAE", "Residual FiLM", "Nearest prototype", "Prototype + FiLM"]
    x = np.arange(len(names))
    a.bar(x, stats["absent_hit_pct"], color=TEAL)
    a.set(ylabel="Motif hits (% of source-negative attempts)")
    donor_match = stats["hit_pct"] - stats["donor_novel_hit_pct"]
    b.bar(x, donor_match, color=GRAY, label="Donor-matching hits")
    b.bar(
        x,
        stats["donor_novel_hit_pct"],
        bottom=donor_match,
        color=GOLD,
        label="Donor-novel hits",
    )
    b.set(ylabel="Motif hits (% of all attempts)")
    b.legend(frameon=False)
    for axis in (a, b):
        axis.set(xticks=x, xticklabels=names, ylim=(0, 108))
        axis.tick_params(axis="x", labelrotation=20)
    _decorate([a, b])
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)

    ET.register_namespace("", SVG)
    canvas = ET.Element(
        f"{{{SVG}}}svg", width="1000", height="870", viewBox="0 0 1000 870"
    )
    chart = ET.fromstring(buffer.getvalue())
    chart.attrib.update(x="0", y="0", width="1000", height="300")
    canvas.append(chart)
    panel = ET.SubElement(
        canvas, f"{{{SVG}}}text", x="16", y="319", attrib={"font-weight": "bold"}
    )
    panel.text = "c"
    previous_coordgen = rdDepictor.GetPreferCoordGen()
    try:
        for i, row in enumerate(
            [{"smiles": rows[0]["source_smiles"], "motif": "Common origin"}, *rows]
        ):
            molecule = Chem.MolFromSmiles(row["smiles"])
            if molecule is None:
                raise ValueError(f"Invalid archived Figure 5 graph for {row['motif']}")
            rdDepictor.SetPreferCoordGen(row["motif"] != "n_rich_diazine")
            rdDepictor.Compute2DCoords(molecule)
            drawer = rdMolDraw2D.MolDraw2DSVG(250, 180)
            legend = row["motif"].replace("_", " ")
            if i:
                novelty = (
                    "donor-novel"
                    if row["donor_bank_novel"] == "True"
                    else "donor-match"
                )
                legend = f"{legend} ({novelty})"
            drawer.DrawMolecule(molecule, legend=legend)
            drawer.FinishDrawing()
            drawing = ET.fromstring(drawer.GetDrawingText())
            drawing.attrib.update(x=str(i % 4 * 250), y=str(325 + i // 4 * 180))
            canvas.append(drawing)
    finally:
        rdDepictor.SetPreferCoordGen(previous_coordgen)
    ET.ElementTree(canvas).write(output, encoding="utf-8", xml_declaration=True)


RERENDER = {"2": _main_two, "3": _main_three, "4": _main_four, "5": _main_five}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure")
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure1-inputs", type=Path)
    parser.add_argument(
        "--mode", choices=("historical", "rerender"), default="historical"
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "historical":
        shutil.copyfile(
            historical_figure(args.archive_root, args.figure, args.figure1_inputs),
            args.output,
        )
    else:
        if args.figure not in RERENDER:
            parser.error(
                "rerender supports Figures 2–5. Use the figure1 module for Figure 1."
            )
        RERENDER[args.figure](args.archive_root, args.output)


if __name__ == "__main__":
    main()
