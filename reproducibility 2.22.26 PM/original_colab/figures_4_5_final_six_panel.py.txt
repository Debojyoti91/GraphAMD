
# =====================================================================
# FINAL MANUSCRIPT FIGURES 4 AND 5
#
# Figure 4:
#   a. Qualified molecular yield
#   b. Computational productivity
#   c. Runtime scalability
#   d. Qualified molecular output scalability
#   e. Maximum source-set Tanimoto similarity
#   f. Synthetic accessibility
#
# Figure 5:
#   a. Introduction of previously absent motifs
#   b. Structural controllability and donor-relative novelty
#   c. Publication-quality vector molecular structures
#
# Single-cell Google Colab implementation.
# No retraining, new molecular generation or simulated data.
# =====================================================================

import sys
import subprocess
import importlib.util

# =====================================================================
# 0. INSTALL REQUIRED PACKAGES
# =====================================================================

dependencies = {
    "rdkit": "rdkit",
    "cairosvg": "cairosvg",
    "lxml": "lxml",
}

for module, package in dependencies.items():
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([
            sys.executable, "-m", "pip",
            "install", "-q", package
        ])

import json
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import StrMethodFormatter

from lxml import etree as ET
import cairosvg

from rdkit import Chem, rdBase
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from google.colab import drive
from IPython.display import display, Image

drive.mount("/content/drive")

# =====================================================================
# 1. PATHS
# =====================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

MODULE25 = (
    ROOT
    / "MULTIMOTIF_REINVENT4_RESIDUAL_MLP_SCALING_V2"
    / "SCALING_ANALYSIS_FINAL"
    / "TABLES"
)

MODULE27 = (
    ROOT
    / "MULTIMOTIF_MODULE27_DECODER_AWARE_TRANSPORT_V1"
    / "run_20261208_092442"
)

MODULE29G = (
    ROOT
    / "MULTIMOTIF_MODULE29G_A100_SCALING_V1"
    / "seed_20261215"
)

MODULE30 = (
    ROOT
    / "MULTIMOTIF_MODULE30_FINAL_VALIDATION_V1"
    / "30B_CHEMICAL_QUALITY"
)

PREVIOUS_FIGURES = (
    ROOT
    / "MANUSCRIPT_FIGURES_SIMPLIFIED"
)

OUT = (
    ROOT
    / "MANUSCRIPT_FIGURES_4_5_FINAL_SIX_PANEL"
)

OUT.mkdir(parents=True, exist_ok=True)

PATHS = {
    "reinvent": (
        MODULE25
        / "MODULE25_FINAL_METHOD_BUDGET_SUMMARY.csv"
    ),
    "a100": (
        MODULE29G
        / "MODULE29G_SCALING_REPORT.json"
    ),
    "chemistry": (
        MODULE30
        / "QUALIFIED_MOLECULE_CHEMISTRY.csv.gz"
    ),
    "m27": (
        MODULE27
        / "ALL_ATTEMPTS.csv.gz"
    ),
    "chem5": (
        MODULE30
        / "FIGURE5_CHEMISTRY_AUDIT.csv"
    ),
    "old5": (
        PREVIOUS_FIGURES
        / "Figure5_actual_molecular_structures.csv"
    ),
}

print("=" * 75)
print("FINAL FIGURES 4 AND 5")
print("=" * 75)

for key, path in PATHS.items():

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing archive [{key}]: {path}"
        )

    print(f"[PASS] {key}: {path.name}")

# =====================================================================
# 2. PUBLICATION STYLE
# =====================================================================

PLUM = "#55475F"
GRAY = "#9996A0"
LAV = "#B6A7CA"
MAUVE = "#9F8296"

INK = "#26252C"
GRID = "#E9E7EB"

COLORS = {
    "CVAE_MLP": PLUM,
    "REINVENT4": GRAY,
    "Graph_DiT": LAV,
}

MOTIFS = [
    "aromatic_n",
    "pyridine",
    "pyrimidine",
    "diazine",
    "triazine",
    "azole",
    "n_rich",
    "strict_n_rich",
    "n_rich_diazine",
    "fused_aza",
]

MOTIF_LABELS = [
    "Aromatic N",
    "Pyridine",
    "Pyrimidine",
    "Diazine",
    "Triazine",
    "Azole",
    "N-rich",
    "Strict N-rich",
    "N-rich diazine",
    "Fused aza",
]

M27_METHODS = [
    "A_frozen_CVAE",
    "B_residual_FiLM",
    "C_nearest_prototype",
    "D_prototype_residual_FiLM",
]

mpl.rcParams.update({

    "font.family": "DejaVu Sans",
    "font.size": 8,

    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.linewidth": 0.65,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.edgecolor": "#77737D",
    "axes.labelcolor": INK,

    "xtick.color": INK,
    "ytick.color": INK,

    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,

    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,

    "xtick.major.size": 3,
    "ytick.major.size": 3,

    "legend.fontsize": 7.3,
    "legend.frameon": False,

    "text.color": INK,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "savefig.facecolor": "white",

})


def style_axis(ax, letter, title, ylabel):

    ax.set_title(
        title,
        loc="left",
        pad=7,
        fontweight="normal",
        x=0.075,
    )

    ax.text(
        0,
        1.045,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        weight="bold",
        fontsize=10,
    )

    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        color=GRID,
        linewidth=0.55,
    )


def save_figure(fig, stem):

    for ext in ["png", "pdf", "svg"]:

        filename = OUT / f"{stem}.{ext}"

        fig.savefig(
            filename,
            dpi=600,
            facecolor="white",
        )

        print("Saved:", filename)

    plt.close(fig)


# =====================================================================
# FIGURE 4
# BENCHMARKING, SCALABILITY AND CHEMICAL CHARACTERIZATION
# =====================================================================

print("\n" + "=" * 75)
print("FIGURE 4 — LOADING BENCHMARK ARCHIVES")
print("=" * 75)

# =====================================================================
# 3. LOAD REINVENT4 SCALABILITY BENCHMARK
# =====================================================================

h = pd.read_csv(PATHS["reinvent"])

assert set(h.method_label) == {
    "Residual MLP",
    "REINVENT4",
}

assert h.n_targets.eq(10).all()

historical = pd.DataFrame({

    "protocol": "REINVENT4",

    "method": h.method_label.map({
        "Residual MLP": "CVAE_MLP",
        "REINVENT4": "REINVENT4",
    }),

    "budget": h.total_budget,

    "seconds": h.wall_seconds_mean,

    "qualified_per_request": (
        h.unique_tier3_per_1000_attempts_mean
        * h.total_budget
        / 1000
    ),

})

print("\nREINVENT4 benchmark:")
print(historical.to_string(index=False))

# =====================================================================
# 4. LOAD GRAPH DiT MATCHED A100 BENCHMARK
# =====================================================================

report = json.loads(
    PATHS["a100"].read_text()
)

design = report["design"]

assert "A100" in design["gpu"]
assert design["batch_size"] == 100
assert design["graphdit_epoch"] == 60
assert design["graphdit_guidance"] == 2
assert design["graphdit_timestep_correction"] is True

z = pd.DataFrame(report["summary"])

assert set(z.method) == {
    "CVAE_MLP",
    "Graph_DiT",
}

assert set(z.attempts_per_motif) == set(
    report["completed_budgets"]
)

assert np.allclose(
    z.total_attempts,
    10 * z.attempts_per_motif,
)

assert np.allclose(
    z.distinct_qualified_yield_pct,
    100 * z.distinct_qualified / z.total_attempts,
)

a100 = pd.DataFrame({

    "protocol": "Graph DiT",

    "method": z.method,

    "budget": z.attempts_per_motif,

    "seconds": z.mean_generation_seconds_per_motif,

    "qualified_per_request": (
        z.distinct_qualified / 10
    ),

})

print("\nGraph DiT benchmark:")
print(a100.to_string(index=False))

# =====================================================================
# 5. COMBINE BENCHMARK RECORDS WITHOUT POOLING PROTOCOLS
# =====================================================================

scaling = pd.concat(
    [historical, a100],
    ignore_index=True,
).sort_values([
    "protocol",
    "method",
    "budget",
])

assert not scaling.duplicated([
    "protocol",
    "method",
    "budget",
]).any()

scaling["yield_pct"] = (
    100
    * scaling.qualified_per_request
    / scaling.budget
)

scaling["qualified_per_min"] = (
    60
    * scaling.qualified_per_request
    / scaling.seconds
)

scaling.to_csv(
    OUT / "Figure4_scaling_source.csv",
    index=False,
)

ORDER = [
    ("REINVENT4", "CVAE_MLP"),
    ("REINVENT4", "REINVENT4"),
    ("Graph DiT", "CVAE_MLP"),
    ("Graph DiT", "Graph_DiT"),
]

common = scaling[
    scaling.budget.eq(2500)
].set_index([
    "protocol",
    "method",
]).loc[ORDER].reset_index()

assert np.allclose(
    common.yield_pct,
    [
        27.888,
        36.328,
        26.948,
        26.976,
    ],
    atol=1e-6,
)

# Full-precision archived timing can differ slightly
# from the historically rounded timing table.

assert np.allclose(
    common.qualified_per_min,
    [
        2612.214312,
        629.034492,
        2774.849821,
        94.954865,
    ],
    atol=0.1,
    rtol=0,
)

common.to_csv(
    OUT / "Figure4_common_budget_source.csv",
    index=False,
)

print("\nMatched 2,500-attempt benchmark:")
print(common.to_string(index=False))

# =====================================================================
# 6. LOAD EXHAUSTIVE CHEMICAL CHARACTERIZATION
# =====================================================================

chemistry = pd.read_csv(
    PATHS["chemistry"],
    low_memory=False,
)

q = chemistry[
    chemistry.qualification_definition.eq("audited")
].copy()

assert q.groupby("method").size().to_dict() == {
    "CVAE_MLP": 6737,
    "Graph_DiT": 6744,
}

assert q.chemistry_smiles.nunique() == 12352

assert q.source_reference_size.eq(93814).all()

assert not q.duplicated([
    "method",
    "requested_motif",
    "chemistry_smiles",
]).any()

assert q.max_source_tanimoto.between(0, 1).all()
assert q.SA_score.between(1, 10).all()

assert np.allclose(
    q.groupby("method").max_source_tanimoto.median(),
    [0.324324324324, 0.463414634146],
    atol=1e-6,
)

assert np.allclose(
    q.groupby("method").SA_score.median(),
    [3.101316, 3.665629],
    atol=1e-6,
)

q[[
    "method",
    "requested_motif",
    "chemistry_smiles",
    "max_source_tanimoto",
    "SA_score",
]].to_csv(
    OUT / "Figure4_chemical_source.csv.gz",
    index=False,
    compression="gzip",
)

print("\nChemical characterization: PASS")

print(
    q.groupby("method")[
        ["max_source_tanimoto", "SA_score"]
    ].agg(["count", "median", "mean"])
)

# =====================================================================
# 7. CONSTRUCT SIX-PANEL FIGURE 4
# =====================================================================

fig4, axes = plt.subplots(
    3,
    2,
    figsize=(7.15, 7.65),
    facecolor="white",
)

fig4.subplots_adjust(
    left=0.115,
    right=0.975,
    bottom=0.075,
    top=0.90,
    wspace=0.37,
    hspace=0.62,
)

a, b, c, d, e, f = axes.ravel()

positions = [
    0.00,
    0.70,
    2.03,
    2.73,
]

# ---------------------------------------------------------------------
# PANEL a — QUALIFIED MOLECULAR YIELD
# PANEL b — GENERATION/READOUT PRODUCTIVITY
# ---------------------------------------------------------------------

for ax, letter, title, ylabel, column in [

    (
        a,
        "a",
        "Qualified molecular yield",
        "Distinct qualified yield (%)",
        "yield_pct",
    ),

    (
        b,
        "b",
        "Computational productivity",
        "Qualified molecules per min",
        "qualified_per_min",
    ),

]:

    style_axis(
        ax,
        letter,
        title,
        ylabel,
    )

    ax.bar(
        positions,
        common[column],
        width=0.58,
        color=[
            PLUM,
            GRAY,
            PLUM,
            LAV,
        ],
        edgecolor="none",
        zorder=3,
    )

    ax.set_xticks(
        [0.35, 2.38],
        [
            "REINVENT4\nprotocol",
            "Graph DiT\nprotocol",
        ],
    )

    ax.set_xlim(-0.5, 3.23)

    if column == "yield_pct":

        ax.set_ylim(0, 40)

    else:

        ax.set_ylim(0, 3200)

        ax.yaxis.set_major_formatter(
            StrMethodFormatter("{x:,.0f}")
        )

# ---------------------------------------------------------------------
# PANEL c — RUNTIME SCALABILITY
# PANEL d — QUALIFIED OUTPUT SCALABILITY
#
# Separate CVAE measurements are retained for both protocols.
# No extrapolation beyond the measured generation budgets.
# ---------------------------------------------------------------------

style_axis(
    c,
    "c",
    "Runtime scaling",
    "Mean runtime per request (s)",
)

style_axis(
    d,
    "d",
    "Qualified output scaling",
    "Mean distinct qualified per request",
)

for protocol, method in ORDER:

    subset = scaling[
        (scaling.protocol == protocol)
        & (scaling.method == method)
    ].sort_values("budget")

    dashed = protocol == "Graph DiT"

    for ax, column in [

        (c, "seconds"),

        (d, "qualified_per_request"),

    ]:

        ax.plot(

            subset.budget / 1000,

            subset[column],

            color=COLORS[method],

            linestyle="--" if dashed else "-",

            marker="s" if dashed else "o",

            markersize=4,

            markeredgewidth=0.9,

            markerfacecolor=(
                "white"
                if dashed
                else COLORS[method]
            ),

            linewidth=1.5,

            zorder=3,

        )

for ax in [c, d]:

    ax.set_xscale("log")

    ax.set_xticks(
        [1, 2.5, 5, 10],
        ["1", "2.5", "5", "10"],
    )

    ax.set_xlim(0.88, 11.6)

    ax.set_xlabel(
        "Attempts or calls per request (×1,000)"
    )

    ax.tick_params(
        axis="x",
        which="minor",
        bottom=False,
    )

c.set_yscale("log")

c.set_ylim(4, 650)

c.set_yticks(
    [5, 10, 30, 100, 300],
    ["5", "10", "30", "100", "300"],
)

c.tick_params(
    axis="y",
    which="minor",
    left=False,
)

d.set_ylim(0, 7400)

d.yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.0f}")
)

# ---------------------------------------------------------------------
# PANEL e — NEAREST-SOURCE TANIMOTO DISTRIBUTION
# PANEL f — SYNTHETIC ACCESSIBILITY DISTRIBUTION
# ---------------------------------------------------------------------

for ax, letter, title, xlabel, column, limits in [

    (
        e,
        "e",
        "Nearest-source similarity",
        "Maximum Tanimoto similarity",
        "max_source_tanimoto",
        (0, 1),
    ),

    (
        f,
        "f",
        "Synthetic accessibility",
        "SA score",
        "SA_score",
        (1, 10),
    ),

]:

    style_axis(
        ax,
        letter,
        title,
        "Cumulative fraction (%)",
    )

    for method in [
        "CVAE_MLP",
        "Graph_DiT",
    ]:

        values = np.sort(
            q.loc[
                q.method.eq(method),
                column,
            ].to_numpy()
        )

        assert np.isfinite(values).all()

        cumulative = (
            100
            * np.arange(1, len(values) + 1)
            / len(values)
        )

        ax.step(

            np.r_[
                limits[0],
                values,
                limits[1],
            ],

            np.r_[
                0,
                cumulative,
                100,
            ],

            where="post",

            color=COLORS[method],

            linewidth=1.75,

        )

    ax.set_xlim(*limits)

    ax.set_ylim(0, 102)

    ax.set_yticks([
        0,
        25,
        50,
        75,
        100,
    ])

    ax.set_xlabel(xlabel)

# ---------------------------------------------------------------------
# SHARED METHOD LEGEND
# ---------------------------------------------------------------------

fig4.legend(

    handles=[

        Patch(
            facecolor=PLUM,
            label="CVAE–MLP",
        ),

        Patch(
            facecolor=GRAY,
            label="REINVENT4",
        ),

        Patch(
            facecolor=LAV,
            label="Graph DiT",
        ),

    ],

    loc="upper center",

    bbox_to_anchor=(0.53, 0.995),

    ncol=3,

    columnspacing=2.0,

    handlelength=1.4,

)

# ---------------------------------------------------------------------
# SHARED PROTOCOL LEGEND
# ---------------------------------------------------------------------

fig4.legend(

    handles=[

        Line2D(

            [0],
            [0],

            color=INK,

            marker="o",

            linewidth=1.2,

            markersize=3,

            label="REINVENT4 protocol",

        ),

        Line2D(

            [0],
            [0],

            color=INK,

            linestyle="--",

            marker="s",

            markerfacecolor="white",

            linewidth=1.2,

            markersize=3,

            label="Graph DiT protocol",

        ),

    ],

    loc="upper center",

    bbox_to_anchor=(0.53, 0.961),

    ncol=2,

    handlelength=2,

    columnspacing=1.4,

)

save_figure(
    fig4,
    "Figure4_Final",
)

print("\nFIGURE 4: COMPLETE")

# =====================================================================
# FIGURE 5
# STRUCTURAL CONTROLLABILITY AND MOLECULAR NOVELTY
# =====================================================================

print("\n" + "=" * 75)
print("FIGURE 5 — LOADING MODULE 27 ARCHIVE")
print("=" * 75)

# =====================================================================
# 8. LOAD ALL 20,000 ORIGINAL GENERATION ATTEMPTS
# =====================================================================

x = pd.read_csv(
    PATHS["m27"],
    keep_default_na=False,
)

BOOLEAN_COLUMNS = [
    "valid",
    "hit",
    "source_absent",
    "donor_bank_novel",
    "selected_donor_match",
]

for column in BOOLEAN_COLUMNS:

    if x[column].dtype != bool:

        x[column] = (
            x[column]
            .astype(str)
            .str.lower()
            .map({
                "true": True,
                "false": False,
                "1": True,
                "0": False,
            })
        )

    assert x[column].notna().all()

assert len(x) == 20000

assert set(x.method) == set(M27_METHODS)

assert not x.duplicated([
    "method",
    "anchor_id",
    "motif_idx",
]).any()

assert x.groupby([
    "method",
    "anchor_id",
]).size().eq(10).all()

assert (
    x.groupby("motif_idx")
    .motif.first()
    .sort_index()
    .tolist()
    == MOTIFS
)

assert not (
    x.hit & ~x.valid
).any()

print("Original generation archive: PASS")

# =====================================================================
# 9. RECONSTRUCT QUANTITATIVE PANELS
# =====================================================================

records = []

for method in M27_METHODS:

    group = x[
        x.method.eq(method)
    ]

    assert len(group) == 5000

    records.append({

        "method": method,

        "absent_hit_pct": (
            100
            * group.loc[
                group.source_absent,
                "hit",
            ].mean()
        ),

        "hit_pct": (
            100
            * group.hit.mean()
        ),

        "donor_novel_hit_pct": (
            100
            * (
                group.hit
                & group.donor_bank_novel
            ).mean()
        ),

    })

t = pd.DataFrame(records)

assert np.allclose(

    t.hit_pct,

    [
        18.50,
        31.92,
        100.00,
        90.30,
    ],

)

assert np.allclose(

    t.donor_novel_hit_pct,

    [
        15.26,
        21.54,
        0.00,
        4.40,
    ],

)

assert np.allclose(

    t.absent_hit_pct.iloc[:2],

    [
        1.522070,
        22.488584,
    ],

    atol=1e-6,

)

t.to_csv(

    OUT / "Figure5_quantitative_source.csv",

    index=False,

)

print("\nStructural control and novelty:")
print(t.to_string(index=False))

# =====================================================================
# 10. RECOVER THE EXACT ORIGINAL MOLECULAR EXAMPLE
# =====================================================================

hits = x[

    x.method.eq(M27_METHODS[-1])

    & x.hit

]

anchor_summary = hits.groupby(
    "anchor_id"
).agg(

    n=("motif_idx", "nunique"),

    distinct=("smiles", "nunique"),

    novel=("donor_bank_novel", "sum"),

)

assert anchor_summary.n.eq(10).sum() == 185

eligible = anchor_summary[

    anchor_summary.n.eq(10)

    & anchor_summary.distinct.eq(10)

].sort_values(

    ["novel", "anchor_id"],

    ascending=[False, True],

)

assert len(eligible) == 35

anchor = int(
    eligible.index[0]
)

assert anchor == 30082

selected = x[

    x.method.eq(M27_METHODS[-1])

    & x.anchor_id.eq(anchor)

].sort_values(
    "motif_idx"
).copy()

assert len(selected) == 10
assert selected.hit.all()
assert selected.valid.all()
assert selected.smiles.nunique() == 10
assert selected.source_smiles.nunique() == 1
assert selected.donor_bank_novel.sum() == 3
assert selected.selected_donor_match.sum() == 5

# ---------------------------------------------------------------------
# Verify that the molecules are identical to the previous Figure 5.
# ---------------------------------------------------------------------

previous = pd.read_csv(
    PATHS["old5"]
).sort_values(
    "motif_idx"
)

assert (
    previous.smiles.tolist()
    == selected.smiles.tolist()
)

assert (
    previous.source_smiles.tolist()
    == selected.source_smiles.tolist()
)

# ---------------------------------------------------------------------
# Independently verify Module 30 chemical characterization.
# ---------------------------------------------------------------------

audit = pd.read_csv(
    PATHS["chem5"]
)

joined = selected.merge(

    audit[[
        "motif",
        "archived_smiles",
        "secondary_chemistry_pass",
        "original_source_novel",
    ]],

    left_on=[
        "motif",
        "smiles",
    ],

    right_on=[
        "motif",
        "archived_smiles",
    ],

    validate="one_to_one",

)

assert len(joined) == 10

assert joined.original_source_novel.all()

assert joined.secondary_chemistry_pass.sum() == 7

selected.to_csv(

    OUT / "Figure5_selected_molecules.csv",

    index=False,

)

print("\nSelected common origin:", anchor)

print(
    "Source molecule:",
    selected.source_smiles.iloc[0],
)

print("\nTen exact archived molecular products:")

print(

    selected[[
        "motif",
        "smiles",
        "donor_bank_novel",
        "selected_donor_match",
    ]].to_string(index=False)

)

# =====================================================================
# 11. MODERN VECTOR MOLECULAR RENDERING ENGINE
#
# CoordGen-assisted coordinates.
# Custom bond width, atom typography and heteroatom palette.
# Exact molecular graph identities remain unchanged.
# =====================================================================

rdDepictor.SetPreferCoordGen(True)

SPECIAL_BRIDGED_SMILES = selected.loc[

    selected.motif.eq("n_rich_diazine"),

    "smiles",

].iloc[0]


def molecule_svg(smiles):

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None, (
        f"Invalid archived SMILES: {smiles}"
    )

    original_identity = Chem.MolToSmiles(

        mol,

        canonical=True,

        isomericSmiles=True,

    )

    # The native coordinate engine is retained for the
    # bridged N-rich diazine example for legibility.

    rdDepictor.Compute2DCoords(

        mol,

        forceRDKit=(
            smiles == SPECIAL_BRIDGED_SMILES
        ),

    )

    final_identity = Chem.MolToSmiles(

        mol,

        canonical=True,

        isomericSmiles=True,

    )

    assert (
        original_identity
        == final_identity
    )

    drawer = rdMolDraw2D.MolDraw2DSVG(

        360,

        225,

    )

    options = drawer.drawOptions()

    options.clearBackground = False

    options.padding = 0.075

    # Start with a restrained monochromatic skeleton.

    options.useBWAtomPalette()

    options.updateAtomPalette({

        # Carbon: charcoal

        6: (
            0.13,
            0.13,
            0.16,
        ),

        # Nitrogen: deep blue

        7: (
            0.12,
            0.28,
            0.57,
        ),

        # Oxygen: muted red

        8: (
            0.72,
            0.18,
            0.20,
        ),

        # Sulfur: muted gold

        16: (
            0.65,
            0.43,
            0.10,
        ),

    })

    options.bondLineWidth = 3.15

    options.scaleBondWidth = False

    options.fixedBondLength = 49

    options.fixedFontSize = 24

    options.multipleBondOffset = 0.16

    options.explicitMethyl = False

    drawer.DrawMolecule(mol)

    drawer.FinishDrawing()

    svg_node = ET.fromstring(

        drawer.GetDrawingText().encode()

    )

    return svg_node, original_identity


# =====================================================================
# 12. CONSTRUCT FIGURE 5 QUANTITATIVE PANELS
# =====================================================================

W = 7.15
H = 7.55

fig5 = plt.figure(

    figsize=(W, H),

    facecolor="white",

)

a5 = fig5.add_axes([

    0.105,

    0.728,

    0.350,

    0.205,

])

b5 = fig5.add_axes([

    0.595,

    0.728,

    0.365,

    0.205,

])

# ---------------------------------------------------------------------
# PANEL a — INTRODUCTION OF PREVIOUSLY ABSENT MOTIFS
# ---------------------------------------------------------------------

style_axis(

    a5,

    "a",

    "Introduction of absent motifs",

    "Absent-motif success (%)",

)

a5.bar(

    [0, 1],

    t.absent_hit_pct.iloc[:2],

    width=0.52,

    color=[
        GRAY,
        MAUVE,
    ],

    edgecolor="none",

    zorder=3,

)

a5.set_xticks(

    [0, 1],

    [
        "Frozen\nCVAE",

        "Residual\n+ FiLM",
    ],

)

a5.set_ylim(0, 28)

# ---------------------------------------------------------------------
# PANEL b — STRUCTURAL ACCESS AND DONOR NOVELTY
# ---------------------------------------------------------------------

style_axis(

    b5,

    "b",

    "Structural access and novelty",

    "Successful attempts (%)",

)

indices = np.arange(4)

# Donor-novel successful products.

b5.bar(

    indices,

    t.donor_novel_hit_pct,

    width=0.58,

    color=PLUM,

    edgecolor="none",

    zorder=3,

)

# Donor-matching successful products.

b5.bar(

    indices,

    t.hit_pct - t.donor_novel_hit_pct,

    bottom=t.donor_novel_hit_pct,

    width=0.58,

    color=LAV,

    edgecolor="none",

    zorder=3,

)

b5.set_xticks(

    indices,

    [

        "Frozen\nCVAE",

        "Residual\n+ FiLM",

        "Prototype\nretrieval",

        "Prototype\n+ FiLM",

    ],

)

b5.set_ylim(0, 105)

# =====================================================================
# 13. PANEL c — PUBLICATION-QUALITY MOLECULAR GALLERY
#
# 3 rows × 4 columns:
#   1 original molecule
#   10 actual generated molecular products
#   1 compact legend
# =====================================================================

fig5.text(

    0.105,

    0.653,

    "c",

    fontsize=10,

    weight="bold",

)

fig5.text(

    0.132,

    0.653,

    "Molecular structures from one common origin",

    fontsize=9,

)

fig5.text(

    0.105,

    0.625,

    "Selected origin 30082  ·  "
    "Ten distinct motif-matched outputs",

    fontsize=7.4,

    color="#625E68",

)

LEFT = 0.07

CELL_WIDTH = 0.225

TOP = 0.595

ROW_HEIGHT = 0.188

entries = [

    (

        "Source molecule",

        selected.source_smiles.iloc[0],

        "source",

    )

]

for i, row in enumerate(
    selected.itertuples()
):

    entries.append((

        MOTIF_LABELS[i],

        row.smiles,

        (
            "novel"
            if row.donor_bank_novel
            else "match"
        ),

    ))

slots = []

# ---------------------------------------------------------------------
# Molecular gallery geometry
# ---------------------------------------------------------------------

for i, (label, smiles, status) in enumerate(entries):

    row_index, col_index = divmod(i, 4)

    x0 = LEFT + col_index * CELL_WIDTH

    ytop = TOP - row_index * ROW_HEIGHT

    y0 = ytop - ROW_HEIGHT

    fig5.text(

        x0 + CELL_WIDTH / 2,

        ytop - 0.014,

        label,

        ha="center",

        va="top",

        fontsize=8.0,

        weight="medium",

    )

    if status == "source":

        # Subtle framing for the common origin.

        fig5.add_artist(

            FancyBboxPatch(

                (

                    x0 + 0.007,

                    y0 + 0.022,

                ),

                CELL_WIDTH - 0.014,

                ROW_HEIGHT - 0.060,

                boxstyle=(

                    "round,pad=0.002,"
                    "rounding_size=0.008"

                ),

                transform=fig5.transFigure,

                facecolor="#F7F5F8",

                edgecolor="#AAA0B0",

                linewidth=0.65,

                zorder=-1,

            )

        )

    else:

        # Compact novelty indicator beneath each molecule.

        strip_color = (

            PLUM

            if status == "novel"

            else LAV

        )

        fig5.add_artist(

            FancyBboxPatch(

                (

                    x0 + 0.065,

                    y0 + 0.018,

                ),

                CELL_WIDTH - 0.130,

                0.007,

                boxstyle=(

                    "round,pad=0,"
                    "rounding_size=0.003"

                ),

                transform=fig5.transFigure,

                facecolor=strip_color,

                edgecolor="none",

            )

        )

    slots.append((

        x0 + 0.012,

        y0 + 0.034,

        CELL_WIDTH - 0.024,

        ROW_HEIGHT - 0.072,

        smiles,

        i,

    ))

# ---------------------------------------------------------------------
# Compact legend in the final gallery cell.
# ---------------------------------------------------------------------

legend_x = LEFT + 3 * CELL_WIDTH

legend_y = TOP - 3 * ROW_HEIGHT

for i, (label, color) in enumerate([

    ("Donor-novel", PLUM),

    ("Donor-bank match", LAV),

]):

    yy = legend_y + 0.110 - i * 0.043

    fig5.add_artist(

        FancyBboxPatch(

            (

                legend_x + 0.014,

                yy - 0.006,

            ),

            0.033,

            0.013,

            boxstyle=(

                "round,pad=0,"
                "rounding_size=0.002"

            ),

            transform=fig5.transFigure,

            facecolor=color,

            edgecolor="none",

        )

    )

    fig5.text(

        legend_x + 0.056,

        yy,

        label,

        ha="left",

        va="center",

        fontsize=7.4,

    )

# =====================================================================
# 14. INSERT TRUE VECTOR MOLECULAR DRAWINGS
#
# The molecules remain SVG paths.
# They are not raster screenshots pasted onto a plot.
# =====================================================================

buffer = io.BytesIO()

# Convert figure typography to vector paths for
# portable SVG-to-PDF rendering.

with mpl.rc_context({

    "svg.fonttype": "path",

}):

    fig5.savefig(

        buffer,

        format="svg",

        facecolor="white",

    )

plt.close(fig5)

svg_root = ET.fromstring(

    buffer.getvalue()

)

molecular_identities = []

for xx, yy, ww, hh, smiles, i in slots:

    node, identity = molecule_svg(smiles)

    molecular_identities.append({

        "slot": i,

        "smiles": smiles,

        "canonical_identity": identity,

    })

    # Convert matplotlib fractional figure coordinates
    # to SVG page coordinates in points.

    node.set(

        "x",

        str(xx * W * 72),

    )

    node.set(

        "y",

        str(
            (1 - yy - hh)
            * H
            * 72
        ),

    )

    node.set(

        "width",

        str(ww * W * 72),

    )

    node.set(

        "height",

        str(hh * H * 72),

    )

    node.set(

        "viewBox",

        "0 0 360 225",

    )

    node.set(

        "preserveAspectRatio",

        "xMidYMid meet",

    )

    svg_root.append(node)

final_svg = ET.tostring(

    svg_root,

    encoding="utf-8",

    xml_declaration=True,

)

# =====================================================================
# 15. EXPORT FIGURE 5 AS SVG, VECTOR PDF AND 600-DPI PNG
# =====================================================================

svg_path = OUT / "Figure5_Final.svg"

svg_path.write_bytes(final_svg)

cairosvg.svg2pdf(

    bytestring=final_svg,

    write_to=str(
        OUT / "Figure5_Final.pdf"
    ),

)

cairosvg.svg2png(

    bytestring=final_svg,

    write_to=str(
        OUT / "Figure5_Final.png"
    ),

    output_width=round(W * 600),

    output_height=round(H * 600),

)

assert len(set(

    item["canonical_identity"]

    for item in molecular_identities[1:]

)) == 10

(

    OUT / "Figure5_molecular_identities.json"

).write_text(

    json.dumps(

        molecular_identities,

        indent=2,

    )

)

print("\nFIGURE 5: COMPLETE")

print("Original molecular identities preserved: PASS")

print("Ten distinct molecular products: PASS")

print("Donor-novel products: 3")

print("Secondary-qualified products: 7")

# =====================================================================
# 16. OPTIONAL HIGH-RESOLUTION TIFF EXPORTS
# =====================================================================

from PIL import Image as PILImage

for figure_name in [

    "Figure4_Final",

    "Figure5_Final",

]:

    image = PILImage.open(

        OUT / f"{figure_name}.png"

    ).convert("RGB")

    image.save(

        OUT / f"{figure_name}.tiff",

        dpi=(600, 600),

        compression="tiff_lzw",

    )

    print(

        "Saved:",

        OUT / f"{figure_name}.tiff",

    )

# =====================================================================
# 17. FINAL MANUSCRIPT CAPTIONS
# =====================================================================

caption4 = (

    "Fig. 4 | Benchmarking, scalability and chemical "
    "characteristics of drug-like molecular generation. "
    "a,b, Distinct qualified yield and qualified output "
    "per measured generation/readout minute at 2,500 "
    "attempts or calls per request. The two paired "
    "protocols are separate; offline training and "
    "separate final screening are excluded, and "
    "REINVENT4 adaptation and oracle calls are included. "
    "c,d, Mean runtime and mean request-wise distinct "
    "qualified output at measured generation budgets. "
    "Solid lines and circles identify the REINVENT4 "
    "protocol; dashed lines and squares identify the "
    "independently matched A100 Graph DiT protocol. "
    "The two CVAE–MLP runs are not pooled. "
    "e,f, Empirical cumulative distributions of "
    "exhaustive maximum source-set Morgan-fingerprint "
    "Tanimoto similarity and estimated synthetic "
    "accessibility for 6,737 CVAE–MLP and 6,744 "
    "Graph DiT request-wise qualified identities. "
    "No unmeasured budget points are inferred."

)

caption5 = (

    "Fig. 5 | Structural control and novelty from "
    "common latent origins. "
    "a, Previously absent motif success among "
    "source-negative requests. "
    "b, Motif compliance partitioned by exact "
    "donor-relative novelty, expressed as fractions "
    "of all attempts. "
    "c, Archived source molecule and ten distinct "
    "motif-matched outputs from selected prototype-"
    "assisted origin 30082. Dark and light purple "
    "strips denote donor-novel and donor-matching "
    "identities, respectively. Selection maximizes "
    "donor-novel hits among 35 ten-distinct-hit origins, "
    "with ties resolved by anchor ID. Each method uses "
    "500 anchors and 5,000 attempts. Structures are "
    "vector depictions of exact archived SMILES. "
    "All ten products pass original source-novelty "
    "and drug-likeness gates; seven pass secondary "
    "SA and structural-alert screening "
    "(Supplementary Table S34)."

)

(

    OUT / "Figure_captions.txt"

).write_text(

    caption4

    + "\n\n"

    + caption5

    + "\n",

    encoding="utf-8",

)

# =====================================================================
# 18. PROVENANCE AND FILE INTEGRITY
# =====================================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as handle:

        for block in iter(

            lambda: handle.read(
                1024 * 1024
            ),

            b"",

        ):

            h.update(block)

    return h.hexdigest()


provenance = {

    "inputs": {

        key: {

            "path": str(path),

            "sha256": sha256_file(path),

        }

        for key, path in PATHS.items()

    },

    "outputs": {

        path.name: sha256_file(path)

        for path in sorted(OUT.glob("Figure*"))

        if path.is_file()

        and path.name != "Figure_provenance.json"

    },

    "figure4": {

        "number_of_panels": 6,

        "common_budget": 2500,

        "benchmark_protocols_pooled": False,

        "unmeasured_budgets_extrapolated": False,

        "productivity_timing": (

            "Generation/readout only; "
            "separate final screening excluded."

        ),

        "CVAE_MLP_qualified": 6737,

        "Graph_DiT_qualified": 6744,

        "globally_distinct_qualified_identities": 12352,

        "source_reference_size": 93814,

        "fingerprint_radius": 2,

        "fingerprint_bits": 2048,

        "fingerprint_chirality": False,

    },

    "figure5": {

        "module27_anchor": anchor,

        "eligible_origins": 35,

        "distinct_molecular_products": 10,

        "donor_novel": 3,

        "selected_donor_matches": 5,

        "secondary_qualified": 7,

        "RDKit": rdBase.rdkitVersion,

        "coordinate_engine": (

            "CoordGen preferred; native RDKit "
            "for bridged N-rich diazine."

        ),

        "molecular_graphs_modified": False,

        "vector_molecular_rendering": True,

    },

    "new_molecular_generation": False,

    "model_retraining": False,

    "simulated_data": False,

}

(

    OUT / "Figure_provenance.json"

).write_text(

    json.dumps(

        provenance,

        indent=2,

    )

)

# =====================================================================
# 19. SAVE FINAL CHEMICAL STATISTICS
# =====================================================================

statistics = []

for method in [

    "CVAE_MLP",

    "Graph_DiT",

]:

    group = q[
        q.method.eq(method)
    ]

    statistics.append({

        "method": method,

        "qualified_molecules": len(group),

        "median_max_source_tanimoto": (
            group.max_source_tanimoto.median()
        ),

        "mean_max_source_tanimoto": (
            group.max_source_tanimoto.mean()
        ),

        "median_SA": (
            group.SA_score.median()
        ),

        "mean_SA": (
            group.SA_score.mean()
        ),

    })

statistics = pd.DataFrame(statistics)

statistics.to_csv(

    OUT / "Figure4_Verified_Statistics.csv",

    index=False,

)

# =====================================================================
# 20. DISPLAY BOTH FINAL FIGURES
# =====================================================================

print("\n" + "=" * 75)

print("FIGURE 4 — BENCHMARKING AND SCALABILITY")

print("=" * 75)

display(

    Image(

        filename=str(

            OUT / "Figure4_Final.png"

        ),

        width=900,

    )

)

print("\n" + "=" * 75)

print("FIGURE 5 — STRUCTURAL CONTROL AND MOLECULAR NOVELTY")

print("=" * 75)

display(

    Image(

        filename=str(

            OUT / "Figure5_Final.png"

        ),

        width=900,

    )

)

# =====================================================================
# 21. FINAL VERIFICATION SUMMARY
# =====================================================================

print("\n" + "=" * 75)

print("ALL FIGURES COMPLETED SUCCESSFULLY")

print("=" * 75)

print("\nFigure 4 — matched-budget performance:\n")

print(

    common[[

        "protocol",

        "method",

        "budget",

        "yield_pct",

        "qualified_per_min",

    ]].to_string(index=False)

)

print("\nFigure 4 — chemical statistics:\n")

print(

    statistics.to_string(index=False)

)

print("\nFigure 5 — quantitative results:\n")

print(

    t.to_string(index=False)

)

print("\nScientific verification:")

print("[PASS] Original benchmark records")

print("[PASS] Separate matched protocols")

print("[PASS] All measured scalability budgets")

print("[PASS] Exhaustive chemical similarity distributions")

print("[PASS] Exact archived molecular structures")

print("[PASS] Molecular graph identities preserved")

print("[PASS] Vector molecular rendering")

print("[PASS] Source data and SHA-256 provenance")

print("\nOutput directory:")

print(OUT)

print("\nGenerated files:")

for path in sorted(OUT.iterdir()):

    if path.is_file():

        print(

            f"  {path.name:<48}"

            f"{path.stat().st_size / 1024:>12.1f} KB"

        )

print("\nNo new molecules generated.")

print("No model retraining performed.")

print("No original experimental archives modified.")

print("=" * 75)
