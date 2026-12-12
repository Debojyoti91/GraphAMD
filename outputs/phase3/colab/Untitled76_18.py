
# ================================================================
# FINAL MANUSCRIPT FIGURES 4 AND 5
#
# Main Figure 4:
#   REINVENT4 and Graph DiT computational comparisons
#
# Main Figure 5:
#   Structural controllability, donor novelty,
#   common-origin coverage and actual molecular structures
#
# Supplementary figures:
#   Graph DiT chemical performance and timing
#   Common-origin quantitative controls
#
# Outputs:
#   PNG (600 dpi), vector PDF, editable SVG
#   Source CSV files and molecular selection audit
#
# No retraining or molecular generation.
# ================================================================

import sys
import json
import hashlib
import warnings
import subprocess
import importlib.util

from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from google.colab import drive
from IPython.display import display, Image

drive.mount("/content/drive")

if importlib.util.find_spec("rdkit") is None:

    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "rdkit",
    ])

from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)

# ================================================================
# 1. PATHS AND CONFIGURATION
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

assert ROOT.is_dir(), f"Project not found: {ROOT}"

OUT = (
    ROOT
    / "MANUSCRIPT_FIGURES_FINAL_29G_27"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

GRAPHDIT_REPORT = (
    ROOT
    / "MULTIMOTIF_MODULE29G_A100_SCALING_V1"
    / "seed_20261215"
    / "MODULE29G_SCALING_REPORT.json"
)

MODULE27_ROOT = (
    ROOT
    / "MULTIMOTIF_MODULE27_DECODER_AWARE_TRANSPORT_V1"
)

# Normally leave this as None.
# Set an exact path only if multiple verified archives exist.

MODULE27_OVERRIDE = None

DISPLAY_FIGURES = True

PNG_DPI = 600

print("=" * 80)
print("FINAL MANUSCRIPT FIGURE GENERATION")
print("=" * 80)

print("Project:", ROOT)
print("Output:", OUT)

# ================================================================
# 2. ORIGINAL MANUSCRIPT COLOR THEME
# ================================================================

PLUM = "#55475F"
GRAY = "#A7A4AD"
LAV = "#C1B6CB"
MAUVE = "#9F8296"
CHAR = "#4D4B54"
RGRAY = "#B3B1B8"
RPURPLE = "#6D6176"

INK = "#303039"
GRID = "#E9E7EB"

WHITE = "#FFFFFF"

plt.rcParams.update({

    "font.family": "DejaVu Sans",
    "font.size": 7.5,

    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "axes.linewidth": 0.65,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.edgecolor": "#77737D",
    "axes.labelcolor": INK,

    "xtick.color": INK,
    "ytick.color": INK,

    "xtick.labelsize": 7,
    "ytick.labelsize": 7,

    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,

    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,

    "legend.fontsize": 7,
    "legend.frameon": False,

    "text.color": INK,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "savefig.facecolor": WHITE,

})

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

LABELS = [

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

SHORT = [

    "Arom. N",
    "Pyridine",
    "Pyrimidine",
    "Diazine",
    "Triazine",
    "Azole",
    "N-rich",
    "Strict N-rich",
    "N-rich diaz.",
    "Fused aza",

]

METHODS = [

    "A_frozen_CVAE",
    "B_residual_FiLM",
    "C_nearest_prototype",
    "D_prototype_residual_FiLM",

]

MLABEL = [

    "Frozen\nCVAE",
    "Residual\n+ FiLM",
    "Prototype\nretrieval",
    "Prototype\n+ FiLM",

]

COLORS = [

    GRAY,
    MAUVE,
    LAV,
    PLUM,

]

# ================================================================
# 3. COMMON PLOTTING FUNCTIONS
# ================================================================

def setup(
    ax,
    letter,
    title,
    ylabel=None,
):

    ax.set_title(
        f"{letter}   {title}",
        loc="left",
        pad=7,
        fontweight="normal",
    )

    if ylabel:

        ax.set_ylabel(ylabel)

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        color=GRID,
        linewidth=0.55,
    )


def save(fig, name):

    for ext in ["png", "pdf", "svg"]:

        path = OUT / f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=PNG_DPI if ext == "png" else 300,
            facecolor=WHITE,
        )

    plt.close(fig)

    print(
        "Saved:",
        name,
        flush=True,
    )


def tick_budget(
    ax,
    budgets,
    label="Attempts per request (×1,000)",
):

    ax.set_xticks(
        budgets,
        [f"{b / 1000:g}" for b in budgets],
    )

    ax.set_xlabel(label)


def bars(
    ax,
    x,
    values,
    color,
    width=0.34,
    offset=0,
    fmt=None,
):

    rectangles = ax.bar(
        np.asarray(x) + offset,
        values,
        width,
        color=color,
        edgecolor="none",
        zorder=3,
    )

    if fmt:

        ax.bar_label(
            rectangles,
            labels=[
                format(v, fmt)
                for v in values
            ],
            padding=2,
            fontsize=6.4,
        )

    return rectangles


def methods_legend(
    ax,
    labels,
    colors,
    loc="upper left",
    ncol=2,
):

    ax.legend(
        handles=[
            Patch(
                facecolor=color,
                label=label,
            )
            for label, color in zip(
                labels,
                colors,
            )
        ],
        loc=loc,
        ncol=ncol,
        handlelength=1.3,
        columnspacing=0.9,
        borderaxespad=0.2,
    )


def show_saved(name):

    path = OUT / f"{name}.png"

    if DISPLAY_FIGURES and path.is_file():

        display(
            Image(
                filename=str(path),
                width=1000,
            )
        )


# ================================================================
# 4. HISTORICAL REINVENT4 BENCHMARK
#
# Original manuscript and SI numerical values.
# This benchmark is kept separate from the new A100
# experiment because the timing boundaries differ.
# ================================================================

historical = pd.DataFrame({

    "budget": [
        1000,
        2500,
        5000,
        10000,
    ],

    "CVAE_MLP": [
        7.483,
        16.014,
        30.031,
        56.169,
    ],

    "REINVENT4": [
        43.724,
        86.628,
        158.986,
        304.191,
    ],

})

historical.to_csv(
    OUT / "SOURCE_REINVENT4_scaling.csv",
    index=False,
)

seed = pd.DataFrame({

    "seed": [
        42,
        43,
        44,
        42,
        43,
        44,
    ],

    "method": (
        ["CVAE_MLP"] * 3
        + ["REINVENT4"] * 3
    ),

    "attempts": [50000] * 6,

    "qualified": [
        13053,
        13085,
        13169,
        25854,
        25143,
        24946,
    ],

    "online_seconds": [
        314.71,
        318.27,
        318.47,
        1550.28,
        1556.75,
        1560.27,
    ],

})

seed["qualified_per_1000"] = (
    1000
    * seed.qualified
    / seed.attempts
)

seed["qualified_per_min"] = (
    60
    * seed.qualified
    / seed.online_seconds
)

seed.to_csv(
    OUT / "SOURCE_REINVENT4_seeds.csv",
    index=False,
)

# Use aggregate times and counts from the original
# manuscript rather than summing rounded values.

old_yield = [

    1000 * 39307 / 150000,

    1000 * 75943 / 150000,

]

old_productivity = [

    60 * 39307 / 951.45,

    60 * 75943 / 4667.29,

]

print("\nHistorical REINVENT4 inputs:")
print(historical.to_string(index=False))

# ================================================================
# 5. MATCHED A100 GRAPH DiT BENCHMARK
#
# Known completed budget points: 1000 and 2500.
#
# If the latest Drive report contains additional
# completed points, use those as well.
#
# Do not extrapolate or fabricate measurements.
# ================================================================

cols = [

    "method",
    "attempts_per_motif",
    "total_attempts",

    "mean_generation_seconds_per_motif",
    "mean_screening_seconds_per_motif",
    "mean_online_seconds_per_motif",

    "validity_pct",
    "motif_compliance_pct",

    "distinct_qualified",
    "distinct_qualified_yield_pct",

    "attempts_per_second",

    "qualified_per_minute_generation",
    "qualified_per_minute_end_to_end",

]

logrows = [

    [
        "CVAE_MLP",
        1000,
        10000,
        5.781801,
        3.274952,
        9.056753,
        98.870,
        34.390,
        2928,
        29.280,
        172.956499,
        3038.499768,
        1939.768065,
    ],

    [
        "Graph_DiT",
        1000,
        10000,
        170.209586,
        1.728560,
        171.938146,
        45.260,
        31.560,
        2761,
        27.610,
        5.875110,
        97.327068,
        96.348602,
    ],

    [
        "CVAE_MLP",
        2500,
        25000,
        14.567275,
        8.243347,
        22.810622,
        98.872,
        33.948,
        6737,
        26.948,
        171.617549,
        2774.849821,
        1772.069189,
    ],

    [
        "Graph_DiT",
        2500,
        25000,
        426.139304,
        4.313118,
        430.452422,
        44.872,
        31.236,
        6744,
        26.976,
        5.866626,
        94.954865,
        94.003421,
    ],

]

reference = pd.DataFrame(
    logrows,
    columns=cols,
)

report = None

if GRAPHDIT_REPORT.is_file():

    report = json.loads(
        GRAPHDIT_REPORT.read_text()
    )

    design = report["design"]

    assert "A100" in design["gpu"]

    assert design["batch_size"] == 100

    assert design["graphdit_epoch"] == 60

    assert (
        design["graphdit_diffusion_steps"]
        == 500
    )

    assert (
        design["cvae_anchor_source"]
        == "training_latent_bank"
    )

    a100 = pd.DataFrame(
        report["summary"]
    )[cols]

    key = [
        "method",
        "attempts_per_motif",
    ]

    check = reference.merge(
        a100,
        on=key,
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )

    assert len(check) == 4, (
        "Report is missing an already "
        "verified budget point."
    )

    for column in cols[2:]:

        assert np.allclose(

            check[column + "_old"],
            check[column + "_new"],

            rtol=0,
            atol=1e-5,

        ), (
            f"Previously reported values "
            f"changed: {column}"
        )

    assert set(
        a100.attempts_per_motif
    ) == set(
        report["completed_budgets"]
    )

    print(
        "\nUsing validated Drive report:",
        GRAPHDIT_REPORT,
    )

else:

    a100 = reference.copy()

    print(
        "\nUsing supplied completed "
        "1000/2500-attempt benchmark."
    )

    print(
        "No additional budget points assumed."
    )

assert not a100.duplicated([
    "method",
    "attempts_per_motif",
]).any()

assert set(a100.method) == {
    "CVAE_MLP",
    "Graph_DiT",
}

for budget, group in a100.groupby(
    "attempts_per_motif"
):

    assert len(group) == 2

    assert (
        group.total_attempts == budget * 10
    ).all()

assert np.allclose(

    a100.distinct_qualified_yield_pct,

    100
    * a100.distinct_qualified
    / a100.total_attempts,

    atol=1e-6,

)

assert np.allclose(

    a100.mean_online_seconds_per_motif,

    a100.mean_generation_seconds_per_motif
    + a100.mean_screening_seconds_per_motif,

    atol=2e-6,

)

a100 = a100.sort_values([
    "attempts_per_motif",
    "method",
])

a100.to_csv(
    OUT / "SOURCE_A100_scaling.csv",
    index=False,
)

bs = sorted(
    a100.attempts_per_motif.unique()
)

latest = max(bs)

def vals(method, column):

    return (
        a100[a100.method == method]
        .set_index("attempts_per_motif")
        .loc[bs, column]
        .to_numpy()
    )


a_methods = [

    "CVAE_MLP",
    "Graph_DiT",

]

a_labels = [

    "CVAE–MLP",
    "Graph DiT",

]

a_colors = [

    PLUM,
    LAV,

]

ratios = pd.DataFrame({

    "budget": bs,

    "generation_speedup": (

        vals(
            "Graph_DiT",
            "mean_generation_seconds_per_motif",
        )

        / vals(
            "CVAE_MLP",
            "mean_generation_seconds_per_motif",
        )

    ),

    "online_speedup": (

        vals(
            "Graph_DiT",
            "mean_online_seconds_per_motif",
        )

        / vals(
            "CVAE_MLP",
            "mean_online_seconds_per_motif",
        )

    ),

    "generation_productivity_ratio": (

        vals(
            "CVAE_MLP",
            "qualified_per_minute_generation",
        )

        / vals(
            "Graph_DiT",
            "qualified_per_minute_generation",
        )

    ),

    "online_productivity_ratio": (

        vals(
            "CVAE_MLP",
            "qualified_per_minute_end_to_end",
        )

        / vals(
            "Graph_DiT",
            "qualified_per_minute_end_to_end",
        )

    ),

})

ratios.to_csv(
    OUT / "SOURCE_A100_ratios.csv",
    index=False,
)

print("\nVerified A100 benchmark:")

print(
    a100.to_string(index=False)
)

print("\nComputed performance ratios:")

print(
    ratios.to_string(index=False)
)

print(
    "\nCompleted budget points:",
    bs,
)

# ================================================================
# 6. MAIN FIGURE 4
#
# Six panels:
#
# a. REINVENT4 generation/readout scaling
# b. Graph DiT matched A100 scaling
# c. REINVENT4 chemical yield
# d. Graph DiT chemical yield
# e. REINVENT4 time-normalized productivity
# f. Graph DiT end-to-end productivity
# ================================================================

fig, axs = plt.subplots(

    3,
    2,

    figsize=(7.35, 7.9),

    layout="constrained",

)

a, b, c, d, e, f = axs.ravel()

# ------------------------------------------------
# Figure 4a
# ------------------------------------------------

setup(

    a,
    "a",

    "REINVENT4: generation/readout",

    "Mean time per request (s)",

)

for method, label, color, marker in [

    (
        "CVAE_MLP",
        "CVAE–MLP",
        PLUM,
        "o",
    ),

    (
        "REINVENT4",
        "REINVENT4",
        RGRAY,
        "s",
    ),

]:

    a.plot(

        historical.budget,
        historical[method],

        marker=marker,
        markersize=4,

        linewidth=1.25,

        color=color,

        label=label,

    )

tick_budget(

    a,

    historical.budget,

    "Calls per request (×1,000)",

)

a.set_ylim(
    0,
    345,
)

a.legend(
    loc="upper left",
)

# ------------------------------------------------
# Figure 4b
# ------------------------------------------------

setup(

    b,
    "b",

    "Graph DiT: matched A100",

    "Mean time per request (s)",

)

for method, label, color, marker in zip(

    a_methods,
    a_labels,
    a_colors,

    ["o", "s"],

):

    # Solid: generation plus screening

    b.plot(

        bs,

        vals(
            method,
            "mean_online_seconds_per_motif",
        ),

        marker=marker,
        markersize=4,

        linewidth=1.3,

        color=color,

        label=label,

    )

    # Dashed: generation/readout only

    b.plot(

        bs,

        vals(
            method,
            "mean_generation_seconds_per_motif",
        ),

        marker=marker,
        markersize=3.3,

        markerfacecolor=WHITE,

        linestyle="--",
        linewidth=1,

        color=color,

    )

b.set_yscale("log")

tick_budget(
    b,
    bs,
)

b.set_ylim(

    3,

    max(

        900,

        vals(
            "Graph_DiT",
            "mean_online_seconds_per_motif",
        ).max() * 1.7,

    ),

)

b.legend(

    handles=[

        Line2D(

            [0],
            [0],

            color=PLUM,
            marker="o",

            label="CVAE–MLP",

        ),

        Line2D(

            [0],
            [0],

            color=LAV,
            marker="s",

            label="Graph DiT",

        ),

        Line2D(

            [0],
            [0],

            color=CHAR,
            linestyle="-",

            label="With screening",

        ),

        Line2D(

            [0],
            [0],

            color=CHAR,
            linestyle="--",

            label="Generation only",

        ),

    ],

    loc="upper left",
    ncol=2,
    fontsize=6.5,

)

# ------------------------------------------------
# Figure 4c
# ------------------------------------------------

setup(

    c,
    "c",

    "REINVENT4: qualified yield",

    "Distinct qualified per 1,000 calls",

)

bars(

    c,

    [0, 1],

    old_yield,

    PLUM,

    width=0.57,

    fmt=".0f",

)

c.patches[1].set_facecolor(RGRAY)

for i, method in enumerate([

    "CVAE_MLP",
    "REINVENT4",

]):

    y = (

        seed[seed.method == method]
        .qualified_per_1000
        .to_numpy()

    )

    c.scatter(

        i + np.array([
            -0.09,
            0,
            0.09,
        ]),

        y,

        s=10,

        c=CHAR,

        edgecolors=WHITE,

        linewidth=0.35,

        zorder=4,

    )

c.set_xticks(

    [0, 1],

    [
        "CVAE–MLP",
        "REINVENT4",
    ],

)

c.set_ylim(
    0,
    620,
)

c.text(

    0.03,
    0.94,

    "5,000 calls/request; 3 seeds",

    transform=c.transAxes,

    va="top",

    fontsize=6.4,

)

# ------------------------------------------------
# Figure 4d
# ------------------------------------------------

setup(

    d,
    "d",

    "Graph DiT: qualified yield",

    "Distinct qualified per 1,000 attempts",

)

x = np.arange(len(bs))

for method, color, offset in zip(

    a_methods,
    a_colors,

    [-0.18, 0.18],

):

    bars(

        d,

        x,

        10 * vals(
            method,
            "distinct_qualified_yield_pct",
        ),

        color,

        offset=offset,

        fmt=".1f",

    )

d.set_xticks(

    x,

    [f"{n:,}" for n in bs],

)

d.set_xlabel(
    "Attempts per request",
)

d.set_ylim(

    0,

    max(

        360,

        10
        * a100.distinct_qualified_yield_pct.max()
        * 1.22,

    ),

)

methods_legend(

    d,

    a_labels,
    a_colors,

)

# ------------------------------------------------
# Figure 4e
# ------------------------------------------------

setup(

    e,
    "e",

    "REINVENT4: time-normalized yield",

    "Distinct qualified / online min",

)

bars(

    e,

    [0, 1],

    old_productivity,

    PLUM,

    width=0.57,

    fmt=",.0f",

)

e.patches[1].set_facecolor(RGRAY)

for i, method in enumerate([

    "CVAE_MLP",
    "REINVENT4",

]):

    y = (

        seed[seed.method == method]
        .qualified_per_min
        .to_numpy()

    )

    e.scatter(

        i + np.array([
            -0.09,
            0,
            0.09,
        ]),

        y,

        s=10,

        c=CHAR,

        edgecolors=WHITE,

        linewidth=0.35,

        zorder=4,

    )

e.set_xticks(

    [0, 1],

    [
        "CVAE–MLP",
        "REINVENT4",
    ],

)

e.set_ylim(
    0,
    3100,
)

e.text(

    0.04,
    0.94,

    "Readout only; 2.54×",

    transform=e.transAxes,

    va="top",

    fontsize=7,

)

# ------------------------------------------------
# Figure 4f
# ------------------------------------------------

setup(

    f,
    "f",

    "Graph DiT: end-to-end productivity",

    "Distinct qualified / online min",

)

for method, color, offset in zip(

    a_methods,
    a_colors,

    [-0.18, 0.18],

):

    bars(

        f,

        x,

        vals(
            method,
            "qualified_per_minute_end_to_end",
        ),

        color,

        offset=offset,

        fmt=",.0f",

    )

f.set_xticks(

    x,

    [f"{n:,}" for n in bs],

)

f.set_xlabel(
    "Attempts per request",
)

f.set_ylim(

    0,

    max(

        2450,

        a100
        .qualified_per_minute_end_to_end
        .max() * 1.28,

    ),

)

methods_legend(

    f,

    a_labels,
    a_colors,

)

f.text(

    0.97,
    0.83,

    (
        f"{ratios.online_productivity_ratio.iloc[-1]:.2f}"
        f"× at {latest:,}"
    ),

    transform=f.transAxes,

    ha="right",

    fontsize=7,

)

save(
    fig,
    "Figure_4_Revised",
)

show_saved(
    "Figure_4_Revised",
)

# ================================================================
# 7. SUPPLEMENTARY GRAPH DiT FIGURE
#
# a. Screened validity
# b. Requested-motif compliance
# c. Generation and end-to-end runtime ratios
# d. Qualified-product productivity ratios
# ================================================================

fig, axs = plt.subplots(

    2,
    2,

    figsize=(7.35, 5.15),

    layout="constrained",

)

a, b, c, d = axs.ravel()

for ax, letter, title, column in [

    (

        a,

        "a",

        "Screened molecular validity",

        "validity_pct",

    ),

    (

        b,

        "b",

        "Requested-motif compliance",

        "motif_compliance_pct",

    ),

]:

    setup(

        ax,

        letter,

        title,

        "Percentage of attempts (%)",

    )

    for method, color, offset in zip(

        a_methods,
        a_colors,

        [-0.18, 0.18],

    ):

        bars(

            ax,

            x,

            vals(
                method,
                column,
            ),

            color,

            offset=offset,

            fmt=".1f",

        )

    ax.set_xticks(

        x,

        [f"{n:,}" for n in bs],

    )

    ax.set_xlabel(
        "Attempts per request",
    )

    ax.set_ylim(

        0,

        125
        if column == "validity_pct"
        else max(
            45,
            a100[column].max() * 1.3,
        ),

    )

    methods_legend(

        ax,

        a_labels,
        a_colors,

    )

# ------------------------------------------------
# Supplementary panel c
# ------------------------------------------------

setup(

    c,
    "c",

    "Runtime ratios",

    "Graph DiT / CVAE–MLP time",

)

for column, label, color, marker in [

    (

        "generation_speedup",

        "Generation",

        PLUM,

        "o",

    ),

    (

        "online_speedup",

        "With screening",

        MAUVE,

        "s",

    ),

]:

    c.plot(

        bs,

        ratios[column],

        color=color,

        marker=marker,

        markersize=4,

        linewidth=1.2,

        label=label,

    )

tick_budget(
    c,
    bs,
)

c.set_ylim(

    0,

    max(

        36,

        ratios.generation_speedup.max()
        * 1.22,

    ),

)

c.legend()

# ------------------------------------------------
# Supplementary panel d
# ------------------------------------------------

setup(

    d,
    "d",

    "Time-normalized qualified output",

    "CVAE–MLP / Graph DiT rate",

)

for column, label, color, marker in [

    (

        "generation_productivity_ratio",

        "Generation",

        PLUM,

        "o",

    ),

    (

        "online_productivity_ratio",

        "With screening",

        MAUVE,

        "s",

    ),

]:

    d.plot(

        bs,

        ratios[column],

        color=color,

        marker=marker,

        markersize=4,

        linewidth=1.2,

        label=label,

    )

tick_budget(
    d,
    bs,
)

d.set_ylim(

    0,

    max(

        38,

        ratios
        .generation_productivity_ratio
        .max() * 1.22,

    ),

)

d.legend()

save(

    fig,

    "SI_GraphDiT_Quality_and_Timing",

)

show_saved(

    "SI_GraphDiT_Quality_and_Timing",

)

# ================================================================
# 8. MODULE 27 COMMON-ORIGIN RESULTS
#
# These values correspond to the existing SI tables.
#
# Donor-relative novelty must not be confused with
# novelty relative to the original ZINC inventory.
# ================================================================

abs_A = np.array([

    4.17,
    1.47,
    2.12,
    1.51,
    0.64,
    1.29,
    3.64,
    3.88,
    0.82,
    1.75,

])

abs_B = np.array([

    27.08,
    22.94,
    17.72,
    23.26,
    21.96,
    17.80,
    70.91,
    20.39,
    19.67,
    28.82,

])

raw_D = np.array([

    92.6,
    87.2,
    91.4,
    88.0,
    88.6,
    86.6,
    99.2,
    91.4,
    89.6,
    88.4,

])

raw = np.array([

    18.50,
    31.92,
    100.0,
    90.30,

])

novel = np.array([

    15.26,
    21.54,
    0.00,
    4.40,

])

cover = np.array([

    0,
    0,
    100,
    37,

])

distinct = np.array([

    0,
    0,
    24.8,
    7.0,

])

avg = np.array([

    0.998,
    2.948,
    8.542,
    7.724,

])

pd.DataFrame({

    "motif": MOTIFS,

    "absent_A_pct": abs_A,

    "absent_B_pct": abs_B,

    "raw_D_pct": raw_D,

}).to_csv(

    OUT / "SOURCE_M27_per_request.csv",

    index=False,

)

pd.DataFrame({

    "method": METHODS,

    "raw_hit_pct": raw,

    "donor_novel_hit_pct": novel,

    "all_ten_pct": cover,

    "all_ten_distinct_pct": distinct,

    "mean_distinct_successes": avg,

}).to_csv(

    OUT / "SOURCE_M27_overall.csv",

    index=False,

)

# ================================================================
# 9. COMMON-ORIGIN PANEL FUNCTIONS
# ================================================================

def absent_plot(ax, letter):

    setup(

        ax,

        letter,

        "Access to previously absent motifs",

        "Absent-motif success (%)",

    )

    xx = np.arange(10)

    bars(

        ax,

        xx,

        abs_A,

        GRAY,

        offset=-0.18,

    )

    bars(

        ax,

        xx,

        abs_B,

        MAUVE,

        offset=0.18,

    )

    ax.set_xticks(

        xx,

        SHORT,

        rotation=40,

        ha="right",

        rotation_mode="anchor",

    )

    ax.set_ylim(
        0,
        83,
    )

    methods_legend(

        ax,

        [
            "Frozen CVAE",
            "Residual + FiLM",
        ],

        [
            GRAY,
            MAUVE,
        ],

    )


def novelty_plot(ax, letter):

    setup(

        ax,

        letter,

        "Structural access and donor novelty",

        "Percentage of attempts (%)",

    )

    xx = np.arange(4)

    # Donor-novel hits form a subset of all hits.

    ax.bar(

        xx,

        novel,

        0.57,

        color=PLUM,

        label="Donor-novel hits",

        zorder=3,

    )

    ax.bar(

        xx,

        raw - novel,

        0.57,

        bottom=novel,

        color=LAV,

        label="Donor-bank hits",

        zorder=3,

    )

    for i, value in enumerate(raw):

        ax.text(

            i,

            value + 2,

            f"{value:g}",

            ha="center",

            fontsize=6.5,

        )

    for i, value in enumerate(novel):

        if value >= 8:

            ax.text(

                i,

                value / 2,

                f"{value:g}",

                ha="center",

                va="center",

                fontsize=6.2,

                color=WHITE,

            )

        elif value > 0:

            ax.text(

                i - 0.32,

                value + 1,

                f"{value:g}",

                ha="right",

                fontsize=6.2,

                color=PLUM,

            )

        else:

            ax.text(

                i,

                0.8,

                "0",

                ha="center",

                va="bottom",

                fontsize=6.3,

                color=PLUM,

            )

    ax.set_xticks(
        xx,
        MLABEL,
    )

    ax.set_ylim(
        0,
        124,
    )

    methods_legend(

        ax,

        [
            "Donor-novel hits",
            "Donor-bank hits",
        ],

        [
            PLUM,
            LAV,
        ],

    )


def coverage_plot(ax, letter):

    setup(

        ax,

        letter,

        "Coverage from a common latent origin",

        "Evaluation anchors (%)",

    )

    xx = np.arange(4)

    bars(

        ax,

        xx,

        cover,

        LAV,

        offset=-0.18,

        fmt=".0f",

    )

    bars(

        ax,

        xx,

        distinct,

        PLUM,

        offset=0.18,

        fmt="g",

    )

    ax.set_xticks(

        xx,

        MLABEL,

    )

    ax.set_ylim(

        0,

        125,

    )

    methods_legend(

        ax,

        [
            "All 10 requests",
            "10 distinct hits",
        ],

        [
            LAV,
            PLUM,
        ],

    )


def proto_plot(ax, letter):

    setup(

        ax,

        letter,

        "Prototype-assisted compliance",

        "Motif success (%)",

    )

    xx = np.arange(10)

    bars(

        ax,

        xx,

        raw_D,

        PLUM,

        width=0.62,

    )

    ax.axhline(

        90.3,

        color=GRAY,

        linestyle="--",

        linewidth=1,

        label="Mean 90.3%",

    )

    ax.set_xticks(

        xx,

        SHORT,

        rotation=40,

        ha="right",

        rotation_mode="anchor",

    )

    ax.set_ylim(

        0,

        115,

    )

    ax.legend(

        loc="upper left",

    )

# ================================================================
# 10. SUPPLEMENTARY COMMON-ORIGIN CONTROLS
# ================================================================

fig, axs = plt.subplots(

    2,
    2,

    figsize=(7.35, 5.35),

    layout="constrained",

)

absent_plot(

    axs[0, 0],

    "a",

)

proto_plot(

    axs[0, 1],

    "b",

)

coverage_plot(

    axs[1, 0],

    "c",

)

novelty_plot(

    axs[1, 1],

    "d",

)

save(

    fig,

    "SI_Common_Origin_Quantitative_Controls",

)

show_saved(

    "SI_Common_Origin_Quantitative_Controls",

)

# ================================================================
# 11. LOCATE AND VERIFY ORIGINAL MODULE 27 ARCHIVE
#
# The molecular structures for Figure 5 must come
# from the original archived experimental outputs.
#
# No molecules are invented or newly generated.
# ================================================================

def bool_col(series):

    mapped = (

        series.astype(str)

        .str.lower()

        .str.strip()

        .map({

            "true": True,
            "false": False,

            "1": True,
            "0": False,

            "1.0": True,
            "0.0": False,

        })

    )

    if mapped.isna().any():

        raise ValueError(

            f"Invalid Boolean column: "
            f"{series.name}"

        )

    return mapped.astype(bool)


def load_m27(path):

    df = pd.read_csv(

        path,

        keep_default_na=False,

    )

    required = {

        "method",

        "anchor_id",

        "motif",

        "motif_idx",

        "source_smiles",

        "smiles",

        "hit",

        "valid",

        "source_absent",

        "donor_bank_novel",

        "selected_donor_match",

        "selected_donor_smiles",

    }

    assert required <= set(df.columns), (

        f"Columns missing: "
        f"{required - set(df.columns)}"

    )

    assert len(df) == 20000

    assert set(df.method) == set(METHODS)

    for column in [

        "hit",

        "valid",

        "source_absent",

        "donor_bank_novel",

        "selected_donor_match",

    ]:

        df[column] = bool_col(df[column])

    assert not df.duplicated([

        "method",

        "anchor_id",

        "motif_idx",

    ]).any()

    assert (

        df.groupby([

            "method",

            "anchor_id",

        ]).size() == 10

    ).all()

    assert df.anchor_id.nunique() == 500

    assert (

        df.groupby("method")
        .anchor_id
        .nunique() == 500

    ).all()

    assert (

        df.groupby("motif_idx")
        .motif
        .nunique()
        .eq(1)
        .all()

    )

    assert (

        df.groupby("motif_idx")
        .motif
        .first()
        .sort_index()
        .tolist()

        == MOTIFS

    )

    # Verify published overall performance.

    for i, method in enumerate(METHODS):

        group = df[df.method == method]

        assert np.isclose(

            100 * group.hit.mean(),

            raw[i],

            atol=1e-8,

        )

        assert np.isclose(

            100
            * (
                group.hit
                & group.donor_bank_novel
            ).mean(),

            novel[i],

            atol=1e-8,

        )

        assert not (

            group.hit
            & ~group.valid

        ).any()

    # Verify prototype-assisted arm.

    d = df[df.method == METHODS[-1]]

    assert len(d) == 5000

    assert int(d.hit.sum()) == 4515

    assert int(

        (
            d.hit
            & ~d.donor_bank_novel
        ).sum()

    ) == 4295

    good = (

        d[d.hit]

        .groupby("anchor_id")

        .agg(

            n=(
                "motif_idx",
                "nunique",
            ),

            distinct=(
                "smiles",
                "nunique",
            ),

            donor_novel=(
                "donor_bank_novel",
                "sum",
            ),

        )

    )

    assert int(
        (good.n == 10).sum()
    ) == 185

    good = good[

        (good.n == 10)

        & (good.distinct == 10)

    ]

    assert len(good) == 35

    return df, good


if MODULE27_OVERRIDE is not None:

    candidates = [
        Path(MODULE27_OVERRIDE)
    ]

else:

    candidates = sorted(

        MODULE27_ROOT.glob(
            "run_*/ALL_ATTEMPTS.csv.gz"
        )

    )

    if not candidates:

        candidates = sorted(

            MODULE27_ROOT.rglob(
                "ALL_ATTEMPTS.csv.gz"
            )

        )

print("\n" + "=" * 80)

print("MODULE 27 ARCHIVE VERIFICATION")

print("=" * 80)

print(
    "Candidate archives:",
    len(candidates),
)

verified = []

for path in candidates:

    try:

        df, good = load_m27(path)

        verified.append(

            (
                path,
                df,
                good,
            )

        )

        print(
            "Verified:",
            path,
        )

    except (

        AssertionError,

        ValueError,

        KeyError,

        OSError,

    ) as exc:

        print(

            "Rejected archive:",

            path,

            repr(exc),

        )

# ================================================================
# 12. SELECT THE REAL MOLECULAR EXAMPLE
#
# Selection rule:
#
# Among the 35 prototype-assisted anchors producing
# ten distinct successful molecular identities,
# select the anchor with the most donor-novel hits.
#
# Tie-breaker: smallest archived anchor ID.
#
# Explicitly label this as a selected example,
# not a representative random sample.
# ================================================================

figure5_generated = False

if len(verified) != 1:

    print("\n" + "=" * 80)

    print("MAIN FIGURE 5 MOLECULAR PANEL NOT GENERATED")

    print("=" * 80)

    print(

        "Expected one verified Module 27 archive."

    )

    print(

        "Verified archives found:",

        len(verified),

    )

    print(

        "Set MODULE27_OVERRIDE to the exact "
        "ALL_ATTEMPTS.csv.gz path if necessary."

    )

    print(

        "All quantitative figures and Figure 4 "
        "have already been saved."

    )

else:

    path, df, good = verified[0]

    good = (

        good.reset_index()

        .sort_values(

            [

                "donor_novel",

                "anchor_id",

            ],

            ascending=[

                False,

                True,

            ],

            kind="stable",

        )

    )

    anchor = good.iloc[0].anchor_id

    example = (

        df[

            (
                df.method
                == METHODS[-1]
            )

            & (
                df.anchor_id
                == anchor
            )

        ]

        .sort_values("motif_idx")

        .copy()

    )

    assert len(example) == 10

    assert example.hit.all()

    assert example.valid.all()

    assert example.smiles.nunique() == 10

    assert example.source_smiles.nunique() == 1

    example.to_csv(

        OUT / "SOURCE_Figure5_selected_molecules.csv",

        index=False,

    )

    digest = hashlib.sha256(

        path.read_bytes()

    ).hexdigest()

    audit = {

        "archive": str(path),

        "sha256": digest,

        "anchor_id": str(anchor),

        "eligible_all_ten_distinct_anchors": 35,

        "selected_donor_novel_hits": int(

            example.donor_bank_novel.sum()

        ),

        "selected_donor_matches": int(

            example.selected_donor_match.sum()

        ),

        "selection": (

            "Maximum donor-novel count among "
            "35 ten-distinct-hit anchors; "
            "ties resolved by lowest anchor ID."

        ),

        "note": (

            "Donor novelty is exact absence from "
            "the Module 27 development donor bank, "
            "not original-source or global novelty."

        ),

    }

    (

        OUT / "Figure5_molecular_selection_audit.json"

    ).write_text(

        json.dumps(

            audit,

            indent=2,

        )

    )

    print("\nSelected molecular example:")

    print(

        json.dumps(

            audit,

            indent=2,

        )

    )

    print(

        example[

            [

                "motif",

                "smiles",

                "donor_bank_novel",

                "selected_donor_match",

            ]

        ].to_string(

            index=False,

        )

    )

    # ============================================================
    # 13. RDKit MOLECULAR DRAWING
    #
    # Draw directly from the archived SMILES.
    # Use standard chemical atom coloring.
    # Preserve the manuscript palette for labels.
    # ============================================================

    def molecule(

        ax,

        smiles,

        label,

        status,

        edge,

    ):

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:

            raise ValueError(

                "Archived SMILES failed RDKit parsing: "

                + smiles

            )

        rdDepictor.Compute2DCoords(mol)

        drawer = rdMolDraw2D.MolDraw2DCairo(

            650,

            440,

        )

        opts = drawer.drawOptions()

        opts.bondLineWidth = 2.2

        opts.padding = 0.09

        drawer.DrawMolecule(mol)

        drawer.FinishDrawing()

        im = plt.imread(

            BytesIO(

                drawer.GetDrawingText()

            ),

            format="png",

        )

        ax.imshow(im)

        ax.set_xticks([])

        ax.set_yticks([])

        ax.grid(False)

        for spine in ax.spines.values():

            spine.set_visible(False)

        ax.set_title(

            label,

            fontsize=7.1,

            pad=1,

            color=INK,

        )

        ax.text(

            0.5,

            -0.02,

            status,

            transform=ax.transAxes,

            ha="center",

            va="top",

            fontsize=6.3,

            color=edge,

            fontweight="medium",

        )

    # ============================================================
    # 14. MAIN FIGURE 5
    #
    # a. Retrieval-free absent-motif access
    # b. Structural compliance versus donor novelty
    # c. All-ten coverage and distinct identities
    # d. Prototype-assisted per-request compliance
    # e. Actual structures from one common origin
    # ============================================================

    fig = plt.figure(

        figsize=(7.35, 8.0),

        layout="constrained",

    )

    gs = fig.add_gridspec(

        3,

        2,

        height_ratios=[

            1.05,

            1.0,

            1.72,

        ],

    )

    absent_plot(

        fig.add_subplot(gs[0, 0]),

        "a",

    )

    novelty_plot(

        fig.add_subplot(gs[0, 1]),

        "b",

    )

    coverage_plot(

        fig.add_subplot(gs[1, 0]),

        "c",

    )

    proto_plot(

        fig.add_subplot(gs[1, 1]),

        "d",

    )

    # ------------------------------------------------------------
    # Figure 5e:
    # One source and ten actual generated structures.
    # Three rows of four positions plus a dedicated header.
    # ------------------------------------------------------------

    sub = gs[2, :].subgridspec(

        4,

        4,

        height_ratios=[

            0.20,

            1,

            1,

            1,

        ],

        hspace=0.12,

        wspace=0.025,

    )

    header = fig.add_subplot(

        sub[0, :]

    )

    header.axis("off")

    header.text(

        0,

        0.7,

        (
            "e   Ten distinct motif-matched outputs "
            "from one common origin"
        ),

        fontsize=8,

        va="center",

    )

    header.text(

        0,

        0.04,

        (

            "Selected example; "

            f"{int(example.donor_bank_novel.sum())}/10 "

            "donor-novel hits; "

            "10 separate requests"

        ),

        fontsize=6.5,

        va="center",

    )

    # Draw the source molecule.

    molecule(

        fig.add_subplot(

            sub[1, 0]

        ),

        example.source_smiles.iloc[0],

        "Source molecule",

        "Common latent origin",

        CHAR,

    )

    # Draw all ten archived successful outputs.

    for j, row in enumerate(

        example.itertuples(index=False),

        start=1,

    ):

        if row.donor_bank_novel:

            status = "Donor-novel"

        elif row.selected_donor_match:

            status = "Selected donor match"

        else:

            status = "Donor-bank match"

        molecule(

            fig.add_subplot(

                sub[

                    1 + j // 4,

                    j % 4,

                ]

            ),

            row.smiles,

            LABELS[int(row.motif_idx)],

            status,

            PLUM
            if row.donor_bank_novel
            else CHAR,

        )

    # Use the remaining grid position for the
    # interpretation of donor-relative novelty.

    blank = fig.add_subplot(

        sub[3, 3]

    )

    blank.axis("off")

    blank.text(

        0.04,

        0.5,

        (

            "Donor-novel:\n"

            "absent from development\n"

            "donor inventory\n\n"

            "Not a random example"

        ),

        fontsize=6.7,

        va="center",

    )

    save(

        fig,

        "Figure_5_Revised",

    )

    figure5_generated = True

    show_saved(

        "Figure_5_Revised",

    )

    print(

        "\nSelected archived anchor:",

        anchor,

    )

    print(

        "Donor-novel outputs:",

        int(example.donor_bank_novel.sum()),

        "/ 10",

    )

# ================================================================
# 15. GENERATE MANUSCRIPT FIGURE CAPTIONS
# ================================================================

figure4_caption = (

    "Fig. 4 | Computational scaling and chemical "
    "productivity of amortized latent generation. "

    "a, Generation/readout time for CVAE–MLP "
    "and REINVENT4 across the measured budgets. "

    "b, Generation time and generation-plus-screening "
    "time for CVAE–MLP and Graph DiT on matched "
    "A100 hardware. "

    "c, Distinct qualified molecules per 1,000 calls "
    "in the REINVENT4 comparison. "

    "d, Distinct qualified molecules per 1,000 "
    "attempts in the Graph DiT comparison. "

    "e, Time-normalized qualified output in the "
    "REINVENT4 comparison. "

    "f, End-to-end qualified molecular productivity "
    "in the Graph DiT comparison. "

    "Points in c and e indicate individual "
    "REINVENT4 benchmark seeds. "

    "The Graph DiT comparison uses cumulative "
    "generation budgets, a fixed batch size of "
    "100 and the development-selected epoch-60 "
    "checkpoint with 500 diffusion steps. "

    "Qualified molecular identities are deduplicated "
    "within each requested condition. "

    "The two external comparisons have distinct "
    "timing boundaries and are not pooled. "

    "Offline training costs are excluded."

)

figure5_caption = (

    "Fig. 5 | Structural controllability and "
    "molecular novelty from common latent origins. "

    "a, Introduction of previously absent motifs "
    "using the frozen decoder and retrieval-free "
    "residual transformations with decoder adaptation. "

    "b, Requested-motif compliance partitioned "
    "into donor-novel and donor-bank identities. "

    "c, Fraction of evaluation anchors serving "
    "all ten separate requests and producing ten "
    "distinct motif-matched molecular identities. "

    "d, Per-request structural compliance of "
    "prototype-assisted residual transformations. "

    "e, Archived source structure and ten distinct "
    "motif-matched outputs from a selected common "
    "latent origin. "

    "The example maximizes donor-novel successes "
    "among the 35 prototype-assisted origins "
    "producing ten distinct successful identities, "
    "with ties resolved by the lowest anchor ID. "

    "Donor novelty denotes exact absence from the "
    "development donor inventory and does not "
    "establish novelty relative to all known molecules. "

    "Each condition is requested separately; "
    "simultaneous motif conjunction is not tested."

)

si_graphdit_caption = (

    "Supplementary Fig. | Chemical performance "
    "and computational efficiency of Graph DiT. "

    "a, Screened molecular validity. "

    "b, Requested-motif compliance. "

    "c, Generation-only and generation-plus-screening "
    "runtime ratios. "

    "d, Ratios of distinct qualified molecules "
    "per unit online time. "

    "Both models were evaluated on matched "
    "A100 hardware with batch size 100 and "
    "identical chemical qualification procedures. "

    "Budget points are cumulative and therefore "
    "not independent experimental replicates."

)

si_common_origin_caption = (

    "Supplementary Fig. | Quantitative controls "
    "for common-origin structural transformations. "

    "a, Introduction of previously absent "
    "structural predicates. "

    "b, Prototype-assisted per-request compliance. "

    "c, All-ten request coverage and distinct "
    "successful molecular identities. "

    "d, Structural compliance partitioned by "
    "donor-relative molecular novelty. "

    "The comparison comprises 500 evaluation "
    "anchors, ten separate requests and four "
    "generation methods."

)

captions = [

    figure4_caption,

    figure5_caption,

    si_graphdit_caption,

    si_common_origin_caption,

]

caption_path = OUT / "Figure_captions.txt"

caption_path.write_text(

    "\n\n".join(captions),

    encoding="utf-8",

)

# ================================================================
# 16. RECORD PLOTTING PROVENANCE
# ================================================================

plotting_audit = {

    "figure4_generated": True,

    "figure5_generated": figure5_generated,

    "supplementary_graphdit_generated": True,

    "supplementary_common_origin_generated": True,

    "a100_completed_budgets": [

        int(budget)

        for budget in bs

    ],

    "a100_latest_budget": int(latest),

    "a100_latest_attempts_per_method": int(

        latest * 10

    ),

    "a100_batch_size": 100,

    "graphdit_selected_epoch": 60,

    "graphdit_diffusion_steps": 500,

    "graphdit_checkpoint_selection": (

        "Maximum development motif compliance"

    ),

    "novelty_definition": (

        "Original-source novelty in Figure 4; "

        "development-donor novelty in Figure 5."

    ),

    "hardware_timing_pooled_across_experiments": False,

    "offline_training_included_in_timing": False,

    "invented_budget_points": False,

    "invented_molecular_structures": False,

    "retraining_performed": False,

    "original_artifacts_modified": False,

    "matplotlib_version": matplotlib.__version__,

    "numpy_version": np.__version__,

    "pandas_version": pd.__version__,

    "output_formats": [

        "PNG 600 dpi",

        "PDF",

        "SVG",

    ],

    "palette": {

        "plum": PLUM,

        "gray": GRAY,

        "lavender": LAV,

        "mauve": MAUVE,

        "charcoal": CHAR,

        "reinvent_gray": RGRAY,

    },

}

(

    OUT / "FIGURE_GENERATION_AUDIT.json"

).write_text(

    json.dumps(

        plotting_audit,

        indent=2,

    )

)

# ================================================================
# 17. FINAL REPORT AND OUTPUT INVENTORY
# ================================================================

print("\n" + "=" * 80)

print("FINAL MANUSCRIPT FIGURE REPORT")

print("=" * 80)

latest_comparison = a100[

    a100.attempts_per_motif == latest

].set_index("method")

print(

    latest_comparison.T.to_string()

)

print("\nRelative performance:")

print(

    ratios.iloc[-1].to_string()

)

print("\nGenerated figures:")

print("Figure 4: COMPLETE")

print(

    "Figure 5:",

    "COMPLETE"
    if figure5_generated
    else "Molecular archive verification required",

)

print(

    "Supplementary Graph DiT figure: COMPLETE"

)

print(

    "Supplementary common-origin figure: COMPLETE"

)

print("\nOutput directory:")

print(OUT)

for path in sorted(OUT.iterdir()):

    if path.is_file():

        print(

            f"  {path.name:55s} "

            f"{path.stat().st_size / 1024:10.1f} KB"

        )

print("\nNo model fitting performed.")

print("No new molecules generated.")

print("No original scientific files modified.")

print("Only completed benchmark budgets plotted.")

# ================================================================
# 18. PACKAGE ALL FIGURES AND SOURCE DATA
# ================================================================

import zipfile

ZIP_PATH = (

    OUT.parent

    / "MANUSCRIPT_FIGURES_4_5_FINAL.zip"

)

with zipfile.ZipFile(

    ZIP_PATH,

    mode="w",

    compression=zipfile.ZIP_DEFLATED,

) as archive:

    for path in sorted(OUT.iterdir()):

        if path.is_file():

            archive.write(

                path,

                arcname=path.name,

            )

print("\n" + "=" * 80)

print("FIGURE PACKAGE CREATED")

print("=" * 80)

print(ZIP_PATH)

print(

    "Package size:",

    round(

        ZIP_PATH.stat().st_size / 1024**2,

        2,

    ),

    "MB",

)

from google.colab import files

files.download(str(ZIP_PATH))
