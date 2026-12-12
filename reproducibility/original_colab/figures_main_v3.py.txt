
# ================================================================
# NCS FIGURES 2–5 | GOOGLE DRIVE | SINGLE COLAB CELL
# ================================================================
# Reads original experimental CSVs from Google Drive.
# Saves PNG, PDF and SVG files to a fixed Drive folder.
# Displays each figure inline in Colab.
#
# Style:
# - Option 3: charcoal and dusty violet
# - No overall figure titles
# - Regular-weight fonts throughout
# - No rotated x-axis labels
# - Figure 2c: Azole label repositioned with a leader line
#
# No original experimental files are modified.
# ================================================================

from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.colors import (
    TwoSlopeNorm,
    LinearSegmentedColormap
)
from IPython.display import display, Image


# ================================================================
# 1. GOOGLE DRIVE CONNECTION
# ================================================================

if "google.colab" in sys.modules or Path("/content").exists():
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

PROJECT = Path(os.environ.get(
    "NCS_PROJECT_ROOT",
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)).expanduser()

if not PROJECT.is_dir():
    raise FileNotFoundError(
        f"Google Drive project directory not found:\n{PROJECT}\n"
        "Check your Drive mount and project location."
    )

OUT = PROJECT / "NCS_CHEMISTRY_MAIN_FIGURES_V3_OPTION03"
OUT.mkdir(parents=True, exist_ok=True)

DPI = 350
SHOW_INLINE = True

print("Google Drive project:", PROJECT)
print("Output directory:", OUT)


# ================================================================
# 2. VERIFIED SOURCE DIRECTORIES
# ================================================================

V2 = (
    PROJECT /
    "NCS_CHEMISTRY_MAIN_FIGURES_V2"
)

STEP3 = (
    PROJECT /
    "MULTIMOTIF_STEP3_SHUFFLED_DECODER_CHEMICAL_ABLATION_V1"
)

STEP4E = (
    PROJECT /
    "MULTIMOTIF_STEP4E_CHEMBL37_FROZEN_EXTERNAL_EVALUATION_V1"
)

M25 = (
    PROJECT /
    "MULTIMOTIF_REINVENT4_RESIDUAL_MLP_SCALING_V2" /
    "SCALING_ANALYSIS_FINAL" /
    "TABLES"
)

INPUTS = {
    "six": STEP3 / "SIX_METHODS_PER_TARGET.csv",

    "f2": V2 /
    "Fig02_class_conditioning_and_chemical_space_per_target.csv",

    "rec": V2 /
    "Fig03_amortized_latent_point_recovery_method_controls.csv",

    "run": V2 /
    "Fig04_runtime_scaling_and_productivity_three_seeds.csv",

    "zinc": V2 /
    "Fig05_cross_chemistry_adaptation_a_cohort.csv",

    "chembl": V2 /
    "Fig05_cross_chemistry_adaptation_b_cohort.csv",

    "chmacro": STEP4E /
    "STEP4E_CHEMBL37_STRICT_EXTERNAL_OVERALL.csv",

    "m25": M25 /
    "MODULE25_FINAL_METHOD_BUDGET_SUMMARY.csv",

    "m25fits": M25 /
    "MODULE25_FINAL_SCALING_FITS.csv",

    "m25speed": M25 /
    "MODULE25_FINAL_PAIRED_SPEEDUP_SUMMARY.csv"
}

missing = [
    str(p) for p in INPUTS.values()
    if not p.is_file()
]

if missing:
    raise FileNotFoundError(
        "Required source CSVs missing:\n"
        + "\n".join(missing)
        + "\nNo fallback or invented values will be used."
    )

for name, path in INPUTS.items():
    print(f"{name:<10} <- {path.relative_to(PROJECT)}")

source_manifest = "\n".join(
    f"{name}: {path}"
    for name, path in INPUTS.items()
)

(OUT / "SOURCE_FILES_READ.txt").write_text(
    source_manifest + "\n",
    encoding="utf-8"
)


# ================================================================
# 3. LOAD ORIGINAL DATA
# ================================================================

six = pd.read_csv(INPUTS["six"])
f2_source = pd.read_csv(INPUTS["f2"])
rec = pd.read_csv(INPUTS["rec"])
run = pd.read_csv(INPUTS["run"])
zinc = pd.read_csv(INPUTS["zinc"])
chembl = pd.read_csv(INPUTS["chembl"])
chmacro = pd.read_csv(INPUTS["chmacro"])
m25 = pd.read_csv(INPUTS["m25"])
m25fits = pd.read_csv(INPUTS["m25fits"])
m25speed = pd.read_csv(INPUTS["m25speed"])

print("\nSuccessfully loaded all 10 CSV files.")


# ================================================================
# 4. LABELS AND MOTIF CLASSES
# ================================================================

TARGETS = [
    "aromatic_n",
    "pyridine",
    "pyrimidine",
    "diazine",
    "triazine",
    "azole",
    "n_rich",
    "strict_n_rich",
    "n_rich_diazine",
    "fused_aza"
]

TARGET_LABEL = [
    "Aromatic N",
    "Pyridine",
    "Pyrimidine",
    "Diazine",
    "Triazine",
    "Azole",
    "N-rich",
    "Strict N-rich",
    "N-rich diazine",
    "Fused aza"
]

# Horizontal labels, split across lines when needed.
TARGET_TICKS = [
    "Arom.\nN",
    "Pyridine",
    "Pyrimidine",
    "Diazine",
    "Triazine",
    "Azole",
    "N-rich",
    "Strict\nN-rich",
    "N-rich\ndiazine",
    "Fused\naza"
]

OS = [
    "oxo_any_ring",
    "oxo_aromatic_five",
    "oxo_fused_aromatic",
    "oxo_saturated_five",
    "oxo_saturated_six",
    "oxo_dioxa_five",
    "thio_any_ring",
    "thio_aromatic_five",
    "thio_saturated_five",
    "thio_saturated_six"
]

OS_LABEL = [
    "O: any ring",
    "O: aromatic 5",
    "O: fused",
    "O: saturated 5",
    "O: saturated 6",
    "O: dioxa 5",
    "S: any ring",
    "S: aromatic 5",
    "S: saturated 5",
    "S: saturated 6"
]

OS_TICKS = [
    "O: any\nring",
    "O: arom.\n5",
    "O: fused",
    "O: sat.\n5",
    "O: sat.\n6",
    "O: dioxa\n5",
    "S: any\nring",
    "S: arom.\n5",
    "S: sat.\n5",
    "S: sat.\n6"
]

METHOD_ORDER = [
    "baseline_bank_std_jitter",
    "target_mean_residual_control",
    "within_target_shuffled_mlp",
    "residual_cfm_student",
    "optimized_bank_jitter_teacher",
    "direct_residual_mlp"
]

METHOD_LABEL = [
    "Baseline",
    "Mean control",
    "Shuffled MLP",
    "Residual CFM",
    "Teacher",
    "Direct MLP"
]

METHOD_TICKS = [
    "Baseline",
    "Mean\ncontrol",
    "Shuffled\nMLP",
    "Residual\nCFM",
    "Teacher",
    "Direct\nMLP"
]

REC_MAP = {
    "baseline_bank_std_jitter":
        "Unoptimized bank jitter",

    "target_mean_residual_control":
        "Target-mean correction",

    "within_target_shuffled_mlp":
        "Shuffled-label MLP",

    "residual_cfm_student":
        "Residual CFM",

    "optimized_bank_jitter_teacher":
        "Optimization teacher",

    "direct_residual_mlp":
        "Direct residual MLP"
}


# ================================================================
# 5. DATA VALIDATION
# ================================================================

for method in [
    "baseline_bank_std_jitter",
    "direct_residual_mlp"
]:
    lhs = (
        six[six.method == method]
        .set_index("target")
        .sort_index()["unique_tier3_n"]
    )

    rhs = (
        f2_source[f2_source.method == method]
        .set_index("target")
        .sort_index()["unique_tier3_n"]
    )

    assert lhs.equals(rhs), (
        f"Figure 2 source mismatch: {method}"
    )

assert set(METHOD_ORDER).issubset(set(six.method))
assert set(TARGETS).issubset(set(six.target))
assert len(six) == 60

assert (
    six[["method", "target"]]
    .duplicated()
    .sum()
    == 0
)

assert {
    "unique_tier3_n",
    "strict_unique_scaffolds",
    "requested_hit_pct"
}.issubset(six.columns)

assert len(run) == 6
assert set(run.Method) == {
    "Direct MLP",
    "REINVENT4"
}

assert (
    six[
        six.method == "baseline_bank_std_jitter"
    ].unique_tier3_n.sum()
    == 8719
)

assert (
    six[
        six.method == "direct_residual_mlp"
    ].unique_tier3_n.sum()
    == 9331
)

for table in (zinc, chembl):
    assert set(OS).issubset(table.target)
    assert len(table) == 10

    assert {
        "baseline_bank_std_jitter",
        "direct_residual_mlp",
        "random_norm_matched_7101",
        "random_norm_matched_7102",
        "random_norm_matched_7103"
    }.issubset(table.columns)

print("Source-data validation: PASSED")


# ================================================================
# 6. OPTION 3 COLORS AND TYPOGRAPHY
# ================================================================

CHARCOAL = "#4D4B54"
GREY = "#A7A4AD"
VIOLET = "#55475F"
LILAC = "#C1B6CB"
WARM = "#9F8296"

INK = "#27252B"
GRID = "#EAE8ED"

DIVERGE = LinearSegmentedColormap.from_list(
    "neutral_violet",
    [
        "#B1ACB6",
        "#F7F7F8",
        "#695774"
    ],
    N=256
)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "font.weight": "normal",
    "axes.titleweight": "normal",
    "axes.labelweight": "normal",
    "mathtext.default": "regular",

    "axes.titlesize": 10.6,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,

    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9A97A0",
    "axes.linewidth": 0.75,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False
})


# ================================================================
# 7. PLOTTING FUNCTIONS
# ================================================================

def chart_grid():
    # No overall title.
    fig, axes = plt.subplots(
        2, 2,
        figsize=(15.5, 10.1),
        layout="constrained"
    )

    fig.set_layout_engine(
        "constrained",
        h_pad=0.13,
        hspace=0.10,
        w_pad=0.18,
        wspace=0.12
    )

    return fig, axes


def decorate(
    ax,
    letter,
    title,
    xgrid=False,
    ygrid=True
):
    ax.set_title(
        f"{letter}   {title}",
        fontweight="normal",
        loc="left",
        pad=10,
        color=INK
    )

    ax.set_axisbelow(True)

    if ygrid:
        ax.grid(
            axis="y",
            color=GRID,
            lw=0.6,
            zorder=0
        )

    if xgrid:
        ax.grid(
            axis="x",
            color=GRID,
            lw=0.6,
            zorder=0
        )


def horizontal_ticks(
    ax,
    positions,
    labels,
    fontsize=7.2
):
    ax.set_xticks(
        positions,
        labels,
        rotation=0,
        ha="center"
    )

    ax.tick_params(
        axis="x",
        labelsize=fontsize,
        pad=5
    )


def compact_legend(
    ax,
    loc="upper left",
    ncol=2
):
    ax.legend(
        frameon=False,
        fontsize=8.1,
        loc=loc,
        ncol=ncol,
        handlelength=1.2,
        columnspacing=1.3
    )


def vertical_pair(
    ax,
    baseline,
    student,
    labels,
    ylabel,
    title,
    letter,
    ylim=None
):
    x = np.arange(len(labels))
    width = 0.37

    ax.bar(
        x - width / 2,
        baseline,
        width,
        color=GREY,
        label="Baseline",
        zorder=3
    )

    ax.bar(
        x + width / 2,
        student,
        width,
        color=VIOLET,
        label="Direct MLP",
        zorder=3
    )

    horizontal_ticks(
        ax,
        x,
        labels
    )

    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(ylim)

    decorate(ax, letter, title)

    compact_legend(
        ax,
        loc="upper right"
    )


def draw_heat(
    ax,
    values,
    xlabels,
    ylabels,
    letter,
    title,
    bound=None,
    fmt=".1f"
):
    values = np.asarray(
        values,
        dtype=float
    )

    if bound is None:
        bound = max(
            0.1,
            float(np.max(np.abs(values)))
        )

    im = ax.imshow(
        values,
        aspect="auto",
        cmap=DIVERGE,
        norm=TwoSlopeNorm(
            vmin=-bound,
            vcenter=0,
            vmax=bound
        )
    )

    horizontal_ticks(
        ax,
        np.arange(len(xlabels)),
        xlabels,
        fontsize=8
    )

    ax.set_yticks(
        np.arange(len(ylabels)),
        ylabels
    )

    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)

    decorate(
        ax,
        letter,
        title,
        ygrid=False
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            value = values[i, j]

            rgb = np.array(
                im.cmap(im.norm(value))[:3]
            )

            luminance = np.dot(
                rgb,
                [0.299, 0.587, 0.114]
            )

            ax.text(
                j,
                i,
                format(value, fmt),
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="normal",
                color=(
                    "white"
                    if luminance < 0.54
                    else INK
                )
            )

    return im


def export(
    fig,
    number,
    caption
):
    for ext in [
        "pdf",
        "svg",
        "png"
    ]:
        fig.savefig(
            OUT / f"Fig{number:02d}.{ext}",
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0.16,
            facecolor="white"
        )

    (
        OUT / f"Fig{number:02d}_caption_draft.txt"
    ).write_text(
        caption,
        encoding="utf-8"
    )

    plt.close(fig)

    print(
        f"\nFigure {number}: "
        "saved PDF, SVG and PNG"
    )

    if SHOW_INLINE:
        display(
            Image(
                filename=str(
                    OUT / f"Fig{number:02d}.png"
                )
            )
        )


# ================================================================
# 8. PREPARE CHEMISTRY MATRICES
# ================================================================

q = six.copy()

assert (q.attempts == 5000).all()

q["unique_tier3_pct"] = (
    q["unique_tier3_n"]
    / q["attempts"]
    * 100.0
)

A = q.pivot(
    index="target",
    columns="method",
    values="unique_tier3_pct"
).loc[TARGETS]

S = q.pivot(
    index="target",
    columns="method",
    values="strict_unique_scaffolds"
).loc[TARGETS]

H = q.pivot(
    index="target",
    columns="method",
    values="requested_hit_pct"
).loc[TARGETS]


# ================================================================
# FIGURE 2 — HETEROCYCLIC CHEMICAL GENERATION
# ================================================================

fig, ax = chart_grid()


# ----------------------------------------------------------------
# 2a. Qualified molecular yield by target class
# ----------------------------------------------------------------

vertical_pair(
    ax[0, 0],
    A["baseline_bank_std_jitter"],
    A["direct_residual_mlp"],
    TARGET_TICKS,
    "Unique qualified products / attempts (%)",
    "Qualified molecular yield across ten motifs",
    "a",
    ylim=(0, 85)
)


# ----------------------------------------------------------------
# 2b. Motif-hit and qualified-yield improvements
# ----------------------------------------------------------------

heat2 = np.column_stack([
    (
        H["direct_residual_mlp"]
        - H["baseline_bank_std_jitter"]
    ).values,

    (
        A["direct_residual_mlp"]
        - A["baseline_bank_std_jitter"]
    ).values
])

im = draw_heat(
    ax[0, 1],
    heat2,
    ["Motif hit", "Unique Tier-3"],
    TARGET_LABEL,
    "b",
    "Improvement relative to unoptimized generation",
    bound=3.5,
    fmt="+.2f"
)

fig.colorbar(
    im,
    ax=ax[0, 1],
    shrink=0.68,
    pad=0.025,
    label="Change (percentage points)"
)


# ----------------------------------------------------------------
# 2c. Qualified molecules versus distinct scaffolds
#     CORRECTED AZOLE ANNOTATION
# ----------------------------------------------------------------

b = ax[1, 0]

decorate(
    b,
    "c",
    "Qualified-product yield and scaffold richness",
    xgrid=True,
    ygrid=True
)

for method, color, label, filled in [
    (
        "baseline_bank_std_jitter",
        GREY,
        "Baseline",
        False
    ),
    (
        "direct_residual_mlp",
        VIOLET,
        "Direct MLP",
        True
    )
]:

    frame = (
        q[q.method == method]
        .set_index("target")
        .loc[TARGETS]
    )

    b.scatter(
        frame["unique_tier3_n"],
        frame["strict_unique_scaffolds"],
        s=58,
        edgecolor=color,
        facecolor=(
            color if filled else "white"
        ),
        linewidths=1.4,
        alpha=0.90,
        label=label,
        zorder=3
    )


# Get real observed MLP coordinates.
student_positions = (
    q[q.method == "direct_residual_mlp"]
    .set_index("target")
)

# Regular annotations for well-separated classes.
for target in [
    "n_rich",
    "strict_n_rich",
    "triazine"
]:

    point = student_positions.loc[target]

    xy = (
        float(point["unique_tier3_n"]),
        float(point["strict_unique_scaffolds"])
    )

    b.annotate(
        TARGET_LABEL[TARGETS.index(target)],
        xy=xy,
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=7.8,
        fontweight="normal",
        color=INK,
        zorder=8
    )


# Azole lies within a dense group of nearby points.
# Move only its text into an empty region of the plot.
# Preserve the measured coordinates and identify the
# correct MLP point using a thin leader line.

azole_point = student_positions.loc["azole"]

azole_xy = (
    float(azole_point["unique_tier3_n"]),
    float(azole_point["strict_unique_scaffolds"])
)

b.annotate(
    "Azole",

    # Actual measured point
    xy=azole_xy,

    # Dedicated empty location in the plot
    xytext=(850, 143),
    textcoords="data",

    ha="center",
    va="center",

    fontsize=8.1,
    fontweight="normal",
    color=INK,

    # White background makes label readable
    bbox={
        "boxstyle": "round,pad=0.20",
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.98
    },

    # Short, unobtrusive connecting line
    arrowprops={
        "arrowstyle": "-",
        "color": VIOLET,
        "lw": 0.95,
        "shrinkA": 1,
        "shrinkB": 8,
        "connectionstyle": "arc3,rad=0.0"
    },

    annotation_clip=False,
    zorder=10
)

b.set_xscale("log")
b.set_yscale("log")

b.set_xlabel(
    "Unique qualified molecules per motif class"
)

b.set_ylabel(
    "Distinct qualified scaffolds per motif class"
)

compact_legend(
    b,
    loc="lower right"
)


# ----------------------------------------------------------------
# 2d. Changes in scaffold richness
# ----------------------------------------------------------------

b = ax[1, 1]

delta_scaffold = (
    S["direct_residual_mlp"]
    - S["baseline_bank_std_jitter"]
).values

x = np.arange(len(TARGETS))

b.bar(
    x,
    delta_scaffold,
    color=[
        VIOLET if value >= 0 else GREY
        for value in delta_scaffold
    ],
    width=0.72,
    zorder=3
)

b.axhline(
    0,
    color=CHARCOAL,
    lw=0.8
)

horizontal_ticks(
    b,
    x,
    TARGET_TICKS
)

b.set_ylabel(
    "Additional distinct qualified scaffolds"
)

decorate(
    b,
    "d",
    "Changes in scaffold richness"
)


export(
    fig,
    2,
    """Figure 2. Target-specific strict Tier-3 yield,
motif hits and qualified scaffold richness across
ten overlapping aza-motif conditions. Each method
uses 5,000 attempts per target. Figure 2c compares
distinct qualified molecules with distinct qualified
scaffolds within each target class. The Azole label
is displaced for legibility, with a leader line
identifying its original measured point. Counts
are deduplicated within target conditions, not
globally across overlapping structural classes."""
)


# ================================================================
# FIGURE 3 — DISTILLATION AND CHEMICAL CONTROLS
# ================================================================

fig, ax = chart_grid()

overall = (
    q.groupby("method")["unique_tier3_n"]
    .sum()
    .reindex(METHOD_ORDER)
    / 500.0
)

method_colors = [
    GREY,
    LILAC,
    LILAC,
    WARM,
    CHARCOAL,
    VIOLET
]


# ----------------------------------------------------------------
# 3a. Six-method qualified molecular yield
# ----------------------------------------------------------------

b = ax[0, 0]
x = np.arange(6)

b.bar(
    x,
    overall.values,
    color=method_colors,
    width=0.70,
    zorder=3
)

horizontal_ticks(
    b,
    x,
    METHOD_TICKS,
    fontsize=8
)

b.set_ylabel(
    "Unique strict Tier-3 (%)"
)

b.set_ylim(0, 21.4)

for i, value in enumerate(overall.values):
    b.text(
        i,
        value + 0.22,
        f"{value:.2f}",
        ha="center",
        fontsize=8.1
    )

decorate(
    b,
    "a",
    "Matched-budget chemical yield across methods"
)


# ----------------------------------------------------------------
# 3b. Improvement by motif class and control
# ----------------------------------------------------------------

comparison_methods = [
    "target_mean_residual_control",
    "within_target_shuffled_mlp",
    "residual_cfm_student",
    "optimized_bank_jitter_teacher",
    "direct_residual_mlp"
]

comparison = A[
    comparison_methods
].subtract(
    A["baseline_bank_std_jitter"],
    axis="index"
)

im = draw_heat(
    ax[0, 1],
    comparison.values,
    [
        "Mean",
        "Shuffled",
        "CFM",
        "Teacher",
        "Direct MLP"
    ],
    TARGET_LABEL,
    "b",
    "Target-specific gain over baseline",
    bound=3.4,
    fmt="+.1f"
)

fig.colorbar(
    im,
    ax=ax[0, 1],
    shrink=0.68,
    pad=0.025,
    label="Δ unique Tier-3 (pp)"
)


# ----------------------------------------------------------------
# 3c. Endpoint recovery versus chemical performance
# ----------------------------------------------------------------

b = ax[1, 0]

decorate(
    b,
    "c",
    "Optimization-endpoint recovery vs chemical yield",
    xgrid=True,
    ygrid=True
)

recovery = rec.set_index("method")

offsets = {
    0: (6, -10),
    1: (5, 8),
    2: (5, -11),
    3: (5, -10),
    4: (5, 9),
    5: (5, 9)
}

for i, method in enumerate(METHOD_ORDER):

    rmse = recovery.loc[
        REC_MAP[method],
        "mean_endpoint_rmse"
    ]

    yield_pct = overall[method]

    b.scatter(
        rmse,
        yield_pct,
        s=112,
        color=method_colors[i],
        edgecolor="white",
        linewidth=0.8,
        zorder=4
    )

    b.annotate(
        METHOD_LABEL[i],
        (rmse, yield_pct),
        xytext=offsets[i],
        textcoords="offset points",
        fontsize=8,
        fontweight="normal"
    )

b.set_xlabel(
    "Mean teacher-endpoint RMSE (lower is better)"
)

b.set_ylabel(
    "Unique qualified molecular yield (%)"
)

b.set_xlim(-0.006, 0.117)
b.set_ylim(17.0, 19.3)


# ----------------------------------------------------------------
# 3d. Qualified scaffold richness across methods
# ----------------------------------------------------------------

b = ax[1, 1]

scaffold_sum = (
    q.groupby("method")["strict_unique_scaffolds"]
    .sum()
    .reindex(METHOD_ORDER)
)

x = np.arange(6)

b.bar(
    x,
    scaffold_sum.values,
    color=method_colors,
    width=0.70,
    zorder=3
)

horizontal_ticks(
    b,
    x,
    METHOD_TICKS,
    fontsize=8
)

b.set_ylabel(
    "Sum of distinct scaffolds within each target class"
)

for i, value in enumerate(scaffold_sum):
    b.text(
        i,
        value + 53,
        f"{value:,}",
        ha="center",
        fontsize=8
    )

b.set_ylim(
    0,
    max(scaffold_sum) * 1.18
)

decorate(
    b,
    "d",
    "Chemically distinct scaffolds recovered"
)


export(
    fig,
    3,
    """Figure 3. Chemical yield and qualified scaffold
breadth of six matched-budget methods, with 50,000
attempts per method across ten target classes.
The heatmap reports changes relative to the
unoptimized baseline. Mean teacher-endpoint RMSE
comes from a separate locked evaluation and is
compared descriptively with chemical productivity;
no causal relationship is inferred. Teacher RMSE
is zero by definition. Scaffold counts are summed
within targets and are not globally deduplicated."""
)


# ================================================================
# FIGURE 4 — LINEAR SCALING AND PRODUCTIVITY
# ================================================================

fig, ax = chart_grid()

methods = [
    "REINVENT4",
    "Direct MLP"
]

colors4 = [
    GREY,
    VIOLET
]


# ----------------------------------------------------------------
# 4a. Observed wall times and linear fits
# ----------------------------------------------------------------

b = ax[0, 0]

decorate(
    b,
    "a",
    "Wall-time scaling: measured and linear fit"
)

fit_colors = {
    "REINVENT4": GREY,
    "Residual MLP": VIOLET
}

for label in [
    "REINVENT4",
    "Residual MLP"
]:

    rows = (
        m25[m25.method_label == label]
        .sort_values("total_budget")
    )

    fit = (
        m25fits
        .set_index("method_label")
        .loc[label]
    )

    N = rows.total_budget.to_numpy(
        dtype=float
    )

    t = rows.wall_seconds_mean.to_numpy(
        dtype=float
    )

    slope = float(
        fit.linear_seconds_per_attempt
    )

    intercept = float(
        fit.linear_intercept_seconds
    )

    # Independently verify the archived OLS fit.
    slope_check, intercept_check = np.polyfit(
        N, t, 1
    )

    assert np.isclose(
        slope,
        slope_check,
        atol=1e-10
    )

    assert np.isclose(
        intercept,
        intercept_check,
        atol=1e-9
    )

    predicted = intercept + slope * N

    r2 = 1 - (
        np.sum((t - predicted)**2)
        / np.sum((t - t.mean())**2)
    )

    assert np.isclose(
        r2,
        float(fit.linear_r2),
        atol=1e-9
    )

    color = fit_colors[label]

    lower_error = (
        t
        - rows.wall_seconds_ci95_low.to_numpy(
            dtype=float
        )
    )

    upper_error = (
        rows.wall_seconds_ci95_high.to_numpy(
            dtype=float
        )
        - t
    )

    b.errorbar(
        N / 1000,
        t,

        yerr=np.vstack([
            lower_error,
            upper_error
        ]),

        fmt="o",
        markersize=6,
        capsize=3,
        capthick=1,

        color=color,
        ecolor=color,

        markeredgecolor="white",
        markeredgewidth=0.8,

        zorder=5,

        label=(
            f"{label} observed "
            "(mean; 95% CI)"
        )
    )

    N_fit = np.linspace(
        1000,
        10000,
        180
    )

    b.plot(
        N_fit / 1000,
        intercept + slope * N_fit,

        color=color,
        linewidth=1.8,
        linestyle="--",

        label=(
            f"{label} fit "
            f"($R^2$={r2:.5f})"
        )
    )

b.set_xlabel(
    "Total evaluation budget (thousands)"
)

b.set_ylabel(
    "Online wall time (seconds)"
)

b.set_xlim(0.5, 10.5)
b.set_ylim(0, 335)

horizontal_ticks(
    b,
    [1, 2.5, 5, 7.5, 10],
    ["1", "2.5", "5", "7.5", "10"],
    fontsize=8.2
)

b.legend(
    frameon=False,
    fontsize=7.1,
    loc="upper left"
)

b.text(
    0.06,
    0.69,

    "Fit:  $t(N)=t_0+sN$\n"
    "MLP:  $t=2.459+0.005398N$\n"
    "REINVENT4:  $t=14.443+0.028960N$",

    transform=b.transAxes,
    fontsize=7.6,
    fontweight="normal",
    color=INK,
    va="top"
)


# ----------------------------------------------------------------
# 4b and 4c. Separate three-seed 50k benchmark
# ----------------------------------------------------------------

def seed_bar(
    axis,
    column,
    letter,
    title,
    ylabel,
    upper
):
    values = [
        (
            run[run.Method == method]
            .sort_values("Seed")[column]
            .to_numpy(dtype=float)
        )
        for method in methods
    ]

    means = np.array([
        value.mean()
        for value in values
    ])

    x = np.arange(2)

    axis.bar(
        x,
        means,
        color=colors4,
        width=0.54,
        alpha=0.86,
        zorder=2
    )

    for i, value in enumerate(values):
        axis.scatter(
            np.full(len(value), i)
            + np.linspace(
                -0.08,
                0.08,
                len(value)
            ),

            value,

            s=37,
            color=INK,
            edgecolor="white",
            linewidth=0.7,
            zorder=5
        )

    for i, mean in enumerate(means):
        axis.text(
            i,
            mean + means.max()*0.04,
            f"{mean:,.0f}",
            ha="center",
            fontsize=9,
            fontweight="normal"
        )

    horizontal_ticks(
        axis,
        x,
        methods,
        fontsize=8.2
    )

    axis.set_ylabel(ylabel)
    axis.set_ylim(0, upper)

    decorate(
        axis,
        letter,
        title
    )


seed_bar(
    ax[0, 1],
    "Unique Tier-3 per 1000 evals",
    "b",
    "Qualified molecules per evaluation (50k campaign)",
    "Unique Tier-3 / 1,000 evaluations",
    620
)

seed_bar(
    ax[1, 0],
    "Unique Tier-3 per online minute",
    "c",
    "Qualified molecules per online minute (50k campaign)",
    "Unique Tier-3 / online minute",
    3000
)


# ----------------------------------------------------------------
# 4d. Matched-budget paired speedup
# ----------------------------------------------------------------

b = ax[1, 1]

decorate(
    b,
    "d",
    "Budget-dependent online speedup over MLP"
)

speedup = (
    m25speed[
        m25speed.metric
        == "speedup_reinvent_over_mlp"
    ]
    .sort_values("total_budget")
)

N = (
    speedup.total_budget.to_numpy(
        dtype=float
    )
    / 1000.0
)

values = speedup["mean"].to_numpy(
    dtype=float
)

low = speedup.ci95_low.to_numpy(
    dtype=float
)

high = speedup.ci95_high.to_numpy(
    dtype=float
)

b.fill_between(
    N,
    low,
    high,
    color=LILAC,
    alpha=0.60,
    linewidth=0,
    zorder=2
)

b.plot(
    N,
    values,
    color=VIOLET,
    linewidth=2,
    marker="o",
    markersize=6,
    zorder=4
)

b.axhline(
    1,
    color=CHARCOAL,
    linestyle=":",
    linewidth=0.8
)

b.set_xlabel(
    "Total evaluation budget (thousands)"
)

b.set_ylabel(
    "REINVENT4 wall time / MLP wall time"
)

horizontal_ticks(
    b,
    N,
    [f"{v:g}" for v in N],
    fontsize=8.2
)

b.set_xlim(0.5, 10.5)
b.set_ylim(0, 7.1)

for x, value in zip(N, values):
    b.annotate(
        f"{value:.2f}×",
        (x, value),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        fontweight="normal",
        color=VIOLET
    )

b.text(
    0.03,
    0.06,
    "Paired across 10 target classes; 95% bootstrap CI",
    transform=b.transAxes,
    fontsize=7.7,
    color=CHARCOAL
)


export(
    fig,
    4,
    """Figure 4. Online wall-time scaling and chemical
productivity in two separately reported protocols.
(a) Observed wall times at matched total budgets
of 1,000–10,000 evaluations, with linear least-squares
fits. Residual MLP: intercept 2.45894 s, slope
0.00539786 s/evaluation, R²=0.9995925.
REINVENT4: intercept 14.44289 s, slope
0.02895981 s/evaluation, R²=0.9999940.
Fits are restricted to the measured budget range.
(b,c) A separate 50,000-evaluation benchmark
reports chemical productivity across sampling
seeds 42–44. (d) Paired REINVENT4/MLP wall-time
speedup across ten target classes, with bootstrap
confidence intervals. Offline pretraining and
distillation costs are excluded; online protocols
differ between methods."""
)


# ================================================================
# FIGURE 5 — O/S HETEROCYCLIC ADAPTATION
# ================================================================

fig, ax = chart_grid()

Z = zinc.set_index("target").loc[OS]
C = chembl.set_index("target").loc[OS]


# ----------------------------------------------------------------
# Shared vertical bar plotting function
# ----------------------------------------------------------------

def transfer_bars(
    axis,
    table,
    letter,
    title
):
    delta = (
        table["direct_residual_mlp"]
        - table["baseline_bank_std_jitter"]
    ).values

    x = np.arange(len(OS))

    axis.bar(
        x,
        delta,
        width=0.70,
        color=[
            VIOLET if value >= 0 else GREY
            for value in delta
        ],
        zorder=3
    )

    axis.axhline(
        0,
        color=CHARCOAL,
        linewidth=0.85
    )

    horizontal_ticks(
        axis,
        x,
        OS_TICKS,
        fontsize=7.2
    )

    axis.set_ylabel(
        "Δ unique Tier-3 yield (pp)"
    )

    padding = max(
        0.11,
        np.max(np.abs(delta)) * 0.15
    )

    axis.set_ylim(
        np.min(delta) - padding,
        np.max(delta) + padding
    )

    decorate(
        axis,
        letter,
        title
    )


# ----------------------------------------------------------------
# 5a. Adapted-domain ZINC O/S
# ----------------------------------------------------------------

transfer_bars(
    ax[0, 0],
    Z,
    "a",
    "Adapted-domain ZINC O/S results"
)


# ----------------------------------------------------------------
# 5b. External ChEMBL37
# ----------------------------------------------------------------

transfer_bars(
    ax[0, 1],
    C,
    "b",
    "External ChEMBL37 scaffold-disjoint results"
)


# ----------------------------------------------------------------
# 5c. Direct MLP compared with random latent controls
# ----------------------------------------------------------------

random_cols = [
    "random_norm_matched_7101",
    "random_norm_matched_7102",
    "random_norm_matched_7103"
]

heat = np.column_stack([
    (
        Z["direct_residual_mlp"]
        - Z[random_cols].mean(axis=1)
    ).values,

    (
        C["direct_residual_mlp"]
        - C[random_cols].mean(axis=1)
    ).values
])

im = draw_heat(
    ax[1, 0],
    heat,
    ["ZINC O/S", "ChEMBL37"],
    OS_LABEL,
    "c",
    "Direct MLP versus norm-matched random controls",
    bound=1.8,
    fmt="+.2f"
)

fig.colorbar(
    im,
    ax=ax[1, 0],
    shrink=0.69,
    pad=0.025,
    label="MLP − random mean (pp)"
)


# ----------------------------------------------------------------
# 5d. Aggregate ChEMBL37 chemical productivity
# ----------------------------------------------------------------

b = ax[1, 1]

macro = (
    chmacro
    .set_index("method")[
        "macro_unique_tier3_pct"
    ]
)

baseline = float(
    macro["baseline_bank_std_jitter"]
)

controls = [
    (
        "Shuffled",
        "within_target_shuffled_mlp"
    ),
    (
        "Mean control",
        "target_mean_residual_control"
    ),
    (
        "Random mean",
        None
    ),
    (
        "Direct MLP",
        "direct_residual_mlp"
    ),
    (
        "Teacher",
        "surrogate_optimized_teacher"
    )
]

changes = []

for label, method in controls:

    if method is None:
        value = float(
            macro[random_cols].mean()
        )
    else:
        value = float(
            macro[method]
        )

    changes.append(
        value - baseline
    )

x = np.arange(5)

b.bar(
    x,
    changes,
    width=0.67,
    color=[
        LILAC,
        LILAC,
        GREY,
        VIOLET,
        CHARCOAL
    ],
    zorder=3
)

b.axhline(
    0,
    color=CHARCOAL,
    linewidth=0.85
)

horizontal_ticks(
    b,
    x,
    [
        "Shuffled",
        "Mean\ncontrol",
        "Random\nmean",
        "Direct\nMLP",
        "Teacher"
    ],
    fontsize=8
)

b.set_ylabel(
    "Δ ChEMBL37 unique Tier-3 (pp)"
)

for i, value in enumerate(changes):

    offset = (
        0.016
        if value >= 0
        else -0.035
    )

    b.text(
        i,
        value + offset,
        f"{value:+.3f}",
        ha="center",
        fontsize=7.9,
        fontweight="normal"
    )

b.set_ylim(-0.075, 0.41)

decorate(
    b,
    "d",
    "External comparisons relative to baseline"
)


export(
    fig,
    5,
    """Figure 5. Domain-adapted oxygen/sulfur
heterocyclic generation; these are not zero-shot
aza-to-O/S transfer results. (a,b) Changes in
target-specific unique strict Tier-3 yield
relative to baseline in ZINC and scaffold-disjoint
ChEMBL37. (c) Student differences from the mean
of three norm-matched random latent controls.
(d) Aggregate ChEMBL37 differences relative to
baseline. The ChEMBL37 MLP-baseline difference
is +0.210 percentage points; the difference
relative to mean random controls is +0.069
percentage points. Exploratory tests do not
establish robust superiority over random controls."""
)


# ================================================================
# 9. PROVENANCE AND SCIENTIFIC LIMITATIONS
# ================================================================

notes = """DATA AND REPORTING LIMITATIONS

FIGURE 2
- Ten aza motif target conditions overlap.
- Unique products and scaffolds are counted within target.
- Figure 2c Azole annotation is displaced only visually.
- The underlying Azole coordinates remain unchanged.

FIGURE 3
- Teacher endpoint RMSE is zero by definition.
- Latent recovery comes from a separate evaluation.
- The recovery-vs-yield scatter is descriptive, not causal.
- Summed scaffold counts are not globally deduplicated.

FIGURE 4
- Module 25 scaling uses ten targets and seed 42.
- Four measured budgets: 1000, 2500, 5000, 10000.
- Fits describe only this observed budget range.
- Panels b/c use a separate 50k evaluation protocol.
- Three seeds are sampling replicates, not retrainings.
- Offline model training and distillation costs excluded.
- Online methods have different optimization protocols.

FIGURE 5
- O/S chemistry is domain adapted, not zero-shot transfer.
- External improvements over random controls are inconclusive.

All plotted numerical data come from source CSVs on Google Drive.
See SOURCE_FILES_READ.txt for the precise paths.
"""

(
    OUT / "DATA_PROVENANCE_AND_LIMITATIONS.txt"
).write_text(
    notes,
    encoding="utf-8"
)


# ================================================================
# 10. FOUR-FIGURE CONTACT SHEET
# ================================================================

try:
    from PIL import Image as PILImage

    tiles = []

    for number in range(2, 6):

        image = PILImage.open(
            OUT / f"Fig{number:02d}.png"
        ).convert("RGB")

        image.thumbnail(
            (1300, 930)
        )

        tile = PILImage.new(
            "RGB",
            (1340, 970),
            "white"
        )

        tile.paste(
            image,
            (
                (1340 - image.width) // 2,
                (970 - image.height) // 2
            )
        )

        tiles.append(tile)

    sheet = PILImage.new(
        "RGB",
        (2680, 1940),
        "white"
    )

    for i, tile in enumerate(tiles):

        sheet.paste(
            tile,
            (
                (i % 2) * 1340,
                (i // 2) * 970
            )
        )

    sheet.save(
        OUT / "All_Figures_Contact_Sheet.png"
    )

    if SHOW_INLINE:
        display(
            Image(
                filename=str(
                    OUT / "All_Figures_Contact_Sheet.png"
                )
            )
        )

except ImportError:
    print(
        "Pillow unavailable; all four individual "
        "figures have still been saved."
    )


# ================================================================
# 11. FINAL OUTPUT
# ================================================================

print("\n" + "=" * 60)
print("FIGURES 2–5 COMPLETED")
print("=" * 60)

for number in range(2, 6):
    print(
        f"Figure {number}: "
        f"Fig{number:02d}.png / "
        f"Fig{number:02d}.pdf / "
        f"Fig{number:02d}.svg"
    )

print("\nAll outputs saved to Google Drive:")
print(OUT)
