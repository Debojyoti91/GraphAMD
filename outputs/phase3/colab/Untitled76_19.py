# ================================================================
# FINAL SIMPLIFIED MANUSCRIPT FIGURES 4 AND 5
# No retraining or new molecular generation
# ================================================================

import sys
import json
import hashlib
import subprocess
import importlib.util

from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
from google.colab import drive, files
from IPython.display import display, Image

drive.mount("/content/drive")

if importlib.util.find_spec("rdkit") is None:
    subprocess.check_call([
        sys.executable, "-m", "pip",
        "install", "-q", "rdkit"
    ])

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

# ================================================================
# CONFIGURATION
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

OUT = ROOT / "MANUSCRIPT_FIGURES_SIMPLIFIED"
OUT.mkdir(parents=True, exist_ok=True)

REPORT = (
    ROOT
    / "MULTIMOTIF_MODULE29G_A100_SCALING_V1"
    / "seed_20261215"
    / "MODULE29G_SCALING_REPORT.json"
)

MODULE27_OVERRIDE = None

assert ROOT.is_dir()
assert REPORT.is_file()

PLUM = "#55475F"
GRAY = "#A7A4AD"
LAV = "#C1B6CB"
MAUVE = "#9F8296"
CHAR = "#4D4B54"
INK = "#303039"
GRID = "#ECEAEE"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#77737D",
    "axes.labelcolor": INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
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

METHODS = [
    "A_frozen_CVAE",
    "B_residual_FiLM",
    "C_nearest_prototype",
    "D_prototype_residual_FiLM",
]

METHOD_LABELS = [
    "Frozen\nCVAE",
    "Residual\n+ FiLM",
    "Prototype\nretrieval",
    "Prototype\n+ FiLM",
]

# ================================================================
# PLOTTING UTILITIES
# ================================================================

def style(ax, letter, title, ylabel=None):

    ax.set_title(
        f"{letter}   {title}",
        loc="left",
        fontweight="normal",
        pad=8,
    )

    if ylabel:
        ax.set_ylabel(ylabel)

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        color=GRID,
        linewidth=0.55,
    )


def save_figure(fig, name):

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=600,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.06,
        )

    plt.close(fig)

    display(
        Image(
            filename=str(OUT / f"{name}.png"),
            width=1000,
        )
    )

    print("Saved:", name)


def budget_axis(ax, budgets):

    ax.set_xticks(budgets)

    ax.xaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    ax.set_xlabel("Attempts per request")


# ================================================================
# FIGURE 4 — THREE GENERATIVE METHODS
#
# Original REINVENT4 measurements:
# Supplementary Table S17.
#
# New Graph DiT measurements:
# Completed Module 29G report.
# ================================================================

historical = pd.DataFrame({

    "budget": [
        1000, 2500, 5000, 10000
    ],

    "cvae_time": [
        7.483, 16.014, 30.031, 56.169
    ],

    "reinvent_time": [
        43.724, 86.628, 158.986, 304.191
    ],

    "cvae_yield_per_1000": [
        292.80, 278.88, 264.24, 235.71
    ],

    "reinvent_yield_per_1000": [
        249.80, 363.28, 513.74, 673.92
    ],

})

report = json.loads(REPORT.read_text())

design = report["design"]

assert "A100" in design["gpu"]
assert design["batch_size"] == 100
assert design["graphdit_epoch"] == 60
assert design["graphdit_diffusion_steps"] == 500

a100 = pd.DataFrame(report["summary"])

assert set(a100.method) == {
    "CVAE_MLP", "Graph_DiT"
}

assert not a100.duplicated([
    "method", "attempts_per_motif"
]).any()

assert np.allclose(
    a100.distinct_qualified_yield_pct,
    100 * a100.distinct_qualified
    / a100.total_attempts,
)

assert (
    a100.total_attempts
    == 10 * a100.attempts_per_motif
).all()

for budget, group in a100.groupby(
    "attempts_per_motif"
):
    assert len(group) == 2

budgets = sorted(
    a100.attempts_per_motif.unique()
)

common_budget = max(
    set(budgets)
    & set(historical.budget)
)

print("Common comparison budget:", common_budget)

old = historical.set_index(
    "budget"
).loc[common_budget]

new = a100[
    a100.attempts_per_motif == common_budget
].set_index("method")


def get_series(method, column):

    return (
        a100[a100.method == method]
        .set_index("attempts_per_motif")
        .loc[budgets, column]
        .to_numpy()
    )


# Common-budget qualification percentages.

yield_values = [
    old.cvae_yield_per_1000 / 10,
    old.reinvent_yield_per_1000 / 10,
    new.loc[
        "CVAE_MLP",
        "distinct_qualified_yield_pct"
    ],
    new.loc[
        "Graph_DiT",
        "distinct_qualified_yield_pct"
    ],
]

# Online productivity using the original
# generation/readout timing boundaries.
#
# REINVENT includes adaptation/oracle calls.
# External final chemical screening time is excluded.
# Graph DiT end-to-end metrics remain in the SI.

productivity_values = [

    60 * common_budget
    * old.cvae_yield_per_1000
    / 1000 / old.cvae_time,

    60 * common_budget
    * old.reinvent_yield_per_1000
    / 1000 / old.reinvent_time,

    new.loc[
        "CVAE_MLP",
        "qualified_per_minute_generation"
    ],

    new.loc[
        "Graph_DiT",
        "qualified_per_minute_generation"
    ],

]

# ================================================================
# MAIN FIGURE 4
# ================================================================

fig, axs = plt.subplots(
    2, 2,
    figsize=(7.35, 5.65),
)

fig.subplots_adjust(
    left=0.10,
    right=0.98,
    bottom=0.10,
    top=0.88,
    wspace=0.36,
    hspace=0.52,
)

a, b, c, d = axs.ravel()

# ------------------------------------------------
# a. Original REINVENT4 timing benchmark
# ------------------------------------------------

style(
    a, "a",
    "REINVENT4 benchmark",
    "Generation/readout time (s)",
)

a.plot(
    historical.budget,
    historical.cvae_time,
    color=PLUM,
    marker="o",
    markersize=4,
    linewidth=1.4,
)

a.plot(
    historical.budget,
    historical.reinvent_time,
    color=GRAY,
    marker="s",
    markersize=4,
    linewidth=1.4,
)

budget_axis(a, historical.budget)
a.set_ylim(bottom=0)

# ------------------------------------------------
# b. Matched A100 Graph DiT timing
# ------------------------------------------------

style(
    b, "b",
    "Graph DiT benchmark",
    "Generation/readout time (s)",
)

for method, color, marker in [
    ("CVAE_MLP", PLUM, "o"),
    ("Graph_DiT", LAV, "s"),
]:

    b.plot(
        budgets,
        get_series(
            method,
            "mean_generation_seconds_per_motif"
        ),
        color=color,
        marker=marker,
        markersize=4,
        linewidth=1.4,
    )

budget_axis(b, budgets)
b.set_ylim(bottom=0)

# ------------------------------------------------
# c and d. Three-method comparisons
#
# CVAE appears twice because it has two
# independently measured benchmark protocols.
# ------------------------------------------------

positions = [0, 0.75, 2.1, 2.85]

bar_colors = [
    PLUM, GRAY, PLUM, LAV
]

for ax, letter, title, ylabel, values in [

    (
        c, "c",
        "Qualified molecular yield",
        "Distinct qualified yield (%)",
        yield_values,
    ),

    (
        d, "d",
        "Chemical productivity",
        "Distinct qualified molecules/min",
        productivity_values,
    ),

]:

    style(
        ax, letter, title, ylabel
    )

    ax.bar(
        positions,
        values,
        color=bar_colors,
        width=0.62,
        edgecolor="none",
        zorder=3,
    )

    ax.set_xticks(
        [0.375, 2.475],
        [
            "REINVENT4\nbenchmark",
            "Graph DiT\nbenchmark",
        ],
    )

    ax.set_ylim(
        0, max(values) * 1.16
    )

    ax.set_xlim(-0.5, 3.35)

    ax.yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

# One shared legend.
# No individual numerical annotations.
# No speedup factors inside panels.

fig.legend(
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
    bbox_to_anchor=(0.5, 0.995),
    ncol=3,
    columnspacing=2,
    handlelength=1.5,
)

save_figure(
    fig, "Figure_4_Final"
)

# Save exact plotting inputs.

historical.to_csv(
    OUT / "Figure4_REINVENT4_source.csv",
    index=False,
)

a100.to_csv(
    OUT / "Figure4_GraphDiT_source.csv",
    index=False,
)

comparison = pd.DataFrame({
    "benchmark": [
        "REINVENT4",
        "REINVENT4",
        "Graph DiT",
        "Graph DiT",
    ],
    "method": [
        "CVAE_MLP",
        "REINVENT4",
        "CVAE_MLP",
        "Graph_DiT",
    ],
    "budget_per_request": common_budget,
    "qualified_yield_pct": yield_values,
    "qualified_per_online_minute":
        productivity_values,
})

comparison.to_csv(
    OUT / "Figure4_common_budget_source.csv",
    index=False,
)

print(comparison.to_string(index=False))

# ================================================================
# FIGURE 5 — ACTUAL COMMON-ORIGIN MOLECULES
# ================================================================

def boolean_column(series):

    result = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "1.0": True,
            "0.0": False,
        })
    )

    assert result.notna().all()

    return result.astype(bool)


def verify_archive(path):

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
    }

    assert required <= set(df.columns)
    assert len(df) == 20000
    assert set(df.method) == set(METHODS)

    for column in [
        "hit",
        "valid",
        "source_absent",
        "donor_bank_novel",
        "selected_donor_match",
    ]:

        df[column] = boolean_column(
            df[column]
        )

    assert df.anchor_id.nunique() == 500

    assert not df.duplicated([
        "method",
        "anchor_id",
        "motif_idx",
    ]).any()

    assert (
        df.groupby([
            "method", "anchor_id"
        ]).size() == 10
    ).all()

    assert (
        df.groupby("method").size() == 5000
    ).all()

    assert not (
        df.hit & ~df.valid
    ).any()

    # Verify the original reported results.

    expected_raw = [
        18.50, 31.92, 100.0, 90.30
    ]

    expected_novel = [
        15.26, 21.54, 0.0, 4.40
    ]

    summary = []

    for i, method in enumerate(METHODS):

        g = df[df.method == method]

        raw = 100 * g.hit.mean()

        novel = 100 * (
            g.hit & g.donor_bank_novel
        ).mean()

        absent = g[g.source_absent]

        absent_rate = (
            100 * absent.hit.mean()
        )

        assert np.isclose(
            raw, expected_raw[i]
        )

        assert np.isclose(
            novel, expected_novel[i]
        )

        summary.append({
            "method": method,
            "raw": raw,
            "novel": novel,
            "absent": absent_rate,
        })

    summary = pd.DataFrame(summary)

    assert np.isclose(
        summary.absent.iloc[0],
        1.5221,
        atol=0.001,
    )

    assert np.isclose(
        summary.absent.iloc[1],
        22.4886,
        atol=0.001,
    )

    # Identify all successful prototype-assisted
    # anchors with ten distinct molecular outputs.

    D = df[
        df.method == METHODS[-1]
    ]

    successful = D[D.hit]

    coverage = successful.groupby(
        "anchor_id"
    ).agg(
        hits=("motif_idx", "nunique"),
        distinct=("smiles", "nunique"),
        novel=("donor_bank_novel", "sum"),
    )

    assert int(
        (coverage.hits == 10).sum()
    ) == 185

    eligible = coverage[
        (coverage.hits == 10)
        & (coverage.distinct == 10)
    ]

    assert len(eligible) == 35

    return df, summary, eligible


# ================================================================
# LOCATE ORIGINAL EXPERIMENTAL ARCHIVE
# ================================================================

if MODULE27_OVERRIDE:

    candidates = [
        Path(MODULE27_OVERRIDE)
    ]

else:

    candidates = sorted({
        path

        for folder in ROOT.glob("*MODULE27*")
        if folder.is_dir()

        for path in folder.rglob(
            "ALL_ATTEMPTS.csv.gz"
        )
    })

verified = []

for path in candidates:

    try:

        df, summary, eligible = (
            verify_archive(path)
        )

        verified.append(
            (path, df, summary, eligible)
        )

        print("Verified archive:", path)

    except (
        AssertionError,
        KeyError,
        ValueError,
        OSError,
    ) as exc:

        print(
            "Rejected archive:",
            path,
            repr(exc),
        )

assert len(verified) == 1, (
    "Exactly one original Module 27 archive "
    "must pass verification. Set MODULE27_OVERRIDE "
    "to the exact archive path if necessary."
)

archive_path, df, summary, eligible = (
    verified[0]
)

# ================================================================
# SELECT ONE REAL COMMON ORIGIN
#
# Maximize donor-novel outputs among the 35
# eligible anchors. Break ties by anchor ID.
# ================================================================

selected = (
    eligible.reset_index()
    .sort_values(
        ["novel", "anchor_id"],
        ascending=[False, True],
    )
    .iloc[0]
)

anchor_id = selected.anchor_id

example = df[
    (df.method == METHODS[-1])
    & (df.anchor_id == anchor_id)
].sort_values(
    "motif_idx"
).copy()

assert len(example) == 10
assert example.hit.all()
assert example.valid.all()
assert example.smiles.nunique() == 10
assert example.source_smiles.nunique() == 1
assert example.motif.tolist() == MOTIFS

example.to_csv(
    OUT / "Figure5_actual_molecular_structures.csv",
    index=False,
)

summary.to_csv(
    OUT / "Figure5_quantitative_source.csv",
    index=False,
)

print("Selected anchor:", anchor_id)

print(
    "Donor-novel structures:",
    int(example.donor_bank_novel.sum()),
    "/10",
)

# ================================================================
# RDKit MOLECULAR DEPICTIONS
# ================================================================

def draw_molecule(
    ax,
    smiles,
    label,
    status=None,
):

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None, (
        f"Unparseable archived SMILES: {smiles}"
    )

    rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DCairo(
        1000, 720
    )

    opts = drawer.drawOptions()

    opts.bondLineWidth = 2.4
    opts.padding = 0.08

    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    image = plt.imread(
        BytesIO(drawer.GetDrawingText()),
        format="png",
    )

    ax.imshow(image)
    ax.set_axis_off()

    ax.set_title(
        label,
        fontsize=7.8,
        fontweight="normal",
        pad=1,
    )

    if status is not None:

        ax.add_patch(
            plt.Rectangle(
                (0.06, 0.01),
                0.88,
                0.045,
                transform=ax.transAxes,
                facecolor=(
                    PLUM if status else LAV
                ),
                edgecolor="none",
                clip_on=False,
            )
        )


# ================================================================
# MAIN FIGURE 5
#
# Two quantitative panels.
# One large actual-molecule panel.
# ================================================================

fig = plt.figure(
    figsize=(7.35, 7.8),
)

gs = fig.add_gridspec(
    2, 2,
    height_ratios=[1, 2.35],
    left=0.10,
    right=0.97,
    top=0.95,
    bottom=0.035,
    wspace=0.38,
    hspace=0.32,
)

a = fig.add_subplot(gs[0, 0])
b = fig.add_subplot(gs[0, 1])

# ------------------------------------------------
# a. Retrieval-free introduction of absent motifs
# ------------------------------------------------

style(
    a, "a",
    "Introduction of absent motifs",
    "Absent-motif success (%)",
)

a.bar(
    [0, 1],
    summary.absent.iloc[:2],
    color=[GRAY, MAUVE],
    width=0.58,
    edgecolor="none",
    zorder=3,
)

a.set_xticks(
    [0, 1],
    [
        "Frozen\nCVAE",
        "Residual\n+ FiLM",
    ],
)

a.set_ylim(0, 28)
a.set_xlim(-0.6, 1.6)

# ------------------------------------------------
# b. Structural control versus novelty
# ------------------------------------------------

style(
    b, "b",
    "Structural access and novelty",
    "Successful attempts (%)",
)

x = np.arange(4)

b.bar(
    x,
    summary.novel,
    width=0.62,
    color=PLUM,
    zorder=3,
)

b.bar(
    x,
    summary.raw - summary.novel,
    width=0.62,
    bottom=summary.novel,
    color=LAV,
    zorder=3,
)

b.set_xticks(
    x,
    METHOD_LABELS,
    fontsize=7,
)

b.set_ylim(0, 120)

b.legend(
    handles=[
        Patch(
            facecolor=PLUM,
            label="Donor-novel",
        ),
        Patch(
            facecolor=LAV,
            label="Donor match",
        ),
    ],
    loc="upper center",
    ncol=2,
    fontsize=7,
)

# ------------------------------------------------
# c. Actual molecular structures
# ------------------------------------------------

molecular_grid = gs[1, :].subgridspec(
    4, 4,
    height_ratios=[0.16, 1, 1, 1],
    hspace=0.20,
    wspace=0.06,
)

header = fig.add_subplot(
    molecular_grid[0, :]
)

header.axis("off")

header.text(
    0, 0.5,
    "c   Molecular structures from one common origin",
    fontsize=8.5,
    va="center",
)

# Original source molecule.

draw_molecule(
    fig.add_subplot(
        molecular_grid[1, 0]
    ),
    example.source_smiles.iloc[0],
    "Source molecule",
)

# Ten actual experimental outputs.

for j, row in enumerate(
    example.itertuples(index=False),
    start=1,
):

    ax = fig.add_subplot(
        molecular_grid[
            1 + j // 4,
            j % 4,
        ]
    )

    draw_molecule(
        ax,
        row.smiles,
        LABELS[int(row.motif_idx)],
        bool(row.donor_bank_novel),
    )

# Compact chemical-novelty legend.

legend_ax = fig.add_subplot(
    molecular_grid[3, 3]
)

legend_ax.axis("off")

legend_ax.legend(
    handles=[
        Patch(
            facecolor=PLUM,
            label="Donor-novel",
        ),
        Patch(
            facecolor=LAV,
            label="Donor match",
        ),
    ],
    loc="center",
    fontsize=7.5,
)

save_figure(
    fig, "Figure_5_Final"
)

# ================================================================
# FIGURE CAPTIONS
# ================================================================

caption4 = (
    "Fig. 4 | Computational performance of "
    "amortized molecular generation. "
    "a,b, Generation/readout time across measured "
    "budgets in the original REINVENT4 and matched "
    "A100 Graph DiT benchmarks, respectively. "
    "c,d, Distinct qualified yield and qualified "
    "molecular productivity at "
    f"{common_budget:,} calls or attempts per request. "
    "CVAE–MLP is measured separately in each benchmark. "
    "Timing excludes offline training and final external "
    "chemical screening; REINVENT4 adaptation and oracle "
    "calls are included. "
    "The two protocols are not pooled."
)

caption5 = (
    "Fig. 5 | Structural controllability and "
    "molecular novelty from common latent origins. "
    "a, Introduction of previously absent motifs "
    "by retrieval-free residual transport and "
    "decoder adaptation. "
    "b, Structural compliance partitioned by "
    "donor-relative novelty across four methods. "
    "c, Original source molecule and ten distinct "
    "motif-matched structures from one selected "
    "prototype-assisted common origin. "
    "The illustrated origin maximizes donor-novel "
    "success among the 35 origins yielding ten "
    "distinct successful molecular identities. "
    "Ties are resolved by anchor ID. "
    "Dark and light purple strips indicate donor-novel "
    "and donor-matching identities, respectively. "
    "Conditions are requested separately."
)

(OUT / "Figure_captions.txt").write_text(
    caption4 + "\n\n" + caption5,
    encoding="utf-8",
)

audit = {
    "common_budget": int(common_budget),
    "molecular_archive": str(archive_path),
    "archive_sha256": hashlib.sha256(
        archive_path.read_bytes()
    ).hexdigest(),
    "selected_anchor": str(anchor_id),
    "eligible_anchors": 35,
    "donor_novel_outputs": int(
        example.donor_bank_novel.sum()
    ),
    "new_molecules_generated": False,
    "retraining_performed": False,
}

(OUT / "Figure_provenance.json").write_text(
    json.dumps(audit, indent=2)
)

# ================================================================
# PACKAGE FINAL FIGURES
# ================================================================

import zipfile

ZIP = (
    OUT.parent
    / "MANUSCRIPT_FIGURES_SIMPLIFIED.zip"
)

with zipfile.ZipFile(
    ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED,
) as archive:

    for path in sorted(OUT.iterdir()):

        if path.is_file():

            archive.write(
                path,
                arcname=path.name,
            )

print("\n" + "=" * 70)
print("FINAL FIGURES COMPLETE")
print("=" * 70)
print("Common comparison budget:", common_budget)
print("Selected molecular origin:", anchor_id)
print("Output directory:", OUT)
print("Package:", ZIP)

files.download(str(ZIP))