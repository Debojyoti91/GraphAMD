
# ================================================================
# FINAL MANUSCRIPT FIGURE 4
#
# a. Distinct qualified molecular yield
# b. Computational productivity
# c. Maximum source-set Tanimoto similarity (ECDF)
# d. Synthetic accessibility score (ECDF)
#
# All results obtained directly from experimental archives.
# No retraining, new generation, or simulated data.
# ================================================================

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
from google.colab import drive, files

drive.mount("/content/drive")

# ================================================================
# 1. PATHS
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

MODULE30 = (
    ROOT
    / "MULTIMOTIF_MODULE30_FINAL_VALIDATION_V1"
)

CHEMISTRY_DIR = (
    MODULE30
    / "30B_CHEMICAL_QUALITY"
)

MODULE29G = (
    ROOT
    / "MULTIMOTIF_MODULE29G_A100_SCALING_V1"
    / "seed_20261215"
)

PREVIOUS_FIGURES = (
    ROOT
    / "MANUSCRIPT_FIGURES_SIMPLIFIED"
)

OUT = ROOT / "MANUSCRIPT_FIGURE4_FINAL"

OUT.mkdir(
    parents=True,
    exist_ok=True
)

BUDGET = 2500

CHEMISTRY_FILE = (
    CHEMISTRY_DIR
    / "QUALIFIED_MOLECULE_CHEMISTRY.csv.gz"
)

SUMMARY_FILE = (
    CHEMISTRY_DIR
    / "OVERALL_CHEMICAL_SUMMARY.csv"
)

BENCHMARK_FILE = (
    PREVIOUS_FIGURES
    / "Figure4_common_budget_source.csv"
)

GRAPHDIT_FILE = (
    MODULE29G
    / "MODULE29G_SCALING_REPORT.json"
)

REPORT_FILE = (
    MODULE30
    / "MODULE30_FINAL_SCIENTIFIC_REPORT.json"
)

for path in [
    CHEMISTRY_FILE,
    SUMMARY_FILE,
    BENCHMARK_FILE,
    GRAPHDIT_FILE,
    REPORT_FILE,
]:

    assert path.is_file(), (
        f"Missing source file: {path}"
    )

print("=" * 75)
print("FINAL FIGURE 4 — EXPERIMENTAL DATA")
print("=" * 75)

# ================================================================
# 2. VERIFY MODULE 30 COMPLETION
# ================================================================

report = json.loads(
    REPORT_FILE.read_text()
)

assert report["status"] == "COMPLETE"

assert len(
    report["completed_modules"]
) == 6

print("Module 30 completion: PASS")

# ================================================================
# 3. LOAD ACTUAL MOLECULAR CHEMISTRY
# ================================================================

chemistry = pd.read_csv(
    CHEMISTRY_FILE,
    low_memory=False,
)

# Use independently audited qualification.
# Do not count original and audited rows twice.

q = chemistry[
    chemistry.qualification_definition
    == "audited"
].copy()

METHODS = [
    "CVAE_MLP",
    "Graph_DiT",
]

assert set(q.method) == set(METHODS)

assert len(q) == 13481

assert (
    q.chemistry_smiles.nunique()
    == 12352
)

assert not q.duplicated([
    "method",
    "requested_motif",
    "chemistry_smiles",
]).any()

assert q.max_source_tanimoto.between(
    0, 1
).all()

assert q.SA_score.between(
    1, 10
).all()

assert (
    q.source_reference_size == 93814
).all()

# ================================================================
# 4. INDEPENDENTLY VERIFY CHEMICAL RESULTS
# ================================================================

summary = pd.read_csv(
    SUMMARY_FILE
)

summary = summary[
    (summary.definition == "audited")
    & (summary.scope == "all_ten")
].set_index("method")

expected_counts = {
    "CVAE_MLP": 6737,
    "Graph_DiT": 6744,
}

for method in METHODS:

    g = q[q.method == method]

    assert len(g) == (
        expected_counts[method]
    )

    assert len(g) == (
        summary.loc[
            method,
            "distinct_qualified",
        ]
    )

    assert np.isclose(
        g.max_source_tanimoto.median(),
        summary.loc[
            method,
            "median_max_source_tanimoto",
        ],
    )

    assert np.isclose(
        g.SA_score.median(),
        summary.loc[
            method,
            "median_SA",
        ],
    )

    print(
        "\nMethod:", method,
        "\nQualified molecules:", len(g),
        "\nMedian maximum Tanimoto:",
        round(
            g.max_source_tanimoto.median(),
            6,
        ),
        "\nMedian SA:",
        round(
            g.SA_score.median(),
            6,
        ),
    )

print("\nMolecular chemistry verification: PASS")

# ================================================================
# 5. LOAD THE THREE-METHOD BENCHMARK
#
# Retain the two original paired protocols.
# Do not imply a single three-way matched experiment.
# ================================================================

comparison = pd.read_csv(
    BENCHMARK_FILE
)

assert comparison.budget_per_request.nunique() == 1

assert comparison.budget_per_request.iloc[0] == (
    BUDGET
)

order = [
    ("REINVENT4", "CVAE_MLP"),
    ("REINVENT4", "REINVENT4"),
    ("Graph DiT", "CVAE_MLP"),
    ("Graph DiT", "Graph_DiT"),
]

comparison = comparison.set_index([
    "benchmark",
    "method",
]).loc[order].reset_index()

# ================================================================
# 6. VERIFY GRAPH DiT BENCHMARK AGAINST ORIGINAL REPORT
# ================================================================

graphdit_report = json.loads(
    GRAPHDIT_FILE.read_text()
)

a100 = pd.DataFrame(
    graphdit_report["summary"]
)

a100 = a100[
    a100.attempts_per_motif == BUDGET
].set_index("method")

assert len(a100) == 2

for method in METHODS:

    row = comparison[
        (comparison.benchmark == "Graph DiT")
        & (comparison.method == method)
    ].iloc[0]

    assert np.isclose(
        row.qualified_yield_pct,
        a100.loc[
            method,
            "distinct_qualified_yield_pct",
        ],
    )

    assert np.isclose(
        row.qualified_per_online_minute,
        a100.loc[
            method,
            "qualified_per_minute_generation",
        ],
    )

    assert a100.loc[
        method,
        "distinct_qualified",
    ] == expected_counts[method]

# The historical CSV column name is ambiguous.
# Panel b uses generation/readout-only productivity,
# NOT screening-inclusive productivity.

comparison = comparison.rename(columns={
    "qualified_per_online_minute":
        "qualified_per_generation_readout_minute"
})

print("\nOriginal benchmark verification: PASS")

print(
    comparison.to_string(index=False)
)

# ================================================================
# 7. ORIGINAL MANUSCRIPT COLOR THEME
# ================================================================

PLUM = "#55475F"
GRAY = "#A7A4AD"
LAV = "#C1B6CB"
INK = "#303039"
GRID = "#ECEAEE"

COLORS = {
    "CVAE_MLP": PLUM,
    "REINVENT4": GRAY,
    "Graph_DiT": LAV,
}

LABELS = {
    "CVAE_MLP": "CVAE–MLP",
    "REINVENT4": "REINVENT4",
    "Graph_DiT": "Graph DiT",
}

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 8,

    "axes.titlesize": 8.8,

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

# ================================================================
# 8. FIGURE LAYOUT
# ================================================================

fig, axs = plt.subplots(

    2, 2,

    figsize=(7.35, 5.55),

    facecolor="white",

)

fig.subplots_adjust(

    left=0.125,

    right=0.98,

    bottom=0.10,

    top=0.89,

    wspace=0.36,

    hspace=0.48,

)

a, b, c, d = axs.ravel()


def style_axis(
    ax,
    letter,
    title,
    ylabel,
):

    ax.set_title(

        f"{letter}   {title}",

        loc="left",

        fontweight="normal",

        pad=7,

    )

    ax.set_ylabel(ylabel)

    ax.set_axisbelow(True)

    ax.grid(

        axis="y",

        color=GRID,

        linewidth=0.55,

    )

    ax.tick_params(

        axis="both",

        width=0.65,

        length=3,

        color="#77737D",

    )


# ================================================================
# PANEL a
# QUALIFIED MOLECULAR YIELD
# ================================================================

style_axis(

    a,

    "a",

    "Qualified molecular yield",

    "Distinct qualified yield (%)",

)

positions = [
    0.00,
    0.72,
    2.02,
    2.74,
]

bar_colors = [
    PLUM,
    GRAY,
    PLUM,
    LAV,
]

a.bar(

    positions,

    comparison.qualified_yield_pct,

    width=0.61,

    color=bar_colors,

    edgecolor="none",

    zorder=3,

)

a.set_xticks(

    [0.36, 2.38],

    [
        "REINVENT4\nbenchmark",
        "Graph DiT\nbenchmark",
    ],

)

a.set_xlim(-0.5, 3.24)

a.set_ylim(0, 40)

a.set_yticks(
    [0, 10, 20, 30, 40]
)

# ================================================================
# PANEL b
# GENERATION/READOUT PRODUCTIVITY
# ================================================================

style_axis(

    b,

    "b",

    "Chemical productivity",

    "Qualified molecules per min",

)

b.bar(

    positions,

    comparison[
        "qualified_per_generation_readout_minute"
    ],

    width=0.61,

    color=bar_colors,

    edgecolor="none",

    zorder=3,

)

b.set_xticks(

    [0.36, 2.38],

    [
        "REINVENT4\nbenchmark",
        "Graph DiT\nbenchmark",
    ],

)

b.set_xlim(-0.5, 3.24)

b.set_ylim(0, 3200)

b.set_yticks(
    [0, 1000, 2000, 3000]
)

b.yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.0f}")
)

# ================================================================
# EMPIRICAL CUMULATIVE DISTRIBUTION FUNCTION
#
# Uses every request-wise distinct qualified molecule.
# No fitted distribution, smoothing, or interpolation.
# ================================================================

def plot_ecdf(

    ax,

    values,

    color,

    limits,

):

    values = np.asarray(
        values,
        dtype=float,
    )

    assert np.isfinite(
        values
    ).all()

    values = np.sort(values)

    assert len(values) > 0

    cumulative = (

        100.0

        * np.arange(
            1,
            len(values) + 1,
        )

        / len(values)

    )

    x = np.concatenate([

        [limits[0]],

        values,

        [limits[1]],

    ])

    y = np.concatenate([

        [0.0],

        cumulative,

        [100.0],

    ])

    ax.step(

        x,

        y,

        where="post",

        color=color,

        linewidth=1.65,

        solid_capstyle="round",

        zorder=3,

    )

    return pd.DataFrame({

        "value": values,

        "cumulative_percentage": cumulative,

    })


# ================================================================
# PANEL c
# MAXIMUM SOURCE-SET TANIMOTO SIMILARITY
# ================================================================

style_axis(

    c,

    "c",

    "Nearest-source similarity",

    "Cumulative fraction (%)",

)

similarity_curves = []

for method in METHODS:

    values = q.loc[

        q.method == method,

        "max_source_tanimoto",

    ].to_numpy()

    curve = plot_ecdf(

        c,

        values,

        COLORS[method],

        limits=(0, 1),

    )

    curve["method"] = method

    similarity_curves.append(
        curve
    )

c.set_xlabel(
    "Maximum Tanimoto similarity"
)

c.set_xlim(0, 1)

c.set_ylim(0, 102)

c.set_xticks([
    0,
    0.2,
    0.4,
    0.6,
    0.8,
    1.0,
])

c.set_yticks([
    0,
    25,
    50,
    75,
    100,
])

# ================================================================
# PANEL d
# SYNTHETIC ACCESSIBILITY SCORE
# ================================================================

style_axis(

    d,

    "d",

    "Synthetic accessibility",

    "Cumulative fraction (%)",

)

sa_curves = []

for method in METHODS:

    values = q.loc[

        q.method == method,

        "SA_score",

    ].to_numpy()

    curve = plot_ecdf(

        d,

        values,

        COLORS[method],

        limits=(1, 10),

    )

    curve["method"] = method

    sa_curves.append(
        curve
    )

d.set_xlabel(
    "SA score"
)

d.set_xlim(1, 10)

d.set_ylim(0, 102)

d.set_xticks([
    1,
    3,
    5,
    7,
    9,
])

d.set_yticks([
    0,
    25,
    50,
    75,
    100,
])

# ================================================================
# 9. SINGLE SHARED LEGEND
#
# No repeated legends.
# No numerical annotations on bars.
# No speedup multipliers.
# No explanatory paragraphs inside panels.
# ================================================================

fig.legend(

    handles=[

        Patch(
            facecolor=PLUM,
            edgecolor="none",
            label="CVAE–MLP",
        ),

        Patch(
            facecolor=GRAY,
            edgecolor="none",
            label="REINVENT4",
        ),

        Patch(
            facecolor=LAV,
            edgecolor="none",
            label="Graph DiT",
        ),

    ],

    loc="upper center",

    bbox_to_anchor=(0.5, 0.995),

    ncol=3,

    columnspacing=2,

    handlelength=1.5,

    frameon=False,

)

# ================================================================
# 10. SAVE PUBLICATION-QUALITY FIGURE
# ================================================================

for ext in [
    "png",
    "pdf",
    "svg",
    "tiff",
]:

    output_file = (
        OUT / f"Figure4_Final.{ext}"
    )

    fig.savefig(

        output_file,

        dpi=600,

        facecolor="white",

    )

    print("Saved:", output_file)

plt.show()

plt.close(fig)

# ================================================================
# 11. SAVE EXACT FIGURE SOURCE DATA
# ================================================================

comparison.to_csv(

    OUT / "Figure4_Panels_AB_Source.csv",

    index=False,

)

q[[
    "method",
    "requested_motif",
    "chemistry_smiles",
    "max_source_tanimoto",
    "nearest_source_smiles",
    "SA_score",
    "qed",
    "source_scaffold_novel",
    "secondary_chemistry_pass",
]].to_csv(

    OUT / "Figure4_Panels_CD_Source.csv.gz",

    index=False,

    compression="gzip",

)

pd.concat(

    similarity_curves,

    ignore_index=True,

).to_csv(

    OUT / "Figure4c_Tanimoto_ECDF.csv",

    index=False,

)

pd.concat(

    sa_curves,

    ignore_index=True,

).to_csv(

    OUT / "Figure4d_SA_ECDF.csv",

    index=False,

)

# ================================================================
# 12. SAVE NUMERICAL VERIFICATION
# ================================================================

verification = []

for method in METHODS:

    g = q[
        q.method == method
    ]

    verification.append({

        "method": method,

        "qualified_molecules":
            len(g),

        "median_max_source_tanimoto":
            g.max_source_tanimoto.median(),

        "mean_max_source_tanimoto":
            g.max_source_tanimoto.mean(),

        "tanimoto_Q25":
            g.max_source_tanimoto.quantile(0.25),

        "tanimoto_Q75":
            g.max_source_tanimoto.quantile(0.75),

        "median_SA":
            g.SA_score.median(),

        "mean_SA":
            g.SA_score.mean(),

        "SA_Q25":
            g.SA_score.quantile(0.25),

        "SA_Q75":
            g.SA_score.quantile(0.75),

    })

verification = pd.DataFrame(
    verification
)

verification.to_csv(

    OUT / "Figure4_Verified_Statistics.csv",

    index=False,

)

# ================================================================
# 13. CAPTION — MATCHES FINAL MANUSCRIPT
# ================================================================

caption = (
    "Fig. 4 | Computational productivity and chemical "
    "characteristics of drug-like candidate generation. "
    "a,b, Distinct qualified yield and generation/readout-"
    "time-normalized output at 2,500 calls or attempts "
    "per request, with CVAE–MLP measured separately in "
    "each protocol. Timing excludes offline training "
    "and separate final screening; REINVENT4 adaptation "
    "and oracle calls are included. "
    "c,d, Empirical cumulative distributions of maximum "
    "source-set Morgan-fingerprint Tanimoto similarity "
    "and synthetic accessibility (SA) score for the "
    "6,737 CVAE–MLP and 6,744 Graph DiT request-wise "
    "qualified identities. Lower similarity and SA "
    "indicate greater fingerprint distance and lower "
    "estimated synthetic complexity, respectively. "
    "See Supplementary Figs. S17–S18 for runtime "
    "and secondary-screening details."
)

(
    OUT / "Figure4_Caption.txt"
).write_text(

    caption,

    encoding="utf-8",

)

# ================================================================
# 14. PROVENANCE AUDIT
# ================================================================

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


audit = {

    "figure": 4,

    "budget_per_request": BUDGET,

    "source_reference_size": 93814,

    "CVAE_MLP_qualified": 6737,

    "Graph_DiT_qualified": 6744,

    "globally_distinct_identities": 12352,

    "request_wise_qualified_entries": 13481,

    "fingerprint_radius": 2,

    "fingerprint_bits": 2048,

    "fingerprint_chirality": False,

    "similarity_reference_subsampled": False,

    "qualification_definition": "audited",

    "productivity_timing":
        "Generation/readout only; separate final "
        "screening excluded.",

    "benchmark_protocols_pooled": False,

    "new_molecules_generated": False,

    "model_retraining_performed": False,

    "source_files": {

        str(path): sha256_file(path)

        for path in [

            CHEMISTRY_FILE,

            SUMMARY_FILE,

            BENCHMARK_FILE,

            GRAPHDIT_FILE,

            REPORT_FILE,

        ]

    },

}

(
    OUT / "Figure4_Provenance.json"
).write_text(

    json.dumps(
        audit,
        indent=2,
    ),

    encoding="utf-8",

)

# ================================================================
# 15. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 75)

print("FIGURE 4 — COMPLETE")

print("=" * 75)

print(
    "\nBenchmark data:\n"
)

print(
    comparison.to_string(index=False)
)

print(
    "\nVerified chemical statistics:\n"
)

print(
    verification.to_string(index=False)
)

print(
    "\nOutput directory:",
    OUT,
)

print(
    "\nAll molecular distributions are empirical."
)

print(
    "No original experimental data modified."
)

print(
    "No retraining or new molecular generation."
)

files.download(
    str(OUT / "Figure4_Final.png")
)
