
# ================================================================
# FINAL FIGURE 5 — STANDALONE CORRECTION
#
# Actual archived molecular structures
# Simplified manuscript layout
# Same purple-lavender-gray color theme
#
# No notebook history
# No recursive execution
# No retraining
# No new molecular generation
# ================================================================

import sys
import json
import hashlib
import zipfile
import subprocess
import importlib.util

from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch, Rectangle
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
# 1. PATHS
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

OUT = ROOT / "MANUSCRIPT_FIGURES_SIMPLIFIED"

OUT.mkdir(parents=True, exist_ok=True)

ARCHIVE = (
    ROOT
    / "MULTIMOTIF_MODULE27_DECODER_AWARE_TRANSPORT_V1"
    / "run_20261208_092442"
    / "ALL_ATTEMPTS.csv.gz"
)

assert ARCHIVE.is_file(), f"Missing archive: {ARCHIVE}"

print("=" * 75)
print("FINAL FIGURE 5 — ACTUAL MOLECULAR STRUCTURES")
print("=" * 75)

print("Archive:", ARCHIVE)
print("Output:", OUT)

# ================================================================
# 2. MANUSCRIPT COLOR THEME
# ================================================================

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
# 3. LOAD ORIGINAL EXPERIMENTAL DATA
# ================================================================

df = pd.read_csv(
    ARCHIVE,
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

assert required <= set(df.columns), (
    f"Missing columns: {required - set(df.columns)}"
)

assert len(df) == 20000
assert set(df.method) == set(METHODS)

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

    assert result.notna().all(), series.name

    return result.astype(bool)


for col in [
    "hit",
    "valid",
    "source_absent",
    "donor_bank_novel",
    "selected_donor_match",
]:

    df[col] = boolean_column(df[col])

df["motif_idx"] = pd.to_numeric(
    df["motif_idx"],
    errors="raise",
).astype(int)

assert df.anchor_id.nunique() == 500

assert not df.duplicated([
    "method",
    "anchor_id",
    "motif_idx",
]).any()

assert (
    df.groupby("method").size() == 5000
).all()

assert (
    df.groupby([
        "method", "anchor_id"
    ]).size() == 10
).all()

assert not (
    df.hit & ~df.valid
).any()

for i, motif in enumerate(MOTIFS):

    assert set(
        df.loc[df.motif_idx == i, "motif"]
    ) == {motif}

print("\nOriginal archive integrity: PASS")
print("Evaluation attempts:", len(df))
print("Common origins:", df.anchor_id.nunique())

# ================================================================
# 4. REPRODUCE MANUSCRIPT STATISTICS
# ================================================================

expected_raw = [
    18.50, 31.92, 100.0, 90.30
]

expected_novel = [
    15.26, 21.54, 0.0, 4.40
]

summary_rows = []

for i, method in enumerate(METHODS):

    g = df[df.method == method]

    absent = g[g.source_absent]

    raw = 100 * g.hit.mean()

    novel = 100 * (
        g.hit & g.donor_bank_novel
    ).mean()

    absent_success = (
        100 * absent.hit.mean()
    )

    coverage = g[g.hit].groupby(
        "anchor_id"
    ).agg(
        hits=("motif_idx", "nunique"),
        distinct=("smiles", "nunique"),
    )

    assert np.isclose(
        raw, expected_raw[i]
    )

    assert np.isclose(
        novel, expected_novel[i]
    )

    summary_rows.append({
        "method": method,
        "raw_hit_pct": raw,
        "donor_novel_hit_pct": novel,
        "absent_hit_pct": absent_success,
        "all_ten_anchors": int(
            (coverage.hits == 10).sum()
        ),
        "ten_distinct_anchors": int(
            (
                (coverage.hits == 10)
                & (coverage.distinct == 10)
            ).sum()
        ),
    })

summary = pd.DataFrame(summary_rows)

assert np.isclose(
    summary.absent_hit_pct.iloc[0],
    1.5221,
    atol=0.001,
)

assert np.isclose(
    summary.absent_hit_pct.iloc[1],
    22.4886,
    atol=0.001,
)

assert summary.all_ten_anchors.iloc[3] == 185
assert summary.ten_distinct_anchors.iloc[3] == 35

print("\nManuscript statistics: PASS")
print(summary.to_string(index=False))

summary.to_csv(
    OUT / "Figure5_quantitative_source.csv",
    index=False,
)

# ================================================================
# 5. SELECT THE ACTUAL COMMON MOLECULAR ORIGIN
#
# Selection rule:
# Among the 35 origins producing ten distinct
# successful molecules, maximize donor-novel hits.
# Break ties using the smallest anchor ID.
# ================================================================

D = df[
    df.method == METHODS[-1]
].copy()

assert int(D.hit.sum()) == 4515

assert int(
    (D.hit & D.donor_bank_novel).sum()
) == 220

assert int(
    (D.hit & ~D.donor_bank_novel).sum()
) == 4295

coverage = D[D.hit].groupby(
    "anchor_id"
).agg(
    hits=("motif_idx", "nunique"),
    distinct=("smiles", "nunique"),
    donor_novel=("donor_bank_novel", "sum"),
)

eligible = coverage[
    (coverage.hits == 10)
    & (coverage.distinct == 10)
].copy()

assert len(eligible) == 35

eligible = (
    eligible.reset_index()
    .sort_values(
        ["donor_novel", "anchor_id"],
        ascending=[False, True],
        kind="stable",
    )
)

anchor_id = eligible.iloc[0]["anchor_id"]

example = D[
    D.anchor_id == anchor_id
].sort_values("motif_idx").copy()

assert len(example) == 10
assert example.hit.all()
assert example.valid.all()
assert example.smiles.nunique() == 10
assert example.source_smiles.nunique() == 1
assert example.motif.tolist() == MOTIFS

# Independently verify that all archived structures
# are chemically readable and canonically distinct.

def canonical_identity(smiles):

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None, (
        f"Invalid archived SMILES: {smiles}"
    )

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True,
    )

example["verified_canonical_smiles"] = (
    example.smiles.map(canonical_identity)
)

assert (
    example.verified_canonical_smiles.nunique()
    == 10
)

source_smiles = example.source_smiles.iloc[0]

canonical_identity(source_smiles)

n_donor_novel = int(
    example.donor_bank_novel.sum()
)

example.to_csv(
    OUT / "Figure5_actual_molecular_structures.csv",
    index=False,
)

eligible.to_csv(
    OUT / "Figure5_eligible_anchor_inventory.csv",
    index=False,
)

print("\nSelected common origin:", anchor_id)
print("Distinct molecular outputs:", len(example))
print("Donor-novel outputs:", n_donor_novel)

print(
    example[
        [
            "motif",
            "smiles",
            "donor_bank_novel",
            "selected_donor_match",
        ]
    ].to_string(index=False)
)

# ================================================================
# 6. PLOTTING UTILITIES
# ================================================================

def style(ax, letter, title, ylabel):

    ax.set_title(
        f"{letter}   {title}",
        loc="left",
        fontweight="normal",
        pad=8,
    )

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

    print("\nSaved:", name)

    display(
        Image(
            filename=str(OUT / f"{name}.png"),
            width=1000,
        )
    )


# ================================================================
# 7. REAL RDKit MOLECULAR DEPICTIONS
#
# Every structure is drawn from archived SMILES.
# No AI-generated structures or schematic placeholders.
# ================================================================

def draw_molecule(
    ax,
    smiles,
    label,
    novelty=None,
    source=False,
):

    mol = Chem.MolFromSmiles(smiles)

    assert mol is not None

    rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DCairo(
        1200, 850
    )

    opts = drawer.drawOptions()

    opts.bondLineWidth = 2.6
    opts.padding = 0.075

    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    image = plt.imread(
        BytesIO(drawer.GetDrawingText()),
        format="png",
    )

    ax.imshow(
        image,
        interpolation="antialiased",
    )

    ax.set_axis_off()

    ax.set_title(
        label,
        fontsize=8,
        fontweight="normal",
        color=INK,
        pad=2,
    )

    # Use a restrained colored strip to identify
    # donor novelty without repeating text.

    if novelty is not None:

        ax.add_patch(
            Rectangle(
                (0.12, -0.025),
                0.76,
                0.045,
                transform=ax.transAxes,
                facecolor=(
                    PLUM if novelty else LAV
                ),
                edgecolor="none",
                clip_on=False,
            )
        )

    # Distinguish the original source molecule.

    if source:

        ax.add_patch(
            Rectangle(
                (0.015, 0.015),
                0.97,
                0.97,
                transform=ax.transAxes,
                facecolor="none",
                edgecolor=GRAY,
                linewidth=0.8,
                clip_on=False,
            )
        )


# ================================================================
# 8. FIGURE 5 — FINAL MAIN-TEXT LAYOUT
#
# a. Absent-motif access
# b. Structural access and donor novelty
# c. One source molecule and ten actual products
#
# No numerical labels over bars.
# No multiplication factors.
# No explanatory paragraphs inside the figure.
# ================================================================

fig = plt.figure(
    figsize=(7.35, 7.8),
    facecolor="white",
)

gs = fig.add_gridspec(
    2, 2,
    height_ratios=[1, 2.3],
    left=0.10,
    right=0.97,
    top=0.95,
    bottom=0.035,
    wspace=0.38,
    hspace=0.34,
)

a = fig.add_subplot(gs[0, 0])
b = fig.add_subplot(gs[0, 1])

# ------------------------------------------------
# Panel a
# ------------------------------------------------

style(
    a,
    "a",
    "Introduction of absent motifs",
    "Absent-motif success (%)",
)

a.bar(
    [0, 1],
    summary.absent_hit_pct.iloc[:2],
    color=[GRAY, MAUVE],
    width=0.56,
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
a.set_yticks([0, 5, 10, 15, 20, 25])

# ------------------------------------------------
# Panel b
# ------------------------------------------------

style(
    b,
    "b",
    "Structural access and novelty",
    "Successful attempts (%)",
)

x = np.arange(4)

b.bar(
    x,
    summary.donor_novel_hit_pct,
    width=0.62,
    color=PLUM,
    edgecolor="none",
    zorder=3,
)

b.bar(
    x,
    summary.raw_hit_pct
    - summary.donor_novel_hit_pct,
    width=0.62,
    bottom=summary.donor_novel_hit_pct,
    color=LAV,
    edgecolor="none",
    zorder=3,
)

b.set_xticks(
    x,
    METHOD_LABELS,
    fontsize=7,
)

b.set_ylim(0, 105)
b.set_yticks([0, 20, 40, 60, 80, 100])

# ------------------------------------------------
# Panel c — large molecular panel
# ------------------------------------------------

molecular_grid = gs[1, :].subgridspec(
    4, 4,
    height_ratios=[0.17, 1, 1, 1],
    hspace=0.24,
    wspace=0.075,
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

# Actual starting molecular structure.

draw_molecule(
    fig.add_subplot(molecular_grid[1, 0]),
    source_smiles,
    "Source molecule",
    source=True,
)

# Actual generated structures for all ten requests.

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
        novelty=bool(row.donor_bank_novel),
    )

# Single shared novelty legend for panels b and c.

legend_ax = fig.add_subplot(
    molecular_grid[3, 3]
)

legend_ax.axis("off")

legend_ax.legend(
    handles=[
        Patch(
            facecolor=PLUM,
            edgecolor="none",
            label="Donor-novel",
        ),
        Patch(
            facecolor=LAV,
            edgecolor="none",
            label="Donor match",
        ),
    ],
    loc="center",
    fontsize=8,
    handlelength=1.5,
    labelspacing=0.8,
)

save_figure(
    fig,
    "Figure_5_Final",
)

# ================================================================
# 9. ADDITIONAL SUPPLEMENTARY FIGURE
#
# Full quantitative controls removed from main Fig. 5.
# ================================================================

fig, axs = plt.subplots(
    2, 2,
    figsize=(7.35, 5.25),
    layout="constrained",
)

a, b, c, d = axs.ravel()

short_labels = [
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

per_request = []

for method in METHODS:

    for idx, motif in enumerate(MOTIFS):

        g = df[
            (df.method == method)
            & (df.motif_idx == idx)
        ]

        assert len(g) == 500

        absent = g[g.source_absent]

        per_request.append({
            "method": method,
            "motif": motif,
            "motif_idx": idx,
            "raw_hit_pct": 100 * g.hit.mean(),
            "absent_hit_pct":
                100 * absent.hit.mean(),
            "donor_novel_hit_pct":
                100 * (
                    g.hit & g.donor_bank_novel
                ).mean(),
        })

per_request = pd.DataFrame(per_request)

per_request.to_csv(
    OUT / "Figure5_per_request_source.csv",
    index=False,
)

def series(method, column):

    return (
        per_request[
            per_request.method == method
        ]
        .sort_values("motif_idx")[column]
        .to_numpy()
    )

xx = np.arange(10)

# Supplementary panel a.

style(
    a, "a",
    "Absent-motif access",
    "Success (%)",
)

a.bar(
    xx - 0.18,
    series(METHODS[0], "absent_hit_pct"),
    width=0.34,
    color=GRAY,
    label="Frozen CVAE",
)

a.bar(
    xx + 0.18,
    series(METHODS[1], "absent_hit_pct"),
    width=0.34,
    color=MAUVE,
    label="Residual + FiLM",
)

a.set_xticks(
    xx,
    short_labels,
    rotation=40,
    ha="right",
)

a.legend(loc="upper left")
a.set_ylim(0, 85)

# Supplementary panel b.

style(
    b, "b",
    "Prototype-assisted compliance",
    "Success (%)",
)

b.bar(
    xx,
    series(METHODS[3], "raw_hit_pct"),
    width=0.62,
    color=PLUM,
)

b.set_xticks(
    xx,
    short_labels,
    rotation=40,
    ha="right",
)

b.set_ylim(0, 105)

# Supplementary panel c.

style(
    c, "c",
    "Coverage of separate requests",
    "Common origins (%)",
)

xx = np.arange(4)

c.bar(
    xx - 0.18,
    100 * summary.all_ten_anchors / 500,
    width=0.34,
    color=LAV,
    label="All ten requests",
)

c.bar(
    xx + 0.18,
    100 * summary.ten_distinct_anchors / 500,
    width=0.34,
    color=PLUM,
    label="Ten distinct outputs",
)

c.set_xticks(
    xx,
    METHOD_LABELS,
    fontsize=7,
)

c.set_ylim(0, 120)
c.legend(loc="upper left")

# Supplementary panel d.

style(
    d, "d",
    "Donor-novel motif success",
    "Successful attempts (%)",
)

d.bar(
    xx,
    summary.donor_novel_hit_pct,
    color=[GRAY, MAUVE, LAV, PLUM],
    width=0.60,
)

d.set_xticks(
    xx,
    METHOD_LABELS,
    fontsize=7,
)

d.set_ylim(0, 26)

save_figure(
    fig,
    "SI_Common_Origin_Quantitative_Controls",
)

# ================================================================
# 10. FIGURE CAPTIONS
# ================================================================

comparison_path = (
    OUT / "Figure4_common_budget_source.csv"
)

assert comparison_path.is_file(), (
    "Figure 4 source data not found."
)

comparison = pd.read_csv(comparison_path)

assert comparison.budget_per_request.nunique() == 1

common_budget = int(
    comparison.budget_per_request.iloc[0]
)

caption4 = (
    "Fig. 4 | Computational performance of "
    "amortized molecular generation. "
    "a,b, Generation/readout time in the original "
    "REINVENT4 and matched A100 Graph DiT "
    "benchmarks. c,d, Distinct qualified yield "
    "and time-normalized qualified output at "
    f"{common_budget:,} calls or attempts per request. "
    "CVAE–MLP was measured separately in each "
    "benchmark. Offline training and final external "
    "chemical screening are excluded from timing. "
    "REINVENT4 adaptation and oracle calls are "
    "included."
)

caption5 = (
    "Fig. 5 | Structural controllability and molecular "
    "novelty from common latent origins. "
    "a, Introduction of previously absent motifs. "
    "b, Motif compliance partitioned by "
    "donor-relative molecular novelty. "
    "c, Original source molecule and ten distinct "
    "motif-matched products from a selected "
    "prototype-assisted common origin. "
    f"The illustrated origin produced {n_donor_novel} "
    "donor-novel outputs and was selected by "
    "maximizing donor-novel success among the 35 "
    "origins yielding ten distinct successful "
    "identities, with ties resolved by anchor ID. "
    "Donor novelty denotes exact absence from "
    "the development donor inventory. "
    "The ten conditions were requested separately."
)

caption_si = (
    "Supplementary Fig. | Quantitative controls for "
    "common-origin molecular generation. "
    "a, Per-request introduction of previously "
    "absent motifs. b, Prototype-assisted motif "
    "compliance. c, Coverage across ten separate "
    "requests and distinct successful identities. "
    "d, Donor-novel motif success. Each method "
    "uses 500 common origins and 5,000 attempts."
)

(OUT / "Figure_captions.txt").write_text(
    "\n\n".join([
        caption4,
        caption5,
        caption_si,
    ]),
    encoding="utf-8",
)

# ================================================================
# 11. PROVENANCE
# ================================================================

audit = {
    "archive": str(ARCHIVE),
    "archive_sha256": hashlib.sha256(
        ARCHIVE.read_bytes()
    ).hexdigest(),
    "archive_selection":
        "Explicit run_20261208_092442 selection",
    "evaluation_attempts": 20000,
    "evaluation_origins": 500,
    "all_ten_successful_origins": 185,
    "ten_distinct_successful_origins": 35,
    "selected_anchor": str(anchor_id),
    "selected_source_smiles": source_smiles,
    "selected_donor_novel_outputs": n_donor_novel,
    "selected_donor_matching_outputs":
        10 - n_donor_novel,
    "selection_rule":
        "Maximum donor-novel hits among the "
        "35 ten-distinct-success origins; "
        "ties by smallest anchor ID.",
    "canonical_distinctness_verified": True,
    "new_molecules_generated": False,
    "retraining_performed": False,
    "original_archive_modified": False,
    "notebook_history_used": False,
    "figure4_common_budget": common_budget,
}

(OUT / "Figure_provenance.json").write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8",
)

# ================================================================
# 12. PACKAGE FINAL FIGURES
#
# Explicit file selection prevents the old recursive
# continuation script from entering the final package.
# ================================================================

ZIP = (
    ROOT / "MANUSCRIPT_FIGURES_SIMPLIFIED_FINAL.zip"
)

figure_names = [
    "Figure_4_Final",
    "Figure_5_Final",
    "SI_Common_Origin_Quantitative_Controls",
]

package_files = []

for name in figure_names:

    for ext in ["png", "pdf", "svg"]:

        path = OUT / f"{name}.{ext}"

        assert path.is_file(), (
            f"Missing final figure: {path}"
        )

        package_files.append(path)

package_files.extend(
    sorted(OUT.glob("Figure4_*.csv"))
)

package_files.extend(
    sorted(OUT.glob("Figure5_*.csv"))
)

package_files.extend([
    OUT / "Figure_captions.txt",
    OUT / "Figure_provenance.json",
])

with zipfile.ZipFile(
    ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED,
) as archive:

    for path in package_files:

        archive.write(
            path,
            arcname=path.name,
        )

# ================================================================
# 13. FINAL OUTPUT
# ================================================================

print("\n" + "=" * 75)
print("FINAL MANUSCRIPT FIGURES COMPLETE")
print("=" * 75)

print("Figure 4: existing completed version retained")
print("Figure 5: newly rendered actual molecules")
print("Supplementary quantitative controls: complete")

print("\nSelected common origin:", anchor_id)
print("Real generated structures: 10")
print("Donor-novel structures:", n_donor_novel)
print("Donor-matching structures:", 10 - n_donor_novel)

print("\nOutput directory:", OUT)

for path in package_files:

    print(
        f"{path.name:52s}"
        f"{path.stat().st_size / 1024:10.1f} KB"
    )

print("\nFinal ZIP:", ZIP)

print("\nNo retraining.")
print("No new molecular generation.")
print("No original experimental files modified.")

files.download(str(ZIP))
