
# ============================================================
# NATURE COMPUTATIONAL SCIENCE — MAIN FIGURES 2–5
# Chemistry-oriented, publication-quality visualizations
#
# One Colab cell. Set STAGES=[2], [3], [4], or [5]
# to produce figures independently.
#
# All results are read from locked Google Drive outputs.
# No molecules are generated or model parameters changed.
# ============================================================

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    pass

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

OUT = ROOT / "NCS_CHEMISTRY_MAIN_FIGURES_V2"
OUT.mkdir(parents=True, exist_ok=True)

STAGES = [2, 3, 4, 5]

# ------------------------------------------------------------
# Scientific visualization style
# ------------------------------------------------------------

BLACK = "#000000"
BLUE = "#265F8A"
TEAL = "#16847C"
ORANGE = "#BA7047"
GREY = "#92999D"
LIGHT = "#DADADA"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "font.weight": "normal",
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "axes.edgecolor": BLACK,
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
    "axes.labelsize": 10.0,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9.2,
    "axes.linewidth": 0.85,
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

TARGETS = [
    "aromatic_n", "pyridine", "pyrimidine",
    "diazine", "triazine", "azole", "n_rich",
    "strict_n_rich", "n_rich_diazine", "fused_aza"
]

TARGET_LABELS = [
    "Aromatic N", "Pyridine", "Pyrimidine",
    "Diazine", "Triazine", "Azole", "N-rich",
    "Strict N-rich", "N-rich diazine", "Fused aza"
]

BASE = "baseline_bank_std_jitter"
MLP = "direct_residual_mlp"
TEACHER = "optimized_bank_jitter_teacher"
CFM = "residual_cfm_student"

def read(relative_path, required_columns):
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing locked file: {path}"
        )

    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    return df


def format_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(
        direction="out",
        length=4,
        width=0.8,
        colors=BLACK
    )


def panel(ax, label, x=-0.075):
    ax.text(
        x, 1.025, label,
        fontsize=11.5,
        color=BLACK,
        fontweight="normal",
        ha="right",
        va="bottom",
        transform=ax.transAxes
    )


def save(fig, name, tables=None):
    stem = OUT / name

    for extension, kwargs in [
        ("pdf", {}),
        ("svg", {}),
        ("png", {"dpi": 350}),
        (
            "tiff",
            {
                "dpi": 600,
                "pil_kwargs": {
                    "compression": "tiff_lzw"
                }
            }
        )
    ]:
        fig.savefig(
            f"{stem}.{extension}",
            bbox_inches="tight",
            pad_inches=0.12,
            **kwargs
        )

    for key, df in (tables or {}).items():
        df.to_csv(
            OUT / f"{name}_{key}.csv",
            index=False
        )

    plt.show()
    plt.close(fig)
    print("Saved:", stem)


# ============================================================
# FIGURE 2
# Multi-motif generation and chemical-space properties
# ============================================================

if 2 in STAGES:

    results = read(
        "MULTIMOTIF_STEP2_OPTIMIZER_DISTILLATION_ABLATION_V1/"
        "STEP2_CHEMICAL_PER_TARGET.csv",
        [
            "method", "target", "attempts",
            "requested_hit_pct", "unique_tier3_pct"
        ]
    )

    matched = read(
        "MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1/"
        "seed_42/"
        "MODULE21_TEST_ALL_METHODS_MATCHED_ATTEMPTS.csv.gz",
        [
            "method", "target", "unique_tier3",
            "MW", "LogP", "qed"
        ]
    )

    subset = results[
        results.target.isin(TARGETS)
        & results.method.isin([BASE, MLP])
    ].copy()

    assert len(subset) == 20
    assert (subset.attempts == 5000).all()

    hits = (
        subset.pivot(
            index="target",
            columns="method",
            values="requested_hit_pct"
        )
        .reindex(TARGETS)
    )

    productivity = (
        subset.pivot(
            index="target",
            columns="method",
            values="unique_tier3_pct"
        )
        .reindex(TARGETS)
    )

    baseline_hit = hits[BASE].to_numpy(float)
    student_hit = hits[MLP].to_numpy(float)

    baseline_yield = productivity[BASE].to_numpy(float)
    student_yield = productivity[MLP].to_numpy(float)

    change = student_yield - baseline_yield

    assert np.isclose(baseline_hit.mean(), 32.138)
    assert np.isclose(student_hit.mean(), 33.802)
    assert np.isclose(baseline_yield.mean(), 17.438)
    assert np.isclose(student_yield.mean(), 18.662)

    chemistry = matched[
        (matched.method == MLP)
        & (matched.unique_tier3 > 0.5)
    ].copy()

    chemistry = (
        chemistry.replace(
            [np.inf, -np.inf], np.nan
        )
        .dropna(subset=["MW", "LogP", "qed"])
    )

    fig = plt.figure(figsize=(9.1, 9.4))

    gs = fig.add_gridspec(
        2, 2,
        left=0.18,
        right=0.965,
        top=0.955,
        bottom=0.085,
        wspace=0.35,
        hspace=0.46,
        height_ratios=[1.30, 1.0]
    )

    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, :])

    for ax in [a, b, c]:
        format_axes(ax)

    y = np.arange(len(TARGETS))

    # a — requested-motif success

    for i in y:
        a.plot(
            [baseline_hit[i], student_hit[i]],
            [i, i],
            color=LIGHT,
            linewidth=1.8,
            zorder=1
        )

    a.scatter(
        baseline_hit, y,
        s=47,
        facecolors="white",
        edgecolors=BLUE,
        linewidth=1.3,
        label="Unoptimized",
        zorder=3
    )

    a.scatter(
        student_hit, y,
        s=45,
        color=TEAL,
        label="Amortized latent points",
        zorder=4
    )

    a.set_yticks(y, TARGET_LABELS)
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.set_xticks([0, 20, 40, 60, 80, 100])

    a.set_xlabel(
        "Requested-motif success (%)",
        labelpad=9
    )

    a.legend(
        frameon=False,
        loc="lower right",
        handlelength=1.2
    )

    panel(a, "a")

    # b — target-resolved gain in qualified yield

    b.axvline(0, color=BLACK, linewidth=0.8)

    for i, value in enumerate(change):
        b.plot(
            [0, value],
            [i, i],
            color=TEAL,
            linewidth=1.3
        )

    b.scatter(
        change, y,
        s=52,
        marker="D",
        color=TEAL,
        edgecolor="white",
        linewidth=0.5,
        zorder=3
    )

    b.set_ylim(a.get_ylim())
    b.set_yticks(y, [])
    b.set_xlim(
        min(-0.3, change.min()-0.2),
        max(3.6, change.max()+0.4)
    )

    b.set_xlabel(
        "Change in unique Tier-3 yield "
        "(percentage points)",
        labelpad=9
    )

    panel(b, "b")

    # c — molecular property space

    hb = c.hexbin(
        chemistry["MW"],
        chemistry["LogP"],
        gridsize=(48, 25),
        extent=(
            max(40, chemistry.MW.quantile(.001)-5),
            min(680, chemistry.MW.quantile(.999)+5),
            max(-5, chemistry.LogP.quantile(.001)-0.1),
            min(9, chemistry.LogP.quantile(.999)+0.1)
        ),
        mincnt=2,
        bins="log",
        cmap="viridis",
        linewidths=0
    )

    c.set_xlabel(
        "Molecular weight (g mol⁻¹)",
        labelpad=8
    )

    c.set_ylabel(
        "Calculated logP",
        labelpad=8
    )

    panel(c, "c", x=-0.048)

    cb = fig.colorbar(
        hb, ax=c,
        fraction=0.029,
        pad=0.020
    )

    cb.set_label(
        "Generated unique Tier-3 molecules per hexagon",
        color=BLACK,
        labelpad=12
    )

    cb.ax.tick_params(colors=BLACK)

    save(
        fig,
        "Fig02_class_conditioning_and_chemical_space",
        {
            "per_target": subset,
            "chemical_descriptors": chemistry[
                ["target", "MW", "LogP", "qed"]
            ]
        }
    )


# ============================================================
# FIGURE 3
# Amortization and recovery of optimized latent points
# ============================================================

if 3 in STAGES:

    target = read(
        "NMI_FIGURE1_LATENT_AMORTIZATION_FINAL_MLP_V1/"
        "seed_42/TABLES/"
        "FIG1_LATENT_AMORTIZATION_TARGET_SUMMARY.csv",
        [
            "target", "endpoint_rmse_q1",
            "endpoint_rmse_median", "endpoint_rmse_q3"
        ]
    ).set_index("target").reindex(TARGETS)

    recovery = read(
        "MULTIMOTIF_STEP2_OPTIMIZER_DISTILLATION_ABLATION_V1/"
        "STEP2_LATENT_RECOVERY_ALL_METHODS.csv",
        [
            "method",
            "mean_endpoint_rmse",
            "mean_correction_cosine"
        ]
    )

    fidelity = read(
        "NMI_FIGURE2_CHEMICAL_FIDELITY_FINAL_MLP_V1/"
        "seed_42/TABLES/"
        "FIG2_OVERALL_FIDELITY_BOOTSTRAP_CI.csv",
        [
            "metric",
            "macro_mean_percent",
            "ci95_low_percent",
            "ci95_high_percent"
        ]
    )

    fidelity_metrics = [
        ("exact_molecule_identity", "Exact molecular identity"),
        ("same_murcko_scaffold", "Murcko scaffold"),
        ("same_generic_scaffold", "Generic scaffold"),
        ("morgan_tanimoto", "Mean Morgan similarity"),
        ("requested_success_agreement", "Requested-motif agreement")
    ]

    f = (
        fidelity.set_index("metric")
        .reindex([item[0] for item in fidelity_metrics])
    )

    fig = plt.figure(figsize=(9.1, 8.45))

    gs = fig.add_gridspec(
        2, 2,
        left=0.205,
        right=0.965,
        top=0.95,
        bottom=0.10,
        height_ratios=[1.15, 0.90],
        hspace=0.42,
        wspace=0.39
    )

    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, :])

    for ax in [a, b, c]:
        format_axes(ax)

    # a — teacher endpoint fidelity by motif

    median = target.endpoint_rmse_median.to_numpy(float)

    q1 = target.endpoint_rmse_q1.to_numpy(float)
    q3 = target.endpoint_rmse_q3.to_numpy(float)

    y = np.arange(len(TARGETS))

    a.errorbar(
        median, y,
        xerr=np.stack([median-q1, q3-median]),
        fmt="o",
        color=TEAL,
        ecolor=TEAL,
        markersize=5.2,
        elinewidth=1.5,
        capsize=2.6
    )

    a.set_yticks(y, TARGET_LABELS)
    a.invert_yaxis()

    a.set_xlabel(
        "Teacher–student endpoint RMSE (latent units)",
        labelpad=8
    )

    a.set_xlim(
        max(0, median.min()-0.015),
        median.max()+0.014
    )

    panel(a, "a")

    # b — correction direction versus endpoint deviation

    methods = [
        ("Target-mean correction", "Target mean", GREY, "s"),
        ("Shuffled-label MLP", "Shuffled control", ORANGE, "^"),
        ("Residual CFM", "Residual CFM", BLUE, "D"),
        ("Direct residual MLP", "Direct MLP", TEAL, "o")
    ]

    label_offset = {
        "Target mean": (7, 12),
        "Shuffled control": (7, -11),
        "Residual CFM": (7, 0),
        "Direct MLP": (7, 0)
    }

    for method, label, color, marker in methods:

        row = recovery.loc[recovery.method == method]

        if len(row) != 1:
            raise ValueError(
                "Missing recovery method: " + method
            )

        x = float(row.iloc[0].mean_endpoint_rmse)
        yy = float(row.iloc[0].mean_correction_cosine)

        b.scatter(
            [x], [yy],
            s=78,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.7,
            zorder=4
        )

        b.annotate(
            label,
            (x, yy),
            xytext=label_offset[label],
            textcoords="offset points",
            fontsize=9,
            color=BLACK,
            va="center"
        )

    b.set_xlabel(
        "Mean endpoint RMSE (latent units)",
        labelpad=8
    )

    b.set_ylabel(
        "Correction cosine similarity",
        labelpad=8
    )

    b.set_xlim(0.018, 0.116)
    b.set_ylim(0.52, 1.035)

    panel(b, "b")

    # c — molecule and scaffold correspondence

    yy = np.arange(len(fidelity_metrics))

    means = f.macro_mean_percent.to_numpy(float)
    low = f.ci95_low_percent.to_numpy(float)
    high = f.ci95_high_percent.to_numpy(float)

    c.errorbar(
        means, yy,
        xerr=np.stack([means-low, high-means]),
        fmt="o",
        markersize=5.8,
        color=TEAL,
        ecolor=BLACK,
        elinewidth=1.15,
        capsize=3.2
    )

    c.set_yticks(
        yy,
        [item[1] for item in fidelity_metrics]
    )

    c.invert_yaxis()
    c.set_xlim(70, 101)
    c.set_xticks(np.arange(70, 101, 5))

    c.set_xlabel(
        "Agreement with decoded optimization-teacher "
        "molecules (%)",
        labelpad=9
    )

    panel(c, "c", x=-0.048)

    save(
        fig,
        "Fig03_amortized_latent_point_recovery",
        {
            "per_target": target.reset_index(),
            "method_controls": recovery,
            "chemical_fidelity": f.reset_index()
        }
    )


# ============================================================
# FIGURE 4
# Generation-time scaling and qualified productivity
# ============================================================

if 4 in STAGES:

    scaling = read(
        "MULTIMOTIF_REINVENT4_RESIDUAL_MLP_SCALING_V2/"
        "SCALING_ANALYSIS_FINAL/TABLES/"
        "MODULE25_FINAL_METHOD_BUDGET_SUMMARY.csv",
        [
            "total_budget", "method_label",
            "wall_seconds_mean",
            "wall_seconds_ci95_low",
            "wall_seconds_ci95_high"
        ]
    )

    profiling = read(
        "MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1/"
        "seed_42/"
        "MODULE21_LATENT_INFERENCE_PROFILING_SUMMARY.csv",
        [
            "method",
            "n_molecules",
            "median_molecules_per_second"
        ]
    )

    seeds = read(
        "STEP1_3Seed_PerSeed_Results_Confirmed.csv",
        [
            "Seed", "Method",
            "Unique Tier-3 per online minute",
            "Unique Tier-3 per 1000 evals"
        ]
    )

    fig = plt.figure(figsize=(9.1, 8.0))

    gs = fig.add_gridspec(
        2, 2,
        left=0.13,
        right=0.97,
        top=0.955,
        bottom=0.105,
        height_ratios=[1.16, 1.0],
        hspace=0.46,
        wspace=0.36
    )

    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])

    for ax in [a, b, c]:
        format_axes(ax)

    # a — measured wall-clock scaling

    for method, color, label in [
        ("Residual MLP", TEAL, "CVAE + amortized MLP"),
        ("REINVENT4", ORANGE, "REINVENT4")
    ]:

        q = scaling[
            (scaling.method_label == method)
            & scaling.total_budget.isin(
                [1000, 2500, 5000, 10000]
            )
        ].sort_values("total_budget")

        if len(q) != 4:
            raise AssertionError(
                "Four budgets required for " + method
            )

        x = q.total_budget.to_numpy(float)
        y = q.wall_seconds_mean.to_numpy(float)

        low = y - q.wall_seconds_ci95_low.to_numpy(float)
        high = q.wall_seconds_ci95_high.to_numpy(float) - y

        a.errorbar(
            x, y,
            yerr=[low, high],
            color=color,
            marker="o",
            markersize=5,
            linewidth=1.8,
            elinewidth=1.2,
            capsize=3,
            label=label
        )

    a.set_xlim(0, 10600)
    a.set_xticks([0, 2500, 5000, 7500, 10000])

    a.set_xlabel(
        "Molecular-generation attempts per requested motif",
        labelpad=8
    )

    a.set_ylabel(
        "Online generation wall time (s)",
        labelpad=10
    )

    a.legend(
        frameon=False,
        loc="upper left"
    )

    panel(a, "a", x=-0.06)

    # b — network-only inference rate

    for method, color, label in [
        ("direct_residual_mlp", TEAL, "Direct MLP"),
        ("residual_cfm_student", BLUE, "Residual CFM (32 steps)")
    ]:

        q = profiling[
            profiling.method == method
        ].sort_values("n_molecules")

        if len(q) != 4:
            raise AssertionError(
                "Four profiling sizes required for " + method
            )

        b.plot(
            q.n_molecules,
            q.median_molecules_per_second / 1e6,
            marker="o",
            markersize=5,
            linewidth=1.6,
            color=color,
            label=label
        )

    b.set_xscale("log")
    b.set_xticks([100, 1000, 10000, 50000])
    b.set_xticklabels(["100", "1k", "10k", "50k"])

    b.set_xlabel(
        "Latent vectors per forward run",
        labelpad=8
    )

    b.set_ylabel(
        "Latent vectors processed (million s⁻¹)",
        labelpad=9
    )

    b.legend(
        frameon=False,
        loc="upper left"
    )

    panel(b, "b")

    # c — yield versus computational productivity

    colors = {
        "Direct MLP": TEAL,
        "REINVENT4": ORANGE
    }

    assert set(seeds.Seed.unique()) == {42, 43, 44}

    for seed in [42, 43, 44]:

        q = seeds[
            seeds.Seed == seed
        ].set_index("Method")

        assert set(q.index) == set(colors)

        x = q.loc[
            ["Direct MLP", "REINVENT4"],
            "Unique Tier-3 per 1000 evals"
        ].to_numpy(float)

        y = q.loc[
            ["Direct MLP", "REINVENT4"],
            "Unique Tier-3 per online minute"
        ].to_numpy(float)

        c.plot(
            x, y,
            color=LIGHT,
            linewidth=1.0,
            zorder=1
        )

        for method in colors:

            row = q.loc[method]

            c.scatter(
                [row["Unique Tier-3 per 1000 evals"]],
                [row["Unique Tier-3 per online minute"]],
                s=60,
                color=colors[method],
                edgecolor="white",
                linewidth=0.5,
                zorder=3
            )

    c.set_xlabel(
        "Unique Tier-3 molecules per 1,000 evaluations",
        labelpad=9
    )

    c.set_ylabel(
        "Unique Tier-3 molecules per online minute",
        labelpad=9
    )

    legend_items = [
        Line2D(
            [0], [0],
            marker="o", linewidth=0,
            color=TEAL,
            markersize=6,
            label="Direct MLP"
        ),
        Line2D(
            [0], [0],
            marker="o", linewidth=0,
            color=ORANGE,
            markersize=6,
            label="REINVENT4"
        )
    ]

    c.legend(
        handles=legend_items,
        frameon=False,
        loc="center right"
    )

    panel(c, "c")

    save(
        fig,
        "Fig04_runtime_scaling_and_productivity",
        {
            "scaling": scaling,
            "latent_profiling": profiling,
            "three_seeds": seeds
        }
    )


# ============================================================
# FIGURE 5
# Extension to oxygen- and sulfur-containing heterocycles
# ============================================================

if 5 in STAGES:

    zinc = read(
        "MULTIMOTIF_STEP4D_OXO_THIO_MODULE21_ALIGNED_V2/"
        "STEP4D_ZINC_HELDOUT_METHOD_TARGET.csv",
        [
            "method", "target",
            "attempts", "unique_tier3_pct"
        ]
    )

    external = read(
        "MULTIMOTIF_STEP4E_CHEMBL37_FROZEN_EXTERNAL_EVALUATION_V1/"
        "STEP4E_CHEMBL37_STRICT_EXTERNAL_PER_TARGET.csv",
        [
            "method", "target",
            "attempts", "unique_tier3_pct"
        ]
    )

    random_methods = [
        "random_norm_matched_7101",
        "random_norm_matched_7102",
        "random_norm_matched_7103"
    ]

    labels = {
        "oxo_any_ring": "O-containing ring",
        "oxo_aromatic_five": "O-aromatic, 5-membered",
        "oxo_fused_aromatic": "O-fused aromatic",
        "oxo_saturated_five": "O-saturated, 5-membered",
        "oxo_saturated_six": "O-saturated, 6-membered",
        "oxo_dioxa_five": "Dioxa, 5-membered",
        "thio_any_ring": "S-containing ring",
        "thio_aromatic_five": "S-aromatic, 5-membered",
        "thio_saturated_five": "S-saturated, 5-membered",
        "thio_saturated_six": "S-saturated, 6-membered"
    }

    order = list(labels)

    fig = plt.figure(figsize=(10.8, 7.0))

    gs = fig.add_gridspec(
        1, 2,
        left=0.21,
        right=0.97,
        top=0.92,
        bottom=0.18,
        wspace=0.30
    )

    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1])
    ]

    tables = {}

    for ax, data, cohort, letter_code in zip(
        axes,
        [zinc, external],
        [
            "ZINC held-out",
            "ChEMBL37 scaffold-disjoint"
        ],
        ["a", "b"]
    ):

        q = data[
            data.target.isin(order)
        ].copy()

        assert not (set(order) - set(q.target.unique()))
        assert (q.attempts == 5000).all()

        p = (
            q.pivot(
                index="target",
                columns="method",
                values="unique_tier3_pct"
            )
            .reindex(order)
        )

        if p.isna().any().any():
            raise AssertionError(
                "Incomplete O/S method matrix"
            )

        random_mean = p[random_methods].mean(axis=1)

        gain_baseline = p[MLP] - p[BASE]
        gain_random = p[MLP] - random_mean

        y = np.arange(len(order))

        format_axes(ax)

        ax.axvline(
            0,
            color=BLACK,
            linewidth=0.85
        )

        # Offset points to prevent overlapping measurements.

        for i in y:
            ax.plot(
                [
                    gain_baseline.iloc[i],
                    gain_random.iloc[i]
                ],
                [i-0.13, i+0.13],
                color=LIGHT,
                linewidth=1.0,
                zorder=1
            )

        ax.scatter(
            gain_baseline,
            y-0.13,
            s=54,
            marker="o",
            color=TEAL,
            edgecolor="white",
            linewidth=0.5,
            zorder=3
        )

        ax.scatter(
            gain_random,
            y+0.13,
            s=52,
            marker="s",
            color=ORANGE,
            edgecolor="white",
            linewidth=0.5,
            zorder=4
        )

        ax.set_yticks(
            y,
            [labels[t] for t in order]
            if letter_code == "a"
            else []
        )

        ax.invert_yaxis()

        ax.axhline(
            5.5,
            color=LIGHT,
            linewidth=0.85
        )

        ax.set_xlabel(
            "Change in unique Tier-3 yield "
            "(percentage points)",
            labelpad=9
        )

        ax.set_xlim(-3, 3)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])

        panel(
            ax,
            letter_code,
            x=-0.065 if letter_code == "a" else -0.04
        )

        ax.text(
            0.5, 1.035,
            cohort,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="normal",
            color=BLACK
        )

        tables[letter_code + "_cohort"] = (
            p.assign(
                mlp_minus_base_pp=gain_baseline,
                mlp_minus_random_pp=gain_random
            ).reset_index()
        )

    legend_items = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            color=TEAL,
            markersize=7,
            label="MLP − unoptimized"
        ),
        Line2D(
            [0], [0],
            marker="s",
            linestyle="none",
            color=ORANGE,
            markersize=7,
            label="MLP − norm-matched random"
        )
    ]

    fig.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.59, 0.035),
        ncol=2,
        frameon=False
    )

    save(
        fig,
        "Fig05_cross_chemistry_adaptation",
        tables
    )

print("\nCompleted stages:", STAGES)
print("All outputs saved under:", OUT)
