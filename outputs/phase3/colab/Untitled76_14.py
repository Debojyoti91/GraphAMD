
# ================================================================
# MODULE 29G — MATCHED A100 SCALING BENCHMARK
#
# CVAE–MLP vs Graph DiT
# Frozen models; original Module 25 chemical screening
# Cumulative budgets; resumable batch-level persistence
# No training or rejection sampling
# ================================================================

import sys
import gc
import json
import time
import random
import hashlib
import platform
import importlib.util

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from google.colab import drive
from rdkit import rdBase
from torch_molecule import GraphDITMolecularGenerator

drive.mount("/content/drive")

# ================================================================
# 1. CONFIGURATION
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

# Increase this sequentially to 2500, 5000 and 10000.
# Existing completed batches will be reused.

RUN_TO_BUDGET = 1000

BUDGETS = [1000, 2500, 5000, 10000]

BATCH_SIZE = 100
SEED = 20261215

assert RUN_TO_BUDGET in BUDGETS
assert RUN_TO_BUDGET % BATCH_SIZE == 0

assert torch.cuda.is_available()

GPU = torch.cuda.get_device_name(0)

assert "A100" in GPU, (
    f"This benchmark requires the matched A100 runtime. "
    f"Current GPU: {GPU}"
)

DEVICE = torch.device("cuda")

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

assert version("torch-molecule") == "0.2.1"

OUT = (
    ROOT
    / "MULTIMOTIF_MODULE29G_A100_SCALING_V1"
    / "seed_20261215"
)

OUT.mkdir(parents=True, exist_ok=True)

BATCH_DIR = OUT / "completed_batches"
BATCH_DIR.mkdir(exist_ok=True)

MODULE25 = (
    ROOT
    / "MULTIMOTIF_REINVENT4_RESIDUAL_MLP_SCALING_V2"
    / "_runtime"
    / "MODULE25_PATCHED_V4_EQUAL_BUDGET_BENCHMARK.py"
)

GRAPHDIT_CHECKPOINT = (
    ROOT
    / "MULTIMOTIF_MODULE29E_GRAPHDIT_STRONG_V1"
    / "seed_42"
    / "epoch_060"
    / "GRAPHDIT_MODEL.pt"
)

DEVELOPMENT_REPORT = (
    GRAPHDIT_CHECKPOINT.parent.parent
    / "MODULE29E_REPORT.json"
)

for path in [
    MODULE25,
    GRAPHDIT_CHECKPOINT,
    DEVELOPMENT_REPORT,
]:
    assert path.is_file(), f"Missing: {path}"

print("=" * 80)
print("MODULE 29G — A100 SCALING BENCHMARK")
print("=" * 80)

print("GPU:", GPU)
print(
    "GPU memory GB:",
    torch.cuda.get_device_properties(0).total_memory
    / 1024**3
)
print("PyTorch:", torch.__version__)
print("RDKit:", rdBase.rdkitVersion)
print("Batch size:", BATCH_SIZE)
print("Budget per motif:", RUN_TO_BUDGET)
print("Output:", OUT)

# ================================================================
# 2. HELPERS
# ================================================================

def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        )
    )

    temporary.replace(path)


seed_all(SEED)

# ================================================================
# 3. IMPORT THE ORIGINAL MODULE 25 IMPLEMENTATION
#
# Importing the module does not execute its main()
# or launch REINVENT4.
# ================================================================

spec = importlib.util.spec_from_file_location(
    "module25_frozen_scaling",
    MODULE25,
)

m25 = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = m25

spec.loader.exec_module(m25)

m25.import_scientific_stack()

MOTIFS = list(m25.MOTIF_NAMES)

paths = m25.make_paths(
    ROOT,
    seed=SEED,
    adaptation_budget=4000,
    evaluation_budget=1000,
    benchmark_seeds=(SEED,),
)

frozen = m25.verify_final_pipeline(paths)

(
    interface,
    model_module,
    decoder_module,
    calibration_module,
    preprocessing_module,
    motif_prior_module,
    anchor_sampling_module,
) = m25.load_package_modules(paths)

assert frozen["selected_decoder"] == (
    m25.EXPECTED_SELECTED_DECODER
)

print("\nOriginal frozen CVAE pipeline verification: PASS")

# ================================================================
# 4. LOAD ORIGINAL NOVELTY REFERENCE
# ================================================================

with np.load(
    paths.graph_npz,
    allow_pickle=False,
) as archive:

    source_set = set(
        archive["graph_key_smiles"]
        .astype(str)
        .tolist()
    )

    archive_motifs = (
        archive["motif_names"]
        .astype(str)
        .tolist()
    )

assert len(source_set) == 93814
assert archive_motifs == MOTIFS

# ================================================================
# 5. LOAD BOTH FROZEN MODELS
# ================================================================

if "model" in globals():
    del model

gc.collect()
torch.cuda.empty_cache()

# CVAE

cvae_checkpoint = m25.torch_load(
    paths.checkpoint,
    map_location="cpu",
)

cvae, architecture_hash, cvae_params = (
    m25.instantiate_cvae(
        model_module,
        cvae_checkpoint,
        DEVICE,
    )
)

mlp_checkpoint = m25.torch_load(
    paths.module21_checkpoint,
    map_location="cpu",
)

mlp, mlp_config, mlp_params = (
    m25.instantiate_locked_direct_residual_mlp(
        mlp_checkpoint,
        DEVICE,
    )
)

means = np.asarray(
    mlp_checkpoint["target_z_base_means"],
    dtype=np.float32,
)

scales = np.asarray(
    mlp_checkpoint["target_z_base_scales"],
    dtype=np.float32,
)

alpha = float(
    frozen["module21"]["blend_alpha"]
)

assert cvae_params == 8865769
assert mlp_params == 2243200

cvae.eval()
mlp.eval()

train_bank = m25.load_npz(
    Path(frozen["train_bank_path"])
)

anchor_config = (
    anchor_sampling_module
    .load_selected_anchor_config(
        paths.anchor_config
    )
)

anchor_setting = (
    anchor_sampling_module
    .resolve_selected_setting(
        anchor_config,
        use_target_specific=False,
    )
)

assert anchor_setting.label == (
    "bank_std_jitter_s0p15"
)

selected_decoder = frozen["selected_decoder"]

decoder_config = decoder_module.PatchedDecoderConfig(
    threshold=float(
        selected_decoder["threshold"]
    )
)

unknown_index = m25.ATOM_TYPES.index("UNK")

# Prepare motif-specific latent banks once.
# This is excluded from steady-state online timing.

target_banks = {}

for i, motif in enumerate(MOTIFS):

    target_banks[motif] = (
        motif_prior_module.select_target_bank(
            train_bank,
            target_index=i,
            seed=SEED,
            max_rows=12000,
            unique_graphs=True,
        )
    )

# Graph DiT

development = json.loads(
    DEVELOPMENT_REPORT.read_text()
)

assert development["completed_epochs"] == 100

diagnostics = pd.DataFrame(
    development["diagnostics"]
)

selected_epoch = int(
    diagnostics.sort_values(
        ["motif_compliance_pct", "epoch"],
        ascending=[False, True],
    ).iloc[0]["epoch"]
)

assert selected_epoch == 60

graphdit = GraphDITMolecularGenerator(
    device="cuda"
)

graphdit.load_from_local(
    str(GRAPHDIT_CHECKPOINT)
)

assert graphdit.is_fitted_
assert graphdit.timesteps == 500
assert graphdit.hidden_size == 512
assert graphdit.num_layer == 6
assert graphdit.max_node == 37

if hasattr(graphdit, "fitting_epoch"):
    assert int(graphdit.fitting_epoch) == 59

graphdit_params = sum(
    p.numel()
    for p in graphdit.model.parameters()
)

assert graphdit_params == 31265859

graphdit.guide_scale = 2.0
graphdit.model.eval()

print("\nBoth frozen models loaded.")
print("CVAE parameters:", cvae_params)
print("Residual MLP parameters:", mlp_params)
print("Graph DiT parameters:", graphdit_params)

# ================================================================
# 6. LOCK PROVENANCE
# ================================================================

manifest = {
    "module": "29G",
    "design": "cumulative_fixed_batch_online_scaling",
    "gpu": GPU,
    "gpu_memory_bytes": int(
        torch.cuda.get_device_properties(0).total_memory
    ),
    "cpu": platform.processor(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "rdkit": rdBase.rdkitVersion,
    "torch_molecule": version("torch-molecule"),
    "batch_size": BATCH_SIZE,
    "seed": SEED,
    "budgets": BUDGETS,
    "motifs": MOTIFS,
    "tf32": False,
    "cvae_epoch": 3,
    "graphdit_epoch": 60,
    "graphdit_diffusion_steps": 500,
    "graphdit_guidance": 2.0,
    "graphdit_timestep_correction": True,
    "cvae_anchor_source": "training_latent_bank",
    "cvae_checkpoint_sha256":
        sha256_file(paths.checkpoint),
    "mlp_checkpoint_sha256":
        sha256_file(paths.module21_checkpoint),
    "graphdit_checkpoint_sha256":
        sha256_file(GRAPHDIT_CHECKPOINT),
    "module25_sha256":
        sha256_file(MODULE25),
    "source_reference_sha256":
        sha256_file(paths.graph_npz),
    "train_bank_sha256":
        frozen["train_bank_sha256"],
    "model_loading_included_in_timing": False,
    "latent_bank_preparation_included": False,
    "warmup_included": False,
    "disk_io_included": False,
    "offline_training_included": False,
    "rejection_sampling": False,
}

MANIFEST_PATH = OUT / "LOCKED_CONFIG.json"

if MANIFEST_PATH.exists():

    assert json.loads(
        MANIFEST_PATH.read_text()
    ) == manifest, (
        "Hardware, environment or benchmark configuration "
        "changed. Do not mix incompatible timing runs."
    )

else:

    save_json(MANIFEST_PATH, manifest)

# ================================================================
# 7. ORIGINAL CVAE–MLP GENERATION FUNCTION
#
# Reuses the original locked model and anchor functions.
# Uses the same decoder and bond-budget configuration.
# ================================================================

def generate_cvae(target_idx, n, batch_seed):

    motif = MOTIFS[target_idx]

    rng = np.random.RandomState(batch_seed)

    z_base = (
        anchor_sampling_module.sample_anchor_latents(
            setting=anchor_setting,
            bank=target_banks[motif],
            count=n,
            rng=rng,
        )
    )

    z_final, _, _ = (
        m25.apply_locked_direct_residual_mlp(
            mlp,
            z_base,
            target_idx,
            means,
            scales,
            alpha,
            DEVICE,
            batch_size=n,
        )
    )

    conditions = np.zeros(
        (n, len(MOTIFS)),
        dtype=np.float32,
    )

    conditions[:, target_idx] = 1.0

    with torch.inference_mode():

        adjacency_logits, feature_logits = (
            cvae.decoder(
                torch.from_numpy(
                    z_final.astype(np.float32)
                ).to(DEVICE),
                torch.from_numpy(
                    conditions
                ).to(DEVICE),
            )
        )

        adjacency_probability = (
            torch.softmax(
                adjacency_logits, dim=-1
            ).cpu().numpy()
        )

        feature_probability = (
            torch.softmax(
                feature_logits, dim=-1
            ).cpu().numpy()
        )

    generated = []

    for j in range(n):

        budget_k = (
            calibration_module.estimate_bond_budget(
                mode=str(
                    selected_decoder["budget_mode"]
                ),
                multiplier=float(
                    selected_decoder["budget_multiplier"]
                ),
                adjacency_probability=
                    adjacency_probability[j],
                feature_probability=
                    feature_probability[j],
                threshold=float(
                    selected_decoder["threshold"]
                ),
                pad_index=0,
                unknown_index=unknown_index,
            )
        )

        molecule, _, _, _ = (
            calibration_module
            .decode_graph_probabilities_with_budget(
                adjacency_probability[j],
                feature_probability[j],
                mode=str(
                    selected_decoder["decode_mode"]
                ),
                atom_types=m25.ATOM_TYPES,
                bond_budget_k=budget_k,
                pad_index=0,
                unknown_index=unknown_index,
                true_edges=None,
                config=decoder_config,
            )
        )

        smiles = ""

        if molecule is not None:

            smiles = (
                decoder_module
                .canonical_decoded_smiles(molecule)
                or ""
            )

        generated.append(smiles)

    assert len(generated) == n

    return generated

# ================================================================
# 8. GRAPH DiT TIMESTEP-CONSISTENT GENERATION
# ================================================================

def timestep_hook(module, args):

    noisy_data = dict(args[0])

    noisy_data["t"] = (
        noisy_data["t"] * graphdit.timesteps
    )

    return (noisy_data, *args[1:])


def generate_graphdit(target_idx, n, batch_seed):

    labels = np.repeat(
        np.eye(
            len(MOTIFS),
            dtype=np.float32,
        )[target_idx:target_idx+1],
        n,
        axis=0,
    )

    counts = (
        graphdit.dataset_info["num_nodes_dist"]
        .sample_n(n, graphdit.device)
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(np.int64)
    )

    assert len(counts) == n
    assert counts.min() > 0
    assert counts.max() <= graphdit.max_node

    with torch.inference_mode():

        generated = list(
            graphdit.generate(
                labels=labels,
                num_nodes=counts,
                batch_size=n,
            )
        )

    assert len(generated) == n

    return [
        raw if isinstance(raw, str) else ""
        for raw in generated
    ]


GENERATORS = {
    "CVAE_MLP": generate_cvae,
    "Graph_DiT": generate_graphdit,
}

# ================================================================
# 9. COMMON SCREENING FUNCTION
#
# Uses the exact original Module 25 screening code,
# rather than reimplementing the qualification rules.
# ================================================================

def screen_attempts(raw, motif, target_idx, method):

    m25.TARGET = motif
    m25.TARGET_INDEX = target_idx

    frame = pd.DataFrame({
        "raw_smiles": raw
    })

    evaluated = m25.evaluate_attempt_frame(
        frame,
        source_smiles=source_set,
        preprocessing_module=preprocessing_module,
        method=method,
    )

    assert len(evaluated) == len(raw)

    return evaluated

# ================================================================
# 10. MEASURE GENERATION AND SCREENING SEPARATELY
# ================================================================

def run_batch(
    method,
    motif,
    target_idx,
    start,
    n,
):

    batch_seed = (
        SEED
        + target_idx * 100000
        + start
    )

    seed_all(batch_seed)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    baseline_memory = (
        torch.cuda.memory_allocated()
    )

    t0 = time.perf_counter()

    raw = GENERATORS[method](
        target_idx,
        n,
        batch_seed,
    )

    torch.cuda.synchronize()

    generation_seconds = (
        time.perf_counter() - t0
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
    )

    incremental_memory = max(
        0,
        peak_memory - baseline_memory,
    )

    t1 = time.perf_counter()

    evaluated = screen_attempts(
        raw,
        motif,
        target_idx,
        method,
    )

    screening_seconds = (
        time.perf_counter() - t1
    )

    evaluated["attempt_index"] = (
        np.arange(start, start + n)
    )

    return {
        "method": method,
        "motif": motif,
        "target_idx": target_idx,
        "start": start,
        "n": n,
        "seed": batch_seed,
        "generation_seconds":
            generation_seconds,
        "screening_seconds":
            screening_seconds,
        "incremental_peak_gpu_bytes":
            int(incremental_memory),
        "rows": json.loads(
            evaluated.to_json(
                orient="records"
            )
        ),
    }

# ================================================================
# 11. RESUMABLE BENCHMARK
#
# Warm up each model before timing.
# Alternate methods within each motif and batch.
# Persist every completed batch to Google Drive.
# ================================================================

hook = (
    graphdit.model
    .register_forward_pre_hook(
        timestep_hook
    )
)

try:

    for target_idx, motif in enumerate(MOTIFS):

        print("\n" + "=" * 80)
        print("TARGET:", motif)
        print("=" * 80)

        # Excluded warmup, with seeds disjoint
        # from final benchmark seeds.

        for method, generator in GENERATORS.items():

            warmup_seed = (
                880000000 + target_idx
            )

            seed_all(warmup_seed)

            _ = generator(
                target_idx,
                BATCH_SIZE,
                warmup_seed,
            )

            torch.cuda.synchronize()

        for start in range(
            0,
            RUN_TO_BUDGET,
            BATCH_SIZE,
        ):

            # Alternate execution order to reduce
            # systematic first/second-method effects.

            methods = list(GENERATORS)

            if (start // BATCH_SIZE) % 2:

                methods.reverse()

            for method in methods:

                folder = (
                    BATCH_DIR / method / motif
                )

                folder.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                batch_file = (
                    folder
                    / f"batch_{start:06d}.json"
                )

                if batch_file.exists():

                    saved = json.loads(
                        batch_file.read_text()
                    )

                    assert saved["method"] == method
                    assert saved["motif"] == motif
                    assert saved["start"] == start
                    assert saved["n"] == BATCH_SIZE
                    assert len(saved["rows"]) == BATCH_SIZE

                    print(
                        f"{method:12s} | "
                        f"{motif:20s} | "
                        f"{start+BATCH_SIZE:5d} | reused"
                    )

                    continue

                result = run_batch(
                    method,
                    motif,
                    target_idx,
                    start,
                    BATCH_SIZE,
                )

                save_json(
                    batch_file,
                    result,
                )

                print(
                    f"{method:12s} | "
                    f"{motif:20s} | "
                    f"{start+BATCH_SIZE:5d}/"
                    f"{RUN_TO_BUDGET} | "
                    f"generation="
                    f"{result['generation_seconds']:.3f}s | "
                    f"screening="
                    f"{result['screening_seconds']:.3f}s",
                    flush=True,
                )

finally:

    hook.remove()

# ================================================================
# 12. COMPUTE CUMULATIVE BUDGET METRICS
# ================================================================

records = []

completed_budgets = [
    budget for budget in BUDGETS
    if budget <= RUN_TO_BUDGET
]

for method in GENERATORS:

    for motif in MOTIFS:

        folder = (
            BATCH_DIR / method / motif
        )

        for budget in completed_budgets:

            batches = []

            for start in range(
                0, budget, BATCH_SIZE
            ):

                path = (
                    folder
                    / f"batch_{start:06d}.json"
                )

                assert path.is_file(), path

                batches.append(
                    json.loads(path.read_text())
                )

            rows = [
                row
                for batch in batches
                for row in batch["rows"]
            ]

            frame = pd.DataFrame(rows)

            assert len(frame) == budget

            assert (
                frame.attempt_index.nunique()
                == budget
            )

            generation_time = sum(
                b["generation_seconds"]
                for b in batches
            )

            screening_time = sum(
                b["screening_seconds"]
                for b in batches
            )

            total_time = (
                generation_time + screening_time
            )

            valid = frame[
                frame["valid"].astype(bool)
            ]

            novel = frame[
                frame[
                    "exact_smiles_novel_vs_source"
                ].astype(bool)
            ]

            qualified = frame[
                frame[
                    "tier3_final_passing_exact_novel"
                ].astype(bool)
            ]

            distinct_qualified = (
                qualified.drop_duplicates(
                    "standardized_smiles"
                )
            )

            uq = len(distinct_qualified)

            n_valid = len(valid)

            n_hit = int(
                frame["target_motif_hit"].sum()
            )

            n_scaffold = (
                distinct_qualified["scaffold"]
                .replace("", np.nan)
                .nunique()
            )

            records.append({
                "method": method,
                "requested_motif": motif,
                "budget": budget,
                "generation_seconds":
                    generation_time,
                "screening_seconds":
                    screening_time,
                "total_online_seconds":
                    total_time,
                "valid_attempts":
                    n_valid,
                "validity_pct":
                    100 * n_valid / budget,
                "motif_hits":
                    n_hit,
                "motif_compliance_pct":
                    100 * n_hit / budget,
                "source_novel_attempts":
                    len(novel),
                "source_novel_pct_attempts":
                    100 * len(novel) / budget,
                "distinct_qualified":
                    uq,
                "distinct_qualified_yield_pct":
                    100 * uq / budget,
                "distinct_qualified_scaffolds":
                    int(n_scaffold),
                "attempts_per_second":
                    budget / generation_time,
                "valid_per_second":
                    n_valid / generation_time,
                "qualified_per_minute_generation":
                    60 * uq / generation_time,
                "qualified_per_minute_end_to_end":
                    60 * uq / total_time,
                "incremental_peak_gpu_GB":
                    max(
                        b["incremental_peak_gpu_bytes"]
                        for b in batches
                    ) / 1024**3,
            })

detail = pd.DataFrame(records)

detail.to_csv(
    OUT / "PER_MOTIF_SCALING.csv",
    index=False,
)

# ================================================================
# 13. POOLED SCALING RESULTS
# ================================================================

summary_rows = []

for (method, budget), group in detail.groupby(
    ["method", "budget"]
):

    assert len(group) == 10

    total_attempts = int(budget * 10)

    t_gen = float(
        group.generation_seconds.sum()
    )

    t_screen = float(
        group.screening_seconds.sum()
    )

    t_total = t_gen + t_screen

    qualified = int(
        group.distinct_qualified.sum()
    )

    valid = int(
        group.valid_attempts.sum()
    )

    hits = int(
        group.motif_hits.sum()
    )

    summary_rows.append({
        "method": method,
        "attempts_per_motif": int(budget),
        "total_attempts": total_attempts,
        "mean_generation_seconds_per_motif":
            t_gen / 10,
        "mean_screening_seconds_per_motif":
            t_screen / 10,
        "mean_online_seconds_per_motif":
            t_total / 10,
        "validity_pct":
            100 * valid / total_attempts,
        "motif_compliance_pct":
            100 * hits / total_attempts,
        "distinct_qualified":
            qualified,
        "distinct_qualified_yield_pct":
            100 * qualified / total_attempts,
        "attempts_per_second":
            total_attempts / t_gen,
        "qualified_per_minute_generation":
            60 * qualified / t_gen,
        "qualified_per_minute_end_to_end":
            60 * qualified / t_total,
    })

summary = pd.DataFrame(summary_rows)

summary = summary.sort_values(
    ["attempts_per_motif", "method"]
)

summary.to_csv(
    OUT / "SCALING_SUMMARY.csv",
    index=False,
)

# ================================================================
# 14. FIT EMPIRICAL SCALING EXPONENTS
#
# Fit only after at least three budget points.
# These are finite-range empirical exponents,
# not theoretical algorithmic complexity.
# ================================================================

fits = []

for method in GENERATORS:

    group = summary[
        summary.method == method
    ].sort_values("attempts_per_motif")

    if len(group) >= 3:

        x = np.log(
            group.attempts_per_motif
            .to_numpy(dtype=float)
        )

        for timing_metric in [
            "mean_generation_seconds_per_motif",
            "mean_online_seconds_per_motif",
        ]:

            y = np.log(
                group[timing_metric]
                .to_numpy(dtype=float)
            )

            exponent, intercept = np.polyfit(
                x, y, 1
            )

            fitted = intercept + exponent * x

            denominator = np.sum(
                (y - y.mean()) ** 2
            )

            r2 = (
                1 - np.sum(
                    (y - fitted) ** 2
                ) / denominator
                if denominator > 0
                else None
            )

            fits.append({
                "method": method,
                "timing_metric": timing_metric,
                "scaling_exponent":
                    float(exponent),
                "prefactor":
                    float(np.exp(intercept)),
                "R_squared":
                    float(r2)
                    if r2 is not None
                    else None,
                "number_of_budget_points":
                    len(group),
            })

# ================================================================
# 15. DIRECT METHOD COMPARISON
# ================================================================

comparisons = []

for budget in completed_budgets:

    a = summary[
        (summary.method == "CVAE_MLP")
        & (
            summary.attempts_per_motif
            == budget
        )
    ].iloc[0]

    b = summary[
        (summary.method == "Graph_DiT")
        & (
            summary.attempts_per_motif
            == budget
        )
    ].iloc[0]

    comparisons.append({
        "attempts_per_motif": budget,
        "cvae_generation_speedup_vs_graphdit":
            float(
                b.mean_generation_seconds_per_motif
                / a.mean_generation_seconds_per_motif
            ),
        "cvae_end_to_end_speedup_vs_graphdit":
            float(
                b.mean_online_seconds_per_motif
                / a.mean_online_seconds_per_motif
            ),
        "cvae_qualified_productivity_ratio":
            float(
                a.qualified_per_minute_generation
                / b.qualified_per_minute_generation
            )
            if b.qualified_per_minute_generation > 0
            else None,
        "cvae_end_to_end_productivity_ratio":
            float(
                a.qualified_per_minute_end_to_end
                / b.qualified_per_minute_end_to_end
            )
            if b.qualified_per_minute_end_to_end > 0
            else None,
    })

comparison = pd.DataFrame(comparisons)

comparison.to_csv(
    OUT / "DIRECT_SCALING_COMPARISON.csv",
    index=False,
)

report = {
    "status": "COMPLETE_THROUGH_REQUESTED_BUDGET",
    "design": manifest,
    "completed_budget_per_motif": RUN_TO_BUDGET,
    "completed_budgets": completed_budgets,
    "summary": json.loads(
        summary.to_json(orient="records")
    ),
    "direct_comparison": comparisons,
    "scaling_fits": fits,
    "per_motif": json.loads(
        detail.to_json(orient="records")
    ),
}

REPORT = OUT / "MODULE29G_SCALING_REPORT.json"

save_json(REPORT, report)

# ================================================================
# 16. DISPLAY RESULTS
# ================================================================

print("\n" + "=" * 80)
print("MATCHED A100 SCALING RESULTS")
print("=" * 80)

print(summary.to_string(index=False))

print("\nDIRECT COMPARISON")

print(comparison.to_string(index=False))

if fits:

    print("\nEMPIRICAL SCALING FITS")

    print(
        pd.DataFrame(fits).to_string(
            index=False
        )
    )

print("\nAll completed batches saved.")
print("Report:", REPORT)
print("No retraining performed.")
print("Original scientific artifacts unchanged.")

from google.colab import files

files.download(str(REPORT))
