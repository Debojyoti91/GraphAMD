
# ================================================================
# MODULE 29G — FULL RUNTIME RECOVERY
# Restore after Colab disconnection
# No retraining or repetition of completed batches
# ================================================================

import sys
import gc
import json
import time
import random
import hashlib
import inspect
import platform
import subprocess
import importlib.util

from pathlib import Path
from dataclasses import asdict
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from google.colab import drive

drive.mount("/content/drive")

# ================================================================
# 1. RESTORE BENCHMARK CONFIGURATION
# ================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

RUN_TO_BUDGET = 2500

BUDGETS = [1000, 2500, 5000, 10000]
BATCH_SIZE = 100
SEED = 20261215

OUT = (
    ROOT
    / "MULTIMOTIF_MODULE29G_A100_SCALING_V1"
    / "seed_20261215"
)

BATCH_DIR = OUT / "completed_batches"

continuation_path = (
    OUT / "VERIFIED_BENCHMARK_CONTINUATION.py"
)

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

assert continuation_path.is_file()
assert BATCH_DIR.is_dir()
assert RUN_TO_BUDGET in BUDGETS

saved_manifest = json.loads(
    (OUT / "LOCKED_CONFIG.json").read_text()
)

MOTIFS = saved_manifest["motifs"]

# ================================================================
# 2. INSPECT ACTUAL PERSISTENT PROGRESS
# ================================================================

progress = []

for motif in MOTIFS:

    record = {"motif": motif}

    for method in ["CVAE_MLP", "Graph_DiT"]:

        folder = BATCH_DIR / method / motif

        completed = 0

        for start in range(
            0, RUN_TO_BUDGET, BATCH_SIZE
        ):

            path = (
                folder / f"batch_{start:06d}.json"
            )

            if path.is_file():

                batch = json.loads(
                    path.read_text()
                )

                assert batch["method"] == method
                assert batch["motif"] == motif
                assert batch["start"] == start
                assert batch["n"] == BATCH_SIZE
                assert len(batch["rows"]) == BATCH_SIZE

                completed += BATCH_SIZE

        record[method] = completed

    progress.append(record)

progress = pd.DataFrame(progress)

print("=" * 80)
print("RECOVERED PERSISTENT BENCHMARK PROGRESS")
print("=" * 80)

print(progress.to_string(index=False))

target_total = RUN_TO_BUDGET * len(MOTIFS)

cvae_done = int(progress["CVAE_MLP"].sum())
graphdit_done = int(progress["Graph_DiT"].sum())

cvae_remaining = target_total - cvae_done
graphdit_remaining = target_total - graphdit_done

print("\nCVAE attempts recovered:", cvae_done)
print("Graph DiT attempts recovered:", graphdit_done)

print("\nCVAE attempts remaining:", cvae_remaining)
print("Graph DiT attempts remaining:", graphdit_remaining)

estimated_seconds = (
    graphdit_remaining / 100 * 17.194
    + cvae_remaining / 100 * 0.906
)

print(
    "\nEstimated remaining computation:",
    round(estimated_seconds / 60, 1),
    "minutes, excluding setup and storage overhead"
)

# ================================================================
# 3. CHECK WHETHER BENCHMARK ALREADY FINISHED
# ================================================================

report_path = OUT / "MODULE29G_SCALING_REPORT.json"

already_complete = False

if report_path.is_file():

    report = json.loads(report_path.read_text())

    already_complete = (
        report.get("completed_budget_per_motif", 0)
        >= RUN_TO_BUDGET
        and cvae_remaining == 0
        and graphdit_remaining == 0
    )

if already_complete:

    print("\nBENCHMARK ALREADY COMPLETE.")
    print(pd.DataFrame(report["summary"]).to_string(index=False))
    print("\nReport:", report_path)

else:

    # ============================================================
    # 4. VERIFY MATCHED HARDWARE AND ENVIRONMENT
    # ============================================================

    assert torch.cuda.is_available(), (
        "Select an A100 GPU runtime before continuing."
    )

    GPU = torch.cuda.get_device_name(0)

    print("\nCurrent GPU:", GPU)

    assert GPU == saved_manifest["gpu"], (
        f"Hardware mismatch: {GPU}. "
        f"Required: {saved_manifest['gpu']}"
    )

    assert torch.__version__ == saved_manifest["torch"]
    assert torch.version.cuda == saved_manifest["cuda"]

    DEVICE = torch.device("cuda")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if importlib.util.find_spec("torch_molecule") is None:

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "torch-molecule==0.2.1",
        ])

    from rdkit import rdBase
    from torch_molecule import GraphDITMolecularGenerator

    assert version("torch-molecule") == "0.2.1"
    assert rdBase.rdkitVersion == saved_manifest["rdkit"]

    # ============================================================
    # 5. RESTORE REQUIRED HELPERS
    # ============================================================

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

    # ============================================================
    # 6. RESTORE ORIGINAL MODULE 25
    # ============================================================

    spec = importlib.util.spec_from_file_location(
        "module25_frozen_scaling",
        MODULE25,
    )

    m25 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m25
    spec.loader.exec_module(m25)

    m25.import_scientific_stack()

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

    assert list(m25.MOTIF_NAMES) == MOTIFS

    print("\nOriginal frozen pipeline: PASS")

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

    # ============================================================
    # 7. RESTORE VERIFIED ARCHITECTURE COMPATIBILITY LOADER
    # ============================================================

    ORIGINAL_ARCHITECTURE_SHA256 = (
        "8931d4cf7bd4fb8ed2727e22e9760e52c5353056caa179f9004f3a8c89bffd2d"
    )

    ORIGINAL_MODEL_SOURCE_SHA256 = (
        "0f753057b44b6c713055655a4456d2a48bc54c7f58064557c1e6aa21e2d550f3"
    )

    ORIGINAL_CHECKPOINT_SHA256 = (
        "9964de394e84b996718c18e7c1105c4c8c0a64de59d8d381715278559075202c"
    )

    assert (
        sha256_file(Path(inspect.getfile(model_module)))
        == ORIGINAL_MODEL_SOURCE_SHA256
    )

    assert (
        sha256_file(paths.checkpoint)
        == ORIGINAL_CHECKPOINT_SHA256
    )

    assert (
        m25.EXPECTED_ARCHITECTURE_SHA256
        == ORIGINAL_ARCHITECTURE_SHA256
    )

    print("Original source and checkpoint hashes: PASS")

    def legacy_layer_representation(layer):

        if type(layer) is nn.Linear:

            return (
                "Linear("
                f"in_features={layer.in_features}, "
                f"out_features={layer.out_features}, "
                f"bias={layer.bias is not None}"
                ")"
            )

        if type(layer) is nn.BatchNorm1d:

            return (
                "BatchNorm1d("
                f"{layer.num_features}, "
                f"eps={layer.eps}, "
                f"momentum={layer.momentum}, "
                f"affine={layer.affine}, "
                f"track_running_stats={layer.track_running_stats}"
                ")"
            )

        raise RuntimeError(
            f"Unexpected layer type: {type(layer)}"
        )

    def legacy_component_representation(component):

        lines = [type(component).__name__ + "("]

        for name, layer in component.named_children():

            lines.append(
                f"  ({name}): "
                + legacy_layer_representation(layer)
            )

        lines.append(")")

        return "\n".join(lines)

    def instantiate_cvae_verified(
        model_module,
        checkpoint,
        device,
    ):

        config = model_module.CVAEConfig()

        model = model_module.OriginalCVAEOnlyBundle(
            config
        )

        state = checkpoint["model_state_dict"]

        assert set(model.state_dict()) == set(state)

        for name, tensor in model.state_dict().items():

            assert tensor.shape == state[name].shape
            assert tensor.dtype == state[name].dtype

        model.load_state_dict(state, strict=True)

        for name, tensor in model.state_dict().items():

            assert torch.equal(
                tensor.detach().cpu(),
                state[name].detach().cpu(),
            ), f"Tensor mismatch: {name}"

        parameter_count = sum(
            p.numel() for p in model.parameters()
        )

        assert parameter_count == 8865769

        payload = {
            "config": asdict(config),
            "components": {
                name: legacy_component_representation(
                    getattr(model, name)
                )
                for name in [
                    "encoder",
                    "decoder",
                    "motif_probe",
                    "qed_probe",
                ]
            },
            "model_family": "CVAE_ONLY",
        }

        historical_hash = hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        assert (
            historical_hash
            == ORIGINAL_ARCHITECTURE_SHA256
        )

        print("Historical architecture SHA-256: PASS")
        print("Strict checkpoint loading: PASS")
        print("Exact checkpoint tensor equality: PASS")

        model.to(device)
        model.eval()

        for parameter in model.parameters():
            parameter.requires_grad_(False)

        return model, historical_hash, parameter_count

    # ============================================================
    # 8. RELOAD CHECKPOINT AND RESUME SAVED BENCHMARK
    # ============================================================

    cvae_checkpoint = m25.torch_load(
        paths.checkpoint,
        map_location="cpu",
    )

    gc.collect()
    torch.cuda.empty_cache()

    print("\n" + "=" * 80)
    print("RESUMING MODULE 29G")
    print("=" * 80)

    print("Target budget:", RUN_TO_BUDGET)
    print("Existing completed batches will be reused.")

    exec(
        compile(
            continuation_path.read_text(),
            str(continuation_path),
            "exec",
        ),
        globals(),
    )
