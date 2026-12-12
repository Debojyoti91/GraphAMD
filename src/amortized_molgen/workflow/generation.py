"""Generate from matched anchors, supplied coordinates or condition latent banks."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from amortized_molgen.workflow.checkpoints import (
    load_checkpoint,
    require_compatible,
    runtime,
)
from amortized_molgen.workflow.dataset import encode_graph, identity, make_contract
from amortized_molgen.workflow.decoding import decode_latents, encode_latents
from amortized_molgen.workflow.registry import ConditionRegistry
from amortized_molgen.workflow.storage import write_json, write_jsonl
from amortized_molgen.workflow.student import student_endpoints
from amortized_molgen.workflow.surrogates import load_banks
from amortized_molgen.workflow.teacher import teacher_endpoints


def _resolve_checkpoint(value, path, kind, device, expected_hash):
    if value is None or isinstance(value, (str, Path)):
        return load_checkpoint(
            path if value is None else value,
            kind=kind,
            device=device,
            sha256=expected_hash,
        )
    if value.kind != kind:
        raise ValueError(f"Expected {kind} checkpoint, found {value.kind}")
    if expected_hash is not None and value.sha256 != expected_hash.lower():
        raise ValueError(f"{kind} checkpoint SHA-256 mismatch")
    value.model.to(device).eval()
    return value


def generate(
    config,
    *,
    cvae=None,
    student=None,
    surrogates=None,
    banks=None,
    starts=None,
    anchors=None,
    functions=None,
    hashes=None,
):
    """Decode all matched method/request attempts and return their raw records.

    Checkpoint arguments accept loaded Checkpoint objects or paths. Pass expected
    SHA-256 strings in hashes when using published checkpoint files.
    """
    workdir = Path(config.workdir)
    registry = ConditionRegistry.from_config(config, functions=functions)
    device = runtime(config)
    settings = config.generation
    hashes = hashes or {}
    cvae = _resolve_checkpoint(
        cvae, workdir / "cvae.npz", "cvae", device, hashes.get("cvae")
    )
    require_compatible(cvae, make_contract(config, registry))
    if "student" in settings.methods:
        student = _resolve_checkpoint(
            student, workdir / "student.npz", "student", device, hashes.get("student")
        )
        require_compatible(student, cvae.contract, cvae=cvae)
    alpha = settings.correction_strength
    if "student" in settings.methods and alpha is None:
        alpha = student.metadata["provenance"]["training_options"][
            "correction_strength"
        ]
    if "teacher" in settings.methods:
        surrogates = _resolve_checkpoint(
            surrogates,
            workdir / "surrogates.npz",
            "surrogates",
            device,
            hashes.get("surrogates"),
        )
        require_compatible(surrogates, cvae.contract, cvae=cvae)
        if "student" in settings.methods:
            require_compatible(student, cvae.contract, surrogates=surrogates)
    anchor_values = tuple(anchors) if anchors is not None else settings.anchors
    if starts is None and settings.latents_npy:
        raw = np.load(settings.latents_npy, allow_pickle=False)
        if not isinstance(raw, np.ndarray):
            raw.close()
            raise ValueError("generation.latents_npy must be one NumPy .npy array")
        starts = raw
    if starts is not None and anchor_values:
        raise ValueError("Specify either SMILES anchors or latent coordinates")
    source = "bank"
    if starts is not None:
        starts = np.asarray(starts, dtype=np.float32)
        if (
            starts.ndim != 2
            or starts.shape[1] != config.cvae.latent_dim
            or len(starts) == 0
            or not np.isfinite(starts).all()
        ):
            raise ValueError(
                f"Latent starts must be a nonempty finite (N, {config.cvae.latent_dim}) array"
            )
        source = "latent"
    elif anchor_values:
        adjacency, features, canonical = [], [], []
        for index, value in enumerate(anchor_values):
            molecule, smiles, reason = identity(value, config.graph)
            if molecule is None:
                raise ValueError(f"Anchor {index} is invalid: {reason}")
            try:
                bonds, atoms = encode_graph(molecule, config.graph)
            except ValueError as exc:
                raise ValueError(f"Anchor {index} ({smiles}): {exc}") from exc
            adjacency.append(bonds)
            features.append(atoms)
            canonical.append(smiles)
        adjacency, features = np.stack(adjacency), np.stack(features)
        source = "smiles"
    else:
        if banks is None or isinstance(banks, (str, Path)):
            banks = load_banks(workdir / "latent-banks.npz" if banks is None else banks)
        banks.check(
            cvae, surrogates=surrogates if "teacher" in settings.methods else None
        )

    records = []
    for request in settings.requests or registry.names:
        target = registry.index(request)
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, target, 231]))
        anchor_ids = None
        if source == "latent":
            base = starts
        elif source == "smiles":
            anchor_ids = canonical
            base = encode_latents(
                cvae.model,
                adjacency,
                features,
                np.full(len(canonical), target),
                settings.batch_size,
            )
        else:
            z = banks.latents["train", target]
            if not len(z):
                raise ValueError(f"No training bank anchors for {request!r}")
            selected = rng.choice(
                len(z), settings.count, replace=len(z) < settings.count
            )
            scale = np.maximum(z.std(axis=0, ddof=0), config.surrogates.minimum_scale)
            base = z[selected] + (
                settings.jitter_scale
                * rng.normal(size=(settings.count, z.shape[1]))
                * scale
            ).astype(np.float32)
            anchor_ids = banks.smiles["train", target][selected].tolist()

        for method in settings.methods:
            teacher_audit = None
            if method == "student":
                endpoint = student_endpoints(
                    student, base, target, alpha=alpha, batch_size=settings.batch_size
                )
            elif method == "teacher":
                endpoint, teacher_audit = teacher_endpoints(
                    config, surrogates, base, target, seed=int(rng.integers(0, 2**32))
                )
            else:
                endpoint = base
            decoded = decode_latents(
                cvae.model,
                endpoint,
                np.full(len(endpoint), target),
                config.graph,
                settings,
            )
            for i, (smiles, reason, bond_count) in enumerate(decoded):
                record = {
                    "attempt_id": len(records),
                    "start_index": i,
                    "start_source": source,
                    "request": request,
                    "method": method,
                    "anchor_smiles": anchor_ids[i] if anchor_ids else None,
                    "smiles": smiles,
                    "decode_reason": reason,
                    "selected_bond_count": bond_count,
                    "latent_displacement_rms": float(
                        np.sqrt(np.mean((endpoint[i] - base[i]) ** 2))
                    ),
                }
                if teacher_audit is not None:
                    record.update(
                        {key: array[i].item() for key, array in teacher_audit.items()}
                    )
                records.append(record)
    write_jsonl(workdir / "attempts.jsonl", records)
    write_json(
        workdir / "generation.json",
        {
            "attempts": len(records),
            "start_source": source,
            "seed": config.seed,
            "checkpoint_sha256": {
                "cvae": cvae.sha256,
                "student": student.sha256 if "student" in settings.methods else None,
                "surrogates": surrogates.sha256
                if "teacher" in settings.methods
                else None,
            },
            "generation": asdict(settings),
            "student_correction_strength": alpha,
            "objectives": [asdict(item) for item in config.objectives],
            "teacher": asdict(config.teacher)
            if "teacher" in settings.methods
            else None,
        },
    )
    return records
