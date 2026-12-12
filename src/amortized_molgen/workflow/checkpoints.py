"""Portable checkpoints for user-trained models using numeric arrays and JSON."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch
from rdkit import rdBase

from amortized_molgen import __version__
from amortized_molgen.models.cvae_model import CVAEConfig, OriginalCVAEOnlyBundle
from amortized_molgen.optimization.residual import (
    DirectConditionalResidualMLP,
    ResidualConfig,
)
from amortized_molgen.optimization.teacher import (
    ConditionalLatentRanker,
    Module14Config,
)
from amortized_molgen.workflow.config import GraphConfig, parse_settings
from amortized_molgen.workflow.storage import atomic_path, digest, json_text

FORMAT = "amortized-molgen.workflow.v1"


def runtime(config):
    device = config.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    device = torch.device(device)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"Requested device {device} is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Requested Apple MPS device is unavailable")
    if device.type == "cpu" and config.cpu_threads is not None:
        torch.set_num_threads(config.cpu_threads)
    return device


def seed_torch(seed):
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def metadata_for(kind, architecture, dataset, device, *, provenance):
    return {
        "format": FORMAT,
        "kind": kind,
        "software_version": __version__,
        "architecture": architecture,
        "contract": dataset.contract,
        "preprocessing": dataset.metadata["preprocessing"],
        "provenance": {
            "dataset_sha256": dataset.sha256,
            "source_sha256": dataset.metadata["source_sha256"],
            "torch": str(torch.__version__),
            "rdkit": rdBase.rdkitVersion,
            "preprocessing_rdkit": dataset.metadata["rdkit"],
            "device": str(device),
            **provenance,
        },
    }


def _encode_training(value, arrays):
    if isinstance(value, torch.Tensor):
        name = f"training/{len(arrays)}"
        arrays[name] = value.detach().cpu().numpy()
        return {"tensor": name}
    if isinstance(value, dict):
        return {
            "mapping": [
                [key, _encode_training(item, arrays)] for key, item in value.items()
            ]
        }
    if isinstance(value, (tuple, list)):
        return {
            "tuple" if isinstance(value, tuple) else "list": [
                _encode_training(item, arrays) for item in value
            ]
        }
    if value is None or type(value) in (int, float, str, bool):
        return value
    raise TypeError(
        f"Unsupported checkpoint training-state type: {type(value).__name__}"
    )


def _numeric(archive, name):
    array = archive[name]
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError(
            f"Checkpoint array {name!r} must contain finite numeric values"
        )
    return array


def _decode_training(value, archive):
    if type(value) in (int, float, str, bool) or value is None:
        return value
    if "tensor" in value and value["tensor"].startswith("training/"):
        return torch.from_numpy(_numeric(archive, value["tensor"]))
    if "mapping" in value:
        return {key: _decode_training(item, archive) for key, item in value["mapping"]}
    if "tuple" in value:
        return tuple(_decode_training(item, archive) for item in value["tuple"])
    if "list" in value:
        return [_decode_training(item, archive) for item in value["list"]]
    raise ValueError("Invalid checkpoint training state")


def save_checkpoint(path, model, metadata, *, normalization=None, training=None):
    arrays = {"metadata": np.asarray(json_text(metadata))}
    arrays.update(
        {
            f"state/{key}": tensor.detach().cpu().numpy()
            for key, tensor in model.state_dict().items()
        }
    )
    arrays.update(
        {
            f"normalization/{key}": np.asarray(value)
            for key, value in (normalization or {}).items()
        }
    )
    if training is not None:
        arrays["training_state"] = np.asarray(
            json_text(_encode_training(training, arrays))
        )
    with atomic_path(path) as temporary, temporary.open("wb") as stream:
        np.savez(stream, **arrays)


@dataclass
class Checkpoint:
    model: torch.nn.Module
    metadata: dict
    normalization: dict[str, np.ndarray]
    sha256: str
    training: dict | None

    @property
    def contract(self):
        return self.metadata["contract"]

    @property
    def kind(self):
        return self.metadata["kind"]


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"Invalid checkpoint {name}")
    return value


def make_model(kind, architecture, contract):
    latent = _positive_int(contract["latent_dim"], "latent dimension")
    names = contract["condition_names"]
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
    ):
        raise ValueError("Invalid checkpoint condition ordering")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate checkpoint condition names")
    expected_names = [motif["name"] for motif in contract["registry"]["motifs"]] or [
        "__unconditional__"
    ]
    if names != expected_names:
        raise ValueError("Checkpoint registry disagrees with stored condition ordering")
    graph = parse_settings(GraphConfig, contract["graph"], "checkpoint graph")
    n_targets = len(names)
    if kind == "cvae":
        options = parse_settings(
            CVAEConfig, architecture, "checkpoint CVAE architecture"
        )
        expected = (
            graph.max_atoms,
            len(graph.atom_types),
            len(graph.bond_channels),
            n_targets,
            latent,
        )
        actual = (
            options.max_atoms,
            options.atom_dim,
            options.bond_dim,
            options.condition_dim,
            options.latent_dim,
        )
        if actual != expected:
            raise ValueError(
                "CVAE architecture disagrees with graph, registry or latent dimensions"
            )
        return OriginalCVAEOnlyBundle(options)
    if kind == "student":
        options = parse_settings(
            ResidualConfig, architecture, "checkpoint student architecture"
        )
        _positive_int(options.hidden_dim, "student width")
        if options.residual_blocks < 0 or not 0 <= options.dropout < 1:
            raise ValueError("Invalid student depth or dropout")
        return DirectConditionalResidualMLP(
            options, latent_dim=latent, n_targets=n_targets
        )
    if kind == "surrogates":
        size = _positive_int(architecture["ensemble_size"], "ensemble size")
        ranker_config = parse_settings(
            Module14Config, architecture["ranker"], "checkpoint ranker architecture"
        )
        for key in ("ranker_hidden_dim", "ranker_layers", "ranker_condition_dim"):
            _positive_int(getattr(ranker_config, key), key)
        if not 0 <= ranker_config.ranker_dropout < 1:
            raise ValueError("Invalid ranker dropout")
        properties = architecture["property_heads"]
        if (
            not isinstance(properties, list)
            or len(set(properties)) != len(properties)
            or "qed" in properties
        ):
            raise ValueError("Invalid ranker property head names")
        return torch.nn.ModuleList(
            [
                ConditionalLatentRanker(
                    cfg=ranker_config,
                    latent_dim=latent,
                    n_targets=n_targets,
                    property_dim=len(properties),
                )
                for _ in range(size)
            ]
        )
    raise ValueError(f"Unknown generic checkpoint kind {kind!r}")


def _normalization(kind, values, contract, architecture):
    shape = (len(contract["condition_names"]), contract["latent_dim"])
    expected = {
        "cvae": {},
        "student": {"means": shape, "scales": shape, "mean_residual_std": shape},
        "surrogates": {
            "means": shape,
            "scales": shape,
            "property_means": (len(architecture.get("property_heads", ())),),
            "property_scales": (len(architecture.get("property_heads", ())),),
        },
    }[kind]
    if set(values) != set(expected):
        raise ValueError("Missing or unexpected checkpoint normalization statistics")
    result = {}
    for name, size in expected.items():
        value = values[name]
        if tuple(value.shape) != size:
            raise ValueError(f"Invalid normalization shape for {name}; expected {size}")
        array = value.astype(np.float32, copy=False)
        if not np.isfinite(array).all() or ("scales" in name and np.any(array <= 0)):
            raise ValueError(f"Invalid normalization values for {name}")
        result[name] = array
    return result


def load_checkpoint(path, *, kind=None, device="cpu", sha256=None) -> Checkpoint:
    """Load a generic CVAE, surrogate ensemble or student; optionally verify its SHA-256."""
    path = Path(path)
    actual = digest(path)
    if sha256 is not None and sha256.lower() != actual:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path.name}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            state = {
                name.removeprefix("state/"): torch.from_numpy(_numeric(archive, name))
                for name in archive.files
                if name.startswith("state/")
            }
            normalization = {
                name.removeprefix("normalization/"): _numeric(archive, name)
                for name in archive.files
                if name.startswith("normalization/")
            }
            training = (
                _decode_training(json.loads(archive["training_state"].item()), archive)
                if "training_state" in archive.files
                else None
            )
        model_kind = metadata["kind"]
        if metadata.get("format") != FORMAT:
            raise ValueError("Unsupported generic checkpoint format")
        if kind is not None and model_kind != kind:
            raise ValueError(f"Expected {kind}, found {model_kind}")
        if not metadata["software_version"] or not isinstance(
            metadata["preprocessing"], dict
        ):
            raise ValueError("Missing checkpoint software or preprocessing metadata")
        provenance = metadata["provenance"]
        for key in ("dataset_sha256", "source_sha256"):
            value = provenance[key]
            if len(value) != 64 or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise ValueError(f"Invalid checkpoint provenance {key}")
        contract, architecture = metadata["contract"], metadata["architecture"]
        model = make_model(model_kind, architecture, contract)
        stats = _normalization(model_kind, normalization, contract, architecture)
        model.load_state_dict(state, strict=True)
        if digest(path) != actual:
            raise ValueError("Checkpoint changed while it was being loaded")
    except (
        KeyError,
        TypeError,
        AttributeError,
        BadZipFile,
        OSError,
        EOFError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise ValueError(f"Cannot load generic checkpoint {path}: {exc}") from exc
    return Checkpoint(model.to(device).eval(), metadata, stats, actual, training)


def require_compatible(
    checkpoint, contract, *, dataset=None, cvae=None, surrogates=None
):
    if json_text(checkpoint.contract) != json_text(contract):
        raise ValueError(
            f"{checkpoint.kind} checkpoint has an incompatible graph, condition order or latent dimensions"
        )
    source = checkpoint.metadata["provenance"]
    if dataset is not None and source["dataset_sha256"] != dataset.sha256:
        raise ValueError(
            f"{checkpoint.kind} checkpoint was trained on a different prepared dataset"
        )
    if cvae is not None and source.get("cvae_sha256") != cvae.sha256:
        raise ValueError(
            f"{checkpoint.kind} checkpoint requires the exact CVAE used during its training"
        )
    if surrogates is not None and source.get("surrogates_sha256") != surrogates.sha256:
        raise ValueError(
            f"{checkpoint.kind} checkpoint requires the exact surrogate ensemble used during its training"
        )


def finite_loss(loss):
    if not math.isfinite(float(loss.detach().cpu())):
        raise FloatingPointError("Non-finite loss encountered")
