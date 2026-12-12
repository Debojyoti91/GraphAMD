"""Validated JSON configuration for archive-independent workflows."""

from __future__ import annotations

import json
import math
import types
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Union, get_args, get_origin, get_type_hints

from rdkit import Chem

from amortized_molgen.chemistry.preprocessing import ATOM_TYPES, BOND_CHANNELS


def _parse(kind, value, name):
    if kind is type(None):
        if value is None:
            return None
    elif is_dataclass(kind):
        if isinstance(value, dict):
            hints = get_type_hints(kind)
            unknown = set(value) - hints.keys()
            if unknown:
                raise ValueError(f"{name}: unknown keys {', '.join(sorted(unknown))}")
            kwargs = {
                key: _parse(hints[key], item, f"{name}.{key}")
                for key, item in value.items()
            }
            try:
                return kind(**kwargs)
            except TypeError as exc:
                raise ValueError(f"{name}: {exc}") from exc
    elif get_origin(kind) in (types.UnionType, Union):
        for option in get_args(kind):
            try:
                return _parse(option, value, name)
            except ValueError:
                continue
    elif get_origin(kind) is tuple:
        if isinstance(value, (tuple, list)):
            subtype = get_args(kind)[0]
            return tuple(
                _parse(subtype, item, f"{name}[{i}]") for i, item in enumerate(value)
            )
    elif kind is float:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    elif type(value) is kind:
        return value
    raise ValueError(f"{name}: expected {kind}, got {value!r}")


def parse_settings(kind, value, name):
    """Validate nested data and reject misspelled configuration keys."""
    return _parse(kind, value, name)


def positive_fields(settings, *names):
    for name in names:
        if getattr(settings, name) <= 0:
            raise ValueError(f"{name} must be positive")


def nonnegative_fields(settings, *names):
    for name in names:
        if getattr(settings, name) < 0:
            raise ValueError(f"{name} must be nonnegative")


def _validate_training(settings):
    positive_fields(settings, "epochs", "batch_size", "learning_rate", "patience")
    nonnegative_fields(settings, "min_delta", "weight_decay")


@dataclass(frozen=True)
class Range:
    name: str
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self):
        if not self.name or (self.minimum is None and self.maximum is None):
            raise ValueError("A range needs a property name and at least one bound")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(f"{self.name}: minimum exceeds maximum")

    def contains(self, value):
        return (self.minimum is None or value >= self.minimum) and (
            self.maximum is None or value <= self.maximum
        )


@dataclass(frozen=True)
class Motif:
    name: str
    kind: str
    value: str

    def __post_init__(self):
        if not self.name.strip() or self.name == "__unconditional__" or not self.value:
            raise ValueError("Motifs need a nonempty, non-reserved name and a value")
        if self.kind not in ("historical", "smarts", "python"):
            raise ValueError(
                f"{self.name}: motif kind must be historical, smarts or python"
            )


@dataclass(frozen=True)
class Property:
    name: str
    descriptor: str | None = None
    column: str | None = None
    function: str | None = None

    def __post_init__(self):
        if not self.name.strip() or not any(
            (self.descriptor, self.column, self.function)
        ):
            raise ValueError(
                "Properties need a name and a descriptor, column or function"
            )
        if self.descriptor is not None and self.function is not None:
            raise ValueError(f"{self.name}: choose one computed property evaluator")


@dataclass(frozen=True)
class Objective:
    name: str
    goal: str = "maximize"
    weight: float = 1.0
    target: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    scale: float | None = None

    def __post_init__(self):
        positive_fields(self, "weight")
        if not self.name:
            raise ValueError("Objectives need a property name")
        if self.scale is not None and self.scale <= 0:
            raise ValueError(f"{self.name}: objective scale must be positive")
        if self.goal == "range":
            Range(self.name, self.minimum, self.maximum)
        if self.goal == "target" and self.target is None:
            raise ValueError(f"{self.name}: target objective needs a target value")
        if self.goal not in ("maximize", "minimize", "target", "range"):
            raise ValueError(f"{self.name}: unknown objective goal {self.goal!r}")
        if self.goal != "target" and self.target is not None:
            raise ValueError(f"{self.name}: target requires goal 'target'")
        if self.goal != "range" and (
            self.minimum is not None or self.maximum is not None
        ):
            raise ValueError(f"{self.name}: minimum and maximum require goal 'range'")


@dataclass(frozen=True)
class GraphConfig:
    max_atoms: int = 37
    min_atoms: int = 3
    atom_types: tuple[str, ...] = ATOM_TYPES
    bond_channels: tuple[str, ...] = BOND_CHANNELS
    standardization: str = "cleanup_parent_uncharge"
    stereo: str = "ignore"

    def __post_init__(self):
        if not 1 <= self.min_atoms <= self.max_atoms:
            raise ValueError(
                "Graph atom limits must satisfy 1 <= min_atoms <= max_atoms"
            )
        if (
            len(self.atom_types) < 2
            or self.atom_types[0] != "PAD"
            or len(set(self.atom_types)) != len(self.atom_types)
            or not set(self.atom_types) - {"PAD", "UNK"}
        ):
            raise ValueError(
                "atom_types must start with PAD and contain unique elements; UNK is optional"
            )
        periodic_table = Chem.GetPeriodicTable()
        supported = {
            periodic_table.GetElementSymbol(i)
            for i in range(2, 119)
            if periodic_table.GetDefaultValence(i) > 0
        }
        unknown = set(self.atom_types) - supported - {"PAD", "UNK"}
        if unknown:
            raise ValueError(f"Unsupported atom types: {', '.join(sorted(unknown))}")
        if (
            len(self.bond_channels) < 2
            or self.bond_channels[0] != "NO_BOND"
            or len(set(self.bond_channels)) != len(self.bond_channels)
            or not set(self.bond_channels) <= set(BOND_CHANNELS)
        ):
            raise ValueError(
                "bond_channels must start with NO_BOND and contain a unique subset of SINGLE, DOUBLE, TRIPLE, AROMATIC"
            )
        if self.standardization not in (
            "preserve",
            "cleanup",
            "cleanup_parent",
            "cleanup_parent_uncharge",
        ):
            raise ValueError(f"Unknown standardization policy: {self.standardization}")
        if self.stereo not in ("ignore", "reject"):
            raise ValueError("graph.stereo must be ignore or reject")


@dataclass(frozen=True)
class DatasetConfig:
    csv: str | None = None
    smiles_column: str = "smiles"
    split: str = "molecule"
    fractions: tuple[float, ...] = (0.8, 0.1, 0.1)
    filters: tuple[Range, ...] = ()
    require_motif: bool = False
    max_rows: int | None = None

    def __post_init__(self):
        if not self.smiles_column:
            raise ValueError("dataset.smiles_column cannot be empty")
        if self.split not in ("molecule", "scaffold"):
            raise ValueError("dataset.split must be molecule or scaffold")
        if (
            len(self.fractions) != 3
            or min(self.fractions) <= 0
            or not math.isclose(sum(self.fractions), 1.0)
        ):
            raise ValueError(
                "dataset.fractions must contain three positive fractions summing to one"
            )
        if self.max_rows is not None and self.max_rows < 1:
            raise ValueError("dataset.max_rows must be positive")


@dataclass(frozen=True)
class Training:
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-3
    patience: int = 10
    min_delta: float = 0.0
    weight_decay: float = 0.0

    def __post_init__(self):
        _validate_training(self)


@dataclass(frozen=True)
class CVAEOptions(Training):
    latent_dim: int = 128
    encoder_hidden: int = 512
    decoder_hidden: int = 512
    condition_embed_dim: int = 96
    auxiliary_hidden: int = 256
    min_kl_weight: float = 0.0
    max_kl_weight: float = 0.015
    kl_warmup_epochs: int = 30
    motif_loss_weight: float = 0.75
    qed_loss_weight: float = 0.10
    reconstruction_loss_weight: float = 1.0
    gradient_clip_norm: float = 5.0
    no_bond_weight: float = 0.12
    real_bond_weight: float = 1.0
    pad_atom_weight: float = 0.20
    real_atom_weight: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        positive_fields(
            self,
            "latent_dim",
            "decoder_hidden",
            "condition_embed_dim",
            "auxiliary_hidden",
            "gradient_clip_norm",
            "no_bond_weight",
            "real_bond_weight",
            "pad_atom_weight",
            "real_atom_weight",
        )
        nonnegative_fields(
            self,
            "min_kl_weight",
            "kl_warmup_epochs",
            "motif_loss_weight",
            "qed_loss_weight",
            "reconstruction_loss_weight",
        )
        if (
            self.encoder_hidden < 2
            or self.max_kl_weight < self.min_kl_weight
            or self.batch_size < 2
        ):
            raise ValueError(
                "CVAE requires encoder_hidden and batch_size >= 2 and max_kl_weight >= min_kl_weight"
            )

    def architecture(self, graph, condition_dim):
        keys = {field.name for field in fields(self)} - {
            "epochs",
            "batch_size",
            "patience",
            "min_delta",
            "weight_decay",
        }
        return {
            **{key: getattr(self, key) for key in keys},
            "max_atoms": graph.max_atoms,
            "atom_dim": len(graph.atom_types),
            "bond_dim": len(graph.bond_channels),
            "condition_dim": condition_dim,
        }


@dataclass(frozen=True)
class Surrogates(Training):
    ensemble_size: int = 3
    hidden_dim: int = 384
    layers: int = 4
    condition_embed_dim: int = 48
    dropout: float = 0.10
    bank_limit: int = 12000
    outcomes_per_condition: int = 3000
    validation_outcomes_per_condition: int = 500
    test_outcomes_per_condition: int = 500
    neighborhood_scales: tuple[float, ...] = (0.0, 0.025, 0.05, 0.075, 0.10)
    include_decoded_outcomes: bool = True
    minimum_scale: float = 1e-4
    gradient_clip_norm: float = 5.0

    def __post_init__(self):
        super().__post_init__()
        positive_fields(
            self,
            "ensemble_size",
            "hidden_dim",
            "layers",
            "condition_embed_dim",
            "bank_limit",
            "outcomes_per_condition",
            "validation_outcomes_per_condition",
            "test_outcomes_per_condition",
            "minimum_scale",
            "gradient_clip_norm",
        )
        if self.bank_limit < 2 or not 0 <= self.dropout < 1:
            raise ValueError("Surrogates require bank_limit >= 2 and dropout in [0, 1)")
        if not self.neighborhood_scales or min(self.neighborhood_scales) < 0:
            raise ValueError(
                "surrogates.neighborhood_scales must contain nonnegative scales"
            )


@dataclass(frozen=True)
class Teacher:
    candidate_count: int = 16
    candidate_local_scales: tuple[float, ...] = (0.025, 0.05, 0.075, 0.10)
    max_correction_rms: float = 0.10
    gradient_steps: int = 8
    gradient_step_size: float = 0.025
    uncertainty_penalty: float = 0.15
    displacement_penalty: float = 0.25
    structural_weight: float = 0.75
    validity_weight: float = 0.35
    quality_weight: float = 0.75
    novelty_weight: float = 0.0
    pairs_per_condition: int = 1000
    validation_pairs_per_condition: int = 250
    test_pairs_per_condition: int = 250
    jitter_scale: float = 0.15
    batch_size: int = 256

    def __post_init__(self):
        positive_fields(
            self,
            "candidate_count",
            "pairs_per_condition",
            "validation_pairs_per_condition",
            "test_pairs_per_condition",
            "batch_size",
        )
        nonnegative_fields(
            self,
            "gradient_steps",
            "gradient_step_size",
            "max_correction_rms",
            "uncertainty_penalty",
            "displacement_penalty",
            "structural_weight",
            "validity_weight",
            "quality_weight",
            "novelty_weight",
            "jitter_scale",
        )
        if self.pairs_per_condition < 2:
            raise ValueError("teacher.pairs_per_condition must be at least two")
        if not self.candidate_local_scales or min(self.candidate_local_scales) < 0:
            raise ValueError(
                "teacher.candidate_local_scales must contain nonnegative scales"
            )


@dataclass(frozen=True)
class Student(Training):
    hidden_dim: int = 512
    residual_blocks: int = 4
    dropout: float = 0.05
    minimum_scale: float = 1e-4
    correction_strength: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        positive_fields(self, "hidden_dim", "minimum_scale")
        nonnegative_fields(self, "residual_blocks", "correction_strength")
        if not 0 <= self.dropout < 1:
            raise ValueError("student.dropout must be in [0, 1)")


DEFAULT_LIMITS = (
    Range("mw", maximum=500),
    Range("logp", maximum=5),
    Range("qed", minimum=0.25),
    Range("hbd", maximum=5),
    Range("hba", maximum=10),
)


@dataclass(frozen=True)
class Qualification:
    reference_csv: str | None = None
    reference_smiles_column: str = "smiles"
    limits: tuple[Range, ...] = DEFAULT_LIMITS
    require_structural_compliance: bool = True
    require_novel: bool = False
    scaffold_mode: str = "typed"
    require_novel_scaffold: bool = False

    def __post_init__(self):
        if (
            self.require_novel or self.require_novel_scaffold
        ) and not self.reference_csv:
            raise ValueError(
                "Novelty qualification requires an explicit qualification.reference_csv"
            )
        if self.scaffold_mode not in ("typed", "generic"):
            raise ValueError("qualification.scaffold_mode must be typed or generic")


@dataclass(frozen=True)
class Generation:
    count: int = 100
    batch_size: int = 256
    requests: tuple[str, ...] = ()
    methods: tuple[str, ...] = ("student",)
    anchors: tuple[str, ...] = ()
    latents_npy: str | None = None
    correction_strength: float | None = None
    jitter_scale: float = 0.15
    threshold: float = 0.5
    decode_mode: str = "patched_arom1_ringfirst"
    budget_mode: str = "atom_count"
    budget_multiplier: float = 1.0

    def __post_init__(self):
        positive_fields(self, "count", "batch_size")
        nonnegative_fields(self, "jitter_scale", "budget_multiplier")
        if self.anchors and self.latents_npy:
            raise ValueError("Provide either SMILES anchors or latents_npy")
        if self.correction_strength is not None and self.correction_strength < 0:
            raise ValueError("generation.correction_strength must be nonnegative")
        if (
            not self.methods
            or not set(self.methods) <= {"base", "student", "teacher"}
            or len(set(self.methods)) != len(self.methods)
        ):
            raise ValueError(
                "generation.methods must list unique choices from base, student and teacher"
            )
        if len(set(self.requests)) != len(self.requests):
            raise ValueError("generation.requests must be unique")
        if not 0 <= self.threshold <= 1:
            raise ValueError("generation.threshold must be in [0, 1]")
        if self.decode_mode not in (
            "patched_arom1_ringfirst",
            "patched_arom1_ringfirst_repair",
        ):
            raise ValueError(
                "generation.decode_mode must be a supported ring-first mode"
            )
        if self.budget_mode not in ("none", "atom_count", "prob_sum"):
            raise ValueError(
                "generation.budget_mode must be none, atom_count or prob_sum"
            )


@dataclass(frozen=True)
class PipelineConfig:
    workdir: str = "molgen-run"
    seed: int = 42
    device: str = "auto"
    cpu_threads: int | None = None
    dataset: DatasetConfig = DatasetConfig()
    graph: GraphConfig = GraphConfig()
    condition_profile: str = "custom"
    conditions: tuple[Motif, ...] = ()
    properties: tuple[Property, ...] = ()
    objectives: tuple[Objective, ...] = (Objective("qed"),)
    cvae: CVAEOptions = CVAEOptions()
    surrogates: Surrogates = Surrogates()
    teacher: Teacher = Teacher()
    student: Student = Student()
    qualification: Qualification = Qualification()
    generation: Generation = Generation()

    def __post_init__(self):
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if self.cpu_threads is not None and self.cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        if self.device not in ("auto", "cpu", "mps", "cuda") and not (
            self.device.startswith("cuda:") and self.device[5:].isdigit()
        ):
            raise ValueError("device must be auto, cpu, mps, cuda or cuda:<index>")
        if self.condition_profile not in ("custom", "historical"):
            raise ValueError("condition_profile must be custom or historical")
        if self.condition_profile == "historical" and self.conditions:
            raise ValueError(
                "Historical profile supplies its frozen ordering; use custom to mix predicates"
            )
        if (
            self.dataset.require_motif
            and self.condition_profile == "custom"
            and not self.conditions
        ):
            raise ValueError(
                "dataset.require_motif requires at least one configured motif"
            )
        if self.teacher.novelty_weight and not self.qualification.reference_csv:
            raise ValueError(
                "teacher.novelty_weight needs an explicit qualification.reference_csv"
            )
        if self.teacher.novelty_weight and not self.surrogates.include_decoded_outcomes:
            raise ValueError(
                "teacher.novelty_weight requires surrogates.include_decoded_outcomes"
            )

    @classmethod
    def from_mapping(cls, mapping):
        return parse_settings(cls, mapping, "config")


def load_config(path: str | Path) -> PipelineConfig:
    """Load JSON and resolve paths against the configuration file's directory."""
    path = Path(path).resolve()
    config = PipelineConfig.from_mapping(json.loads(path.read_text(encoding="utf-8")))

    def resolve(value):
        return str((path.parent / value).resolve()) if value is not None else None

    return replace(
        config,
        workdir=resolve(config.workdir),
        dataset=replace(config.dataset, csv=resolve(config.dataset.csv)),
        qualification=replace(
            config.qualification,
            reference_csv=resolve(config.qualification.reference_csv),
        ),
        generation=replace(
            config.generation, latents_npy=resolve(config.generation.latents_npy)
        ),
    )
