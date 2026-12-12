"""Archive-independent public API for preprocessing, training and generation."""

from importlib import import_module

from amortized_molgen.workflow.config import PipelineConfig, load_config
from amortized_molgen.workflow.dataset import load_dataset, preprocess
from amortized_molgen.workflow.evaluation import evaluate, load_reference
from amortized_molgen.workflow.registry import ConditionRegistry

_LAZY = {
    "generate": "generation",
    "load_banks": "surrogates",
    "load_checkpoint": "checkpoints",
    "load_pairs": "teacher",
    "optimize": "teacher",
    "run": "pipeline",
    "student_endpoints": "student",
    "teacher_endpoints": "teacher",
    "train_cvae": "cvae",
    "train_student": "student",
    "train_surrogates": "surrogates",
}

__all__ = [
    "ConditionRegistry",
    "PipelineConfig",
    "evaluate",
    "load_config",
    "load_dataset",
    "load_reference",
    "preprocess",
    *_LAZY,
]


def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(name)
    value = getattr(import_module(f".{_LAZY[name]}", __name__), name)
    globals()[name] = value
    return value
