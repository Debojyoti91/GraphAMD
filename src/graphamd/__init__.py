"""GraphAMD (Graph-based Amortized Molecular Design)."""

from importlib import import_module

from amortized_molgen import __version__ as __version__

__all__ = ["__version__", "workflow"]


def __getattr__(name):
    if name == "workflow":
        return import_module(".workflow", __name__)
    raise AttributeError(name)
