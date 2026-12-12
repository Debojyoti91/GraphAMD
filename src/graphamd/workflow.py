"""Public GraphAMD workflow API."""

from amortized_molgen import workflow as _workflow

__all__ = _workflow.__all__


def __getattr__(name):
    if name in __all__:
        return getattr(_workflow, name)
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
