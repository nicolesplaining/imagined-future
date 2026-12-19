"""Causal interventions for jointly generated action and future latents."""

from importlib import import_module

_EXPORT_MODULES = {
    "BranchPoint": "branching",
    "LatentFrameGroups": "frames",
    "SemanticFutureClamp": "interventions",
    "donor_steering": "metrics",
    "resample_frames": "interventions",
    "validate_replay_stability": "branching",
}


def __getattr__(name):
    """Keep artifact analysis independent of the model's Torch runtime."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORT_MODULES[name]}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "BranchPoint",
    "LatentFrameGroups",
    "SemanticFutureClamp",
    "donor_steering",
    "resample_frames",
    "validate_replay_stability",
]
