"""Offline result tooling must not initialize the inference runtime."""

import importlib
import subprocess
import sys

import pytest


def test_artifact_analysis_does_not_import_torch():
    subprocess.run(
        [sys.executable, "-c", """
import sys
import imagined_future.capability
import imagined_future.completion_metrics
import imagined_future.artifact_publication
import imagined_future.artifact_verification
import imagined_future.cosmos3_capability_audit
assert 'torch' not in sys.modules
"""],
        check=True,
        timeout=60,
    )


def test_lazy_public_exports_preserve_api():
    import imagined_future

    expected = {
        "BranchPoint": "branching",
        "LatentFrameGroups": "frames",
        "SemanticFutureClamp": "interventions",
        "donor_steering": "metrics",
        "resample_frames": "interventions",
        "validate_replay_stability": "branching",
    }
    assert set(imagined_future.__all__) == set(expected)
    for name, module in expected.items():
        defining_module = importlib.import_module(f"imagined_future.{module}")
        assert getattr(imagined_future, name) is getattr(defining_module, name)
        assert name in dir(imagined_future)
    with pytest.raises(AttributeError, match="no attribute 'missing_export'"):
        imagined_future.missing_export
