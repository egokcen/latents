"""Tests for benchmark source and environment provenance."""

import importlib.metadata
import json
import platform

import torch

import latents
from benchmarks._common.provenance import (
    collect_environment_provenance,
    collect_source_provenance,
)


class TestSourceProvenance:
    """Tests for provenance describing the benchmarked source tree."""

    def test_records_repository_revision_and_package_version(self) -> None:
        """Source provenance identifies both Git state and installed Latents."""
        actual = collect_source_provenance()

        assert isinstance(actual["git_commit"], str)
        assert actual["git_commit"]
        assert isinstance(actual["git_dirty"], bool)
        assert actual["latents_version"] == latents.__version__
        json.dumps(actual)


class TestEnvironmentProvenance:
    """Tests for software, hardware, and device provenance."""

    def test_records_cpu_environment_as_json_compatible_values(self) -> None:
        """CPU provenance records the active interpreter and core dependencies."""
        actual = collect_environment_provenance(device="cpu")

        assert actual["software"] == {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": importlib.metadata.version("numpy"),
            "scipy": importlib.metadata.version("scipy"),
            "joblib": importlib.metadata.version("joblib"),
        }
        assert actual["device"] == {"name": "cpu", "type": "cpu"}
        assert actual["hardware"]["cpu_count_logical"] is not None
        assert actual["hardware"]["memory_bytes"] > 0
        json.dumps(actual)
