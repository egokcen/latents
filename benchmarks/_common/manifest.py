"""Versioned manifests for benchmark results and provenance."""

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

_BENCHMARK_FORMAT_VERSION = 1
_TOP_LEVEL_KEYS = {
    "benchmark_format_version",
    "benchmark_run_id",
    "created_at",
    "study",
    "source",
    "environment",
    "execution",
    "randomness",
    "results",
}


def _validate_mapping(name: str, value: object) -> None:
    """Require a string-keyed mapping for one flexible manifest section."""
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        msg = f"{name} must be a mapping with string keys."
        raise TypeError(msg)


def _validate_nonempty_string(name: str, value: object) -> None:
    """Require a nonempty string for one manifest identifier."""
    if not isinstance(value, str):
        msg = f"{name} must be a string."
        raise TypeError(msg)
    if not value:
        msg = f"{name} must be nonempty."
        raise ValueError(msg)


def _require_keys(
    mapping: Mapping[str, object],
    expected: set[str],
    *,
    section: str,
) -> None:
    """Require exactly the supported keys in one fixed manifest section."""
    actual = set(mapping)
    missing = expected - actual
    unsupported = actual - expected
    if missing:
        msg = f"{section} is missing required keys: {sorted(missing)}."
        raise ValueError(msg)
    if unsupported:
        msg = f"{section} contains unsupported keys: {sorted(unsupported)}."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class BenchmarkManifest:
    """Record the configuration and provenance of one benchmark invocation.

    Parameters
    ----------
    benchmark_run_id : str
        Nonempty identifier shared by the manifest and its result rows.
    created_at : str
        Nonempty timestamp describing when the benchmark invocation began.
    study_name : str
        Nonempty stable name of the benchmark study.
    study_configuration : mapping of str to object
        Complete serialized study configuration.
    source : mapping of str to object
        Source provenance, such as the Git commit and Latents version.
    environment : mapping of str to object
        Software, hardware, and operating-system provenance.
    execution : mapping of str to object
        Execution settings relevant to interpreting the results.
    base_seed : int
        Nonnegative base seed used to derive benchmark random streams.
    result_files : tuple of str
        Nonempty relative paths to result files expected from the invocation.
    benchmark_format_version : int, default 1
        Version governing this manifest and its referenced result files.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If a required string or result-file collection is empty, the base seed is
        negative, or the format version is unsupported.

    Notes
    -----
    The mapping fields allow different studies to record appropriate configuration
    and provenance without changing the top-level manifest schema. Treat their
    contents as read-only. Expected result files need not exist when the manifest is
    created; this allows the manifest to define a run before computation begins.
    """

    benchmark_run_id: str
    created_at: str
    study_name: str
    study_configuration: Mapping[str, object]
    source: Mapping[str, object]
    environment: Mapping[str, object]
    execution: Mapping[str, object]
    base_seed: int
    result_files: tuple[str, ...]
    benchmark_format_version: int = _BENCHMARK_FORMAT_VERSION

    def __post_init__(self) -> None:
        for name in ("benchmark_run_id", "created_at", "study_name"):
            _validate_nonempty_string(name, getattr(self, name))
        for name in ("study_configuration", "source", "environment", "execution"):
            _validate_mapping(name, getattr(self, name))

        if type(self.base_seed) is not int:
            msg = "base_seed must be an integer."
            raise TypeError(msg)
        if self.base_seed < 0:
            msg = "base_seed must be nonnegative."
            raise ValueError(msg)
        if not isinstance(self.result_files, tuple) or any(
            not isinstance(path, str) for path in self.result_files
        ):
            msg = "result_files must be a tuple of strings."
            raise TypeError(msg)
        if not self.result_files or any(not path for path in self.result_files):
            msg = "result_files must contain nonempty paths."
            raise ValueError(msg)
        if type(self.benchmark_format_version) is not int:
            msg = "benchmark_format_version must be an integer."
            raise TypeError(msg)
        if self.benchmark_format_version != _BENCHMARK_FORMAT_VERSION:
            msg = (
                "Unsupported benchmark format version: "
                f"{self.benchmark_format_version}."
            )
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        """Return the hierarchical mapping stored in the JSON manifest."""
        return {
            "benchmark_format_version": self.benchmark_format_version,
            "benchmark_run_id": self.benchmark_run_id,
            "created_at": self.created_at,
            "study": {
                "name": self.study_name,
                "configuration": dict(self.study_configuration),
            },
            "source": dict(self.source),
            "environment": dict(self.environment),
            "execution": dict(self.execution),
            "randomness": {"base_seed": self.base_seed},
            "results": {"files": list(self.result_files)},
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> Self:
        """Construct a manifest from its hierarchical JSON representation.

        Parameters
        ----------
        value : mapping of str to object
            Decoded JSON manifest.

        Returns
        -------
        BenchmarkManifest
            Validated typed manifest.

        Raises
        ------
        TypeError
            If a manifest section has an incompatible type.
        ValueError
            If a required key is missing or an unsupported key is present.
        """
        _validate_mapping("manifest", value)
        _require_keys(value, _TOP_LEVEL_KEYS, section="manifest")

        fixed_sections = {
            "study": {"name", "configuration"},
            "randomness": {"base_seed"},
            "results": {"files"},
        }
        sections = {}
        for name, keys in fixed_sections.items():
            section_value = value[name]
            _validate_mapping(name, section_value)
            _require_keys(section_value, keys, section=name)
            sections[name] = section_value

        study = sections["study"]
        randomness = sections["randomness"]
        results = sections["results"]
        configuration = study["configuration"]
        _validate_mapping("study configuration", configuration)

        result_files = results["files"]
        if not isinstance(result_files, list) or any(
            not isinstance(path, str) for path in result_files
        ):
            msg = "results files must be a list of strings."
            raise TypeError(msg)

        return cls(
            benchmark_run_id=value["benchmark_run_id"],
            created_at=value["created_at"],
            study_name=study["name"],
            study_configuration=configuration,
            source=value["source"],
            environment=value["environment"],
            execution=value["execution"],
            base_seed=randomness["base_seed"],
            result_files=tuple(result_files),
            benchmark_format_version=value["benchmark_format_version"],
        )


def save_manifest(
    manifest: BenchmarkManifest,
    path: str | os.PathLike[str],
) -> None:
    """Atomically save a benchmark manifest as formatted JSON.

    Parameters
    ----------
    manifest : BenchmarkManifest
        Manifest to save.
    path : str or PathLike
        Destination file. Its parent directory must already exist.

    Raises
    ------
    TypeError
        If `manifest` has an incompatible type or contains a value that JSON cannot
        serialize.

    Notes
    -----
    The temporary file resides beside the destination so `os.replace` operates
    within one filesystem. Failure before replacement preserves an existing
    manifest.
    """
    if not isinstance(manifest, BenchmarkManifest):
        msg = "manifest must be a BenchmarkManifest."
        raise TypeError(msg)

    serialized = json.dumps(manifest.to_dict(), indent=2)
    destination = Path(path)
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(file_descriptor)
    try:
        Path(temporary_path).write_text(f"{serialized}\n", encoding="utf-8")
        os.replace(temporary_path, destination)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def load_manifest(path: str | os.PathLike[str]) -> BenchmarkManifest:
    """Load and validate a benchmark manifest from JSON.

    Parameters
    ----------
    path : str or PathLike
        Manifest file to load.

    Returns
    -------
    BenchmarkManifest
        Validated typed manifest.

    Raises
    ------
    TypeError
        If the JSON root or a manifest section has an incompatible type.
    ValueError
        If the manifest schema or format version is unsupported.
    json.JSONDecodeError
        If the file does not contain valid JSON.
    """
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        msg = "manifest JSON must contain an object at its root."
        raise TypeError(msg)
    return BenchmarkManifest.from_dict(value)
