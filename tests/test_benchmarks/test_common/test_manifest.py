"""Tests for benchmark manifest persistence."""

import json
from pathlib import Path

import pytest

import benchmarks._common.manifest as manifest_module
from benchmarks._common.manifest import (
    BenchmarkManifest,
    load_manifest,
    save_manifest,
)


def _fail_replacement(*_args: object, **_kwargs: object) -> None:
    """Simulate a filesystem failure during atomic replacement."""
    msg = "simulated replacement failure"
    raise OSError(msg)


def _make_manifest(**changes: object) -> BenchmarkManifest:
    """Construct a representative manifest with selected field changes."""
    fields = {
        "benchmark_run_id": "gfa-recovery-2026-11-08-001",
        "created_at": "2026-11-08T14:30:00+00:00",
        "study_name": "gfa_recovery",
        "study_configuration": {
            "n_repetitions": 10,
            "sweeps": {"n_samples": [100, 1_000, 10_000]},
        },
        "source": {
            "git_commit": "0123456789abcdef",
            "latents_version": "0.0.6.dev1",
        },
        "environment": {
            "python": "3.11.14",
            "torch": "2.14.0",
            "device": "cpu",
        },
        "execution": {"dtype": "float64", "cpu_threads": 8},
        "base_seed": 42,
        "result_files": ("gfa/recovery/n_samples.csv",),
    }
    fields.update(changes)
    return BenchmarkManifest(**fields)


class TestBenchmarkManifest:
    """Tests for the typed manifest and its hierarchical representation."""

    def test_to_dict_uses_hierarchical_schema(self) -> None:
        """Typed fields are grouped into the agreed JSON sections."""
        actual = _make_manifest().to_dict()

        assert actual["benchmark_format_version"] == 1
        assert actual["study"] == {
            "name": "gfa_recovery",
            "configuration": {
                "n_repetitions": 10,
                "sweeps": {"n_samples": [100, 1_000, 10_000]},
            },
        }
        assert actual["randomness"] == {"base_seed": 42}
        assert actual["results"] == {"files": ["gfa/recovery/n_samples.csv"]}

    @pytest.mark.parametrize(
        ("changes", "exception", "message"),
        [
            ({"benchmark_run_id": ""}, ValueError, "benchmark_run_id"),
            ({"study_configuration": []}, TypeError, "study_configuration"),
            ({"base_seed": -1}, ValueError, "base_seed"),
            ({"result_files": ()}, ValueError, "result_files"),
            ({"benchmark_format_version": 2}, ValueError, "format version"),
        ],
    )
    def test_rejects_invalid_fields(
        self,
        changes: dict[str, object],
        exception: type[Exception],
        message: str,
    ) -> None:
        """Invalid core fields fail with focused errors."""
        with pytest.raises(exception, match=message):
            _make_manifest(**changes)


class TestManifestPersistence:
    """Tests for JSON save and load behavior."""

    def test_round_trip(self, tmp_path: Path) -> None:
        """Saving and loading preserves every manifest field by value."""
        expected = _make_manifest()
        path = tmp_path / "manifest.json"

        save_manifest(expected, path)
        actual = load_manifest(path)

        assert actual == expected

    def test_save_writes_formatted_json_with_trailing_newline(
        self,
        tmp_path: Path,
    ) -> None:
        """The generated file remains readable in reviews and command-line tools."""
        path = tmp_path / "manifest.json"

        save_manifest(_make_manifest(), path)
        text = path.read_text(encoding="utf-8")

        assert text.endswith("\n")
        assert '\n  "benchmark_run_id"' in text
        assert json.loads(text)["study"]["name"] == "gfa_recovery"

    def test_replaces_existing_manifest(self, tmp_path: Path) -> None:
        """A completed atomic write replaces the previous manifest."""
        path = tmp_path / "manifest.json"
        save_manifest(_make_manifest(), path)
        expected = _make_manifest(benchmark_run_id="replacement-run")

        save_manifest(expected, path)

        assert load_manifest(path) == expected

    def test_failed_replacement_preserves_existing_manifest(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A replacement failure preserves the prior file and removes its temporary."""
        path = tmp_path / "manifest.json"
        expected = _make_manifest()
        save_manifest(expected, path)
        monkeypatch.setattr(manifest_module.os, "replace", _fail_replacement)

        with pytest.raises(OSError, match="replacement failure"):
            save_manifest(_make_manifest(benchmark_run_id="replacement-run"), path)

        assert load_manifest(path) == expected
        assert set(tmp_path.iterdir()) == {path}

    def test_rejects_unsupported_version(self, tmp_path: Path) -> None:
        """A manifest from an unsupported schema version fails clearly."""
        value = _make_manifest().to_dict()
        value["benchmark_format_version"] = 2
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(value), encoding="utf-8")

        with pytest.raises(ValueError, match="format version"):
            load_manifest(path)

    def test_rejects_missing_required_section(self, tmp_path: Path) -> None:
        """A missing top-level section cannot silently change interpretation."""
        value = _make_manifest().to_dict()
        del value["randomness"]
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(value), encoding="utf-8")

        with pytest.raises(ValueError, match="missing required keys"):
            load_manifest(path)

    def test_rejects_unsupported_key(self, tmp_path: Path) -> None:
        """An unknown top-level key cannot silently bypass schema versioning."""
        value = _make_manifest().to_dict()
        value["unknown"] = True
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(value), encoding="utf-8")

        with pytest.raises(ValueError, match="unsupported keys"):
            load_manifest(path)

    def test_rejects_nonserializable_configuration(self, tmp_path: Path) -> None:
        """Unsupported configuration values fail before a file is created."""
        manifest = _make_manifest(study_configuration={"values": {1, 2}})
        path = tmp_path / "manifest.json"

        with pytest.raises(TypeError, match="JSON serializable"):
            save_manifest(manifest, path)

        assert not path.exists()
