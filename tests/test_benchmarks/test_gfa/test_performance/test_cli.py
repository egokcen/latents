"""Tests for the group factor analysis scaling command."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks.cli import main
from benchmarks.gfa.performance import cli as performance_cli


class TestScalingCommand:
    """Exercise report generation through the repository command line."""

    def test_smoke_report_covers_all_sweeps(self, tmp_path: Path) -> None:
        """A smoke run writes timings for each sweep and one shared baseline."""
        run_directory = tmp_path / "scaling-smoke"

        assert main(["gfa", "scaling", "--output", str(run_directory), "--smoke"]) == 0

        report_path = run_directory / "scaling.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        sweeps = [measurement["sweep"] for measurement in report["measurements"]]
        assert set(sweeps) == {
            "baseline",
            "n_samples",
            "observation_dim",
            "fitted_latent_dim",
            "n_groups",
        }
        assert sweeps.count("baseline") == 1
        n_blocks = report["execution"]["measured_blocks"]
        for measurement in report["measurements"]:
            assert len(measurement["block_seconds"]) == n_blocks

    def test_rejects_existing_report_before_timing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An occupied output path is rejected before starting the benchmark."""
        (tmp_path / "scaling.json").write_text("{}\n", encoding="utf-8")
        run_study = Mock()
        monkeypatch.setattr(performance_cli, "run_scaling_study", run_study)

        with pytest.raises(FileExistsError, match="Scaling report already exists"):
            main(["gfa", "scaling", "--output", str(tmp_path)])

        run_study.assert_not_called()


def test_preserves_report_published_during_timing(tmp_path: Path) -> None:
    """Publication preserves a concurrent result and cleans up its temporary file."""
    path = tmp_path / "scaling.json"
    existing_report = '{"created_at": "earlier"}\n'
    path.write_text(existing_report, encoding="utf-8")

    # Simulate a report appearing between the command's early check and publication.
    with pytest.raises(FileExistsError):
        performance_cli._save_scaling_report(path, {"created_at": "later"})

    assert path.read_text(encoding="utf-8") == existing_report
    assert list(tmp_path.iterdir()) == [path]
