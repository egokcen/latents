"""Tests for the group factor analysis performance commands."""

import json
import math
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks.cli import main
from benchmarks.gfa.performance import cli as performance_cli
from benchmarks.gfa.performance.design import fit_timing_cases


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


class TestFitTimingCommand:
    """Check complete-fit reports through the repository command line."""

    def test_smoke_report_records_fit_outcomes(self, tmp_path: Path) -> None:
        """A smoke run stores the outcome and elapsed time of each measured fit."""
        run_directory = tmp_path / "fit-timing-smoke"
        arguments = ["gfa", "fit-timing", "--output", str(run_directory), "--smoke"]

        assert main(arguments) == 0

        report_path = run_directory / "fit-timing.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        cases = fit_timing_cases(smoke=True)
        n_repetitions = report["execution"]["measured_repetitions"]
        max_iterations = report["execution"]["solver"]["max_iterations"]
        for measurement, case in zip(report["measurements"], cases, strict=True):
            assert measurement["name"] == case.name
            assert measurement["workload"]["n_samples"] == case.workload.n_samples
            assert len(measurement["fits"]) == n_repetitions
            for fit in measurement["fits"]:
                assert fit["elapsed_seconds"] > 0
                assert fit["stop_reason"] == "max_iterations"
                assert fit["completed_iterations"] == max_iterations


class TestExecutionComparisonCommand:
    """Check command options and report publication without code generation."""

    @pytest.mark.parametrize(
        ("device_options", "expected_devices"),
        [([], {"cpu"}), (["--device", "both"], {"cpu", "cuda"})],
        ids=["default-cpu", "both-devices"],
    )
    def test_smoke_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        device_options: list[str],
        expected_devices: set[str],
    ) -> None:
        """The smoke command sends a small paired design to the runner."""
        report = {"measurements": [{"mode": "eager"}, {"mode": "compiled"}]}
        run = Mock(return_value=report)
        monkeypatch.setattr(performance_cli, "run_execution_comparison", run)

        arguments = [
            "gfa",
            "execution-comparison",
            "--output",
            str(tmp_path),
            "--smoke",
            *device_options,
        ]
        assert main(arguments) == 0

        (cases,) = run.call_args.args
        assert {(case.device, case.mode) for case in cases} == {
            (device, mode)
            for device in expected_devices
            for mode in ("eager", "compiled")
        }
        assert run.call_args.kwargs == {"n_iterations": 3, "n_blocks": 2}
        path = tmp_path / "execution-comparison.json"
        assert json.loads(path.read_text(encoding="utf-8")) == report


def test_precision_smoke_report(tmp_path: Path) -> None:
    """The CPU smoke command reports analyses for both precisions at each size."""
    assert main(["gfa", "precision", "--output", str(tmp_path), "--smoke"]) == 0

    path = tmp_path / "precision.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    measurements = report["measurements"]
    assert len(measurements) == 4
    assert {(entry["name"], entry["dtype"]) for entry in measurements} == {
        (name, dtype)
        for name in ("scaling_baseline", "more_samples")
        for dtype in ("float32", "float64")
    }
    for entry in measurements:
        assert entry["numerical_failure"] is None
        assert math.isfinite(entry["fit"]["final_elbo"])
        assert math.isfinite(entry["evaluation"]["held_out_r2"])


@pytest.mark.parametrize(
    ("study", "runner"),
    [
        ("scaling", "run_scaling_study"),
        ("fit-timing", "run_fit_timing_study"),
        ("execution-comparison", "run_execution_comparison"),
        ("precision", "run_precision_study"),
    ],
)
def test_rejects_existing_report_before_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, study: str, runner: str
) -> None:
    """An occupied output path is rejected before starting a benchmark."""
    (tmp_path / f"{study}.json").write_text("{}\n", encoding="utf-8")
    run_study = Mock()
    monkeypatch.setattr(performance_cli, runner, run_study)

    with pytest.raises(FileExistsError, match="Report already exists"):
        main(["gfa", study, "--output", str(tmp_path)])

    run_study.assert_not_called()


def test_preserves_report_published_during_timing(tmp_path: Path) -> None:
    """Publication preserves a concurrent result and cleans up its temporary file."""
    path = tmp_path / "scaling.json"
    existing_report = '{"created_at": "earlier"}\n'
    path.write_text(existing_report, encoding="utf-8")

    # Simulate a report appearing between the command's early check and publication.
    with pytest.raises(FileExistsError):
        performance_cli._save_report(path, {"created_at": "later"})

    assert path.read_text(encoding="utf-8") == existing_report
    assert list(tmp_path.iterdir()) == [path]
