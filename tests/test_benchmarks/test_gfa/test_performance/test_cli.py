"""Tests for the group factor analysis performance commands."""

import json
import math
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from benchmarks._common.manifest import load_manifest
from benchmarks.cli import main
from benchmarks.gfa.performance import cli as performance_cli
from benchmarks.gfa.performance.design import execution_cases, fit_timing_cases
from benchmarks.gfa.performance.execution_comparison import run_execution_comparison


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
        summary = pd.read_csv(run_directory / "scaling-summary.csv")
        assert list(summary["sweep"]) == sweeps
        manifest = load_manifest(run_directory / "manifest.json")
        assert manifest.result_files == ("scaling.json", "scaling-summary.csv")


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
        summary = pd.read_csv(run_directory / "fit-timing-summary.csv")
        assert list(summary["workload"]) == [case.name for case in cases]
        manifest = load_manifest(run_directory / "manifest.json")
        assert manifest.result_files == ("fit-timing.json", "fit-timing-summary.csv")


@pytest.fixture
def execution_report() -> dict[str, object]:
    """Measure a tiny eager case and pair it with a synthetic compiled timing."""
    case = execution_cases(smoke=True)[0]
    report = run_execution_comparison((case,), n_iterations=1, n_blocks=2)
    measurements = report["measurements"]
    measurements.append(
        {**measurements[0], "mode": "compiled", "first_compiled_call_seconds": 1.0}
    )
    return report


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
        execution_report: dict[str, object],
    ) -> None:
        """The smoke command sends a small paired design to the runner."""
        run = Mock(return_value=execution_report)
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
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(
            json.dumps(execution_report)
        )

    def test_archived_report_reproduces_outputs_without_timing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        execution_report: dict[str, object],
    ) -> None:
        """A completed report can regenerate its summary and original provenance."""
        source = tmp_path / "archived.json"
        source.write_text(json.dumps(execution_report), encoding="utf-8")
        output = tmp_path / "regenerated"
        run = Mock()
        monkeypatch.setattr(performance_cli, "run_execution_comparison", run)

        arguments = [
            "gfa",
            "execution-comparison",
            "--from-report",
            str(source),
            "--output",
            str(output),
        ]
        assert main(arguments) == 0

        run.assert_not_called()
        manifest = load_manifest(output / "manifest.json")
        assert manifest.source == execution_report["source"]
        assert set(manifest.result_files) == {
            "execution-comparison.json",
            "execution-comparison-summary.csv",
        }
        summary = pd.read_csv(output / "execution-comparison-summary.csv")
        assert list(summary["mode"]) == ["eager", "compiled"]
        compiled = summary.loc[summary["mode"] == "compiled"]
        assert compiled["first_compiled_call_seconds"].item() == 1.0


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

    summary = pd.read_csv(tmp_path / "precision-summary.csv")
    assert len(summary) == 2
    assert summary["held_out_r2_float32"].notna().all()
    assert summary["held_out_r2_float64"].notna().all()
    manifest = load_manifest(tmp_path / "manifest.json")
    assert manifest.source == report["source"]
    assert manifest.result_files == ("precision.json", "precision-summary.csv")


@pytest.mark.parametrize(
    ("study", "runner", "occupied_file"),
    [
        ("scaling", "run_scaling_study", "scaling.json"),
        ("fit-timing", "run_fit_timing_study", "fit-timing.json"),
        (
            "execution-comparison",
            "run_execution_comparison",
            "execution-comparison.json",
        ),
        ("precision", "run_precision_study", "precision.json"),
        ("precision", "run_precision_study", "manifest.json"),
    ],
)
def test_rejects_existing_report_before_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    study: str,
    runner: str,
    occupied_file: str,
) -> None:
    """An occupied output path is rejected before starting a benchmark."""
    (tmp_path / occupied_file).write_text("{}\n", encoding="utf-8")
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
