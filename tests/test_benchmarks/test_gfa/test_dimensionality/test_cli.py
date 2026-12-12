"""Tests for the GFA dimensionality command-line interface."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from benchmarks.cli import build_parser, main
from benchmarks.gfa.dimensionality.design import DimensionalityDesign
import benchmarks.gfa.dimensionality.cli as dimensionality_cli
from latents.gfa.fitting.solvers import CAVI


class TestDimensionalityCommand:
    """Test parsing and dispatching dimensionality benchmark runs."""

    def test_dispatches_default_configuration(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The concise command supplies the standard design and run defaults."""
        run_study = Mock(return_value=())
        monkeypatch.setattr(
            dimensionality_cli,
            "run_dimensionality_study",
            run_study,
        )
        monkeypatch.setattr(
            dimensionality_cli,
            "collect_source_provenance",
            Mock(return_value={"source": "test"}),
        )
        monkeypatch.setattr(
            dimensionality_cli,
            "collect_environment_provenance",
            Mock(return_value={"environment": "test"}),
        )
        run_directory = tmp_path / "dimensionality-run"

        return_code = main(["gfa", "dimensionality", "--output", str(run_directory)])

        assert return_code == 0
        arguments = run_study.call_args.kwargs
        assert run_study.call_args.args == (DimensionalityDesign(),)
        assert arguments["run_directory"] == run_directory
        assert arguments["benchmark_run_id"] == "dimensionality-run"
        assert arguments["source"] == {"source": "test"}
        assert arguments["environment"] == {"environment": "test"}
        assert isinstance(arguments["solver"], CAVI)
        assert arguments["solver"].execution == "eager"
        assert arguments["n_workers"] == 1
        assert arguments["threads_per_worker"] == 1
        assert arguments["dtype"] == torch.float64
        assert arguments["device"] == torch.device("cpu")

    def test_dispatches_compact_smoke_design(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The smoke option evaluates four small factorial conditions."""
        run_study = Mock(return_value=())
        monkeypatch.setattr(
            dimensionality_cli,
            "run_dimensionality_study",
            run_study,
        )
        monkeypatch.setattr(
            dimensionality_cli,
            "collect_source_provenance",
            Mock(return_value={}),
        )
        monkeypatch.setattr(
            dimensionality_cli,
            "collect_environment_provenance",
            Mock(return_value={}),
        )

        main(
            [
                "gfa",
                "dimensionality",
                "--smoke",
                "--output",
                str(tmp_path / "smoke"),
            ]
        )

        assert run_study.call_args.args == (
            DimensionalityDesign(
                n_samples=(50, 100),
                signal_to_noise_ratio=(0.3, 1.0),
                group_dims=(4,),
                generating_latent_dim=2,
                fitted_latent_dim=3,
                n_repetitions=1,
                base_seed=42,
            ),
        )

    def test_dispatches_explicit_execution_options(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Explicit run identity and computational settings reach the runner."""
        run_study = Mock(return_value=())
        monkeypatch.setattr(
            dimensionality_cli,
            "run_dimensionality_study",
            run_study,
        )
        monkeypatch.setattr(
            dimensionality_cli,
            "collect_source_provenance",
            Mock(return_value={}),
        )
        monkeypatch.setattr(
            dimensionality_cli,
            "collect_environment_provenance",
            Mock(return_value={}),
        )

        main(
            [
                "gfa",
                "dimensionality",
                "--output",
                str(tmp_path / "run"),
                "--run-id",
                "custom-run",
                "--workers",
                "2",
                "--threads-per-worker",
                "3",
                "--dtype",
                "float32",
                "--device",
                "cpu",
                "--execution",
                "compiled",
            ]
        )

        arguments = run_study.call_args.kwargs
        assert arguments["benchmark_run_id"] == "custom-run"
        assert arguments["solver"].execution == "compiled"
        assert arguments["n_workers"] == 2
        assert arguments["threads_per_worker"] == 3
        assert arguments["dtype"] == torch.float32

    @pytest.mark.parametrize(
        ("option", "value"),
        [("--workers", "0"), ("--threads-per-worker", "-1")],
    )
    def test_rejects_nonpositive_execution_counts(
        self,
        tmp_path: Path,
        option: str,
        value: str,
    ) -> None:
        """Worker and thread counts must be positive before execution."""
        parser = build_parser()

        with pytest.raises(SystemExit) as error:
            parser.parse_args(
                [
                    "gfa",
                    "dimensionality",
                    "--output",
                    str(tmp_path / "run"),
                    option,
                    value,
                ]
            )

        assert error.value.code == 2
