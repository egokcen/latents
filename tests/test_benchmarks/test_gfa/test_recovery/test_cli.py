"""Tests for the group factor analysis recovery command-line interface."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from benchmarks.cli import build_parser, main
from benchmarks._common.design import Sweep
from benchmarks.gfa.recovery.design import RecoveryDesign
import benchmarks.gfa.recovery.cli as recovery_cli
from latents.gfa.fitting.solvers import CAVI


class TestRecoveryCommand:
    """Tests for parsing and dispatching recovery benchmark runs."""

    def test_dispatches_default_recovery_configuration(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The concise command supplies the standard design and execution defaults."""
        run_study = Mock(return_value=())
        monkeypatch.setattr(recovery_cli, "run_recovery_study", run_study)
        monkeypatch.setattr(
            recovery_cli,
            "collect_source_provenance",
            Mock(return_value={"source": "test"}),
        )
        monkeypatch.setattr(
            recovery_cli,
            "collect_environment_provenance",
            Mock(return_value={"environment": "test"}),
        )
        run_directory = tmp_path / "recovery-run"

        return_code = main(["gfa", "recovery", "--output", str(run_directory)])

        assert return_code == 0
        arguments = run_study.call_args.kwargs
        assert isinstance(run_study.call_args.args[0], RecoveryDesign)
        assert arguments["run_directory"] == run_directory
        assert arguments["benchmark_run_id"] == "recovery-run"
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
        """The smoke option evaluates every sweep with a small diagnostic design."""
        run_study = Mock(return_value=())
        monkeypatch.setattr(recovery_cli, "run_recovery_study", run_study)
        monkeypatch.setattr(
            recovery_cli,
            "collect_source_provenance",
            Mock(return_value={}),
        )
        monkeypatch.setattr(
            recovery_cli,
            "collect_environment_provenance",
            Mock(return_value={}),
        )

        main(
            [
                "gfa",
                "recovery",
                "--smoke",
                "--output",
                str(tmp_path / "smoke"),
            ]
        )

        assert run_study.call_args.args[0] == RecoveryDesign(
            n_samples=Sweep(100, (50, 100)),
            observation_dim_per_group=Sweep(4, (2, 4)),
            generating_latent_dim=Sweep(2, (1, 2)),
            n_groups=Sweep(2, (1, 2)),
            signal_to_noise_ratio=Sweep(1.0, (0.5, 1.0)),
            group_count_total_observation_dim=4,
            n_repetitions=1,
            held_out_n_samples=50,
            base_seed=42,
        )

    def test_dispatches_explicit_execution_options(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Explicit run identity and computational settings reach the study runner."""
        run_study = Mock(return_value=())
        monkeypatch.setattr(recovery_cli, "run_recovery_study", run_study)
        monkeypatch.setattr(
            recovery_cli,
            "collect_source_provenance",
            Mock(return_value={}),
        )
        monkeypatch.setattr(
            recovery_cli,
            "collect_environment_provenance",
            Mock(return_value={}),
        )

        main(
            [
                "gfa",
                "recovery",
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
        """Worker and thread counts must be positive before study execution."""
        parser = build_parser()

        with pytest.raises(SystemExit) as error:
            parser.parse_args(
                [
                    "gfa",
                    "recovery",
                    "--output",
                    str(tmp_path / "run"),
                    option,
                    value,
                ]
            )

        assert error.value.code == 2
