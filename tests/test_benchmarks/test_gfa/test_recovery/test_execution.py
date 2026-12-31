"""Tests for executing GFA recovery sweeps."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch

import benchmarks.gfa.recovery.execution as recovery_execution
from benchmarks._common.manifest import load_manifest
from benchmarks._common.design import Sweep
from benchmarks.gfa.recovery.design import (
    RECOVERY_SWEEP_NAMES,
    RecoveryDesign,
    recovery_conditions,
)
from benchmarks.gfa.recovery.execution import (
    RecoveryWorkUnit,
    execute_recovery_shard,
    execute_recovery_work_unit,
    finalize_recovery_run,
    prepare_recovery_run,
    recovery_fragment_path,
    recovery_work_units,
    run_recovery_study,
    run_recovery_sweep,
)
from benchmarks.gfa.recovery.persistence import (
    load_recovery_result_fragment,
    save_recovery_result_fragment,
)
from benchmarks.gfa.recovery.results import GFARecoveryResultRow
from benchmarks.gfa.recovery.summary import summarize_recovery_results
from latents.gfa.fitting.solvers import CAVI


def _design() -> RecoveryDesign:
    """Construct a compact two-condition recovery design."""
    return RecoveryDesign(
        n_samples=Sweep(8, (6, 8)),
        observation_dim_per_group=Sweep(2, (2,)),
        generating_latent_dim=Sweep(2, (2,)),
        n_groups=Sweep(2, (2,)),
        signal_to_noise_ratio=Sweep(1.0, (1.0,)),
        group_count_total_observation_dim=4,
        n_repetitions=2,
        held_out_n_samples=5,
        base_seed=80,
    )


def _solver() -> CAVI:
    """Construct a one-iteration solver for execution tests."""
    return CAVI(
        max_iterations=1,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )


def _workflow_design() -> RecoveryDesign:
    """Construct the smallest complete design for workflow tests."""
    return RecoveryDesign(
        n_samples=Sweep(6, (6,)),
        observation_dim_per_group=Sweep(2, (2,)),
        generating_latent_dim=Sweep(2, (2,)),
        n_groups=Sweep(2, (2,)),
        signal_to_noise_ratio=Sweep(1.0, (1.0,)),
        group_count_total_observation_dim=4,
        n_repetitions=1,
        held_out_n_samples=4,
        base_seed=80,
    )


def _run_sweep() -> tuple[GFARecoveryResultRow, ...]:
    """Run the compact sample-count sweep."""
    return run_recovery_sweep(
        _design(),
        sweep="n_samples",
        repetition=1,
        benchmark_run_id="gfa-recovery-execution-test",
        solver=_solver(),
    )


def _fail_if_executed(*_args: object, **_kwargs: object) -> None:
    """Fail if a restored work unit repeats simulation or fitting."""
    msg = "Existing recovery work was unexpectedly repeated."
    raise AssertionError(msg)


def _fail_if_saved(*_args: object, **_kwargs: object) -> None:
    """Fail if a compatible manifest is unnecessarily rewritten."""
    msg = "Compatible benchmark manifest was unexpectedly rewritten."
    raise AssertionError(msg)


def _source_provenance() -> dict[str, object]:
    """Return representative source provenance for run-preparation tests."""
    return {"git_commit": "0123456789abcdef", "latents_version": "0.0.6.dev1"}


def _environment_provenance() -> dict[str, object]:
    """Return representative environment provenance for run-preparation tests."""
    return {"python": "3.11.14", "torch": "2.14.0", "device": "cpu"}


def _execution_settings() -> dict[str, object]:
    """Return representative execution settings for run-preparation tests."""
    return {
        "solver": "cavi",
        "dtype": "float64",
        "device": "cpu",
        "cpu_threads": 1,
    }


def _write_complete_recovery_fragments(
    run_directory: Path,
    template: GFARecoveryResultRow,
    *,
    benchmark_run_id: str = "gfa-recovery-finalization-test",
) -> tuple[Path, ...]:
    """Prepare one run and write every requested result fragment."""
    design = _design()
    prepare_recovery_run(
        design,
        run_directory=run_directory,
        benchmark_run_id=benchmark_run_id,
        source=_source_provenance(),
        environment=_environment_provenance(),
        execution=_execution_settings(),
    )

    fragment_paths = []
    for work_unit in recovery_work_units(design):
        rows = tuple(
            replace(
                template,
                benchmark_run_id=benchmark_run_id,
                sweep=condition.sweep,
                repetition=work_unit.repetition,
                n_samples=condition.n_samples,
                observation_dim_per_group=condition.observation_dim_per_group,
                generating_latent_dim=condition.generating_latent_dim,
                n_groups=condition.n_groups,
                signal_to_noise_ratio=condition.signal_to_noise_ratio,
            )
            for condition in recovery_conditions(design, sweep=work_unit.sweep)
        )
        path = recovery_fragment_path(run_directory / "fragments", work_unit)
        save_recovery_result_fragment(path, rows)
        fragment_paths.append(path)
    return tuple(fragment_paths)


@pytest.fixture(scope="module")
def result_rows() -> tuple[GFARecoveryResultRow, ...]:
    """Provide rows from one compact recovery sweep."""
    return _run_sweep()


@pytest.fixture(scope="module")
def completed_shard(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, tuple[Path, ...]]:
    """Execute one compact shard for persistence and restart tests."""
    fragment_directory = tmp_path_factory.mktemp("completed-recovery-shard")
    paths = execute_recovery_shard(
        _design(),
        shard_index=1,
        n_shards=5,
        fragment_directory=fragment_directory,
        benchmark_run_id="gfa-recovery-shard-test",
        solver=_solver(),
    )
    return fragment_directory, paths


@pytest.fixture(scope="module")
def completed_recovery_study(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, tuple[GFARecoveryResultRow, ...]]:
    """Run one compact serial study for workflow and restart tests."""
    run_directory = tmp_path_factory.mktemp("completed-recovery-study")
    rows = run_recovery_study(
        _workflow_design(),
        run_directory=run_directory,
        benchmark_run_id="gfa-recovery-study-test",
        source=_source_provenance(),
        environment=_environment_provenance(),
        solver=_solver(),
    )
    return run_directory, rows


class TestRecoveryWorkUnit:
    """Test typed recovery work identities."""

    def test_rejects_unsupported_sweep(self) -> None:
        """A work identity requires one of the configured recovery sweeps."""
        with pytest.raises(ValueError, match="sweep"):
            RecoveryWorkUnit(sweep="unsupported", repetition=0)

    def test_rejects_negative_repetition(self) -> None:
        """A work identity requires a nonnegative repetition index."""
        with pytest.raises(ValueError, match="repetition"):
            RecoveryWorkUnit(sweep="n_samples", repetition=-1)


class TestPrepareRecoveryRun:
    """Test recovery manifest creation and compatibility checks."""

    def test_creates_manifest_before_result_artifacts(self, tmp_path: Path) -> None:
        """A new run records its contract and prepares its fragment directory."""
        manifest = prepare_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )

        assert load_manifest(tmp_path / "manifest.json") == manifest
        assert manifest.study_name == "gfa_recovery"
        assert manifest.study_configuration == _design().to_dict()
        assert manifest.base_seed == _design().base_seed
        assert manifest.result_files == (
            "recovery.csv",
            "recovery-summary.csv",
        )
        assert (tmp_path / "fragments").is_dir()
        assert not (tmp_path / "recovery.csv").exists()
        assert not (tmp_path / "recovery-summary.csv").exists()

    def test_restores_compatible_manifest_without_rewriting(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Preparing the same run again preserves its original manifest."""
        expected = prepare_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )
        monkeypatch.setattr(recovery_execution, "save_manifest", _fail_if_saved)

        actual = prepare_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )

        assert actual == expected

    def test_rejects_changed_design_without_rewriting_manifest(
        self,
        tmp_path: Path,
    ) -> None:
        """A changed scientific design cannot resume under the same run directory."""
        expected = prepare_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )
        changed_design = replace(_design(), base_seed=81)

        with pytest.raises(ValueError, match="incompatible"):
            prepare_recovery_run(
                changed_design,
                run_directory=tmp_path,
                benchmark_run_id="gfa-recovery-preparation-test",
                source=_source_provenance(),
                environment=_environment_provenance(),
                execution=_execution_settings(),
            )

        assert load_manifest(tmp_path / "manifest.json") == expected

    def test_rejects_changed_execution_without_rewriting_manifest(
        self,
        tmp_path: Path,
    ) -> None:
        """Changed execution settings require a distinct benchmark run."""
        expected = prepare_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )
        changed_execution = {**_execution_settings(), "dtype": "float32"}

        with pytest.raises(ValueError, match="incompatible"):
            prepare_recovery_run(
                _design(),
                run_directory=tmp_path,
                benchmark_run_id="gfa-recovery-preparation-test",
                source=_source_provenance(),
                environment=_environment_provenance(),
                execution=changed_execution,
            )

        assert load_manifest(tmp_path / "manifest.json") == expected


class TestRecoveryWorkUnits:
    """Test deterministic recovery work enumeration and sharding."""

    def test_enumerates_sweeps_then_repetitions(self) -> None:
        """Complete work follows canonical sweep and repetition order."""
        actual = recovery_work_units(_design())
        expected = tuple(
            RecoveryWorkUnit(sweep=sweep, repetition=repetition)
            for sweep in RECOVERY_SWEEP_NAMES
            for repetition in range(2)
        )

        assert actual == expected

    def test_assigns_round_robin_shards(self) -> None:
        """Each shard selects every nth unit beginning at its own index."""
        all_work_units = recovery_work_units(_design())

        assert (
            recovery_work_units(_design(), shard_index=1, n_shards=3)
            == (all_work_units[1::3])
        )

    def test_shards_partition_complete_work(self) -> None:
        """All shards together contain every unit exactly once."""
        all_work_units = recovery_work_units(_design())
        shards = tuple(
            recovery_work_units(_design(), shard_index=index, n_shards=3)
            for index in range(3)
        )
        assigned_work = tuple(work_unit for shard in shards for work_unit in shard)

        assert len(assigned_work) == len(set(assigned_work))
        assert set(assigned_work) == set(all_work_units)

    @pytest.mark.parametrize(
        ("shard_index", "n_shards", "error", "message"),
        [
            (0, 0, ValueError, "n_shards"),
            (-1, 2, ValueError, "shard_index"),
            (2, 2, ValueError, "shard_index"),
            (0, 11, ValueError, "n_shards"),
            (0.0, 1, TypeError, "shard_index"),
            (0, 1.0, TypeError, "n_shards"),
        ],
    )
    def test_rejects_invalid_shard_configuration(
        self,
        shard_index: object,
        n_shards: object,
        error: type[Exception],
        message: str,
    ) -> None:
        """Shard indices and counts must use valid integer values."""
        with pytest.raises(error, match=message):
            recovery_work_units(
                _design(),
                shard_index=shard_index,
                n_shards=n_shards,
            )


class TestRecoveryWorkUnitExecution:
    """Test work-unit persistence and restart behavior."""

    def test_constructs_identity_based_fragment_path(self, tmp_path: Path) -> None:
        """Fragment names identify their sweep and zero-padded repetition."""
        work_unit = RecoveryWorkUnit(
            sweep="signal_to_noise_ratio",
            repetition=7,
        )

        actual = recovery_fragment_path(tmp_path / "fragments", work_unit)

        assert actual == (
            tmp_path / "fragments" / "signal_to_noise_ratio-repetition-007.csv"
        )

    def test_executes_and_persists_missing_work(self, tmp_path: Path) -> None:
        """Missing work is executed and atomically stored at its standard path."""
        work_unit = RecoveryWorkUnit(sweep="n_samples", repetition=1)
        fragment_directory = tmp_path / "nested" / "fragments"

        actual = execute_recovery_work_unit(
            _design(),
            work_unit,
            fragment_directory=fragment_directory,
            benchmark_run_id="gfa-recovery-execution-test",
            solver=_solver(),
        )

        path = recovery_fragment_path(fragment_directory, work_unit)
        assert path.is_file()
        assert load_recovery_result_fragment(path) == actual

    def test_restores_valid_fragment_without_repeating_work(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A valid existing fragment bypasses simulation and fitting."""
        work_unit = RecoveryWorkUnit(sweep="n_samples", repetition=1)
        path = recovery_fragment_path(tmp_path, work_unit)
        save_recovery_result_fragment(path, result_rows)
        # Make accidental execution fail explicitly; loading should return first.
        monkeypatch.setattr(
            recovery_execution,
            "run_recovery_sweep",
            _fail_if_executed,
        )

        actual = execute_recovery_work_unit(
            _design(),
            work_unit,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-recovery-execution-test",
            solver=_solver(),
        )

        assert actual == result_rows

    def test_rejects_fragment_from_another_run(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """Restart cannot reuse a fragment with another run identifier."""
        work_unit = RecoveryWorkUnit(sweep="n_samples", repetition=1)
        path = recovery_fragment_path(tmp_path, work_unit)
        mismatched_rows = tuple(
            replace(row, benchmark_run_id="another-run") for row in result_rows
        )
        save_recovery_result_fragment(path, mismatched_rows)

        with pytest.raises(ValueError, match="requested work unit"):
            execute_recovery_work_unit(
                _design(),
                work_unit,
                fragment_directory=tmp_path,
                benchmark_run_id="gfa-recovery-execution-test",
                solver=_solver(),
            )

        assert load_recovery_result_fragment(path) == mismatched_rows

    def test_rejects_fragment_from_another_work_unit(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """Restart cannot reuse rows from another sweep repetition."""
        work_unit = RecoveryWorkUnit(sweep="n_samples", repetition=0)
        path = recovery_fragment_path(tmp_path, work_unit)
        save_recovery_result_fragment(path, result_rows)

        with pytest.raises(ValueError, match="requested work unit"):
            execute_recovery_work_unit(
                _design(),
                work_unit,
                fragment_directory=tmp_path,
                benchmark_run_id="gfa-recovery-execution-test",
                solver=_solver(),
            )

        assert load_recovery_result_fragment(path) == result_rows


class TestRecoveryShardExecution:
    """Test serial execution and restart of one recovery shard."""

    def test_persists_assigned_work_in_order(
        self,
        completed_shard: tuple[Path, tuple[Path, ...]],
    ) -> None:
        """Returned fragments follow the shard's deterministic work order."""
        fragment_directory, actual_paths = completed_shard
        work_units = recovery_work_units(_design(), shard_index=1, n_shards=5)
        expected_paths = tuple(
            recovery_fragment_path(fragment_directory, work_unit)
            for work_unit in work_units
        )

        assert actual_paths == expected_paths
        for path, work_unit in zip(actual_paths, work_units, strict=True):
            rows = load_recovery_result_fragment(path)
            assert all(row.sweep == work_unit.sweep for row in rows)
            assert all(row.repetition == work_unit.repetition for row in rows)

    def test_restores_completed_shard_without_repeating_work(
        self,
        completed_shard: tuple[Path, tuple[Path, ...]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeating a completed shard only validates its saved fragments."""
        fragment_directory, expected_paths = completed_shard
        # Any missing fragment would reach fitting and trigger this explicit failure.
        monkeypatch.setattr(
            recovery_execution,
            "run_recovery_sweep",
            _fail_if_executed,
        )

        actual_paths = execute_recovery_shard(
            _design(),
            shard_index=1,
            n_shards=5,
            fragment_directory=fragment_directory,
            benchmark_run_id="gfa-recovery-shard-test",
            solver=_solver(),
        )

        assert actual_paths == expected_paths

    def test_invalid_shard_writes_no_fragments(self, tmp_path: Path) -> None:
        """Shard validation completes before any work-unit artifact is created."""
        fragment_directory = tmp_path / "fragments"

        with pytest.raises(ValueError, match="shard_index"):
            execute_recovery_shard(
                _design(),
                shard_index=5,
                n_shards=5,
                fragment_directory=fragment_directory,
                benchmark_run_id="gfa-recovery-shard-test",
                solver=_solver(),
            )

        assert not fragment_directory.exists()

    def test_preserves_completed_work_when_later_fragment_is_invalid(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """A mismatched later fragment does not remove earlier completed work."""
        work_units = recovery_work_units(_design(), shard_index=0, n_shards=5)
        assert work_units == (
            RecoveryWorkUnit(sweep="n_samples", repetition=0),
            RecoveryWorkUnit(sweep="generating_latent_dim", repetition=1),
        )
        first_path = recovery_fragment_path(tmp_path, work_units[0])
        second_path = recovery_fragment_path(tmp_path, work_units[1])
        # One row has the expected count for the second work unit, but identifies
        # the wrong sweep. Execution should stop after saving the first fragment.
        mismatched_rows = (result_rows[0],)
        save_recovery_result_fragment(second_path, mismatched_rows)

        with pytest.raises(ValueError, match="requested work unit"):
            execute_recovery_shard(
                _design(),
                shard_index=0,
                n_shards=5,
                fragment_directory=tmp_path,
                benchmark_run_id="gfa-recovery-execution-test",
                solver=_solver(),
            )

        assert first_path.is_file()
        assert load_recovery_result_fragment(second_path) == mismatched_rows


class TestFinalizeRecoveryRun:
    """Test validation and persistence of complete recovery runs."""

    def test_writes_complete_result_in_canonical_order(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """Finalization writes complete raw and condition-level results."""
        _write_complete_recovery_fragments(tmp_path, result_rows[0])

        actual = finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )

        result_path = tmp_path / "recovery.csv"
        summary_path = tmp_path / "recovery-summary.csv"
        assert result_path.is_file()
        assert load_recovery_result_fragment(result_path) == actual
        pd.testing.assert_frame_equal(
            pd.read_csv(summary_path),
            summarize_recovery_results(actual),
            check_dtype=False,
        )
        assert tuple(row.sweep for row in actual) == tuple(
            sweep
            for sweep in RECOVERY_SWEEP_NAMES
            for _condition in recovery_conditions(_design(), sweep=sweep)
            for _repetition in range(_design().n_repetitions)
        )

    def test_preserves_worker_fragments(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """Successful finalization leaves independently written fragments intact."""
        fragment_paths = _write_complete_recovery_fragments(
            tmp_path,
            result_rows[0],
        )

        finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )

        assert all(path.is_file() for path in fragment_paths)

    def test_revalidates_existing_result_without_rewriting(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeated finalization validates the completed table without replacing it."""
        _write_complete_recovery_fragments(tmp_path, result_rows[0])
        expected = finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )
        monkeypatch.setattr(
            recovery_execution,
            "save_recovery_result_fragment",
            _fail_if_saved,
        )

        actual = finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )

        assert actual == expected

    def test_derives_missing_summary_from_existing_result(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A completed raw table can restore its missing derived summary."""
        _write_complete_recovery_fragments(tmp_path, result_rows[0])
        expected = finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )
        summary_path = tmp_path / "recovery-summary.csv"
        summary_path.unlink()
        monkeypatch.setattr(
            recovery_execution,
            "save_recovery_result_fragment",
            _fail_if_saved,
        )

        actual = finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )

        assert actual == expected
        pd.testing.assert_frame_equal(
            pd.read_csv(summary_path),
            summarize_recovery_results(expected),
            check_dtype=False,
        )

    def test_replaces_stale_summary_from_existing_result(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """A stale derived summary is rebuilt from the validated raw table."""
        _write_complete_recovery_fragments(tmp_path, result_rows[0])
        expected = finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )
        summary_path = tmp_path / "recovery-summary.csv"
        summary_path.write_text("stale contents\n", encoding="utf-8")

        finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )

        pd.testing.assert_frame_equal(
            pd.read_csv(summary_path),
            summarize_recovery_results(expected),
            check_dtype=False,
        )

    def test_rejects_missing_fragment_before_writing_result(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """Incomplete worker output cannot produce an apparently complete table."""
        fragment_paths = _write_complete_recovery_fragments(
            tmp_path,
            result_rows[0],
        )
        fragment_paths[-1].unlink()

        with pytest.raises(ValueError, match="missing result fragments"):
            finalize_recovery_run(
                _design(),
                run_directory=tmp_path,
                benchmark_run_id="gfa-recovery-finalization-test",
            )

        assert not (tmp_path / "recovery.csv").exists()

    def test_rejects_incompatible_existing_result(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """An existing table from another run is preserved and rejected."""
        _write_complete_recovery_fragments(tmp_path, result_rows[0])
        expected = finalize_recovery_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-finalization-test",
        )
        incompatible = tuple(
            replace(row, benchmark_run_id="another-run") for row in expected
        )
        result_path = tmp_path / "recovery.csv"
        save_recovery_result_fragment(result_path, incompatible)

        with pytest.raises(ValueError, match="benchmark_run_id"):
            finalize_recovery_run(
                _design(),
                run_directory=tmp_path,
                benchmark_run_id="gfa-recovery-finalization-test",
            )

        assert load_recovery_result_fragment(result_path) == incompatible

    def test_rejects_incompatible_manifest(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """Finalization cannot reinterpret a manifest created for another design."""
        _write_complete_recovery_fragments(tmp_path, result_rows[0])
        changed_design = replace(_design(), base_seed=81)

        with pytest.raises(ValueError, match="manifest is incompatible"):
            finalize_recovery_run(
                changed_design,
                run_directory=tmp_path,
                benchmark_run_id="gfa-recovery-finalization-test",
            )

        assert not (tmp_path / "recovery.csv").exists()


class TestRunRecoveryStudy:
    """Test orchestration of complete local recovery studies."""

    def test_serial_run_writes_complete_artifact_set(
        self,
        completed_recovery_study: tuple[
            Path,
            tuple[GFARecoveryResultRow, ...],
        ],
    ) -> None:
        """One call composes preparation, execution, and finalization."""
        run_directory, expected_rows = completed_recovery_study
        fragment_paths = tuple((run_directory / "fragments").glob("*.csv"))

        assert (run_directory / "manifest.json").is_file()
        assert len(fragment_paths) == len(recovery_work_units(_workflow_design()))
        assert load_recovery_result_fragment(run_directory / "recovery.csv") == (
            expected_rows
        )
        assert (run_directory / "recovery-summary.csv").is_file()

    def test_records_actual_execution_settings(
        self,
        completed_recovery_study: tuple[
            Path,
            tuple[GFARecoveryResultRow, ...],
        ],
    ) -> None:
        """The manifest describes the solver and local parallelism policy."""
        run_directory, _rows = completed_recovery_study
        manifest = load_manifest(run_directory / "manifest.json")

        assert manifest.execution == {
            "solver": {
                "name": "cavi",
                "max_iterations": 1,
                "relative_tolerance": 0.0,
                "absolute_tolerance": 0.0,
                "minimum_private_variance_fraction": 1e-3,
                "execution": "eager",
            },
            "dtype": "float64",
            "device": "cpu",
            "n_workers": 1,
            "threads_per_worker": 1,
        }

    def test_completed_run_returns_without_dispatching_work(
        self,
        completed_recovery_study: tuple[
            Path,
            tuple[GFARecoveryResultRow, ...],
        ],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeating a complete invocation only validates saved artifacts."""
        run_directory, expected_rows = completed_recovery_study
        monkeypatch.setattr(
            recovery_execution,
            "execute_recovery_work_unit",
            _fail_if_executed,
        )

        actual_rows = run_recovery_study(
            _workflow_design(),
            run_directory=run_directory,
            benchmark_run_id="gfa-recovery-study-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            solver=_solver(),
        )

        assert actual_rows == expected_rows

    def test_two_workers_match_serial_results(
        self,
        completed_recovery_study: tuple[
            Path,
            tuple[GFARecoveryResultRow, ...],
        ],
        tmp_path: Path,
    ) -> None:
        """Process scheduling does not change deterministic scientific results."""
        _serial_directory, serial_rows = completed_recovery_study

        parallel_rows = run_recovery_study(
            _workflow_design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-recovery-parallel-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            solver=_solver(),
            n_workers=2,
        )

        normalized_serial = tuple(
            replace(row, benchmark_run_id="normalized") for row in serial_rows
        )
        normalized_parallel = tuple(
            replace(row, benchmark_run_id="normalized") for row in parallel_rows
        )
        assert normalized_parallel == normalized_serial

    @pytest.mark.parametrize(
        ("settings", "error", "message"),
        [
            ({"n_workers": 0}, ValueError, "n_workers"),
            ({"n_workers": 1.0}, TypeError, "n_workers"),
            ({"threads_per_worker": 0}, ValueError, "threads_per_worker"),
            ({"dtype": torch.int64}, ValueError, "dtype"),
            ({"n_workers": 2, "device": "cuda"}, ValueError, "CPU"),
        ],
    )
    def test_rejects_invalid_execution_before_creating_run(
        self,
        settings: dict[str, object],
        error: type[Exception],
        message: str,
        tmp_path: Path,
    ) -> None:
        """Invalid local execution settings leave no benchmark artifacts."""
        run_directory = tmp_path / "run"

        with pytest.raises(error, match=message):
            run_recovery_study(
                _workflow_design(),
                run_directory=run_directory,
                benchmark_run_id="gfa-recovery-validation-test",
                source=_source_provenance(),
                environment=_environment_provenance(),
                solver=_solver(),
                **settings,
            )

        assert not run_directory.exists()


class TestRunRecoverySweep:
    """Test composition of simulation, fitting, and result construction."""

    def test_returns_rows_in_configured_condition_order(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
    ) -> None:
        """Rows follow the selected sweep's configured value order."""
        assert tuple(row.n_samples for row in result_rows) == (6, 8)
        assert all(isinstance(row, GFARecoveryResultRow) for row in result_rows)

    def test_records_work_identity_and_fit_status(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
    ) -> None:
        """Every row identifies its work unit and completed one solver iteration."""
        assert all(
            row.benchmark_run_id == "gfa-recovery-execution-test" for row in result_rows
        )
        assert all(row.sweep == "n_samples" for row in result_rows)
        assert all(row.repetition == 1 for row in result_rows)
        assert all(row.completed_iterations == 1 for row in result_rows)
        assert all(row.stop_reason == "max_iterations" for row in result_rows)

    def test_reproduces_complete_rows(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
    ) -> None:
        """Stable simulation and fitting streams reproduce every result value."""
        assert _run_sweep() == result_rows

    def test_rows_round_trip_through_fragment_persistence(
        self,
        result_rows: tuple[GFARecoveryResultRow, ...],
        tmp_path: Path,
    ) -> None:
        """Execution output is directly compatible with worker fragments."""
        path = tmp_path / "recovery-fragment.csv"

        save_recovery_result_fragment(path, result_rows)

        assert load_recovery_result_fragment(path) == result_rows

    @pytest.mark.parametrize(
        ("benchmark_run_id", "error"),
        [
            (object(), TypeError),
            ("", ValueError),
        ],
    )
    def test_rejects_invalid_run_identifier_before_execution(
        self,
        benchmark_run_id: object,
        error: type[Exception],
    ) -> None:
        """Invalid run identifiers fail before simulation and fitting begin."""
        with pytest.raises(error, match="benchmark_run_id"):
            run_recovery_sweep(
                _design(),
                sweep="n_samples",
                repetition=1,
                benchmark_run_id=benchmark_run_id,
                solver=_solver(),
            )
