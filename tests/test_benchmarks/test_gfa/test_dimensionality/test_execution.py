"""Tests for executing group factor analysis dimensionality repetitions."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch

import benchmarks.gfa.dimensionality.execution as dimensionality_execution
from benchmarks._common.manifest import load_manifest
from benchmarks.gfa.dimensionality.design import (
    DimensionalityDesign,
    dimensionality_conditions,
)
from benchmarks.gfa.dimensionality.execution import (
    DimensionalityWorkUnit,
    dimensionality_fragment_path,
    dimensionality_work_units,
    execute_dimensionality_shard,
    execute_dimensionality_work_unit,
    finalize_dimensionality_run,
    prepare_dimensionality_run,
    run_dimensionality_study,
)
from benchmarks.gfa.dimensionality.persistence import (
    load_dimensionality_result_fragment,
    save_dimensionality_result_fragment,
)
from benchmarks.gfa.dimensionality.results import GFADimensionalityResultRow
from benchmarks.gfa.dimensionality.summary import summarize_dimensionality_results
from latents.gfa.fitting.solvers import CAVI


def _design() -> DimensionalityDesign:
    """Construct a compact four-condition dimensionality design."""
    return DimensionalityDesign(
        n_samples=(6, 8),
        signal_to_noise_ratio=(0.5, 1.0),
        group_dims=(5,),
        generating_latent_dim=1,
        fitted_latent_dim=2,
        n_repetitions=4,
        base_seed=80,
    )


def _solver() -> CAVI:
    """Construct a one-iteration solver for execution tests."""
    return CAVI(
        max_iterations=1,
        relative_tolerance=0.0,
        absolute_tolerance=0.0,
    )


def _workflow_design() -> DimensionalityDesign:
    """Construct the smallest complete design for workflow tests."""
    return DimensionalityDesign(
        n_samples=(6,),
        signal_to_noise_ratio=(1.0,),
        group_dims=(4,),
        generating_latent_dim=1,
        fitted_latent_dim=2,
        n_repetitions=2,
        base_seed=80,
    )


def _fail_fit(*_args: object, **_kwargs: object) -> None:
    """Represent a fitting failure before a complete fragment is available."""
    msg = "Deliberate dimensionality fit failure."
    raise RuntimeError(msg)


def _fail_if_executed(*_args: object, **_kwargs: object) -> None:
    """Fail if a completed run dispatches repetition work."""
    msg = "Completed dimensionality work was unexpectedly repeated."
    raise AssertionError(msg)


def _fail_save(*_args: object, **_kwargs: object) -> None:
    """Fail if a compatible manifest is unnecessarily rewritten."""
    msg = "Compatible dimensionality manifest was unexpectedly rewritten."
    raise AssertionError(msg)


def _fail_summary_save(*_args: object, **_kwargs: object) -> None:
    """Represent a failure after the complete result has been written."""
    msg = "Deliberate dimensionality summary failure."
    raise RuntimeError(msg)


def _source_provenance() -> dict[str, object]:
    """Return representative source provenance for preparation tests."""
    return {"git_commit": "0123456789abcdef", "latents_version": "0.0.6.dev1"}


def _environment_provenance() -> dict[str, object]:
    """Return representative software and hardware provenance."""
    return {"python": "3.11.14", "torch": "2.14.0", "device": "cpu"}


def _execution_settings() -> dict[str, object]:
    """Return representative execution settings for preparation tests."""
    return {
        "solver": "cavi",
        "dtype": "float64",
        "device": "cpu",
        "cpu_threads": 1,
    }


def _result_row(**changes: object) -> GFADimensionalityResultRow:
    """Construct one representative row for finalization tests."""
    row = GFADimensionalityResultRow(
        benchmark_run_id="gfa-dimensionality-finalization-test",
        repetition=0,
        n_samples=6,
        observation_dim=5,
        signal_to_noise_ratio=0.5,
        generating_latent_dim=1,
        fitted_latent_dim=2,
        generating_method="gfa",
        fitted_method="gfa",
        solver="cavi",
        analysis_method="posterior_predictive",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        converged=True,
        stop_reason="converged",
        completed_iterations=10,
        elbo_decreased=False,
        private_variance_floor_applied=False,
        estimated_dimensionality=1,
        dimensionality_error=0,
        dimensionality_outcome="exact",
        estimated_signal_to_noise_ratio=0.9,
        generating_energy_outside_fitted_fraction=0.1,
        fitted_energy_outside_generating_fraction=0.05,
        loading_subspace_symmetric_error=0.2,
    )
    return replace(row, **changes)


def _write_complete_fragments(
    run_directory: Path,
    *,
    benchmark_run_id: str = "gfa-dimensionality-finalization-test",
) -> tuple[GFADimensionalityResultRow, ...]:
    """Prepare one run and write every requested repetition fragment."""
    design = _design()
    prepare_dimensionality_run(
        design,
        run_directory=run_directory,
        benchmark_run_id=benchmark_run_id,
        source=_source_provenance(),
        environment=_environment_provenance(),
        execution=_execution_settings(),
    )
    rows = tuple(
        replace(
            _result_row(),
            benchmark_run_id=benchmark_run_id,
            repetition=repetition,
            n_samples=condition.n_samples,
            signal_to_noise_ratio=condition.signal_to_noise_ratio,
            completed_iterations=10 + repetition,
        )
        for condition in dimensionality_conditions(design)
        for repetition in range(design.n_repetitions)
    )
    fragment_directory = run_directory / "fragments"
    for work_unit in dimensionality_work_units(design):
        repetition_rows = tuple(
            row for row in rows if row.repetition == work_unit.repetition
        )
        save_dimensionality_result_fragment(
            dimensionality_fragment_path(fragment_directory, work_unit),
            repetition_rows,
        )
    return rows


@pytest.fixture(scope="module")
def completed_dimensionality_study(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, tuple[GFADimensionalityResultRow, ...]]:
    """Run one compact serial study for workflow and restart tests."""
    run_directory = tmp_path_factory.mktemp("completed-dimensionality-study")
    rows = run_dimensionality_study(
        _workflow_design(),
        run_directory=run_directory,
        benchmark_run_id="gfa-dimensionality-study-test",
        source=_source_provenance(),
        environment=_environment_provenance(),
        solver=_solver(),
    )
    return run_directory, rows


class TestDimensionalityWorkUnit:
    """Test dimensionality work identities and shard assignment."""

    def test_rejects_negative_repetition(self) -> None:
        """A work identity requires a nonnegative repetition index."""
        with pytest.raises(ValueError, match="repetition"):
            DimensionalityWorkUnit(repetition=-1)

    def test_enumerates_repetitions_in_order(self) -> None:
        """The unsharded study preserves increasing repetition order."""
        actual = dimensionality_work_units(_design())

        assert tuple(unit.repetition for unit in actual) == (0, 1, 2, 3)

    def test_assigns_repetitions_round_robin(self) -> None:
        """Shards receive deterministic interleaved repetition indices."""
        first = dimensionality_work_units(_design(), shard_index=0, n_shards=2)
        second = dimensionality_work_units(_design(), shard_index=1, n_shards=2)

        assert tuple(unit.repetition for unit in first) == (0, 2)
        assert tuple(unit.repetition for unit in second) == (1, 3)

    def test_rejects_more_shards_than_repetitions(self) -> None:
        """Every requested shard must receive at least one work unit."""
        with pytest.raises(ValueError, match="cannot exceed"):
            dimensionality_work_units(_design(), n_shards=5)


class TestPrepareDimensionalityRun:
    """Test dimensionality manifest creation and compatibility."""

    def test_creates_manifest_before_result_artifacts(self, tmp_path: Path) -> None:
        """A new run records provenance and prepares its fragment directory."""
        manifest = prepare_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )

        assert load_manifest(tmp_path / "manifest.json") == manifest
        assert manifest.study_name == "gfa_dimensionality"
        assert manifest.study_configuration == _design().to_dict()
        assert manifest.base_seed == _design().base_seed
        assert manifest.result_files == (
            "dimensionality.csv",
            "dimensionality-summary.csv",
        )
        assert (tmp_path / "fragments").is_dir()
        assert not (tmp_path / "dimensionality.csv").exists()
        assert not (tmp_path / "dimensionality-summary.csv").exists()

    def test_restores_compatible_manifest_without_rewriting(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Preparing the same run preserves its original manifest."""
        expected = prepare_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )
        monkeypatch.setattr(dimensionality_execution, "save_manifest", _fail_save)

        actual = prepare_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )

        assert actual == expected

    def test_rejects_incompatible_existing_manifest(self, tmp_path: Path) -> None:
        """A run directory cannot silently change its recorded design."""
        prepare_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-preparation-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            execution=_execution_settings(),
        )
        incompatible_design = replace(_design(), shared_variance_threshold=0.05)

        with pytest.raises(ValueError, match="incompatible"):
            prepare_dimensionality_run(
                incompatible_design,
                run_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-preparation-test",
                source=_source_provenance(),
                environment=_environment_provenance(),
                execution=_execution_settings(),
            )


class TestDimensionalityFragmentPath:
    """Test the standard identity-based fragment filename."""

    def test_identifies_repetition_with_zero_padding(self, tmp_path: Path) -> None:
        """Fragment names remain sortable as repetition counts grow."""
        actual = dimensionality_fragment_path(
            tmp_path,
            DimensionalityWorkUnit(repetition=3),
        )

        assert actual == tmp_path / "repetition-003.csv"


class TestExecuteDimensionalityWorkUnit:
    """Test one complete dimensionality-repetition execution."""

    def test_fits_complete_grid_in_configured_order(self, tmp_path: Path) -> None:
        """One work unit emits every sample-count and SNR combination in order."""
        work_unit = DimensionalityWorkUnit(repetition=1)

        rows = execute_dimensionality_work_unit(
            _design(),
            work_unit,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-execution-test",
            solver=_solver(),
        )

        assert tuple((row.n_samples, row.signal_to_noise_ratio) for row in rows) == (
            (6, 0.5),
            (6, 1.0),
            (8, 0.5),
            (8, 1.0),
        )
        assert all(row.repetition == 1 for row in rows)
        assert all(
            row.benchmark_run_id == "gfa-dimensionality-execution-test" for row in rows
        )
        path = dimensionality_fragment_path(tmp_path, work_unit)
        assert load_dimensionality_result_fragment(path) == rows

    def test_restores_existing_fragment_without_fitting(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A compatible completed repetition is not recomputed."""
        work_unit = DimensionalityWorkUnit(repetition=0)
        expected = execute_dimensionality_work_unit(
            _design(),
            work_unit,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-restart-test",
            solver=_solver(),
        )
        monkeypatch.setattr(dimensionality_execution, "fit_condition", _fail_fit)

        actual = execute_dimensionality_work_unit(
            _design(),
            work_unit,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-restart-test",
            solver=_solver(),
        )

        assert actual == expected

    def test_rejects_and_preserves_incompatible_fragment(
        self,
        tmp_path: Path,
    ) -> None:
        """Mismatched completed work remains available for diagnosis."""
        work_unit = DimensionalityWorkUnit(repetition=0)
        rows = execute_dimensionality_work_unit(
            _design(),
            work_unit,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-restart-test",
            solver=_solver(),
        )
        path = dimensionality_fragment_path(tmp_path, work_unit)
        incompatible_rows = (replace(rows[0], observation_dim=6), *rows[1:])
        save_dimensionality_result_fragment(path, incompatible_rows)
        contents_before_restore = path.read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="requested work"):
            execute_dimensionality_work_unit(
                _design(),
                work_unit,
                fragment_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-restart-test",
                solver=_solver(),
            )

        assert path.read_text(encoding="utf-8") == contents_before_restore

    def test_repeats_with_same_design_and_seeds(self, tmp_path: Path) -> None:
        """Independent executions reproduce the same rows from fixed seeds."""
        work_unit = DimensionalityWorkUnit(repetition=0)
        first = execute_dimensionality_work_unit(
            _design(),
            work_unit,
            fragment_directory=tmp_path / "first",
            benchmark_run_id="gfa-dimensionality-determinism-test",
            solver=_solver(),
        )
        repeated = execute_dimensionality_work_unit(
            _design(),
            work_unit,
            fragment_directory=tmp_path / "repeated",
            benchmark_run_id="gfa-dimensionality-determinism-test",
            solver=_solver(),
        )

        assert repeated == first

    def test_failure_does_not_write_fragment(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed condition cannot leave a fragment that appears complete."""
        work_unit = DimensionalityWorkUnit(repetition=0)
        monkeypatch.setattr(dimensionality_execution, "fit_condition", _fail_fit)

        with pytest.raises(RuntimeError, match="Deliberate"):
            execute_dimensionality_work_unit(
                _design(),
                work_unit,
                fragment_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-failure-test",
                solver=_solver(),
            )

        assert not dimensionality_fragment_path(tmp_path, work_unit).exists()

    def test_rejects_repetition_outside_design(self, tmp_path: Path) -> None:
        """Execution validates the work identity before creating artifacts."""
        work_unit = DimensionalityWorkUnit(repetition=4)

        with pytest.raises(ValueError, match="outside"):
            execute_dimensionality_work_unit(
                _design(),
                work_unit,
                fragment_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-validation-test",
                solver=_solver(),
            )

        assert tuple(tmp_path.iterdir()) == ()


class TestExecuteDimensionalityShard:
    """Test serial execution and continuation within one shard."""

    def test_executes_assigned_repetitions_in_order(self, tmp_path: Path) -> None:
        """A shard returns paths for only its round-robin assignments."""
        paths = execute_dimensionality_shard(
            _design(),
            shard_index=1,
            n_shards=2,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-shard-test",
            solver=_solver(),
        )

        assert paths == (
            tmp_path / "repetition-001.csv",
            tmp_path / "repetition-003.csv",
        )
        assert all(path.is_file() for path in paths)

    def test_restores_completed_repetitions(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeating a completed shard reads every existing fragment."""
        expected = execute_dimensionality_shard(
            _design(),
            shard_index=0,
            n_shards=2,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-shard-test",
            solver=_solver(),
        )
        monkeypatch.setattr(dimensionality_execution, "fit_condition", _fail_fit)

        actual = execute_dimensionality_shard(
            _design(),
            shard_index=0,
            n_shards=2,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-shard-test",
            solver=_solver(),
        )

        assert actual == expected

    def test_continues_with_missing_repetitions(self, tmp_path: Path) -> None:
        """A partial shard retains completed work and fills its missing fragment."""
        completed_work = DimensionalityWorkUnit(repetition=0)
        completed_rows = execute_dimensionality_work_unit(
            _design(),
            completed_work,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-continuation-test",
            solver=_solver(),
        )

        paths = execute_dimensionality_shard(
            _design(),
            shard_index=0,
            n_shards=2,
            fragment_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-continuation-test",
            solver=_solver(),
        )

        assert paths == (
            tmp_path / "repetition-000.csv",
            tmp_path / "repetition-002.csv",
        )
        assert load_dimensionality_result_fragment(paths[0]) == completed_rows
        assert paths[1].is_file()


class TestFinalizeDimensionalityRun:
    """Test validated assembly of complete dimensionality-study outputs."""

    def test_writes_complete_results_and_summary(self, tmp_path: Path) -> None:
        """Finalization creates both manifest-declared result artifacts."""
        expected = _write_complete_fragments(tmp_path)

        actual = finalize_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-finalization-test",
        )

        assert actual == expected
        assert (
            load_dimensionality_result_fragment(tmp_path / "dimensionality.csv")
            == expected
        )
        expected_summary = summarize_dimensionality_results(expected)
        actual_summary = pd.read_csv(tmp_path / "dimensionality-summary.csv")
        pd.testing.assert_frame_equal(actual_summary, expected_summary)
        assert all(
            dimensionality_fragment_path(tmp_path / "fragments", work_unit).is_file()
            for work_unit in dimensionality_work_units(_design())
        )

    def test_rejects_missing_manifest(self, tmp_path: Path) -> None:
        """Finalization requires the provenance recorded before execution."""
        with pytest.raises(FileNotFoundError):
            finalize_dimensionality_run(
                _design(),
                run_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-finalization-test",
            )

    def test_rejects_incompatible_manifest(self, tmp_path: Path) -> None:
        """Final outputs cannot be assembled under a different design."""
        _write_complete_fragments(tmp_path)
        incompatible_design = replace(_design(), shared_variance_threshold=0.05)

        with pytest.raises(ValueError, match="manifest is incompatible"):
            finalize_dimensionality_run(
                incompatible_design,
                run_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-finalization-test",
            )

    def test_rejects_missing_fragment_before_writing_outputs(
        self,
        tmp_path: Path,
    ) -> None:
        """An incomplete run cannot produce files that appear final."""
        _write_complete_fragments(tmp_path)
        missing_path = dimensionality_fragment_path(
            tmp_path / "fragments",
            DimensionalityWorkUnit(repetition=3),
        )
        missing_path.unlink()

        with pytest.raises(ValueError, match="missing result fragments"):
            finalize_dimensionality_run(
                _design(),
                run_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-finalization-test",
            )

        assert not (tmp_path / "dimensionality.csv").exists()
        assert not (tmp_path / "dimensionality-summary.csv").exists()

    def test_uses_valid_existing_result_without_fragments(self, tmp_path: Path) -> None:
        """Repeated finalization can regenerate derived output from full results."""
        expected = _write_complete_fragments(tmp_path)
        finalize_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-finalization-test",
        )
        for path in (tmp_path / "fragments").iterdir():
            path.unlink()
        (tmp_path / "dimensionality-summary.csv").unlink()

        actual = finalize_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-finalization-test",
        )

        assert actual == expected
        assert (tmp_path / "dimensionality-summary.csv").is_file()

    def test_preserves_incompatible_existing_result(self, tmp_path: Path) -> None:
        """A conflicting final table remains available for diagnosis."""
        expected = _write_complete_fragments(tmp_path)
        result_path = tmp_path / "dimensionality.csv"
        incompatible = (replace(expected[0], observation_dim=6), *expected[1:])
        save_dimensionality_result_fragment(result_path, incompatible)
        contents_before_finalization = result_path.read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="incompatible with the study design"):
            finalize_dimensionality_run(
                _design(),
                run_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-finalization-test",
            )

        assert result_path.read_text(encoding="utf-8") == contents_before_finalization
        assert not (tmp_path / "dimensionality-summary.csv").exists()

    def test_recovers_after_summary_write_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A rerun completes derived output after the full table is durable."""
        expected = _write_complete_fragments(tmp_path)
        original_save = dimensionality_execution.save_summary_csv
        monkeypatch.setattr(
            dimensionality_execution,
            "save_summary_csv",
            _fail_summary_save,
        )

        with pytest.raises(RuntimeError, match="summary failure"):
            finalize_dimensionality_run(
                _design(),
                run_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-finalization-test",
            )
        assert (
            load_dimensionality_result_fragment(tmp_path / "dimensionality.csv")
            == expected
        )
        assert not (tmp_path / "dimensionality-summary.csv").exists()

        monkeypatch.setattr(
            dimensionality_execution,
            "save_summary_csv",
            original_save,
        )
        actual = finalize_dimensionality_run(
            _design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-finalization-test",
        )

        assert actual == expected
        assert (tmp_path / "dimensionality-summary.csv").is_file()


class TestRunDimensionalityStudy:
    """Test complete local dimensionality-study orchestration."""

    def test_composes_complete_serial_workflow(
        self,
        completed_dimensionality_study: tuple[
            Path,
            tuple[GFADimensionalityResultRow, ...],
        ],
    ) -> None:
        """One call prepares, executes, and finalizes the complete study."""
        run_directory, expected_rows = completed_dimensionality_study
        fragment_paths = tuple((run_directory / "fragments").glob("*.csv"))

        assert (run_directory / "manifest.json").is_file()
        assert len(fragment_paths) == len(dimensionality_work_units(_workflow_design()))
        assert (
            load_dimensionality_result_fragment(run_directory / "dimensionality.csv")
            == expected_rows
        )
        assert (run_directory / "dimensionality-summary.csv").is_file()

    def test_records_actual_execution_settings(
        self,
        completed_dimensionality_study: tuple[
            Path,
            tuple[GFADimensionalityResultRow, ...],
        ],
    ) -> None:
        """The manifest describes the solver and local parallelism policy."""
        run_directory, _rows = completed_dimensionality_study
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
        completed_dimensionality_study: tuple[
            Path,
            tuple[GFADimensionalityResultRow, ...],
        ],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeating a complete invocation only validates saved artifacts."""
        run_directory, expected_rows = completed_dimensionality_study
        monkeypatch.setattr(
            dimensionality_execution,
            "execute_dimensionality_work_unit",
            _fail_if_executed,
        )

        actual_rows = run_dimensionality_study(
            _workflow_design(),
            run_directory=run_directory,
            benchmark_run_id="gfa-dimensionality-study-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            solver=_solver(),
        )

        assert actual_rows == expected_rows

    def test_two_workers_match_serial_results(
        self,
        completed_dimensionality_study: tuple[
            Path,
            tuple[GFADimensionalityResultRow, ...],
        ],
        tmp_path: Path,
    ) -> None:
        """Process scheduling does not change deterministic scientific results."""
        _serial_directory, serial_rows = completed_dimensionality_study

        parallel_rows = run_dimensionality_study(
            _workflow_design(),
            run_directory=tmp_path,
            benchmark_run_id="gfa-dimensionality-study-test",
            source=_source_provenance(),
            environment=_environment_provenance(),
            solver=_solver(),
            n_workers=2,
        )

        assert parallel_rows == serial_rows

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
            run_dimensionality_study(
                _workflow_design(),
                run_directory=run_directory,
                benchmark_run_id="gfa-dimensionality-validation-test",
                source=_source_provenance(),
                environment=_environment_provenance(),
                solver=_solver(),
                **settings,
            )

        assert not run_directory.exists()

    def test_failure_preserves_completed_fragment(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A later fitting failure leaves earlier durable work resumable."""
        design = _workflow_design()
        fragment_directory = tmp_path / "fragments"
        completed_work = DimensionalityWorkUnit(repetition=0)
        execute_dimensionality_work_unit(
            design,
            completed_work,
            fragment_directory=fragment_directory,
            benchmark_run_id="gfa-dimensionality-failure-test",
            solver=_solver(),
        )
        monkeypatch.setattr(dimensionality_execution, "fit_condition", _fail_fit)

        with pytest.raises(RuntimeError, match="Deliberate"):
            run_dimensionality_study(
                design,
                run_directory=tmp_path,
                benchmark_run_id="gfa-dimensionality-failure-test",
                source=_source_provenance(),
                environment=_environment_provenance(),
                solver=_solver(),
            )

        assert dimensionality_fragment_path(
            fragment_directory,
            completed_work,
        ).is_file()
        assert not (tmp_path / "dimensionality.csv").exists()
