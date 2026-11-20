"""Execution of group factor analysis recovery sweeps."""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from joblib import Parallel, delayed, parallel_config

from benchmarks._common.manifest import (
    BenchmarkManifest,
    load_manifest,
    save_manifest,
)
from benchmarks._common.random import RandomStreamRole, torch_generator
from benchmarks.gfa.design import (
    RECOVERY_SWEEP_NAMES,
    RecoveryDesign,
    RecoverySweepName,
    recovery_conditions,
)
from benchmarks.gfa.fitting import fit_condition
from benchmarks.gfa.recovery.persistence import (
    load_recovery_result_fragment,
    merge_recovery_result_fragments,
    save_recovery_result_fragment,
    save_recovery_summary,
)
from benchmarks.gfa.recovery.results import (
    GFARecoveryResultRow,
    build_recovery_result_row,
)
from benchmarks.gfa.recovery.summary import summarize_recovery_results
from benchmarks.gfa.simulation import simulate_recovery_sweep
from latents.gfa.fitting.solvers import CAVI

_RECOVERY_STUDY_ID = 0
_RECOVERY_STUDY_NAME = "gfa_recovery"
_RECOVERY_RESULT_FILENAME = "recovery.csv"
_RECOVERY_SUMMARY_FILENAME = "recovery-summary.csv"
_RECOVERY_RESULT_FILENAMES = (
    _RECOVERY_RESULT_FILENAME,
    _RECOVERY_SUMMARY_FILENAME,
)
_MANIFEST_FILENAME = "manifest.json"
_FRAGMENT_DIRECTORY_NAME = "fragments"

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecoveryWorkUnit:
    """Identify one independently executable recovery sweep repetition.

    Parameters
    ----------
    sweep : str
        Recovery factor varied by the work unit.
    repetition : int
        Zero-based independent repetition index.

    Raises
    ------
    TypeError
        If a field has an incompatible type.
    ValueError
        If the sweep is unsupported or the repetition is negative.
    """

    sweep: RecoverySweepName
    repetition: int

    def __post_init__(self) -> None:
        if not isinstance(self.sweep, str):
            msg = "sweep must be a string."
            raise TypeError(msg)
        if self.sweep not in RECOVERY_SWEEP_NAMES:
            msg = f"sweep must be one of {RECOVERY_SWEEP_NAMES}."
            raise ValueError(msg)
        if type(self.repetition) is not int:
            msg = "repetition must be an integer."
            raise TypeError(msg)
        if self.repetition < 0:
            msg = "repetition must be nonnegative."
            raise ValueError(msg)


def prepare_recovery_run(
    design: RecoveryDesign,
    *,
    run_directory: str | os.PathLike[str],
    benchmark_run_id: str,
    source: Mapping[str, object],
    environment: Mapping[str, object],
    execution: Mapping[str, object],
) -> BenchmarkManifest:
    """Create or validate the immutable manifest for one recovery run.

    Parameters
    ----------
    design : RecoveryDesign
        Complete recovery study configuration.
    run_directory : str or PathLike
        Directory containing the manifest, work fragments, and final result.
    benchmark_run_id : str
        Nonempty identifier shared by the manifest and result rows.
    source : mapping of str to object
        Source provenance, such as the Git commit and Latents version.
    environment : mapping of str to object
        Software, hardware, and operating-system provenance.
    execution : mapping of str to object
        Solver, data type, device, thread, and shard settings.

    Returns
    -------
    BenchmarkManifest
        Newly written or previously compatible run manifest.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If a field is invalid or an existing manifest describes a different run.

    Notes
    -----
    The manifest is written before simulation or fitting and names the planned
    `recovery.csv` result. Its creation time is preserved when a compatible run is
    resumed. The final result file, rather than the manifest, indicates completion.
    """
    run_path = Path(run_directory)
    manifest_path = run_path / _MANIFEST_FILENAME
    if manifest_path.exists():
        manifest = load_manifest(manifest_path)
        expected = _make_recovery_manifest(
            design,
            benchmark_run_id=benchmark_run_id,
            created_at=manifest.created_at,
            source=source,
            environment=environment,
            execution=execution,
        )
        if manifest != expected:
            msg = "Existing benchmark manifest is incompatible with this recovery run."
            raise ValueError(msg)
        (run_path / _FRAGMENT_DIRECTORY_NAME).mkdir(parents=True, exist_ok=True)
        return manifest

    manifest = _make_recovery_manifest(
        design,
        benchmark_run_id=benchmark_run_id,
        created_at=datetime.now(UTC).isoformat(),
        source=source,
        environment=environment,
        execution=execution,
    )
    (run_path / _FRAGMENT_DIRECTORY_NAME).mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, manifest_path)
    return manifest


def recovery_work_units(
    design: RecoveryDesign,
    *,
    shard_index: int = 0,
    n_shards: int = 1,
) -> tuple[RecoveryWorkUnit, ...]:
    """Enumerate the recovery work assigned to one deterministic shard.

    Parameters
    ----------
    design : RecoveryDesign
        Recovery study defining the number of repetitions.
    shard_index : int, default 0
        Zero-based index of the requested shard.
    n_shards : int, default 1
        Total number of shards dividing the complete study.

    Returns
    -------
    tuple of RecoveryWorkUnit
        Assigned work in canonical sweep and repetition order.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the shard count is invalid, the shard index lies outside the
        requested range, or more shards than work units are requested.

    Notes
    -----
    Work is assigned round-robin from the complete ordered study. The assignment
    depends only on the study design and shard identity, not on execution order.
    """
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    for name, value in (("shard_index", shard_index), ("n_shards", n_shards)):
        if type(value) is not int:
            msg = f"{name} must be an integer."
            raise TypeError(msg)
    if n_shards <= 0:
        msg = "n_shards must be positive."
        raise ValueError(msg)
    if shard_index < 0 or shard_index >= n_shards:
        msg = "shard_index must lie between zero and n_shards - 1."
        raise ValueError(msg)

    all_work_units = tuple(
        RecoveryWorkUnit(sweep=sweep, repetition=repetition)
        for sweep in RECOVERY_SWEEP_NAMES
        for repetition in range(design.n_repetitions)
    )
    if n_shards > len(all_work_units):
        msg = "n_shards cannot exceed the number of recovery work units."
        raise ValueError(msg)
    return all_work_units[shard_index::n_shards]


def recovery_fragment_path(
    directory: str | os.PathLike[str],
    work_unit: RecoveryWorkUnit,
) -> Path:
    """Return the standard result-fragment path for one recovery work unit.

    Parameters
    ----------
    directory : str or PathLike
        Directory containing fragments from one benchmark run.
    work_unit : RecoveryWorkUnit
        Sweep and repetition represented by the fragment.

    Returns
    -------
    pathlib.Path
        Path whose filename identifies the sweep and repetition.

    Raises
    ------
    TypeError
        If `work_unit` has an incompatible type.
    """
    if not isinstance(work_unit, RecoveryWorkUnit):
        msg = "work_unit must be a RecoveryWorkUnit."
        raise TypeError(msg)
    filename = f"{work_unit.sweep}-repetition-{work_unit.repetition:03d}.csv"
    return Path(directory) / filename


def execute_recovery_work_unit(
    design: RecoveryDesign,
    work_unit: RecoveryWorkUnit,
    *,
    fragment_directory: str | os.PathLike[str],
    benchmark_run_id: str,
    solver: CAVI,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[GFARecoveryResultRow, ...]:
    """Execute or restore one recovery work unit and persist its rows.

    Parameters
    ----------
    design : RecoveryDesign
        Recovery study defining the conditions and random-stream base seed.
    work_unit : RecoveryWorkUnit
        Sweep and repetition to execute.
    fragment_directory : str or PathLike
        Directory for identity-based result fragments. Missing parent directories
        are created before a new fragment is written.
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    solver : CAVI
        Coordinate ascent variational inference solver used for every condition.
    dtype : torch.dtype, default torch.float64
        Floating-point data type used for simulation and fitting.
    device : torch.device or str, default "cpu"
        Device used for simulation, fitting, and random streams.

    Returns
    -------
    tuple of GFARecoveryResultRow
        Validated rows in configured condition order.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the work unit or run identifier is invalid, or an existing fragment
        does not represent the requested work.

    Notes
    -----
    A valid existing fragment is returned without repeating simulation or fitting.
    Invalid or mismatched fragments are left untouched so interrupted or incorrectly
    configured runs do not silently overwrite diagnostic evidence. The caller must
    use a new run identifier whenever study or execution settings change.
    """
    _validate_work_request(
        design,
        work_unit,
        benchmark_run_id=benchmark_run_id,
        solver=solver,
    )
    path = recovery_fragment_path(fragment_directory, work_unit)
    if path.exists():
        rows = load_recovery_result_fragment(path)
        _validate_work_unit_rows(
            rows,
            design=design,
            work_unit=work_unit,
            benchmark_run_id=benchmark_run_id,
        )
        return rows

    rows = run_recovery_sweep(
        design,
        sweep=work_unit.sweep,
        repetition=work_unit.repetition,
        benchmark_run_id=benchmark_run_id,
        solver=solver,
        dtype=dtype,
        device=device,
    )
    _validate_work_unit_rows(
        rows,
        design=design,
        work_unit=work_unit,
        benchmark_run_id=benchmark_run_id,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_recovery_result_fragment(path, rows)
    return rows


def execute_recovery_shard(
    design: RecoveryDesign,
    *,
    shard_index: int,
    n_shards: int,
    fragment_directory: str | os.PathLike[str],
    benchmark_run_id: str,
    solver: CAVI,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[Path, ...]:
    """Execute or restore every work unit assigned to one recovery shard.

    Parameters
    ----------
    design : RecoveryDesign
        Recovery study defining the conditions and random-stream base seed.
    shard_index : int
        Zero-based index of the requested shard.
    n_shards : int
        Total number of shards dividing the complete study.
    fragment_directory : str or PathLike
        Directory for identity-based result fragments.
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    solver : CAVI
        Coordinate ascent variational inference solver used for every condition.
    dtype : torch.dtype, default torch.float64
        Floating-point data type used for simulation and fitting.
    device : torch.device or str, default "cpu"
        Device used for simulation, fitting, and random streams.

    Returns
    -------
    tuple of pathlib.Path
        Fragment paths in the shard's assigned work order.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the shard configuration, work request, or existing fragment is
        invalid.

    Notes
    -----
    Work units run serially within a shard. Run distinct shard indices in separate
    processes or remote workers for parallel execution. If execution stops, a
    repeated call restores completed fragments before continuing with missing work.
    """
    work_units = recovery_work_units(
        design,
        shard_index=shard_index,
        n_shards=n_shards,
    )
    fragment_paths = []
    for work_unit in work_units:
        execute_recovery_work_unit(
            design,
            work_unit,
            fragment_directory=fragment_directory,
            benchmark_run_id=benchmark_run_id,
            solver=solver,
            dtype=dtype,
            device=device,
        )
        fragment_paths.append(recovery_fragment_path(fragment_directory, work_unit))
    return tuple(fragment_paths)


def finalize_recovery_run(
    design: RecoveryDesign,
    *,
    run_directory: str | os.PathLike[str],
    benchmark_run_id: str,
) -> tuple[GFARecoveryResultRow, ...]:
    """Validate and write the complete result table for one recovery run.

    Parameters
    ----------
    design : RecoveryDesign
        Recovery study defining all expected work.
    run_directory : str or PathLike
        Directory containing the run manifest and `fragments` directory.
    benchmark_run_id : str
        Nonempty identifier shared by the manifest and result rows.

    Returns
    -------
    tuple of GFARecoveryResultRow
        Complete rows in canonical study order.

    Raises
    ------
    FileNotFoundError
        If the run manifest does not exist.
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the manifest is incompatible, expected fragments are missing, or saved
        results do not describe the complete requested study.
    RuntimeError
        If the final result changes during its atomic write and reload.

    Notes
    -----
    A valid existing `recovery.csv` is returned without rewriting it. Otherwise,
    every expected fragment must be present before the final table is written. A
    condition-level summary is then derived from the complete results. The fragments
    remain available for diagnosis and reproducible reassembly.
    """
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    if not isinstance(benchmark_run_id, str):
        msg = "benchmark_run_id must be a string."
        raise TypeError(msg)
    if not benchmark_run_id:
        msg = "benchmark_run_id must be nonempty."
        raise ValueError(msg)

    run_path = Path(run_directory)
    manifest = load_manifest(run_path / _MANIFEST_FILENAME)
    _validate_recovery_manifest(
        manifest,
        design=design,
        benchmark_run_id=benchmark_run_id,
    )

    result_path = run_path / _RECOVERY_RESULT_FILENAME
    if result_path.exists():
        rows = merge_recovery_result_fragments(
            (result_path,),
            design=design,
            benchmark_run_id=benchmark_run_id,
        )
    else:
        fragment_directory = run_path / _FRAGMENT_DIRECTORY_NAME
        fragment_paths = tuple(
            recovery_fragment_path(fragment_directory, work_unit)
            for work_unit in recovery_work_units(design)
        )
        missing_paths = tuple(path for path in fragment_paths if not path.is_file())
        if missing_paths:
            missing_names = tuple(path.name for path in missing_paths)
            msg = f"Recovery run is missing result fragments: {missing_names}."
            raise ValueError(msg)

        rows = merge_recovery_result_fragments(
            fragment_paths,
            design=design,
            benchmark_run_id=benchmark_run_id,
        )
        save_recovery_result_fragment(result_path, rows)
        reloaded_rows = merge_recovery_result_fragments(
            (result_path,),
            design=design,
            benchmark_run_id=benchmark_run_id,
        )
        if reloaded_rows != rows:
            msg = "Final recovery results changed during persistence."
            raise RuntimeError(msg)
        rows = reloaded_rows

    summary = summarize_recovery_results(rows)
    save_recovery_summary(run_path / _RECOVERY_SUMMARY_FILENAME, summary)
    return rows


def run_recovery_study(
    design: RecoveryDesign,
    *,
    run_directory: str | os.PathLike[str],
    benchmark_run_id: str,
    source: Mapping[str, object],
    environment: Mapping[str, object],
    solver: CAVI,
    n_workers: int = 1,
    threads_per_worker: int = 1,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[GFARecoveryResultRow, ...]:
    """Run or resume one complete group factor analysis recovery study.

    Parameters
    ----------
    design : RecoveryDesign
        Complete scientific design for the recovery study.
    run_directory : str or PathLike
        Directory for the manifest, result fragments, and final result table.
    benchmark_run_id : str
        Nonempty identifier shared by every artifact in the run.
    source : mapping of str to object
        Source provenance, such as the Git commit and Latents version.
    environment : mapping of str to object
        Software, hardware, and operating-system provenance.
    solver : CAVI
        Coordinate ascent variational inference solver used for every fit.
    n_workers : int, default 1
        Positive number of local worker processes. A value of one executes work
        directly in the calling process.
    threads_per_worker : int, default 1
        Positive number of PyTorch intra-operation threads available to each
        worker.
    dtype : torch.dtype, default torch.float64
        Floating-point data type used for simulation and fitting.
    device : torch.device or str, default "cpu"
        Device used for simulation and fitting. Multiple workers currently require
        a CPU device.

    Returns
    -------
    tuple of GFARecoveryResultRow
        Complete validated rows in canonical study order.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If a count is invalid, multiple workers request a non-CPU device, or an
        existing run is incompatible with the requested execution.

    Notes
    -----
    Missing work units are scheduled independently, which allows local workers to
    balance conditions with different runtimes. Existing fragments are validated
    and reused. A valid final result returns without dispatching further work.
    """
    resolved_device = _validate_study_execution(
        design,
        solver=solver,
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        dtype=dtype,
        device=device,
    )
    execution = _recovery_execution_settings(
        solver,
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        dtype=dtype,
        device=resolved_device,
    )
    prepare_recovery_run(
        design,
        run_directory=run_directory,
        benchmark_run_id=benchmark_run_id,
        source=source,
        environment=environment,
        execution=execution,
    )

    run_path = Path(run_directory)
    if (run_path / _RECOVERY_RESULT_FILENAME).exists():
        return finalize_recovery_run(
            design,
            run_directory=run_path,
            benchmark_run_id=benchmark_run_id,
        )

    work_units = recovery_work_units(design)
    fragment_directory = run_path / _FRAGMENT_DIRECTORY_NAME
    total_work_units = len(work_units)
    logger.info("Recovery execution contains %d work units", total_work_units)
    if n_workers == 1:
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(threads_per_worker)
            for completed, work_unit in enumerate(work_units, start=1):
                rows = execute_recovery_work_unit(
                    design,
                    work_unit,
                    fragment_directory=fragment_directory,
                    benchmark_run_id=benchmark_run_id,
                    solver=solver,
                    dtype=dtype,
                    device=resolved_device,
                )
                _report_recovery_progress(
                    rows,
                    completed=completed,
                    total=total_work_units,
                )
        finally:
            torch.set_num_threads(previous_threads)
    else:
        # Joblib limits native-library thread pools, while the initializer applies
        # the same policy explicitly to PyTorch's intra-operation thread pool.
        work_arguments = (
            delayed(execute_recovery_work_unit)(
                design,
                work_unit,
                fragment_directory=fragment_directory,
                benchmark_run_id=benchmark_run_id,
                solver=solver,
                dtype=dtype,
                device=resolved_device,
            )
            for work_unit in work_units
        )
        with parallel_config(
            backend="loky",
            n_jobs=n_workers,
            inner_max_num_threads=threads_per_worker,
            initializer=_configure_recovery_worker,
            initargs=(threads_per_worker,),
        ):
            # Results are reported as workers finish so one slow work unit does
            # not hide progress made by the remaining processes.
            completed_rows = Parallel(return_as="generator_unordered")(work_arguments)
            for completed, rows in enumerate(completed_rows, start=1):
                _report_recovery_progress(
                    rows,
                    completed=completed,
                    total=total_work_units,
                )

    return finalize_recovery_run(
        design,
        run_directory=run_path,
        benchmark_run_id=benchmark_run_id,
    )


def _report_recovery_progress(
    rows: tuple[GFARecoveryResultRow, ...],
    *,
    completed: int,
    total: int,
) -> None:
    """Log validated work-unit progress from the parent process."""
    latest = rows[0]
    logger.info(
        "Recovery progress: %d/%d work units validated (%d remaining); "
        "%s repetition %d",
        completed,
        total,
        total - completed,
        latest.sweep,
        latest.repetition,
    )


def run_recovery_sweep(
    design: RecoveryDesign,
    *,
    sweep: RecoverySweepName,
    repetition: int,
    benchmark_run_id: str,
    solver: CAVI,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[GFARecoveryResultRow, ...]:
    """Run one repetition of a GFA recovery sweep.

    Parameters
    ----------
    design : RecoveryDesign
        Recovery study defining the conditions and random-stream base seed.
    sweep : str
        Factor varied across the fitted conditions.
    repetition : int
        Zero-based independent repetition index.
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    solver : CAVI
        Coordinate ascent variational inference solver used for every condition.
    dtype : torch.dtype, default torch.float64
        Floating-point data type used for simulation and fitting.
    device : torch.device or str, default "cpu"
        Device used for simulation, fitting, and random streams.

    Returns
    -------
    tuple of GFARecoveryResultRow
        Persistence-ready rows in the configured order of the selected sweep.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the run identifier is empty, the sweep is unsupported, or the
        repetition lies outside the configured range.

    Notes
    -----
    Each condition receives its own fitting-initialization stream. The stream is
    determined by the study, sweep, repetition, and condition index, so changing
    execution order does not change a fit's initialization.
    """
    if not isinstance(benchmark_run_id, str):
        msg = "benchmark_run_id must be a string."
        raise TypeError(msg)
    if not benchmark_run_id:
        msg = "benchmark_run_id must be nonempty."
        raise ValueError(msg)
    if not isinstance(solver, CAVI):
        msg = "solver must be a CAVI object."
        raise TypeError(msg)

    simulations = simulate_recovery_sweep(
        design,
        sweep=sweep,
        repetition=repetition,
        dtype=dtype,
        device=device,
    )
    sweep_id = RECOVERY_SWEEP_NAMES.index(sweep)
    rows = []
    for simulation in simulations:
        # The condition index distinguishes fitting streams even when paired
        # simulations deliberately share generating quantities.
        identifiers = (
            _RECOVERY_STUDY_ID,
            sweep_id,
            repetition,
            simulation.condition.value_index,
        )
        condition_fit = fit_condition(
            simulation,
            solver=solver,
            generator=torch_generator(
                design.base_seed,
                role=RandomStreamRole.FIT_INITIALIZATION,
                identifiers=identifiers,
                device=simulation.training.observations.device,
            ),
        )
        rows.append(
            build_recovery_result_row(
                condition_fit,
                benchmark_run_id=benchmark_run_id,
                repetition=repetition,
            )
        )
    return tuple(rows)


def _make_recovery_manifest(
    design: RecoveryDesign,
    *,
    benchmark_run_id: str,
    created_at: str,
    source: Mapping[str, object],
    environment: Mapping[str, object],
    execution: Mapping[str, object],
) -> BenchmarkManifest:
    """Construct the expected immutable manifest for one recovery run."""
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    return BenchmarkManifest(
        benchmark_run_id=benchmark_run_id,
        created_at=created_at,
        study_name=_RECOVERY_STUDY_NAME,
        study_configuration=design.to_dict(),
        source=source,
        environment=environment,
        execution=execution,
        base_seed=design.base_seed,
        result_files=_RECOVERY_RESULT_FILENAMES,
    )


def _validate_recovery_manifest(
    manifest: BenchmarkManifest,
    *,
    design: RecoveryDesign,
    benchmark_run_id: str,
) -> None:
    """Require a manifest to identify the requested recovery run."""
    expected_fields = (
        _RECOVERY_STUDY_NAME,
        benchmark_run_id,
        design.to_dict(),
        design.base_seed,
        _RECOVERY_RESULT_FILENAMES,
    )
    actual_fields = (
        manifest.study_name,
        manifest.benchmark_run_id,
        manifest.study_configuration,
        manifest.base_seed,
        manifest.result_files,
    )
    if actual_fields != expected_fields:
        msg = "Benchmark manifest is incompatible with this recovery run."
        raise ValueError(msg)


def _validate_study_execution(
    design: RecoveryDesign,
    *,
    solver: CAVI,
    n_workers: int,
    threads_per_worker: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.device:
    """Validate local execution settings before creating run artifacts."""
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    if not isinstance(solver, CAVI):
        msg = "solver must be a CAVI object."
        raise TypeError(msg)
    for name, value in (
        ("n_workers", n_workers),
        ("threads_per_worker", threads_per_worker),
    ):
        if type(value) is not int:
            msg = f"{name} must be an integer."
            raise TypeError(msg)
        if value <= 0:
            msg = f"{name} must be positive."
            raise ValueError(msg)
    if not isinstance(dtype, torch.dtype):
        msg = "dtype must be a torch.dtype."
        raise TypeError(msg)
    if not dtype.is_floating_point:
        msg = "dtype must be floating point."
        raise ValueError(msg)
    try:
        resolved_device = torch.device(device)
    except (TypeError, RuntimeError) as error:
        msg = "device must identify a valid PyTorch device."
        raise TypeError(msg) from error
    if n_workers > 1 and resolved_device.type != "cpu":
        msg = "Multiple recovery workers currently require a CPU device."
        raise ValueError(msg)
    return resolved_device


def _recovery_execution_settings(
    solver: CAVI,
    *,
    n_workers: int,
    threads_per_worker: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, object]:
    """Return the manifest settings derived from the actual invocation."""
    return {
        "solver": {
            "name": "cavi",
            "max_iterations": solver.max_iterations,
            "relative_tolerance": solver.relative_tolerance,
            "absolute_tolerance": solver.absolute_tolerance,
            "minimum_private_variance_fraction": (
                solver.minimum_private_variance_fraction
            ),
            "execution": solver.execution,
        },
        "dtype": str(dtype).removeprefix("torch."),
        "device": str(device),
        "n_workers": n_workers,
        "threads_per_worker": threads_per_worker,
    }


def _configure_recovery_worker(threads_per_worker: int) -> None:
    """Apply the recorded PyTorch thread policy in a worker process."""
    torch.set_num_threads(threads_per_worker)


def _validate_work_request(
    design: RecoveryDesign,
    work_unit: RecoveryWorkUnit,
    *,
    benchmark_run_id: str,
    solver: CAVI,
) -> None:
    """Validate one work request before reading or producing a fragment."""
    if not isinstance(design, RecoveryDesign):
        msg = "design must be a RecoveryDesign."
        raise TypeError(msg)
    if not isinstance(work_unit, RecoveryWorkUnit):
        msg = "work_unit must be a RecoveryWorkUnit."
        raise TypeError(msg)
    if work_unit.repetition >= design.n_repetitions:
        msg = "work_unit repetition lies outside the recovery design."
        raise ValueError(msg)
    if not isinstance(benchmark_run_id, str):
        msg = "benchmark_run_id must be a string."
        raise TypeError(msg)
    if not benchmark_run_id:
        msg = "benchmark_run_id must be nonempty."
        raise ValueError(msg)
    if not isinstance(solver, CAVI):
        msg = "solver must be a CAVI object."
        raise TypeError(msg)


def _validate_work_unit_rows(
    rows: tuple[GFARecoveryResultRow, ...],
    *,
    design: RecoveryDesign,
    work_unit: RecoveryWorkUnit,
    benchmark_run_id: str,
) -> None:
    """Require fragment rows to match one requested work unit exactly."""
    expected_conditions = recovery_conditions(design, sweep=work_unit.sweep)
    if len(rows) != len(expected_conditions):
        msg = "Recovery fragment does not contain every requested condition."
        raise ValueError(msg)

    for row, condition in zip(rows, expected_conditions, strict=True):
        expected_identity = (
            benchmark_run_id,
            condition.sweep,
            work_unit.repetition,
            condition.n_samples,
            condition.observation_dim_per_group,
            condition.generating_latent_dim,
            condition.n_groups,
            condition.signal_to_noise_ratio,
        )
        actual_identity = (
            row.benchmark_run_id,
            row.sweep,
            row.repetition,
            row.n_samples,
            row.observation_dim_per_group,
            row.generating_latent_dim,
            row.n_groups,
            row.signal_to_noise_ratio,
        )
        if actual_identity != expected_identity:
            msg = "Recovery fragment does not match the requested work unit."
            raise ValueError(msg)
