"""Execute group factor analysis dimensionality-study repetitions."""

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
    DimensionalityDesign,
    dimensionality_conditions,
)
from benchmarks.gfa.dimensionality.persistence import (
    load_dimensionality_result_fragment,
    merge_dimensionality_result_fragments,
    save_dimensionality_result_fragment,
    save_dimensionality_summary,
)
from benchmarks.gfa.dimensionality.results import (
    GFADimensionalityResultRow,
    build_dimensionality_result_row,
)
from benchmarks.gfa.dimensionality.summary import summarize_dimensionality_results
from benchmarks.gfa.fitting import fit_condition
from benchmarks.gfa.simulation import simulate_dimensionality_grid
from latents.gfa.fitting.solvers import CAVI

_DIMENSIONALITY_STUDY_ID = 1
_DIMENSIONALITY_STUDY_NAME = "gfa_dimensionality"
_DIMENSIONALITY_RESULT_FILENAME = "dimensionality.csv"
_DIMENSIONALITY_SUMMARY_FILENAME = "dimensionality-summary.csv"
_DIMENSIONALITY_RESULT_FILENAMES = (
    _DIMENSIONALITY_RESULT_FILENAME,
    _DIMENSIONALITY_SUMMARY_FILENAME,
)
_MANIFEST_FILENAME = "manifest.json"
_FRAGMENT_DIRECTORY_NAME = "fragments"

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DimensionalityWorkUnit:
    """Identify one independently executable dimensionality repetition.

    Parameters
    ----------
    repetition : int
        Zero-based independent repetition index.

    Raises
    ------
    TypeError
        If `repetition` is not an integer.
    ValueError
        If `repetition` is negative.
    """

    repetition: int

    def __post_init__(self) -> None:
        if type(self.repetition) is not int:
            msg = "repetition must be an integer."
            raise TypeError(msg)
        if self.repetition < 0:
            msg = "repetition must be nonnegative."
            raise ValueError(msg)


def prepare_dimensionality_run(
    design: DimensionalityDesign,
    *,
    run_directory: str | os.PathLike[str],
    benchmark_run_id: str,
    source: Mapping[str, object],
    environment: Mapping[str, object],
    execution: Mapping[str, object],
) -> BenchmarkManifest:
    """Create or validate the immutable manifest for one dimensionality run.

    Parameters
    ----------
    design : DimensionalityDesign
        Complete dimensionality-study configuration.
    run_directory : str or PathLike
        Directory containing the manifest, fragments, and final results.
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
        If a field is invalid or an existing manifest describes another run.

    Notes
    -----
    The manifest is written before simulation or fitting. Its creation time is
    preserved when a compatible run is resumed. Final result files, rather than
    the manifest alone, indicate that the study completed.
    """
    run_path = Path(run_directory)
    manifest_path = run_path / _MANIFEST_FILENAME
    if manifest_path.exists():
        manifest = load_manifest(manifest_path)
        expected = _make_dimensionality_manifest(
            design,
            benchmark_run_id=benchmark_run_id,
            created_at=manifest.created_at,
            source=source,
            environment=environment,
            execution=execution,
        )
        if manifest != expected:
            msg = (
                "Existing benchmark manifest is incompatible with this "
                "dimensionality run."
            )
            raise ValueError(msg)
        (run_path / _FRAGMENT_DIRECTORY_NAME).mkdir(parents=True, exist_ok=True)
        return manifest

    manifest = _make_dimensionality_manifest(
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


def dimensionality_work_units(
    design: DimensionalityDesign,
    *,
    shard_index: int = 0,
    n_shards: int = 1,
) -> tuple[DimensionalityWorkUnit, ...]:
    """Enumerate dimensionality repetitions assigned to one shard.

    Parameters
    ----------
    design : DimensionalityDesign
        Study defining the number of independent repetitions.
    shard_index : int, default 0
        Zero-based index of the requested shard.
    n_shards : int, default 1
        Total number of shards dividing the study.

    Returns
    -------
    tuple of DimensionalityWorkUnit
        Assigned work in increasing repetition order.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the shard count or index is invalid, or more shards than work units
        are requested.

    Notes
    -----
    Work is assigned round-robin. The assignment depends only on the design and
    shard identity, not on execution order.
    """
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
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
    if n_shards > design.n_repetitions:
        msg = "n_shards cannot exceed the number of dimensionality work units."
        raise ValueError(msg)

    all_work_units = tuple(
        DimensionalityWorkUnit(repetition=repetition)
        for repetition in range(design.n_repetitions)
    )
    return all_work_units[shard_index::n_shards]


def dimensionality_fragment_path(
    directory: str | os.PathLike[str],
    work_unit: DimensionalityWorkUnit,
) -> Path:
    """Return the standard result path for one dimensionality work unit.

    Parameters
    ----------
    directory : str or PathLike
        Directory containing fragments from one benchmark run.
    work_unit : DimensionalityWorkUnit
        Repetition represented by the fragment.

    Returns
    -------
    pathlib.Path
        Path whose filename identifies the repetition.

    Raises
    ------
    TypeError
        If `work_unit` has an incompatible type.
    """
    if not isinstance(work_unit, DimensionalityWorkUnit):
        msg = "work_unit must be a DimensionalityWorkUnit."
        raise TypeError(msg)
    return Path(directory) / f"repetition-{work_unit.repetition:03d}.csv"


def execute_dimensionality_work_unit(
    design: DimensionalityDesign,
    work_unit: DimensionalityWorkUnit,
    *,
    fragment_directory: str | os.PathLike[str],
    benchmark_run_id: str,
    solver: CAVI,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[GFADimensionalityResultRow, ...]:
    """Execute or restore one complete dimensionality-study repetition.

    Parameters
    ----------
    design : DimensionalityDesign
        Study defining the factorial grid and random-stream base seed.
    work_unit : DimensionalityWorkUnit
        Independent repetition to execute.
    fragment_directory : str or PathLike
        Directory for result fragments. Missing parent directories are created
        before a new fragment is written.
    benchmark_run_id : str
        Nonempty identifier shared with the eventual benchmark manifest.
    solver : CAVI
        Coordinate ascent variational inference (CAVI) solver used for every
        condition.
    dtype : torch.dtype, default torch.float64
        Floating-point data type used for simulation and fitting.
    device : torch.device or str, default "cpu"
        Device used for simulation, fitting, and random streams.

    Returns
    -------
    tuple of GFADimensionalityResultRow
        Validated rows ordered first by sample count and then by signal-to-noise
        ratio.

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
    Otherwise, the paired simulation grid is generated once and each condition
    receives a deterministic fitting-initialization stream based on its grid
    indices. A new fragment is written atomically only after every fit succeeds.
    Invalid existing fragments remain untouched for diagnosis.
    """
    _validate_work_request(
        design,
        work_unit,
        benchmark_run_id=benchmark_run_id,
        solver=solver,
    )
    path = dimensionality_fragment_path(fragment_directory, work_unit)
    if path.exists():
        rows = load_dimensionality_result_fragment(path)
        _validate_work_unit_rows(
            rows,
            design=design,
            work_unit=work_unit,
            benchmark_run_id=benchmark_run_id,
        )
        return rows

    simulations = simulate_dimensionality_grid(
        design,
        repetition=work_unit.repetition,
        dtype=dtype,
        device=device,
    )

    rows = []
    for simulation in simulations:
        condition = simulation.condition
        # Grid indices keep a condition's initialization stable if the execution
        # order changes while preserving independent streams across conditions.
        identifiers = (
            _DIMENSIONALITY_STUDY_ID,
            work_unit.repetition,
            condition.sample_count_index,
            condition.signal_to_noise_ratio_index,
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
            build_dimensionality_result_row(
                condition_fit,
                design=design,
                benchmark_run_id=benchmark_run_id,
                repetition=work_unit.repetition,
            )
        )

    validated_rows = tuple(rows)
    _validate_work_unit_rows(
        validated_rows,
        design=design,
        work_unit=work_unit,
        benchmark_run_id=benchmark_run_id,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_dimensionality_result_fragment(path, validated_rows)
    return validated_rows


def execute_dimensionality_shard(
    design: DimensionalityDesign,
    *,
    shard_index: int,
    n_shards: int,
    fragment_directory: str | os.PathLike[str],
    benchmark_run_id: str,
    solver: CAVI,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[Path, ...]:
    """Execute or restore every repetition assigned to one shard.

    Parameters
    ----------
    design : DimensionalityDesign
        Study defining the conditions and random-stream base seed.
    shard_index : int
        Zero-based index of the requested shard.
    n_shards : int
        Total number of shards dividing the study.
    fragment_directory : str or PathLike
        Directory for identity-based result fragments.
    benchmark_run_id : str
        Nonempty identifier shared with the benchmark manifest.
    solver : CAVI
        Coordinate ascent variational inference (CAVI) solver used for every
        condition.
    dtype : torch.dtype, default torch.float64
        Floating-point data type used for simulation and fitting.
    device : torch.device or str, default "cpu"
        Device used for simulation, fitting, and random streams.

    Returns
    -------
    tuple of pathlib.Path
        Fragment paths in the shard's assigned repetition order.

    Raises
    ------
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the shard configuration, work request, or existing fragment is
        invalid.

    Notes
    -----
    Repetitions run serially within a shard. Distinct shard indices may run in
    separate local or remote processes. Repeating a shard restores compatible
    fragments before continuing with missing work.
    """
    fragment_paths = []
    for work_unit in dimensionality_work_units(
        design,
        shard_index=shard_index,
        n_shards=n_shards,
    ):
        execute_dimensionality_work_unit(
            design,
            work_unit,
            fragment_directory=fragment_directory,
            benchmark_run_id=benchmark_run_id,
            solver=solver,
            dtype=dtype,
            device=device,
        )
        fragment_paths.append(
            dimensionality_fragment_path(fragment_directory, work_unit)
        )
    return tuple(fragment_paths)


def finalize_dimensionality_run(
    design: DimensionalityDesign,
    *,
    run_directory: str | os.PathLike[str],
    benchmark_run_id: str,
) -> tuple[GFADimensionalityResultRow, ...]:
    """Validate and write the complete outputs for one dimensionality run.

    Parameters
    ----------
    design : DimensionalityDesign
        Study defining every expected condition and repetition.
    run_directory : str or PathLike
        Directory containing the run manifest and `fragments` directory.
    benchmark_run_id : str
        Nonempty identifier shared by the manifest and result rows.

    Returns
    -------
    tuple of GFADimensionalityResultRow
        Complete rows in canonical condition and repetition order.

    Raises
    ------
    FileNotFoundError
        If the run manifest does not exist.
    TypeError
        If an argument has an incompatible type.
    ValueError
        If the manifest is incompatible, expected fragments are missing, or
        saved results do not describe the complete requested study.
    RuntimeError
        If the final result changes during its atomic write and reload.

    Notes
    -----
    A valid existing `dimensionality.csv` is used without rewriting it.
    Otherwise, every expected fragment must be present before the final table is
    written. The condition-level summary is then derived from the validated full
    results. Repetition fragments remain available for diagnosis and reproducible
    reassembly.
    """
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)
    if not isinstance(benchmark_run_id, str):
        msg = "benchmark_run_id must be a string."
        raise TypeError(msg)
    if not benchmark_run_id:
        msg = "benchmark_run_id must be nonempty."
        raise ValueError(msg)

    run_path = Path(run_directory)
    manifest = load_manifest(run_path / _MANIFEST_FILENAME)
    _validate_dimensionality_manifest(
        manifest,
        design=design,
        benchmark_run_id=benchmark_run_id,
    )

    result_path = run_path / _DIMENSIONALITY_RESULT_FILENAME
    if result_path.exists():
        rows = merge_dimensionality_result_fragments(
            (result_path,),
            design=design,
            benchmark_run_id=benchmark_run_id,
        )
    else:
        fragment_directory = run_path / _FRAGMENT_DIRECTORY_NAME
        fragment_paths = tuple(
            dimensionality_fragment_path(fragment_directory, work_unit)
            for work_unit in dimensionality_work_units(design)
        )
        missing_paths = tuple(path for path in fragment_paths if not path.is_file())
        if missing_paths:
            missing_names = tuple(path.name for path in missing_paths)
            msg = f"Dimensionality run is missing result fragments: {missing_names}."
            raise ValueError(msg)

        rows = merge_dimensionality_result_fragments(
            fragment_paths,
            design=design,
            benchmark_run_id=benchmark_run_id,
        )
        save_dimensionality_result_fragment(result_path, rows)
        reloaded_rows = merge_dimensionality_result_fragments(
            (result_path,),
            design=design,
            benchmark_run_id=benchmark_run_id,
        )
        if reloaded_rows != rows:
            msg = "Final dimensionality results changed during persistence."
            raise RuntimeError(msg)
        rows = reloaded_rows

    summary = summarize_dimensionality_results(rows)
    save_dimensionality_summary(
        run_path / _DIMENSIONALITY_SUMMARY_FILENAME,
        summary,
    )
    return rows


def run_dimensionality_study(
    design: DimensionalityDesign,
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
) -> tuple[GFADimensionalityResultRow, ...]:
    """Run or resume one complete dimensionality-recovery study.

    Parameters
    ----------
    design : DimensionalityDesign
        Complete scientific design for the dimensionality study.
    run_directory : str or PathLike
        Directory for the manifest, fragments, and final result tables.
    benchmark_run_id : str
        Nonempty identifier shared by every artifact in the run.
    source : mapping of str to object
        Source provenance, such as the Git commit and Latents version.
    environment : mapping of str to object
        Software, hardware, and operating-system provenance.
    solver : CAVI
        Coordinate ascent variational inference (CAVI) solver used for every fit.
    n_workers : int, default 1
        Positive number of local worker processes. A value of one executes work
        directly in the calling process.
    threads_per_worker : int, default 1
        Positive number of PyTorch intra-operation threads available to each
        worker.
    dtype : torch.dtype, default torch.float64
        Floating-point data type used for simulation and fitting.
    device : torch.device or str, default "cpu"
        Device used for simulation and fitting. Multiple workers currently
        require a central processing unit (CPU) device.

    Returns
    -------
    tuple of GFADimensionalityResultRow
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
    Independent repetitions are scheduled as separate work units. Existing
    fragments are validated and reused. A valid full result returns without
    dispatching further work.
    """
    resolved_device = _validate_study_execution(
        design,
        solver=solver,
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        dtype=dtype,
        device=device,
    )
    execution = _dimensionality_execution_settings(
        solver,
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        dtype=dtype,
        device=resolved_device,
    )
    prepare_dimensionality_run(
        design,
        run_directory=run_directory,
        benchmark_run_id=benchmark_run_id,
        source=source,
        environment=environment,
        execution=execution,
    )

    run_path = Path(run_directory)
    if (run_path / _DIMENSIONALITY_RESULT_FILENAME).exists():
        return finalize_dimensionality_run(
            design,
            run_directory=run_path,
            benchmark_run_id=benchmark_run_id,
        )

    work_units = dimensionality_work_units(design)
    fragment_directory = run_path / _FRAGMENT_DIRECTORY_NAME
    total_work_units = len(work_units)
    logger.info("Dimensionality execution contains %d work units", total_work_units)
    if n_workers == 1:
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(threads_per_worker)
            for completed, work_unit in enumerate(work_units, start=1):
                rows = execute_dimensionality_work_unit(
                    design,
                    work_unit,
                    fragment_directory=fragment_directory,
                    benchmark_run_id=benchmark_run_id,
                    solver=solver,
                    dtype=dtype,
                    device=resolved_device,
                )
                _report_dimensionality_progress(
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
            delayed(execute_dimensionality_work_unit)(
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
            initializer=_configure_dimensionality_worker,
            initargs=(threads_per_worker,),
        ):
            completed_rows = Parallel(return_as="generator_unordered")(work_arguments)
            for completed, rows in enumerate(completed_rows, start=1):
                _report_dimensionality_progress(
                    rows,
                    completed=completed,
                    total=total_work_units,
                )

    return finalize_dimensionality_run(
        design,
        run_directory=run_path,
        benchmark_run_id=benchmark_run_id,
    )


def _report_dimensionality_progress(
    rows: tuple[GFADimensionalityResultRow, ...],
    *,
    completed: int,
    total: int,
) -> None:
    """Log validated work-unit progress from the parent process."""
    repetition = rows[0].repetition
    logger.info(
        "Dimensionality progress: %d/%d repetitions validated (%d remaining); "
        "repetition %d",
        completed,
        total,
        total - completed,
        repetition,
    )


def _make_dimensionality_manifest(
    design: DimensionalityDesign,
    *,
    benchmark_run_id: str,
    created_at: str,
    source: Mapping[str, object],
    environment: Mapping[str, object],
    execution: Mapping[str, object],
) -> BenchmarkManifest:
    """Construct the expected immutable manifest for one dimensionality run."""
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)
    return BenchmarkManifest(
        benchmark_run_id=benchmark_run_id,
        created_at=created_at,
        study_name=_DIMENSIONALITY_STUDY_NAME,
        study_configuration=design.to_dict(),
        source=source,
        environment=environment,
        execution=execution,
        base_seed=design.base_seed,
        result_files=_DIMENSIONALITY_RESULT_FILENAMES,
    )


def _validate_dimensionality_manifest(
    manifest: BenchmarkManifest,
    *,
    design: DimensionalityDesign,
    benchmark_run_id: str,
) -> None:
    """Require a manifest to identify the requested dimensionality run."""
    expected_fields = (
        _DIMENSIONALITY_STUDY_NAME,
        benchmark_run_id,
        design.to_dict(),
        design.base_seed,
        _DIMENSIONALITY_RESULT_FILENAMES,
    )
    actual_fields = (
        manifest.study_name,
        manifest.benchmark_run_id,
        manifest.study_configuration,
        manifest.base_seed,
        manifest.result_files,
    )
    if actual_fields != expected_fields:
        msg = "Benchmark manifest is incompatible with this dimensionality run."
        raise ValueError(msg)


def _validate_study_execution(
    design: DimensionalityDesign,
    *,
    solver: CAVI,
    n_workers: int,
    threads_per_worker: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.device:
    """Validate local execution settings before creating run artifacts."""
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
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
        msg = "Multiple dimensionality workers currently require a CPU device."
        raise ValueError(msg)
    return resolved_device


def _dimensionality_execution_settings(
    solver: CAVI,
    *,
    n_workers: int,
    threads_per_worker: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, object]:
    """Return manifest settings derived from the actual invocation."""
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


def _configure_dimensionality_worker(threads_per_worker: int) -> None:
    """Apply the recorded PyTorch thread policy in a worker process."""
    torch.set_num_threads(threads_per_worker)


def _validate_work_request(
    design: DimensionalityDesign,
    work_unit: DimensionalityWorkUnit,
    *,
    benchmark_run_id: str,
    solver: CAVI,
) -> None:
    """Validate one work request before simulation or file creation."""
    if not isinstance(design, DimensionalityDesign):
        msg = "design must be a DimensionalityDesign."
        raise TypeError(msg)
    if not isinstance(work_unit, DimensionalityWorkUnit):
        msg = "work_unit must be a DimensionalityWorkUnit."
        raise TypeError(msg)
    if work_unit.repetition >= design.n_repetitions:
        msg = "work_unit repetition lies outside the dimensionality design."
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
    rows: tuple[GFADimensionalityResultRow, ...],
    *,
    design: DimensionalityDesign,
    work_unit: DimensionalityWorkUnit,
    benchmark_run_id: str,
) -> None:
    """Require rows to represent one complete requested repetition."""
    expected_conditions = dimensionality_conditions(design)
    if len(rows) != len(expected_conditions):
        msg = "Dimensionality fragment does not contain every requested condition."
        raise ValueError(msg)

    for row, condition in zip(rows, expected_conditions, strict=True):
        expected_identity = (
            benchmark_run_id,
            work_unit.repetition,
            condition.n_samples,
            condition.group_dims[0],
            condition.signal_to_noise_ratio,
            condition.generating_latent_dim,
            condition.fitted_latent_dim,
            design.analysis_method,
            design.shared_variance_threshold,
            design.signal_to_noise_ratio_threshold,
        )
        actual_identity = (
            row.benchmark_run_id,
            row.repetition,
            row.n_samples,
            row.observation_dim,
            row.signal_to_noise_ratio,
            row.generating_latent_dim,
            row.fitted_latent_dim,
            row.analysis_method,
            row.shared_variance_threshold,
            row.signal_to_noise_ratio_threshold,
        )
        if actual_identity != expected_identity:
            msg = "Dimensionality fragment rows do not match the requested work."
            raise ValueError(msg)
