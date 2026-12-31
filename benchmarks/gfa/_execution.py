"""Local execution and manifest settings shared by group factor analysis studies."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import TypeVar

import torch
from joblib import Parallel, delayed, parallel_config

from latents.gfa.fitting.solvers import CAVI

WorkUnitType = TypeVar("WorkUnitType")
WorkUnitResultType = TypeVar("WorkUnitResultType")


def validate_execution_options(
    *,
    solver: CAVI,
    n_workers: int,
    threads_per_worker: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.device:
    """Validate local execution settings before a study creates run artifacts.

    Parameters
    ----------
    solver : CAVI
        Coordinate ascent variational inference solver used to fit each condition.
    n_workers : int
        Positive worker count. Multiple workers require a central processing
        unit (CPU) device.
    threads_per_worker : int
        Positive PyTorch intra-operation thread count per worker.
    dtype : torch.dtype
        Floating-point data type used for simulation and fitting.
    device : torch.device or str
        Device specification used for simulation and fitting.

    Returns
    -------
    torch.device
        Parsed device specification.

    Raises
    ------
    TypeError
        If the solver, counts, or data type have incompatible types, or
        PyTorch cannot parse the device specification.
    ValueError
        If a count is nonpositive, the data type is nonfloating, or multiple
        workers request a device other than the CPU.
    """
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
        msg = "Multiple workers currently require a CPU device."
        raise ValueError(msg)
    return resolved_device


def execution_manifest_settings(
    solver: CAVI,
    *,
    n_workers: int,
    threads_per_worker: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, object]:
    """Describe the validated execution settings in a run manifest.

    Parameters
    ----------
    solver : CAVI
        Coordinate ascent variational inference solver used for the fits.
    n_workers : int
        Number of workers requested for the run.
    threads_per_worker : int
        Configured PyTorch intra-operation thread count per worker.
    dtype : torch.dtype
        Floating-point data type used for simulation and fitting.
    device : torch.device
        Parsed simulation and fitting device.

    Returns
    -------
    dict of str to object
        Settings that can be stored in the manifest as JSON, including solver
        configuration, worker and thread counts, data type, and device.
    """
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


@contextmanager
def completed_work_units(
    work_units: Iterable[WorkUnitType],
    execute_work_unit: Callable[[WorkUnitType], WorkUnitResultType],
    *,
    n_workers: int,
    threads_per_worker: int,
) -> Iterator[Iterator[WorkUnitResultType]]:
    """Run independent work units and expose their results as they finish.

    Parameters
    ----------
    work_units : iterable
        Independent units of work accepted by `execute_work_unit`.
    execute_work_unit : callable
        Function that accepts one work unit and returns its result. It must
        be serializable by Joblib when using multiple processes.
    n_workers : int
        Validated worker count. A count of one runs in the calling process.
    threads_per_worker : int
        Validated PyTorch intra-operation thread count per worker.

    Yields
    ------
    iterator
        Work-unit results in input order for serial execution and completion
        order for parallel execution. Consume the iterator inside the context.

    Notes
    -----
    Serial execution restores the caller's PyTorch thread count on exit.
    Exceptions from work units propagate to the caller during iteration.
    """
    if n_workers == 1:
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(threads_per_worker)
            yield map(execute_work_unit, work_units)
        finally:
            torch.set_num_threads(previous_threads)
        return

    # Joblib limits native-library threads, while the initializer applies the
    # same limit to PyTorch's intra-operation threads in each worker.
    with (
        parallel_config(
            backend="loky",
            n_jobs=n_workers,
            inner_max_num_threads=threads_per_worker,
            initializer=_configure_worker,
            initargs=(threads_per_worker,),
        ),
        Parallel(return_as="generator_unordered") as parallel,
    ):
        yield parallel(
            delayed(execute_work_unit)(work_unit) for work_unit in work_units
        )


def _configure_worker(threads_per_worker: int) -> None:
    """Apply the configured PyTorch thread limit inside a worker process."""
    torch.set_num_threads(threads_per_worker)
