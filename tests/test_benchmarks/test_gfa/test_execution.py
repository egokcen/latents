"""Tests for shared local execution of group factor analysis studies."""

import pytest
import torch

from benchmarks.gfa._execution import completed_work_units


def _fail_work_unit(expected_threads: int) -> None:
    """Check the serial thread limit, then fail before returning a result."""
    assert torch.get_num_threads() == expected_threads
    msg = "Deliberate work-unit failure."
    raise RuntimeError(msg)


def test_restores_threads_after_serial_work_failure() -> None:
    """A failing serial work unit leaves the caller's thread count intact."""
    previous_threads = torch.get_num_threads()
    worker_threads = 2 if previous_threads == 1 else 1

    try:
        with (
            pytest.raises(RuntimeError, match="Deliberate work-unit failure"),
            completed_work_units(
                (worker_threads,),
                _fail_work_unit,
                n_workers=1,
                threads_per_worker=worker_threads,
            ) as results,
        ):
            next(results)

        assert torch.get_num_threads() == previous_threads
    finally:
        # Keep the rest of the suite isolated even if restoration regresses.
        torch.set_num_threads(previous_threads)
