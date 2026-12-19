"""Process-wide PyTorch settings used for performance measurements."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

# Use full single-precision arithmetic for CUDA matrix multiplications.
CUDA_MATMUL_PRECISION = "ieee"


@contextmanager
def torch_timing_settings(*, uses_cuda: bool) -> Iterator[None]:
    """Set CUDA matrix precision and restore the caller's PyTorch settings.

    Parameters
    ----------
    uses_cuda : bool
        Set full single-precision arithmetic for CUDA matrix multiplication.

    Yields
    ------
    None
        Callers can set PyTorch's central processing unit (CPU) thread count
        for individual measurements. Both settings are restored on exit.

    Raises
    ------
    RuntimeError
        If CUDA is requested and no device is available.
    """
    if uses_cuda and not torch.cuda.is_available():
        msg = "The benchmark requests CUDA but no device is available."
        raise RuntimeError(msg)

    previous_threads = torch.get_num_threads()
    previous_cuda_precision = (
        torch.backends.cuda.matmul.fp32_precision if uses_cuda else None
    )
    try:
        if uses_cuda:
            torch.backends.cuda.matmul.fp32_precision = CUDA_MATMUL_PRECISION
        yield
    finally:
        torch.set_num_threads(previous_threads)
        if previous_cuda_precision is not None:
            torch.backends.cuda.matmul.fp32_precision = previous_cuda_precision
