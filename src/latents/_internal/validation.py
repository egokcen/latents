"""Shared validation helpers for configuration classes."""

from __future__ import annotations

from collections.abc import Sequence


def validate_random_seed(seed: int | Sequence[int] | None) -> None:
    """Validate random_seed field value.

    Parameters
    ----------
    seed : int, sequence of int, or None
        The seed value to validate.

    Raises
    ------
    TypeError
        If seed is not an int, sequence of ints, or None.
    ValueError
        If seed is negative, sequence is empty, or sequence contains negatives.
    """
    if seed is None:
        return

    if isinstance(seed, int):
        if seed < 0:
            msg = f"random_seed must be non-negative, got {seed}"
            raise ValueError(msg)
    elif isinstance(seed, str):
        # Strings are Sequences but not valid seeds
        msg = f"random_seed must be an int, sequence of ints, or None, got {seed!r}"
        raise TypeError(msg)
    elif isinstance(seed, Sequence):
        if len(seed) == 0:
            msg = "random_seed sequence must not be empty"
            raise ValueError(msg)
        for i, val in enumerate(seed):
            if not isinstance(val, int):
                msg = (
                    f"random_seed sequence must contain integers, "
                    f"got {type(val).__name__} at index {i}"
                )
                raise TypeError(msg)
            if val < 0:
                msg = (
                    f"random_seed sequence values must be non-negative, "
                    f"got {val} at index {i}"
                )
                raise ValueError(msg)
    else:
        msg = (
            f"random_seed must be an int, sequence of ints, or None, "
            f"got {type(seed).__name__}"
        )
        raise TypeError(msg)
