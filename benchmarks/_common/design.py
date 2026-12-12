"""Study-design utilities shared by benchmark methods."""

import math
from dataclasses import dataclass
from typing import Generic, TypeVar

_SweepValueType = TypeVar("_SweepValueType", int, float)


def validate_repetition(repetition: int, n_repetitions: int) -> None:
    """Require an index within a study's configured repetitions.

    Parameters
    ----------
    repetition : int
        Zero-based repetition index to check.
    n_repetitions : int
        Positive repetition count from a validated study design.

    Raises
    ------
    TypeError
        If `repetition` has a type other than `int`.
    ValueError
        If `repetition` is outside `[0, n_repetitions)`.
    """
    if type(repetition) is not int:
        msg = "repetition must be an integer."
        raise TypeError(msg)
    if repetition < 0 or repetition >= n_repetitions:
        msg = f"repetition must be in [0, {n_repetitions})."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Sweep(Generic[_SweepValueType]):
    """Describe the default and evaluated values of one benchmark factor.

    Parameters
    ----------
    default : int or float
        Value used while another factor is varied.
    values : tuple of int or tuple of float
        Ordered unique values evaluated when this factor is varied.

    Raises
    ------
    TypeError
        If the default or values have incompatible numeric types.
    ValueError
        If values are empty, nonpositive, non-finite, or duplicated.
    """

    default: _SweepValueType
    values: tuple[_SweepValueType, ...]

    def __post_init__(self) -> None:
        if type(self.default) not in (int, float):
            msg = "default must be an integer or float."
            raise TypeError(msg)
        expected_type = type(self.default)
        if not isinstance(self.values, tuple) or any(
            type(value) is not expected_type for value in self.values
        ):
            msg = "values must be a tuple with the same numeric type as default."
            raise TypeError(msg)
        if not self.values:
            msg = "values must be nonempty."
            raise ValueError(msg)
        if any(
            not math.isfinite(value) or value <= 0
            for value in (self.default, *self.values)
        ):
            msg = "default and values must be positive and finite."
            raise ValueError(msg)
        if len(set(self.values)) != len(self.values):
            msg = "values must be unique."
            raise ValueError(msg)

    def to_dict(self) -> dict[str, int | float | list[int] | list[float]]:
        """Return a JSON-compatible representation of the sweep."""
        return {"default": self.default, "values": list(self.values)}
