"""Input validation shared by benchmark modules."""

import math


def validate_positive_integer(name: str, value: object) -> None:
    """Require one positive integer value.

    Parameters
    ----------
    name : str
        Field named in the reported error.
    value : object
        Candidate value for the field.

    Raises
    ------
    TypeError
        If `value` is not a built-in integer.
    ValueError
        If it is zero or negative.
    """
    if type(value) is not int:
        msg = f"{name} must be an integer."
        raise TypeError(msg)
    if value <= 0:
        msg = f"{name} must be positive."
        raise ValueError(msg)


def validate_positive_finite_float(name: str, value: object) -> None:
    """Require one positive finite floating-point value.

    Parameters
    ----------
    name : str
        Field named in the reported error.
    value : object
        Candidate value for the field.

    Raises
    ------
    TypeError
        If `value` is not a built-in float.
    ValueError
        If it is nonpositive or non-finite.
    """
    if type(value) is not float:
        msg = f"{name} must be a float."
        raise TypeError(msg)
    if not math.isfinite(value) or value <= 0:
        msg = f"{name} must be positive and finite."
        raise ValueError(msg)


def validate_positive_integer_tuple(name: str, values: object) -> None:
    """Require a nonempty tuple of positive integers.

    Parameters
    ----------
    name : str
        Field named in the reported error.
    values : object
        Candidate value for the field.

    Raises
    ------
    TypeError
        If `values` is not a tuple of integers.
    ValueError
        If the tuple is empty or an entry is nonpositive.
    """
    if not isinstance(values, tuple) or any(type(value) is not int for value in values):
        msg = f"{name} must be a tuple of integers."
        raise TypeError(msg)
    if not values or any(value <= 0 for value in values):
        msg = f"{name} must contain positive values."
        raise ValueError(msg)
