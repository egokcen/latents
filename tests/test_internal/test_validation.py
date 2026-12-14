"""Tests for shared configuration validation helpers."""

import pytest

from latents._internal.validation import validate_random_seed


@pytest.mark.parametrize("seed", [None, 0, 42, [0, 1, 42], (1, 2, 3)])
def test_random_seed_valid(seed):
    """Test random_seed accepts None, non-negative ints, and int sequences."""
    validate_random_seed(seed)


@pytest.mark.parametrize(
    ("seed", "error", "match"),
    [
        (-1, ValueError, "non-negative"),
        ([], ValueError, "must not be empty"),
        ([1, -2, 3], ValueError, "non-negative"),
        ([1, 2.5, 3], TypeError, "must contain integers"),
        (3.14, TypeError, "int, sequence of ints, or None"),
        ("42", TypeError, "int, sequence of ints, or None"),
    ],
)
def test_random_seed_invalid(seed, error, match):
    """Test random_seed rejects invalid inputs."""
    with pytest.raises(error, match=match):
        validate_random_seed(seed)
