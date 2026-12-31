"""Tests for shared benchmark designs."""

import pytest

from benchmarks._common.design import Sweep


class TestSweep:
    """Tests for one-factor sweep values."""

    def test_serializes_default_and_ordered_values(self) -> None:
        """The manifest representation preserves the configured order."""
        sweep = Sweep(default=10, values=(3, 10, 30))

        assert sweep.to_dict() == {"default": 10, "values": [3, 10, 30]}

    @pytest.mark.parametrize(
        ("default", "values", "exception", "message"),
        [
            (1, (), ValueError, "nonempty"),
            (1, (1.0,), TypeError, "same numeric type"),
            (1, (0,), ValueError, "positive"),
            (1.0, (float("inf"),), ValueError, "finite"),
            (1, (1, 1), ValueError, "unique"),
        ],
    )
    def test_rejects_invalid_values(
        self,
        default: int | float,
        values: tuple[int | float, ...],
        exception: type[Exception],
        message: str,
    ) -> None:
        """A sweep requires a nonempty sequence of compatible positive values."""
        with pytest.raises(exception, match=message):
            Sweep(default=default, values=values)
