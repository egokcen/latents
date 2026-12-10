"""Tests for shared benchmark summary persistence."""

from pathlib import Path

import pandas as pd
import pytest

import benchmarks._common.persistence as persistence
from benchmarks._common.persistence import save_summary_csv


def _fail_if_replaced(*_args: object, **_kwargs: object) -> None:
    """Fail if persistence replaces an identical summary."""
    msg = "An identical summary was unexpectedly replaced."
    raise AssertionError(msg)


def _fail_replacement(*_args: object, **_kwargs: object) -> None:
    """Simulate a filesystem failure after the temporary file is written."""
    msg = "simulated replacement failure"
    raise OSError(msg)


class TestSaveSummaryCsv:
    """Test persistence of derived benchmark summaries."""

    def test_round_trip_preserves_columns_and_values(self, tmp_path: Path) -> None:
        """The saved CSV can recreate the complete summary table."""
        summary = pd.DataFrame({"n_samples": [100, 1_000], "error_mean": [0.5, 0.2]})
        path = tmp_path / "summary.csv"

        save_summary_csv(path, summary)

        pd.testing.assert_frame_equal(pd.read_csv(path), summary)

    def test_replaces_stale_summary(self, tmp_path: Path) -> None:
        """A new summary supersedes stale contents."""
        path = tmp_path / "summary.csv"
        path.write_text("stale contents\n", encoding="utf-8")
        summary = pd.DataFrame({"metric_mean": [0.5]})

        save_summary_csv(path, summary)

        pd.testing.assert_frame_equal(pd.read_csv(path), summary)

    def test_preserves_identical_summary(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An identical write preserves the destination and cleans up."""
        path = tmp_path / "summary.csv"
        summary = pd.DataFrame({"metric_mean": [0.5]})
        save_summary_csv(path, summary)
        monkeypatch.setattr(persistence.os, "replace", _fail_if_replaced)

        save_summary_csv(path, summary)

        assert tuple(tmp_path.iterdir()) == (path,)

    def test_failed_replacement_preserves_existing_summary(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed replacement preserves the previous summary and cleans up."""
        path = tmp_path / "summary.csv"
        previous = pd.DataFrame({"metric_mean": [0.5]})
        save_summary_csv(path, previous)
        monkeypatch.setattr(persistence.os, "replace", _fail_replacement)

        with pytest.raises(OSError, match="simulated replacement failure"):
            save_summary_csv(path, pd.DataFrame({"metric_mean": [0.2]}))

        pd.testing.assert_frame_equal(pd.read_csv(path), previous)
        assert tuple(tmp_path.iterdir()) == (path,)

    @pytest.mark.parametrize(
        ("summary", "exception", "message"),
        [
            ({}, TypeError, "DataFrame"),
            (pd.DataFrame(), ValueError, "nonempty"),
        ],
    )
    def test_rejects_invalid_summary(
        self,
        tmp_path: Path,
        summary: object,
        exception: type[Exception],
        message: str,
    ) -> None:
        """The writer requires a nonempty pandas data frame."""
        with pytest.raises(exception, match=message):
            save_summary_csv(tmp_path / "summary.csv", summary)
