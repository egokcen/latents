"""Tests for GFA recovery-result persistence and merging."""

import csv
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

import benchmarks.gfa.recovery.persistence as recovery_persistence
from benchmarks.gfa.design import (
    RECOVERY_SWEEP_NAMES,
    RecoveryDesign,
    Sweep,
    recovery_conditions,
)
from benchmarks.gfa.recovery.persistence import (
    load_recovery_result_fragment,
    merge_recovery_result_fragments,
    save_recovery_result_fragment,
    save_recovery_summary,
)
from benchmarks.gfa.recovery.results import GFARecoveryResultRow


def _result_row(**changes: object) -> GFARecoveryResultRow:
    """Construct one representative recovery result row."""
    row = GFARecoveryResultRow(
        benchmark_run_id="gfa-recovery-test",
        sweep="n_samples",
        repetition=0,
        n_samples=8,
        observation_dim_per_group=3,
        generating_latent_dim=2,
        n_groups=2,
        signal_to_noise_ratio=1.0,
        generating_method="gfa",
        fitted_method="gfa",
        solver="cavi",
        converged=False,
        stop_reason="max_iterations",
        completed_iterations=2,
        elbo_decreased=False,
        private_variance_floor_applied=False,
        loading_subspace_omission_error=0.1,
        loading_subspace_symmetric_error=0.2,
        offset_relative_error=0.3,
        noise_variance_relative_error=0.4,
        ard_variance_relative_error=0.5,
        denoised_signal_r2=0.6,
        denoised_signal_r2_limit=0.65,
        prediction_r2=0.7,
        prediction_r2_limit=0.75,
        prediction_mean_squared_error=0.8,
    )
    return replace(row, **changes)


def _recovery_design() -> RecoveryDesign:
    """Construct a compact complete design for fragment-merge tests."""
    return RecoveryDesign(
        n_samples=Sweep(8, (8, 12)),
        observation_dim_per_group=Sweep(3, (2, 3)),
        generating_latent_dim=Sweep(2, (1, 2)),
        n_groups=Sweep(2, (1, 2)),
        signal_to_noise_ratio=Sweep(1.0, (0.5, 1.0)),
        group_count_total_observation_dim=4,
        n_repetitions=2,
        held_out_n_samples=4,
        base_seed=50,
    )


def _complete_recovery_rows(
    result_row: GFARecoveryResultRow,
    design: RecoveryDesign,
) -> tuple[GFARecoveryResultRow, ...]:
    """Construct one representative row for every requested fit."""
    rows = []
    for sweep in RECOVERY_SWEEP_NAMES:
        for condition in recovery_conditions(design, sweep=sweep):
            for repetition in range(design.n_repetitions):
                prediction_r2 = result_row.prediction_r2
                prediction_r2_limit = result_row.prediction_r2_limit
                prediction_mean_squared_error = result_row.prediction_mean_squared_error
                if condition.n_groups == 1:
                    prediction_r2 = None
                    prediction_r2_limit = None
                    prediction_mean_squared_error = None
                rows.append(
                    replace(
                        result_row,
                        sweep=sweep,
                        repetition=repetition,
                        n_samples=condition.n_samples,
                        observation_dim_per_group=(condition.observation_dim_per_group),
                        generating_latent_dim=condition.generating_latent_dim,
                        n_groups=condition.n_groups,
                        signal_to_noise_ratio=condition.signal_to_noise_ratio,
                        prediction_r2=prediction_r2,
                        prediction_r2_limit=prediction_r2_limit,
                        prediction_mean_squared_error=(prediction_mean_squared_error),
                    )
                )
    return tuple(rows)


@pytest.fixture
def result_row() -> GFARecoveryResultRow:
    """Provide one directly constructed result row without fitting a model."""
    return _result_row()


def _fail_if_replaced(*_args: object, **_kwargs: object) -> None:
    """Fail if persistence replaces an identical summary."""
    msg = "An identical recovery summary was unexpectedly replaced."
    raise AssertionError(msg)


class TestRecoverySummaryPersistence:
    """Test CSV persistence for derived condition summaries."""

    def test_replaces_stale_summary(self, tmp_path: Path) -> None:
        """The raw-results-derived summary supersedes stale contents."""
        path = tmp_path / "recovery-summary.csv"
        path.write_text("stale contents\n", encoding="utf-8")
        expected = pd.DataFrame({"sweep": ["n_samples"], "metric_mean": [0.5]})

        save_recovery_summary(path, expected)

        pd.testing.assert_frame_equal(pd.read_csv(path), expected)

    def test_preserves_identical_summary(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeated persistence avoids replacing an unchanged artifact."""
        path = tmp_path / "recovery-summary.csv"
        summary = pd.DataFrame({"sweep": ["n_samples"], "metric_mean": [0.5]})
        save_recovery_summary(path, summary)
        monkeypatch.setattr(recovery_persistence.os, "replace", _fail_if_replaced)

        save_recovery_summary(path, summary)


class TestRecoveryResultFragmentPersistence:
    """Test CSV persistence for independently written result fragments."""

    def test_round_trip(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """A fragment preserves multiple rows and their order."""
        path = tmp_path / "fragment.csv"
        expected = (result_row, replace(result_row, repetition=1))

        save_recovery_result_fragment(path, expected)

        assert load_recovery_result_fragment(path) == expected

    def test_round_trip_preserves_missing_prediction_values(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """Empty CSV cells preserve inapplicable one-group prediction values."""
        path = tmp_path / "one-group.csv"
        expected = replace(
            result_row,
            n_groups=1,
            prediction_r2=None,
            prediction_r2_limit=None,
            prediction_mean_squared_error=None,
        )

        save_recovery_result_fragment(path, (expected,))

        with path.open(encoding="utf-8", newline="") as file:
            record = next(csv.DictReader(file))
        assert record["prediction_r2"] == ""
        assert record["prediction_r2_limit"] == ""
        assert record["prediction_mean_squared_error"] == ""
        assert load_recovery_result_fragment(path) == (expected,)

    def test_writes_stable_header(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """The CSV header follows the result row's documented field order."""
        path = tmp_path / "fragment.csv"

        save_recovery_result_fragment(path, (result_row,))

        header = path.read_text(encoding="utf-8").splitlines()[0]
        assert header == ",".join(result_row.to_dict())

    def test_round_trip_preserves_nonfinite_metrics(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """Nonfinite diagnostics remain available for later reporting."""
        path = tmp_path / "nonfinite.csv"
        expected = replace(
            result_row,
            loading_subspace_omission_error=math.nan,
            offset_relative_error=math.inf,
            denoised_signal_r2=-math.inf,
        )

        save_recovery_result_fragment(path, (expected,))
        (actual,) = load_recovery_result_fragment(path)

        assert math.isnan(actual.loading_subspace_omission_error)
        assert actual.offset_relative_error == math.inf
        assert actual.denoised_signal_r2 == -math.inf

    def test_rejects_missing_column(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """A CSV fragment must contain every result column."""
        path = tmp_path / "missing-column.csv"
        columns = tuple(result_row.to_dict())[:-1]
        path.write_text(",".join(columns) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="missing columns"):
            load_recovery_result_fragment(path)

    def test_rejects_unsupported_column(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """A CSV fragment cannot silently add an unknown result column."""
        path = tmp_path / "unsupported-column.csv"
        columns = (*result_row.to_dict(), "extra")
        path.write_text(",".join(columns) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="unsupported columns"):
            load_recovery_result_fragment(path)

    def test_rejects_malformed_typed_value(
        self,
        result_row: GFARecoveryResultRow,
    ) -> None:
        """A malformed field reports the affected result column."""
        record = {
            name: "" if value is None else str(value)
            for name, value in result_row.to_dict().items()
        }
        record["repetition"] = "not-an-integer"

        with pytest.raises(ValueError, match="repetition"):
            GFARecoveryResultRow.from_dict(record)

    def test_rejects_empty_fragment(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """A header without result rows is not a valid fragment."""
        path = tmp_path / "empty.csv"
        path.write_text(",".join(result_row.to_dict()) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="nonempty"):
            load_recovery_result_fragment(path)

    def test_rejects_mixed_run_identifiers(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """One fragment cannot combine rows from different benchmark runs."""
        path = tmp_path / "fragment.csv"
        rows = (
            result_row,
            replace(result_row, benchmark_run_id="another-run"),
        )

        with pytest.raises(ValueError, match="benchmark_run_id"):
            save_recovery_result_fragment(path, rows)

    def test_replaces_existing_fragment(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """A completed atomic write replaces an existing destination."""
        path = tmp_path / "fragment.csv"
        path.write_text("stale contents\n", encoding="utf-8")

        save_recovery_result_fragment(path, (result_row,))

        assert load_recovery_result_fragment(path) == (result_row,)


class TestMergeRecoveryResultFragments:
    """Test validation and deterministic assembly of worker fragments."""

    def test_merges_complete_fragments_in_design_order(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """Fragment and row order do not affect the complete result order."""
        design = _recovery_design()
        expected = _complete_recovery_rows(result_row, design)
        first_path = tmp_path / "first.csv"
        second_path = tmp_path / "second.csv"
        save_recovery_result_fragment(first_path, tuple(reversed(expected[::2])))
        save_recovery_result_fragment(second_path, tuple(reversed(expected[1::2])))

        actual = merge_recovery_result_fragments(
            (second_path, first_path),
            design=design,
            benchmark_run_id=result_row.benchmark_run_id,
        )

        assert actual == expected
        one_group_rows = tuple(row for row in actual if row.n_groups == 1)
        assert one_group_rows
        assert all(row.prediction_r2 is None for row in one_group_rows)

    def test_rejects_duplicate_result(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """Repeated work across worker fragments is rejected."""
        design = _recovery_design()
        rows = _complete_recovery_rows(result_row, design)
        first_path = tmp_path / "first.csv"
        second_path = tmp_path / "second.csv"
        save_recovery_result_fragment(first_path, rows[:10])
        save_recovery_result_fragment(second_path, (rows[0], *rows[10:]))

        with pytest.raises(ValueError, match="Duplicate recovery result"):
            merge_recovery_result_fragments(
                (first_path, second_path),
                design=design,
                benchmark_run_id=result_row.benchmark_run_id,
            )

    def test_rejects_missing_requested_work(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """Every condition and repetition requested by the design is required."""
        design = _recovery_design()
        path = tmp_path / "incomplete.csv"
        rows = _complete_recovery_rows(result_row, design)
        save_recovery_result_fragment(path, rows[:-1])

        with pytest.raises(ValueError, match="missing requested work"):
            merge_recovery_result_fragments(
                (path,),
                design=design,
                benchmark_run_id=result_row.benchmark_run_id,
            )

    def test_rejects_unexpected_work(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """A row outside the requested design cannot enter the merged table."""
        design = _recovery_design()
        path = tmp_path / "unexpected.csv"
        rows = _complete_recovery_rows(result_row, design)
        unexpected = replace(rows[-1], n_samples=999)
        save_recovery_result_fragment(path, (*rows[:-1], unexpected))

        with pytest.raises(ValueError, match="unexpected work"):
            merge_recovery_result_fragments(
                (path,),
                design=design,
                benchmark_run_id=result_row.benchmark_run_id,
            )

    def test_rejects_run_identifier_mismatch_across_fragments(
        self,
        result_row: GFARecoveryResultRow,
        tmp_path: Path,
    ) -> None:
        """All worker fragments must belong to the requested benchmark run."""
        design = _recovery_design()
        rows = _complete_recovery_rows(result_row, design)
        first_path = tmp_path / "first.csv"
        second_path = tmp_path / "second.csv"
        save_recovery_result_fragment(first_path, rows[:10])
        save_recovery_result_fragment(
            second_path,
            tuple(replace(row, benchmark_run_id="another-run") for row in rows[10:]),
        )

        with pytest.raises(ValueError, match="benchmark_run_id"):
            merge_recovery_result_fragments(
                (first_path, second_path),
                design=design,
                benchmark_run_id=result_row.benchmark_run_id,
            )
