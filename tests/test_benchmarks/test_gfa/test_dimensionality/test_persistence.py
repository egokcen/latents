"""Tests for group factor analysis dimensionality benchmark persistence."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from benchmarks.gfa.design import DimensionalityDesign, dimensionality_conditions
from benchmarks.gfa.dimensionality.persistence import (
    load_dimensionality_result_fragment,
    merge_dimensionality_result_fragments,
    save_dimensionality_result_fragment,
    save_dimensionality_summary,
)
from benchmarks.gfa.dimensionality.results import GFADimensionalityResultRow


def _result_row(**changes: object) -> GFADimensionalityResultRow:
    """Construct one representative dimensionality result row."""
    row = GFADimensionalityResultRow(
        benchmark_run_id="gfa-dimensionality-test",
        repetition=0,
        n_samples=8,
        observation_dim=6,
        signal_to_noise_ratio=1.0,
        generating_latent_dim=2,
        fitted_latent_dim=3,
        generating_method="gfa",
        fitted_method="gfa",
        solver="cavi",
        analysis_method="posterior_predictive",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        converged=True,
        stop_reason="converged",
        completed_iterations=20,
        elbo_decreased=False,
        private_variance_floor_applied=False,
        estimated_dimensionality=2,
        dimensionality_error=0,
        dimensionality_outcome="exact",
        estimated_signal_to_noise_ratio=0.9,
        loading_subspace_omission_error=0.1,
        loading_subspace_symmetric_error=0.2,
    )
    return replace(row, **changes)


def _dimensionality_design() -> DimensionalityDesign:
    """Construct a compact complete design for fragment-merge tests."""
    return DimensionalityDesign(
        n_samples=(8, 12),
        signal_to_noise_ratio=(0.5, 1.0),
        group_dims=(6,),
        generating_latent_dim=2,
        fitted_latent_dim=3,
        n_repetitions=2,
        base_seed=90,
    )


def _complete_dimensionality_rows(
    result_row: GFADimensionalityResultRow,
    design: DimensionalityDesign,
) -> tuple[GFADimensionalityResultRow, ...]:
    """Construct one representative row for every requested fit."""
    return tuple(
        replace(
            result_row,
            repetition=repetition,
            n_samples=condition.n_samples,
            observation_dim=condition.group_dims[0],
            signal_to_noise_ratio=condition.signal_to_noise_ratio,
            generating_latent_dim=condition.generating_latent_dim,
            fitted_latent_dim=condition.fitted_latent_dim,
            analysis_method=design.analysis_method,
            shared_variance_threshold=design.shared_variance_threshold,
            signal_to_noise_ratio_threshold=(design.signal_to_noise_ratio_threshold),
        )
        for condition in dimensionality_conditions(design)
        for repetition in range(design.n_repetitions)
    )


@pytest.fixture
def result_row() -> GFADimensionalityResultRow:
    """Provide one directly constructed result row without fitting a model."""
    return _result_row()


class TestDimensionalityResultFragmentPersistence:
    """Test CSV persistence for independently written repetition fragments."""

    def test_round_trip(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """A fragment preserves multiple conditions and their order."""
        path = tmp_path / "fragment.csv"
        expected = (
            result_row,
            replace(result_row, repetition=1, n_samples=12),
        )

        save_dimensionality_result_fragment(path, expected)

        assert load_dimensionality_result_fragment(path) == expected

    def test_writes_stable_header(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """The CSV header follows the result row's documented field order."""
        path = tmp_path / "fragment.csv"

        save_dimensionality_result_fragment(path, (result_row,))

        header = path.read_text(encoding="utf-8").splitlines()[0]
        assert header == ",".join(result_row.to_dict())

    @pytest.mark.parametrize("column_kind", ["missing", "unsupported"])
    def test_rejects_invalid_columns(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
        column_kind: str,
    ) -> None:
        """A fragment must contain exactly the result schema."""
        path = tmp_path / f"{column_kind}-column.csv"
        columns = tuple(result_row.to_dict())
        columns = columns[:-1] if column_kind == "missing" else (*columns, "extra")
        path.write_text(",".join(columns) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match=f"{column_kind} columns"):
            load_dimensionality_result_fragment(path)

    def test_rejects_empty_fragment(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """A header without result rows is not a valid fragment."""
        path = tmp_path / "empty.csv"
        path.write_text(",".join(result_row.to_dict()) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="nonempty"):
            load_dimensionality_result_fragment(path)

    def test_rejects_mixed_run_identifiers(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """One result file cannot combine different benchmark runs."""
        path = tmp_path / "fragment.csv"
        rows = (
            result_row,
            replace(result_row, benchmark_run_id="another-run"),
        )

        with pytest.raises(ValueError, match="benchmark_run_id"):
            save_dimensionality_result_fragment(path, rows)


class TestDimensionalitySummaryPersistence:
    """Test atomic persistence of condition-level summaries."""

    def test_round_trip_preserves_columns_and_values(self, tmp_path: Path) -> None:
        """The saved CSV can recreate the complete summary table."""
        summary = pd.DataFrame(
            {
                "n_samples": [100, 1_000],
                "dimensionality_error_mean": [-1.0, 0.5],
            }
        )
        path = tmp_path / "dimensionality-summary.csv"

        save_dimensionality_summary(path, summary)
        actual = pd.read_csv(path)

        pd.testing.assert_frame_equal(actual, summary)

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
        """Only a nonempty pandas data frame can be persisted."""
        with pytest.raises(exception, match=message):
            save_dimensionality_summary(tmp_path / "summary.csv", summary)


class TestMergeDimensionalityResultFragments:
    """Test validation and deterministic assembly of repetition fragments."""

    def test_merges_complete_fragments_in_design_order(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """Fragment and row order do not affect the complete result order."""
        design = _dimensionality_design()
        expected = _complete_dimensionality_rows(result_row, design)
        paths = []
        for repetition in reversed(range(design.n_repetitions)):
            path = tmp_path / f"repetition-{repetition:03d}.csv"
            repetition_rows = tuple(
                reversed(tuple(row for row in expected if row.repetition == repetition))
            )
            save_dimensionality_result_fragment(path, repetition_rows)
            paths.append(path)

        actual = merge_dimensionality_result_fragments(
            paths,
            design=design,
            benchmark_run_id=result_row.benchmark_run_id,
        )

        assert actual == expected

    def test_rejects_duplicate_result(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """Repeated work across fragment inputs is rejected."""
        design = _dimensionality_design()
        rows = _complete_dimensionality_rows(result_row, design)
        path = tmp_path / "repetition-000.csv"
        save_dimensionality_result_fragment(
            path,
            tuple(row for row in rows if row.repetition == 0),
        )

        with pytest.raises(ValueError, match="Duplicate dimensionality result"):
            merge_dimensionality_result_fragments(
                (path, path),
                design=design,
                benchmark_run_id=result_row.benchmark_run_id,
            )

    def test_rejects_missing_requested_work(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """Every grid condition and repetition requested by the design is required."""
        design = _dimensionality_design()
        rows = _complete_dimensionality_rows(result_row, design)
        paths = []
        for repetition in range(design.n_repetitions):
            path = tmp_path / f"repetition-{repetition:03d}.csv"
            repetition_rows = tuple(row for row in rows if row.repetition == repetition)
            if repetition == design.n_repetitions - 1:
                repetition_rows = repetition_rows[:-1]
            save_dimensionality_result_fragment(path, repetition_rows)
            paths.append(path)

        with pytest.raises(ValueError, match="missing requested work"):
            merge_dimensionality_result_fragments(
                paths,
                design=design,
                benchmark_run_id=result_row.benchmark_run_id,
            )

    def test_rejects_unexpected_work(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
    ) -> None:
        """A row outside the requested grid cannot enter the merged table."""
        design = _dimensionality_design()
        rows = _complete_dimensionality_rows(result_row, design)
        path = tmp_path / "repetition-000.csv"
        repetition_rows = tuple(row for row in rows if row.repetition == 0)
        unexpected = replace(repetition_rows[-1], n_samples=999)
        save_dimensionality_result_fragment(
            path,
            (*repetition_rows[:-1], unexpected),
        )

        with pytest.raises(ValueError, match="unexpected work"):
            merge_dimensionality_result_fragments(
                (path,),
                design=replace(design, n_repetitions=1),
                benchmark_run_id=result_row.benchmark_run_id,
            )

    @pytest.mark.parametrize(
        ("changed_field", "changed_value", "message"),
        [
            ("observation_dim", 7, "incompatible with the study design"),
            ("benchmark_run_id", "another-run", "benchmark_run_id"),
        ],
    )
    def test_rejects_incompatible_provenance(
        self,
        result_row: GFADimensionalityResultRow,
        tmp_path: Path,
        changed_field: str,
        changed_value: object,
        message: str,
    ) -> None:
        """Rows must agree with the requested design and benchmark run."""
        design = replace(_dimensionality_design(), n_repetitions=1)
        rows = tuple(
            replace(row, **{changed_field: changed_value})
            for row in _complete_dimensionality_rows(result_row, design)
        )
        path = tmp_path / "repetition-000.csv"
        save_dimensionality_result_fragment(path, rows)

        with pytest.raises(ValueError, match=message):
            merge_dimensionality_result_fragments(
                (path,),
                design=design,
                benchmark_run_id=result_row.benchmark_run_id,
            )
