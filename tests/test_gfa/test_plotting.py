"""Test visualization utilities for Group Factor Analysis (GFA)."""

from dataclasses import replace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from latents.data import GroupLayout
from latents.gfa.analysis import DimensionalityResult, PairwiseDimensionalityResult
from latents.gfa.plotting import (
    plot_dimensionality_by_type,
    plot_pair_dimensionality,
    plot_pair_shared_variance_fraction,
    plot_pairwise_dimensionality,
    plot_pairwise_shared_variance_fraction,
    plot_shared_variance_fraction_by_type,
)

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    """Close Matplotlib figures after each test."""
    yield
    plt.close("all")


@pytest.fixture
def dimensionality_result() -> DimensionalityResult:
    """Construct a result with known exclusive group-membership types."""
    membership_types = torch.tensor(
        [
            [False, False, False],
            [True, False, False],
            [False, True, False],
            [False, False, True],
            [True, True, False],
            [False, True, True],
            [True, True, True],
        ],
    )
    type_counts = torch.tensor([2, 4, 2, 1, 3, 2, 1])
    latent_membership = torch.repeat_interleave(
        membership_types,
        type_counts,
        dim=0,
    )
    significant_latent_mask = latent_membership.T
    dimension_types, type_indices, counts = torch.unique(
        latent_membership,
        dim=0,
        return_inverse=True,
        return_counts=True,
    )
    latent_dim = latent_membership.shape[0]
    shared_variance_fraction = torch.full((3, latent_dim), 1 / latent_dim)
    shared_variance_fraction_by_type = torch.zeros(
        dimension_types.shape[0],
        3,
    ).index_add(0, type_indices, shared_variance_fraction.T)

    return DimensionalityResult(
        group_layout=GroupLayout(
            (2, 3, 4),
            names=("Group A", "Group B", "Group C"),
        ),
        method="posterior_predictive",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        shared_variance=shared_variance_fraction,
        shared_variance_fraction=shared_variance_fraction,
        signal_to_noise_ratio=torch.ones(3),
        significant_latent_mask=significant_latent_mask,
        dimension_types=dimension_types,
        counts=counts,
        shared_variance_fraction_by_type=shared_variance_fraction_by_type,
    )


@pytest.fixture
def pairwise_result() -> PairwiseDimensionalityResult:
    """Construct a three-group result with distinct pairwise overlaps."""
    return PairwiseDimensionalityResult(
        group_layout=GroupLayout(
            (2, 3, 4),
            names=("Group A", "Group B", "Group C"),
        ),
        method="posterior_predictive",
        shared_variance_threshold=0.02,
        signal_to_noise_ratio_threshold=0.001,
        pairs=torch.tensor([[0, 1], [0, 2], [1, 2]]),
        group_dimensionality=torch.tensor([5, 4, 3]),
        shared_dimensionality=torch.tensor([2, 1, 3]),
        shared_variance_fraction=torch.tensor(
            [[0.4, 0.5], [0.2, 0.3], [0.6, 0.7]],
        ),
    )


class TestPlotDimensionalityByType:
    """Tests for exact group-membership dimensionality plots."""

    def test_orders_types_by_cardinality_and_group_indices(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """Exclusive types follow a stable, scientifically readable order."""
        _figure, ax = plt.subplots()

        plot_dimensionality_by_type(dimensionality_result, ax=ax)

        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "Group A",
            "Group B",
            "Group C",
            "Group A-Group B",
            "Group B-Group C",
            "Group A-Group B-Group C",
        ]
        assert [bar.get_height() for bar in ax.patches] == [4, 2, 1, 3, 2, 1]
        assert [text.get_text() for text in ax.texts] == ["4", "2", "1", "3", "2", "1"]

    def test_can_include_insignificant_latent_variables(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """The all-false type is optional and appears after membership types."""
        _figure, ax = plt.subplots()

        plot_dimensionality_by_type(
            dimensionality_result,
            include_insignificant=True,
            ax=ax,
        )

        assert ax.get_xticklabels()[-1].get_text() == "Not significant"
        assert ax.patches[-1].get_height() == 2

    def test_reports_zero_dimensional_result(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """An all-insignificant result is identified explicitly when excluded."""
        insignificant_index = torch.nonzero(
            ~dimensionality_result.dimension_types.any(dim=1),
        ).item()
        dimensionality_result = replace(
            dimensionality_result,
            dimension_types=dimensionality_result.dimension_types[
                insignificant_index : insignificant_index + 1
            ],
            counts=dimensionality_result.counts[
                insignificant_index : insignificant_index + 1
            ],
            shared_variance_fraction_by_type=(
                dimensionality_result.shared_variance_fraction_by_type[
                    insignificant_index : insignificant_index + 1
                ]
            ),
        )
        _figure, ax = plt.subplots()

        plot_dimensionality_by_type(dimensionality_result, ax=ax)

        assert len(ax.patches) == 0
        assert [text.get_text() for text in ax.texts] == ["No significant dimensions"]

    def test_uses_plot_specific_group_names(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """Explicit group names replace names stored by the layout."""
        _figure, ax = plt.subplots()

        plot_dimensionality_by_type(
            dimensionality_result,
            group_names=["A", "B", "C"],
            ax=ax,
        )

        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "A",
            "B",
            "C",
            "A-B",
            "B-C",
            "A-B-C",
        ]

    def test_returns_supplied_axes(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_dimensionality_by_type(dimensionality_result, ax=ax)

        assert returned is ax

    def test_rejects_non_dimensionality_result(self) -> None:
        """The plot requires the typed groupwise analysis result."""
        with pytest.raises(TypeError, match="DimensionalityResult"):
            plot_dimensionality_by_type(object())  # type: ignore[arg-type]

    def test_rejects_non_boolean_include_option(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """The insignificant-type option follows its Boolean annotation."""
        with pytest.raises(TypeError, match="must be a bool"):
            plot_dimensionality_by_type(
                dimensionality_result,
                include_insignificant=1,  # type: ignore[arg-type]
            )


class TestPlotSharedVarianceFractionByType:
    """Tests for groupwise shared-variance fractions by exact type."""

    def test_orders_and_orients_groupwise_fractions(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """Rows represent groups and columns follow the dimensionality plot."""
        _figure, ax = plt.subplots()

        plot_shared_variance_fraction_by_type(dimensionality_result, ax=ax)

        ordered_membership = torch.tensor(
            [
                [True, False, False],
                [False, True, False],
                [False, False, True],
                [True, True, False],
                [False, True, True],
                [True, True, True],
            ],
        )
        type_indices = [
            torch.nonzero(
                torch.all(
                    dimensionality_result.dimension_types == membership,
                    dim=1,
                ),
            ).item()
            for membership in ordered_membership
        ]
        expected = dimensionality_result.shared_variance_fraction_by_type[
            type_indices
        ].T.numpy()

        np.testing.assert_allclose(ax.images[0].get_array(), expected)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "Group A",
            "Group B",
            "Group C",
            "Group A-Group B",
            "Group B-Group C",
            "Group A-Group B-Group C",
        ]
        assert [tick.get_text() for tick in ax.get_yticklabels()] == [
            "Group A",
            "Group B",
            "Group C",
        ]

    def test_displays_values_outside_significant_membership(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """A nonsignificant group-type combination remains quantitatively visible."""
        _figure, ax = plt.subplots()

        plot_shared_variance_fraction_by_type(dimensionality_result, ax=ax)

        # Group B is absent from the Group A-only type, but its small loading
        # contributions are not structural zeros and therefore remain visible.
        assert ax.images[0].get_array()[1, 0] > 0
        assert ax.texts[6].get_text() != ""

    def test_can_include_insignificant_type(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """The optional insignificant column appears after membership types."""
        _figure, ax = plt.subplots()

        plot_shared_variance_fraction_by_type(
            dimensionality_result,
            include_insignificant=True,
            ax=ax,
        )

        assert ax.get_xticklabels()[-1].get_text() == "Not significant"
        assert ax.images[0].get_array().shape == (3, 7)

    def test_uses_fixed_fraction_scale(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """Color scaling is comparable across dimensionality analyses."""
        _figure, ax = plt.subplots()

        plot_shared_variance_fraction_by_type(dimensionality_result, ax=ax)

        assert ax.images[0].get_clim() == (0.0, 1.0)

    def test_reports_zero_dimensional_result(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """An all-insignificant result is identified explicitly when excluded."""
        insignificant_index = torch.nonzero(
            ~dimensionality_result.dimension_types.any(dim=1),
        ).item()
        dimensionality_result = replace(
            dimensionality_result,
            dimension_types=dimensionality_result.dimension_types[
                insignificant_index : insignificant_index + 1
            ],
            counts=dimensionality_result.counts[
                insignificant_index : insignificant_index + 1
            ],
            shared_variance_fraction_by_type=(
                dimensionality_result.shared_variance_fraction_by_type[
                    insignificant_index : insignificant_index + 1
                ]
            ),
        )
        _figure, ax = plt.subplots()

        plot_shared_variance_fraction_by_type(dimensionality_result, ax=ax)

        assert len(ax.images) == 0
        assert [text.get_text() for text in ax.texts] == ["No significant dimensions"]

    def test_returns_supplied_axes(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_shared_variance_fraction_by_type(
            dimensionality_result,
            ax=ax,
        )

        assert returned is ax

    def test_rejects_non_dimensionality_result(self) -> None:
        """The plot requires the typed groupwise analysis result."""
        with pytest.raises(TypeError, match="DimensionalityResult"):
            plot_shared_variance_fraction_by_type(object())  # type: ignore[arg-type]

    def test_rejects_non_boolean_include_option(
        self,
        dimensionality_result: DimensionalityResult,
    ) -> None:
        """The insignificant-type option follows its Boolean annotation."""
        with pytest.raises(TypeError, match="must be a bool"):
            plot_shared_variance_fraction_by_type(
                dimensionality_result,
                include_insignificant=1,  # type: ignore[arg-type]
            )


class TestPlotPairwiseDimensionality:
    """Tests for the all-pairs dimensionality matrix."""

    def test_rejects_non_pairwise_result(self) -> None:
        """The plot requires the typed pairwise analysis result."""
        with pytest.raises(TypeError, match="PairwiseDimensionalityResult"):
            plot_pairwise_dimensionality(object())  # type: ignore[arg-type]

    def test_places_group_and_pair_dimensionalities(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The diagonal contains group totals and off-diagonals contain overlaps."""
        _figure, ax = plt.subplots()

        plot_pairwise_dimensionality(pairwise_result, ax=ax)

        expected = np.array([[5, 2, 1], [2, 4, 3], [1, 3, 3]])
        assert len(ax.images) == 1
        assert (ax.images[0].get_array() == expected).all()
        assert [text.get_text() for text in ax.texts] == [
            "5",
            "2",
            "1",
            "2",
            "4",
            "3",
            "1",
            "3",
            "3",
        ]

    def test_uses_group_layout_names_by_default(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Omitted plot labels use names stored by the group layout."""
        _figure, ax = plt.subplots()

        plot_pairwise_dimensionality(pairwise_result, ax=ax)

        expected = ["Group A", "Group B", "Group C"]
        assert [tick.get_text() for tick in ax.get_xticklabels()] == expected
        assert [tick.get_text() for tick in ax.get_yticklabels()] == expected

    def test_uses_numeric_labels_without_group_layout_names(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """An unnamed group layout falls back to one-based numeric labels."""
        pairwise_result = replace(
            pairwise_result,
            group_layout=GroupLayout(pairwise_result.group_layout.dims),
        )
        _figure, ax = plt.subplots()

        plot_pairwise_dimensionality(pairwise_result, ax=ax)

        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["1", "2", "3"]
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["1", "2", "3"]

    def test_uses_custom_group_labels(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Caller-provided names label both matrix axes."""
        _figure, ax = plt.subplots()

        plot_pairwise_dimensionality(
            pairwise_result,
            group_names=["A", "B", "C"],
            ax=ax,
        )

        expected = ["A", "B", "C"]
        assert [tick.get_text() for tick in ax.get_xticklabels()] == expected
        assert [tick.get_text() for tick in ax.get_yticklabels()] == expected

    def test_returns_supplied_axes(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_pairwise_dimensionality(pairwise_result, ax=ax)

        assert returned is ax

    def test_rejects_incorrect_group_name_count(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """A custom label is required for every observation group."""
        with pytest.raises(ValueError, match="one label per observation group"):
            plot_pairwise_dimensionality(pairwise_result, group_names=["A", "B"])

    def test_rejects_non_string_group_name(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Group labels must contain only strings."""
        with pytest.raises(TypeError, match="must be a string"):
            plot_pairwise_dimensionality(
                pairwise_result,
                group_names=["A", "B", 3],  # type: ignore[list-item]
            )


class TestPlotPairDimensionality:
    """Tests for the focused dimensionality comparison of one group pair."""

    def test_plots_group_totals_and_shared_dimensionality(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The three bars compare both group totals with their overlap."""
        _figure, ax = plt.subplots()

        plot_pair_dimensionality(pairwise_result, pair=(0, 2), ax=ax)

        assert [bar.get_height() for bar in ax.patches] == [5, 1, 3]
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "Group A total",
            "Shared",
            "Group C total",
        ]
        assert [text.get_text() for text in ax.texts] == ["5", "1", "3"]

    def test_preserves_requested_pair_order(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Reversing a pair reverses its group totals but not their overlap."""
        _figure, ax = plt.subplots()

        plot_pair_dimensionality(pairwise_result, pair=(2, 0), ax=ax)

        assert [bar.get_height() for bar in ax.patches] == [3, 1, 5]
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "Group C total",
            "Shared",
            "Group A total",
        ]

    def test_uses_plot_specific_group_names(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Explicit group names override labels stored by the layout."""
        _figure, ax = plt.subplots()

        plot_pair_dimensionality(
            pairwise_result,
            pair=(0, 1),
            group_names=["A", "B", "C"],
            ax=ax,
        )

        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "A total",
            "Shared",
            "B total",
        ]

    def test_returns_supplied_axes(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_pair_dimensionality(pairwise_result, pair=(0, 1), ax=ax)

        assert returned is ax

    @pytest.mark.parametrize(
        ("pair", "error", "message"),
        [
            ([0, 1], TypeError, "tuple"),
            ((0,), ValueError, "exactly two"),
            ((0, 1.0), TypeError, "integer"),
            ((1, 1), ValueError, "distinct"),
            ((-1, 1), ValueError, "interval"),
            ((0, 3), ValueError, "interval"),
        ],
    )
    def test_rejects_invalid_pair(
        self,
        pairwise_result: PairwiseDimensionalityResult,
        pair: object,
        error: type[Exception],
        message: str,
    ) -> None:
        """A pair contains two distinct, in-range integer group indices."""
        with pytest.raises(error, match=message):
            plot_pair_dimensionality(
                pairwise_result,
                pair=pair,  # type: ignore[arg-type]
            )

    def test_rejects_non_pairwise_result(self) -> None:
        """The plot requires the typed pairwise analysis result."""
        with pytest.raises(TypeError, match="PairwiseDimensionalityResult"):
            plot_pair_dimensionality(  # type: ignore[arg-type]
                object(),
                pair=(0, 1),
            )


class TestPlotPairSharedVarianceFraction:
    """Tests for the focused shared-variance comparison of one group pair."""

    def test_plots_group_normalized_fractions(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The two bars retain the distinct normalizations of their groups."""
        _figure, ax = plt.subplots()

        plot_pair_shared_variance_fraction(pairwise_result, pair=(0, 2), ax=ax)

        np.testing.assert_allclose(
            [bar.get_height() for bar in ax.patches],
            [0.2, 0.3],
        )
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "Group A",
            "Group C",
        ]
        assert [text.get_text() for text in ax.texts] == ["0.20", "0.30"]

    def test_preserves_requested_pair_order(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Reversing a pair reverses both its bars and group labels."""
        _figure, ax = plt.subplots()

        plot_pair_shared_variance_fraction(pairwise_result, pair=(2, 0), ax=ax)

        np.testing.assert_allclose(
            [bar.get_height() for bar in ax.patches],
            [0.3, 0.2],
        )
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            "Group C",
            "Group A",
        ]

    def test_uses_fixed_fraction_scale(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The full fraction range remains comparable across group pairs."""
        _figure, ax = plt.subplots()

        plot_pair_shared_variance_fraction(pairwise_result, pair=(0, 1), ax=ax)

        assert ax.get_ylim() == (0.0, 1.0)
        assert ax.get_ylabel() == "Fraction of shared variance"

    def test_returns_supplied_axes(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_pair_shared_variance_fraction(
            pairwise_result,
            pair=(0, 1),
            ax=ax,
        )

        assert returned is ax

    def test_reuses_pair_validation(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The focused plots reject the same invalid group selections."""
        with pytest.raises(ValueError, match="distinct"):
            plot_pair_shared_variance_fraction(
                pairwise_result,
                pair=(1, 1),
            )

    def test_rejects_non_pairwise_result(self) -> None:
        """The plot requires the typed pairwise analysis result."""
        with pytest.raises(TypeError, match="PairwiseDimensionalityResult"):
            plot_pair_shared_variance_fraction(  # type: ignore[arg-type]
                object(),
                pair=(0, 1),
            )


class TestPlotPairwiseSharedVarianceFraction:
    """Tests for the all-pairs shared-variance-fraction matrix."""

    def test_places_asymmetric_fractions_and_leaves_diagonal_blank(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Each directed cell uses the fraction normalized within its row group."""
        _figure, ax = plt.subplots()

        plot_pairwise_shared_variance_fraction(pairwise_result, ax=ax)

        expected = np.array(
            [[np.nan, 0.4, 0.2], [0.5, np.nan, 0.6], [0.3, 0.7, np.nan]],
        )
        plotted = ax.images[0].get_array()
        np.testing.assert_allclose(plotted.data, expected, equal_nan=True)
        assert np.array_equal(np.ma.getmaskarray(plotted), np.eye(3, dtype=bool))
        assert [text.get_text() for text in ax.texts] == [
            "0.40",
            "0.20",
            "0.50",
            "0.60",
            "0.30",
            "0.70",
        ]

    def test_uses_fixed_fraction_scale_and_directional_axis_labels(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Color scaling is comparable across plots and axes explain direction."""
        _figure, ax = plt.subplots()

        plot_pairwise_shared_variance_fraction(pairwise_result, ax=ax)

        assert ax.images[0].get_clim() == (0.0, 1.0)
        assert ax.get_xlabel() == "Partner group"
        assert ax.get_ylabel() == "Reference group"

    def test_uses_group_layout_names(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """Default labels come from the result's group layout."""
        _figure, ax = plt.subplots()

        plot_pairwise_shared_variance_fraction(pairwise_result, ax=ax)

        expected = ["Group A", "Group B", "Group C"]
        assert [tick.get_text() for tick in ax.get_xticklabels()] == expected
        assert [tick.get_text() for tick in ax.get_yticklabels()] == expected

    def test_returns_supplied_axes(
        self,
        pairwise_result: PairwiseDimensionalityResult,
    ) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_pairwise_shared_variance_fraction(pairwise_result, ax=ax)

        assert returned is ax

    def test_rejects_non_pairwise_result(self) -> None:
        """The plot requires the typed pairwise analysis result."""
        with pytest.raises(TypeError, match="PairwiseDimensionalityResult"):
            plot_pairwise_shared_variance_fraction(object())  # type: ignore[arg-type]
