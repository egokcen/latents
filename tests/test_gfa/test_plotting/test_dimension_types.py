"""Test plots for exact group factor analysis dimension types."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from latents.gfa.analysis import DimensionalityResult
from latents.gfa.plotting import (
    plot_dimensionality_by_type,
    plot_shared_variance_fraction_by_type,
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
