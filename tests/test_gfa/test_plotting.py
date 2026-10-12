"""Test visualization utilities for Group Factor Analysis (GFA)."""

from dataclasses import replace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from latents.data import GroupLayout
from latents.gfa.analysis import PairwiseDimensionalityResult
from latents.gfa.plotting import plot_pairwise_dimensionality

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    """Close Matplotlib figures after each test."""
    yield
    plt.close("all")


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
