"""Test loading-matrix visualization."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from latents.data import GroupLayout
from latents.plotting import plot_loading_mask, plot_loading_matrix


class TestPlotLoadingMatrix:
    """Tests for grouped loading-matrix plots."""

    def test_draws_loading_elements_and_semantic_labels(self) -> None:
        """Rows and columns receive their observation and latent labels."""
        loading = torch.tensor(
            [
                [1.0, -0.5, 0.0],
                [0.2, 0.4, -0.8],
                [-0.3, 0.0, 0.6],
                [0.1, -0.7, 0.5],
                [0.9, 0.2, -0.4],
            ],
        )
        group_layout = GroupLayout((2, 3), names=("Group A", "Group B"))
        _figure, ax = plt.subplots()

        plot_loading_matrix(loading, group_layout, ax=ax)

        assert len(ax.patches) == loading.numel()
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["1", "2", "3"]
        assert [tick.get_text() for tick in ax.get_yticklabels()] == [
            "Group A",
            "Group B",
        ]
        np.testing.assert_allclose(ax.get_yticks(), [0.5, 3.0])
        assert ax.get_xlabel() == "Latent variable"
        assert ax.get_ylabel() == "Observation group"

    def test_draws_group_boundaries_between_observation_rows(self) -> None:
        """Each internal group boundary is marked at a half-step position."""
        _figure, ax = plt.subplots()

        plot_loading_matrix(
            np.ones((6, 2)),
            GroupLayout((1, 2, 3)),
            ax=ax,
        )

        boundary_positions = [line.get_ydata()[0] for line in ax.lines]
        assert boundary_positions == [0.5, 2.5]

    def test_preserves_complete_zero_matrix_extent(self) -> None:
        """Zero-area squares do not collapse the displayed matrix extent."""
        _figure, ax = plt.subplots()

        plot_loading_matrix(
            np.zeros((5, 3)),
            GroupLayout((2, 3)),
            ax=ax,
        )

        assert ax.get_xlim() == (-0.5, 2.5)
        assert ax.get_ylim() == (4.5, -0.5)

    def test_uses_numeric_labels_for_unnamed_groups(self) -> None:
        """An unnamed layout receives stable one-based group labels."""
        _figure, ax = plt.subplots()

        plot_loading_matrix(np.eye(3), GroupLayout((1, 2)), ax=ax)

        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["1", "2"]

    def test_forwards_shared_loading_scale(self) -> None:
        """An explicit scale supports visual comparisons between matrices."""
        _figure, ax = plt.subplots()

        plot_loading_matrix(
            np.ones((2, 1)),
            GroupLayout((2,)),
            max_weight=4.0,
            ax=ax,
        )

        # Hinton square area is proportional to loading magnitude, so a unit
        # loading has side length 0.9 * sqrt(1 / 4) under this shared scale.
        assert all(patch.get_width() == pytest.approx(0.45) for patch in ax.patches)

    def test_returns_supplied_axes(self) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_loading_matrix(np.eye(2), GroupLayout((2,)), ax=ax)

        assert returned is ax

    @pytest.mark.parametrize(
        "loading",
        [np.ones(3), torch.ones(2, 3, 4)],
    )
    def test_rejects_non_matrix_loading(
        self,
        loading: np.ndarray | torch.Tensor,
    ) -> None:
        """A loading input must have observation and latent dimensions."""
        with pytest.raises(ValueError, match="observation_dim, latent_dim"):
            plot_loading_matrix(loading, GroupLayout((3,)))

    def test_rejects_incompatible_observation_dimension(self) -> None:
        """Loading rows must match the total observation dimensionality."""
        with pytest.raises(ValueError, match="must be 3, got 2"):
            plot_loading_matrix(np.ones((2, 4)), GroupLayout((1, 2)))

    def test_rejects_non_array_loading(self) -> None:
        """Loading values must use a supported numerical array type."""
        with pytest.raises(TypeError, match="NumPy array or PyTorch tensor"):
            plot_loading_matrix(  # type: ignore[arg-type]
                [[1.0, 0.0], [0.0, 1.0]],
                GroupLayout((2,)),
            )

    def test_rejects_non_group_layout(self) -> None:
        """Group structure is supplied through the shared layout object."""
        with pytest.raises(TypeError, match="must be a GroupLayout"):
            plot_loading_matrix(
                np.eye(2),
                (2,),  # type: ignore[arg-type]
            )


class TestPlotLoadingMask:
    """Tests for groupwise loading-mask plots."""

    def test_draws_tensor_mask_with_semantic_labels(self) -> None:
        """Image rows and columns represent groups and latent variables."""
        loading_mask = torch.tensor(
            [[True, False, True], [False, True, True]],
        )
        group_layout = GroupLayout((3, 4), names=("Group A", "Group B"))
        _figure, ax = plt.subplots()

        plot_loading_mask(loading_mask, group_layout, ax=ax)

        np.testing.assert_array_equal(
            ax.images[0].get_array(),
            loading_mask.numpy(),
        )
        assert ax.images[0].get_cmap().name == "Greys"
        assert ax.images[0].get_clim() == (0.0, 1.0)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ["1", "2", "3"]
        assert [tick.get_text() for tick in ax.get_yticklabels()] == [
            "Group A",
            "Group B",
        ]
        assert ax.get_xlabel() == "Latent variable"
        assert ax.get_ylabel() == "Observation group"

    def test_uses_numeric_labels_for_unnamed_groups(self) -> None:
        """An unnamed layout receives stable one-based group labels."""
        _figure, ax = plt.subplots()

        plot_loading_mask(
            np.ones((2, 3), dtype=bool),
            GroupLayout((1, 2)),
            ax=ax,
        )

        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["1", "2"]

    def test_returns_supplied_axes(self) -> None:
        """The returned axes are the caller-provided axes."""
        _figure, ax = plt.subplots()

        returned = plot_loading_mask(
            np.ones((1, 2), dtype=bool),
            GroupLayout((3,)),
            ax=ax,
        )

        assert returned is ax

    @pytest.mark.parametrize(
        "loading_mask",
        [np.ones((2, 3), dtype=np.int64), torch.ones(2, 3)],
    )
    def test_rejects_non_boolean_mask(
        self,
        loading_mask: np.ndarray | torch.Tensor,
    ) -> None:
        """Structural masks require an unambiguous Boolean representation."""
        with pytest.raises(TypeError, match="Boolean dtype"):
            plot_loading_mask(loading_mask, GroupLayout((2, 2)))

    def test_rejects_non_matrix_mask(self) -> None:
        """A loading mask must have group and latent dimensions."""
        with pytest.raises(ValueError, match="n_groups, latent_dim"):
            plot_loading_mask(torch.ones(3, dtype=torch.bool), GroupLayout((2,)))

    def test_rejects_incompatible_group_count(self) -> None:
        """Mask rows must correspond one-to-one with observation groups."""
        with pytest.raises(ValueError, match="contain 2 group rows, got 3"):
            plot_loading_mask(
                torch.ones(3, 2, dtype=torch.bool),
                GroupLayout((2, 2)),
            )

    def test_rejects_non_array_mask(self) -> None:
        """Mask values must use a supported numerical array type."""
        with pytest.raises(TypeError, match="NumPy array or PyTorch tensor"):
            plot_loading_mask(  # type: ignore[arg-type]
                [[True, False], [False, True]],
                GroupLayout((2, 2)),
            )

    def test_rejects_non_group_layout(self) -> None:
        """Group structure is supplied through the shared layout object."""
        with pytest.raises(TypeError, match="must be a GroupLayout"):
            plot_loading_mask(
                np.ones((1, 2), dtype=bool),
                (2,),  # type: ignore[arg-type]
            )
