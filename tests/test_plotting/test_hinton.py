"""Test Hinton diagram plotting."""

import matplotlib.pyplot as plt
import numpy as np
import torch

from latents.plotting import hinton_diagram


class TestHintonDiagram:
    """Tests for Hinton diagram rendering."""

    def test_draws_each_matrix_element(self) -> None:
        """A two-dimensional NumPy matrix produces one patch per element."""
        _fig, ax = plt.subplots()
        hinton_diagram(np.random.default_rng(0).standard_normal((5, 3)), ax=ax)

        assert len(ax.patches) == 15

    def test_accepts_tensor(self) -> None:
        """A CPU tensor is accepted without caller-side conversion."""
        _fig, ax = plt.subplots()

        hinton_diagram(torch.tensor([[1.0, -2.0], [0.5, 0.0]]), ax=ax)

        assert len(ax.patches) == 4

    def test_detaches_gradient_tracked_tensor(self) -> None:
        """Plotting a tensor does not retain or alter its autograd graph."""
        matrix = torch.tensor([[1.0, -1.0]], requires_grad=True)
        _fig, ax = plt.subplots()

        hinton_diagram(matrix, ax=ax)

        assert matrix.requires_grad
        assert matrix.grad is None

    def test_returns_supplied_axes(self) -> None:
        """The returned axes are the caller-provided axes."""
        _fig, ax = plt.subplots()

        returned = hinton_diagram(np.eye(2), ax=ax)

        assert returned is ax

    def test_1d_array(self) -> None:
        """1D array is treated as a column vector."""
        _fig, ax = plt.subplots()
        hinton_diagram(np.array([1.0, -2.0, 0.5]), ax=ax)

        assert len(ax.patches) == 3

    def test_no_ax_returns_current_axes(self) -> None:
        """Calling without an axis draws on and returns the current axes."""
        plt.figure()
        ax = plt.gca()

        returned = hinton_diagram(np.eye(2))

        assert returned is ax
        assert len(ax.patches) == 4

    def test_zero_matrix_uses_finite_scale(self) -> None:
        """An all-zero matrix produces zero-area patches without invalid values."""
        _fig, ax = plt.subplots()

        hinton_diagram(np.zeros((2, 2)), ax=ax)

        assert all(patch.get_width() == 0 for patch in ax.patches)
        assert all(patch.get_height() == 0 for patch in ax.patches)

    def test_custom_max_weight(self) -> None:
        """Custom max_weight is accepted without error."""
        _fig, ax = plt.subplots()
        hinton_diagram(np.ones((2, 2)), max_weight=5.0, ax=ax)

        assert len(ax.patches) == 4
