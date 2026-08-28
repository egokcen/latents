"""Test the data module."""

import numpy as np
import pytest
import torch

from latents.data import GroupLayout, ObsStatic


class TestGroupLayout:
    """Tests for feature-last group metadata."""

    def test_properties(self) -> None:
        """Derived metadata describes the contiguous group layout."""
        layout = GroupLayout((2, 3, 4), names=("a", "b", "c"))

        assert layout.dim == 9
        assert layout.n_groups == 3
        assert layout.boundaries == (2, 5)
        assert layout.slices == (slice(0, 2), slice(2, 5), slice(5, 9))

    @pytest.mark.parametrize(
        ("dims", "match"),
        [
            ((), "at least one group"),
            ((2, 0), "only positive values"),
            ((2, -1), "only positive values"),
        ],
    )
    def test_rejects_nonpositive_layouts(
        self, dims: tuple[int, ...], match: str
    ) -> None:
        """Layouts require at least one positive-dimensional group."""
        with pytest.raises(ValueError, match=match):
            GroupLayout(dims)

    def test_rejects_noninteger_dimensions(self) -> None:
        """Group dimensions must be integers rather than numeric approximations."""
        with pytest.raises(TypeError, match="dims must contain only integers"):
            GroupLayout((2, 3.0))  # type: ignore[arg-type]

    def test_rejects_misaligned_names(self) -> None:
        """Optional names must align one-to-one with groups."""
        with pytest.raises(ValueError, match="same number of groups"):
            GroupLayout((2, 3), names=("only-one",))

    def test_split_preserves_leading_dimensions_and_gradients(self) -> None:
        """Feature-last splitting remains connected to autograd."""
        layout = GroupLayout((2, 1, 3))
        tensor = torch.arange(24.0).reshape(2, 2, 6).requires_grad_()

        groups = layout.split(tensor)

        assert tuple(group.shape for group in groups) == (
            (2, 2, 2),
            (2, 2, 1),
            (2, 2, 3),
        )
        torch.testing.assert_close(groups[1], tensor[..., 2:3])

        sum(group.sum() for group in groups).backward()
        torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))

    def test_split_rejects_mismatched_feature_dimension(self) -> None:
        """Splitting rejects tensors that do not match the layout."""
        layout = GroupLayout((2, 3))

        with pytest.raises(ValueError, match="final dimension 5"):
            layout.split(torch.zeros(4, 6))


class TestObsStatic:
    """Tests for ObsStatic data container."""

    def test_init_correct(self) -> None:
        """Correct instantiation sets attributes and repr."""
        data = np.ones((10, 20))
        dims = np.array([5, 5])
        Y = ObsStatic(data=data, dims=dims)

        assert np.array_equal(Y.data, data)
        assert np.array_equal(Y.dims, dims)
        assert repr(Y) == "ObsStatic(data.shape=(10, 20), dims=[5 5])"

    def test_init_unspecified_attributes(self) -> None:
        """Raises TypeError when data or dims are None."""
        data = np.ones((10, 20))
        dims = np.array([5, 5])

        with pytest.raises(TypeError, match=r"data must be a numpy\.ndarray\."):
            ObsStatic(data=None, dims=None)
        with pytest.raises(TypeError, match=r"data must be a numpy\.ndarray\."):
            ObsStatic(data=None, dims=dims)
        with pytest.raises(TypeError, match=r"dims must be a numpy\.ndarray\."):
            ObsStatic(data=data, dims=None)

    def test_init_mismatched_dims(self) -> None:
        """Raises ValueError when dims don't sum to data rows."""
        data = np.ones((10, 20))
        dims = np.array([5, 6])
        with pytest.raises(
            ValueError, match=r"The sum of dims must equal the number of rows in data\."
        ):
            ObsStatic(data=data, dims=dims)

    def test_get_groups(self) -> None:
        """get_groups returns correct views into the data array."""
        Y = ObsStatic(
            data=np.arange(90).reshape(9, 10).copy(),
            dims=np.array([2, 3, 4]),
        )

        groups = Y.get_groups()
        assert len(groups) == Y.dims.shape[0]
        assert np.array_equal(groups[0], Y.data[:2, :])
        assert np.array_equal(groups[1], Y.data[2:5, :])
        assert np.array_equal(groups[2], Y.data[5:, :])
        # Each group is a view, not a copy
        for group_idx in range(len(groups)):
            assert not groups[group_idx].flags.owndata
            assert groups[group_idx].base is Y.data
