"""Test shared data-layout metadata."""

import pytest
import torch

from latents.data import GroupLayout


class TestGroupLayout:
    """Test feature-last group metadata."""

    def test_properties(self) -> None:
        """Derived metadata describes the contiguous group layout."""
        group_layout = GroupLayout((2, 3, 4), names=("a", "b", "c"))

        assert group_layout.dim == 9
        assert group_layout.n_groups == 3
        assert group_layout.boundaries == (2, 5)
        assert group_layout.slices == (slice(0, 2), slice(2, 5), slice(5, 9))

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
        """Group dimensions must be integers rather than approximations."""
        with pytest.raises(TypeError, match="dims must contain only integers"):
            GroupLayout((2, 3.0))  # type: ignore[arg-type]

    def test_rejects_misaligned_names(self) -> None:
        """Optional names must align one-to-one with groups."""
        with pytest.raises(ValueError, match="same number of groups"):
            GroupLayout((2, 3), names=("only-one",))

    def test_split_preserves_leading_dimensions_and_gradients(self) -> None:
        """Feature-last splitting remains connected to autograd."""
        group_layout = GroupLayout((2, 1, 3))
        tensor = torch.arange(24.0).reshape(2, 2, 6).requires_grad_()

        groups = group_layout.split(tensor)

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
        group_layout = GroupLayout((2, 3))

        with pytest.raises(ValueError, match="final dimension 5"):
            group_layout.split(torch.zeros(4, 6))
