"""Tests for tensor metrics shared across benchmark studies."""

import pytest
import torch
from torch.testing import assert_close

from benchmarks._common.metrics import (
    energy_outside_subspace_fraction,
    match_latent_dimensions,
    relative_l2_error,
    symmetric_subspace_error,
)


class TestRelativeL2Error:
    """Test relative error values and tensor behavior."""

    def test_known_error(self) -> None:
        """A zero estimate has unit error relative to a nonzero reference."""
        reference = torch.tensor([3.0, 4.0], dtype=torch.float64)
        estimate = torch.zeros(2, dtype=torch.float64)

        error = relative_l2_error(reference, estimate)

        assert_close(error, torch.tensor(1.0, dtype=torch.float64))

    def test_identical_values_have_zero_error(self) -> None:
        """Identical tensors have zero relative error."""
        reference = torch.tensor([[1.0, -2.0]], dtype=torch.float64)

        error = relative_l2_error(reference, reference)

        assert_close(error, torch.tensor(0.0, dtype=torch.float64))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The scalar result remains on the input data type and device."""
        reference = torch.tensor([1.0, 2.0], dtype=dtype)

        error = relative_l2_error(reference, reference)

        assert error.dtype == reference.dtype
        assert error.device == reference.device

    def test_rejects_different_shapes(self) -> None:
        """Inputs with different shapes are rejected."""
        with pytest.raises(ValueError, match="same shape"):
            relative_l2_error(torch.ones(2), torch.ones(2, 1))


class TestEnergyOutsideSubspaceFraction:
    """Test the loading energy outside a comparison subspace."""

    def test_is_invariant_to_equivalent_column_bases(self) -> None:
        """Equivalent bases leave no loading energy outside their span."""
        reference = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            dtype=torch.float64,
        )
        # Scaling, reordering, and rotating columns do not change their span.
        basis_change = torch.tensor(
            [[0.0, 2.0], [-3.0, 0.0]],
            dtype=torch.float64,
        )
        estimate = reference @ basis_change

        fraction = energy_outside_subspace_fraction(reference, estimate)

        assert_close(fraction, torch.tensor(0.0, dtype=torch.float64))

    def test_directional_fractions_measure_squared_loading_norms(self) -> None:
        """A missing direction with one fifth of the energy contributes one fifth."""
        reference = torch.tensor(
            [[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            dtype=torch.float64,
        )
        estimate = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64)

        forward = energy_outside_subspace_fraction(reference, estimate)
        reverse = energy_outside_subspace_fraction(estimate, reference)

        assert_close(forward, reference.new_tensor(0.2))
        assert_close(reverse, reference.new_tensor(0.0))

    def test_orthogonal_subspaces_have_unit_fraction(self) -> None:
        """All loading energy lies outside an orthogonal subspace."""
        reference = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        estimate = torch.tensor([[0.0], [1.0]], dtype=torch.float64)

        fraction = energy_outside_subspace_fraction(reference, estimate)

        assert_close(fraction, torch.tensor(1.0, dtype=torch.float64))

    def test_empty_basis_has_unit_fraction(self) -> None:
        """All positive loading energy lies outside the zero subspace."""
        loadings = torch.tensor([[2.0], [0.0]], dtype=torch.float64)
        basis = loadings[:, :0]

        assert_close(
            energy_outside_subspace_fraction(loadings, basis),
            loadings.new_tensor(1.0),
        )

    @pytest.mark.parametrize("n_columns", [0, 1])
    def test_zero_loading_energy_is_undefined(self, n_columns: int) -> None:
        """Both an empty matrix and zero loading columns give an undefined ratio."""
        loadings = torch.zeros(2, n_columns, dtype=torch.float64)
        basis = torch.eye(2, dtype=torch.float64)

        assert torch.isnan(energy_outside_subspace_fraction(loadings, basis))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The scalar result remains on the input data type and device."""
        reference = torch.tensor([[1.0], [0.0]], dtype=dtype)

        fraction = energy_outside_subspace_fraction(reference, reference)

        assert fraction.dtype == reference.dtype
        assert fraction.device == reference.device


class TestSymmetricSubspaceError:
    """Test symmetric column-space disagreement."""

    def test_is_invariant_to_equivalent_column_bases(self) -> None:
        """Equivalent bases have zero symmetric subspace error."""
        reference = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            dtype=torch.float64,
        )
        basis_change = torch.tensor(
            [[0.0, 2.0], [-3.0, 0.0]],
            dtype=torch.float64,
        )
        estimate = reference @ basis_change

        error = symmetric_subspace_error(reference, estimate)

        assert_close(error, torch.tensor(0.0, dtype=torch.float64))

    def test_penalizes_extra_direction(self) -> None:
        """An extra estimated direction increases symmetric error."""
        reference = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64)
        estimate = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            dtype=torch.float64,
        )

        error = symmetric_subspace_error(reference, estimate)

        assert_close(error, torch.tensor(1.0 / 3.0**0.5, dtype=torch.float64))

    def test_known_missing_direction(self) -> None:
        """A missing reference direction gives the known symmetric error."""
        reference = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            dtype=torch.float64,
        )
        estimate = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float64)

        error = symmetric_subspace_error(reference, estimate)

        assert_close(error, torch.tensor(1.0 / 3.0**0.5, dtype=torch.float64))

    def test_orthogonal_subspaces_have_unit_error(self) -> None:
        """Orthogonal subspaces have unit symmetric error."""
        reference = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        estimate = torch.tensor([[0.0], [1.0]], dtype=torch.float64)

        error = symmetric_subspace_error(reference, estimate)

        assert_close(error, torch.tensor(1.0, dtype=torch.float64))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_preserves_dtype_and_device(self, dtype: torch.dtype) -> None:
        """The scalar result remains on the input data type and device."""
        reference = torch.tensor([[1.0], [0.0]], dtype=dtype)

        error = symmetric_subspace_error(reference, reference)

        assert error.dtype == reference.dtype
        assert error.device == reference.device

    def test_rank_deficiency_depends_on_spanned_subspace(self) -> None:
        """Repeated columns do not change the represented subspace."""
        reference = torch.tensor(
            [[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]],
            dtype=torch.float64,
        )
        estimate = torch.tensor([[3.0], [0.0], [0.0]], dtype=torch.float64)

        error = symmetric_subspace_error(reference, estimate)

        assert_close(error, torch.tensor(0.0, dtype=torch.float64))


class TestMatchLatentDimensions:
    """Test correlation-based latent matching."""

    def test_recovers_permutation_despite_sign_reversal(self) -> None:
        """Matching recovers reordered latents with reversed signs."""
        reference = torch.tensor(
            [
                [-2.0, 1.0, 0.0],
                [-1.0, -1.0, 2.0],
                [1.0, -1.0, -2.0],
                [2.0, 1.0, 0.0],
            ],
            dtype=torch.float64,
        )
        # Estimate columns correspond to reference columns [2, 0, 1].
        estimate = torch.stack(
            (-reference[:, 2], reference[:, 0], -reference[:, 1]),
            dim=1,
        )

        indices = match_latent_dimensions(reference, estimate)

        assert torch.equal(indices, torch.tensor([1, 2, 0]))
        assert_close(estimate[:, indices].abs(), reference.abs())

    def test_constant_dimension_produces_valid_assignment(self) -> None:
        """A constant latent dimension still yields a complete assignment."""
        reference = torch.tensor(
            [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]],
            dtype=torch.float32,
        )
        estimate = reference.flip(dims=(1,))

        indices = match_latent_dimensions(reference, estimate)

        assert indices.dtype == torch.long
        assert indices.device == reference.device
        assert torch.equal(indices.sort().values, torch.tensor([0, 1]))

    def test_rejects_different_latent_dimensions(self) -> None:
        """Latent matrices with different dimensions are rejected."""
        with pytest.raises(ValueError, match="same shape"):
            match_latent_dimensions(torch.ones(3, 2), torch.ones(3, 3))


class TestMetricValidation:
    """Test validation shared across benchmark metrics."""

    def test_rejects_integer_tensors(self) -> None:
        """Metrics reject tensors that cannot represent continuous values."""
        with pytest.raises(TypeError, match="floating-point"):
            energy_outside_subspace_fraction(
                torch.ones(2, 1),
                torch.ones(2, 1, dtype=torch.int64),
            )

    def test_rejects_different_dtypes(self) -> None:
        """Paired tensors must use the same data type."""
        with pytest.raises(ValueError, match="same dtype"):
            symmetric_subspace_error(
                torch.ones(2, 1, dtype=torch.float32),
                torch.ones(2, 1, dtype=torch.float64),
            )

    def test_rejects_different_ambient_dimensions(self) -> None:
        """Subspace matrices must share one ambient dimension."""
        with pytest.raises(ValueError, match="ambient dimension"):
            symmetric_subspace_error(torch.ones(2, 1), torch.ones(3, 1))
