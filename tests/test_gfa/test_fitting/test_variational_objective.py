"""Test tensor evaluation of the GFA variational objective."""

import torch

from latents.gfa.fitting._variational_objective import variational_elbo
from latents.gfa.fitting._variational_parameters import GFAVariationalParameters


def _make_variational_parameters() -> GFAVariationalParameters:
    """Construct nontrivial parameters for direct objective tests."""
    return GFAVariationalParameters(
        loading_mean=torch.tensor(
            [[0.4, -0.1], [0.2, 0.5], [-0.3, 0.6]],
            dtype=torch.float64,
        ),
        loading_covariance_factor=torch.tensor(
            [
                [[0.3, 0.0], [0.1, 0.2]],
                [[0.2, 0.0], [-0.1, 0.4]],
                [[0.4, 0.0], [0.2, 0.3]],
            ],
            dtype=torch.float64,
        ),
        ard_shape=torch.tensor(
            [[3.0, 4.0], [1.6, 2.4]],
            dtype=torch.float64,
        ),
        ard_rate=torch.full((2, 2), 2.0, dtype=torch.float64),
        offset_mean=torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64),
        offset_std=torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64),
        noise_precision_shape=torch.tensor(
            [4.0, 3.0, 6.0],
            dtype=torch.float64,
        ),
        noise_precision_rate=torch.full((3,), 2.0, dtype=torch.float64),
        latent_mean=torch.tensor(
            [[0.5, -0.2], [1.0, 0.3], [-0.4, 0.8], [0.2, 0.6]],
            dtype=torch.float64,
        ),
        latent_covariance_cholesky=torch.tensor(
            [[0.4, 0.0], [0.1, 0.3]],
            dtype=torch.float64,
        ),
    )


class TestVariationalELBO:
    """Tests for the tensor-only evidence lower bound."""

    def test_all_active_path_matches_explicit_mask(self) -> None:
        """Skipping masks preserves the fully active objective value."""
        observations = torch.tensor(
            [
                [1.0, -0.5, 0.2],
                [0.3, 0.8, -0.4],
                [-0.2, 0.4, 1.1],
                [0.6, -0.1, 0.5],
            ],
            dtype=torch.float64,
        )
        parameters = _make_variational_parameters()
        prior_ard_shape = torch.tensor(
            [[1.2, 1.5], [0.8, 1.1]],
            dtype=torch.float64,
        )
        prior_ard_rate = torch.tensor(
            [[0.7, 0.9], [1.3, 0.6]],
            dtype=torch.float64,
        )
        prior_offset_precision = torch.tensor(
            [0.8, 1.2, 1.0],
            dtype=torch.float64,
        )
        prior_noise_shape = torch.tensor(
            [1.2, 1.5, 0.9],
            dtype=torch.float64,
        )
        prior_noise_rate = torch.tensor(
            [0.7, 1.1, 0.8],
            dtype=torch.float64,
        )

        fast = variational_elbo(
            observations,
            parameters,
            prior_ard_shape=prior_ard_shape,
            prior_ard_rate=prior_ard_rate,
            prior_offset_precision=prior_offset_precision,
            prior_noise_precision_shape=prior_noise_shape,
            prior_noise_precision_rate=prior_noise_rate,
            group_dims=(2, 1),
            loading_mask=None,
        )
        masked = variational_elbo(
            observations,
            parameters,
            prior_ard_shape=prior_ard_shape,
            prior_ard_rate=prior_ard_rate,
            prior_offset_precision=prior_offset_precision,
            prior_noise_precision_shape=prior_noise_shape,
            prior_noise_precision_rate=prior_noise_rate,
            group_dims=(2, 1),
            loading_mask=torch.ones(2, 2, dtype=torch.bool),
        )

        torch.testing.assert_close(fast, masked, rtol=0, atol=0)
