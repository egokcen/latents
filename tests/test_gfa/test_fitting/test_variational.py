"""Test Group Factor Analysis variational state."""

from dataclasses import replace

import pytest
import torch

from latents.data import GroupLayout
from latents.distributions import DiagonalGaussianPosterior, GammaPosterior
from latents.gfa.fitting.variational import GFAVariationalState
from latents.observation.gaussian import (
    BayesianGaussianObservationPosterior,
    GaussianLoadingPosterior,
)
from latents.state import StaticLatentPosterior


def _make_observation_posterior(
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> BayesianGaussianObservationPosterior:
    """Construct an observation posterior for variational-state tests."""
    group_layout = GroupLayout((3, 2))
    return BayesianGaussianObservationPosterior(
        loading=GaussianLoadingPosterior(
            group_layout=group_layout,
            mean=torch.ones(group_layout.dim, 3, dtype=dtype, device=device),
            covariance_factor=torch.eye(3, dtype=dtype, device=device).expand(
                group_layout.dim, 3, 3
            ),
            loading_mask=torch.ones(
                group_layout.n_groups, 3, dtype=torch.bool, device=device
            ),
        ),
        ard=GammaPosterior(
            shape=torch.ones(group_layout.n_groups, 3, dtype=dtype, device=device),
            rate=torch.ones(group_layout.n_groups, 3, dtype=dtype, device=device),
        ),
        offset=DiagonalGaussianPosterior(
            mean=torch.zeros(group_layout.dim, dtype=dtype, device=device),
            std=torch.ones(group_layout.dim, dtype=dtype, device=device),
        ),
        noise_precision=GammaPosterior(
            shape=torch.ones(group_layout.dim, dtype=dtype, device=device),
            rate=torch.ones(group_layout.dim, dtype=dtype, device=device),
        ),
    )


def _make_latent_posterior(
    *,
    latent_dim: int = 3,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> StaticLatentPosterior:
    """Construct a latent posterior for variational-state tests."""
    return StaticLatentPosterior(
        mean=torch.ones(4, latent_dim, dtype=dtype, device=device),
        covariance_cholesky=torch.eye(latent_dim, dtype=dtype, device=device),
    )


def _make_variational_state(
    *,
    dtype: torch.dtype = torch.float32,
) -> GFAVariationalState:
    """Construct a complete variational state for focused tests."""
    return GFAVariationalState(
        observation_posterior=_make_observation_posterior(dtype=dtype),
        latent_posterior=_make_latent_posterior(dtype=dtype),
    )


class TestGFAVariationalState:
    """Tests for complete mathematical variational iterates."""

    def test_preserves_components_and_derives_metadata(self) -> None:
        """Construction retains both posteriors and exposes their dimensions."""
        observation_posterior = _make_observation_posterior()
        latent_posterior = _make_latent_posterior()

        variational_state = GFAVariationalState(
            observation_posterior=observation_posterior,
            latent_posterior=latent_posterior,
        )

        assert variational_state.observation_posterior is observation_posterior
        assert variational_state.latent_posterior is latent_posterior
        assert variational_state.group_layout is observation_posterior.group_layout
        assert variational_state.observation_dim == 5
        assert variational_state.latent_dim == 3
        assert variational_state.n_samples == 4

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_exposes_shared_dtype_and_device(self, dtype: torch.dtype) -> None:
        """Variational-state metadata reflects the compatible components."""
        variational_state = _make_variational_state(dtype=dtype)

        assert variational_state.dtype == dtype
        assert variational_state.device.type == "cpu"

    def test_uses_identity_equality(self) -> None:
        """Equivalent variational states compare by identity."""
        variational_state = _make_variational_state()

        assert variational_state == variational_state
        assert variational_state != replace(variational_state)


class TestGFAVariationalStateValidation:
    """Tests for compatibility across posterior components."""

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            (
                "observation_posterior",
                object(),
                "observation_posterior must be a",
            ),
            ("latent_posterior", object(), "latent_posterior must be a"),
        ],
    )
    def test_rejects_invalid_component_types(
        self,
        field: str,
        value: object,
        match: str,
    ) -> None:
        """Both fields must contain their prescribed posterior type."""
        components = {
            "observation_posterior": _make_observation_posterior(),
            "latent_posterior": _make_latent_posterior(),
        }
        components[field] = value

        with pytest.raises(TypeError, match=match):
            GFAVariationalState(**components)  # type: ignore[arg-type]

    def test_rejects_mismatched_latent_dimension(self) -> None:
        """Observation and latent posteriors must share one latent space."""
        with pytest.raises(ValueError, match="same latent_dim"):
            GFAVariationalState(
                observation_posterior=_make_observation_posterior(),
                latent_posterior=_make_latent_posterior(latent_dim=2),
            )

    def test_rejects_mismatched_dtype(self) -> None:
        """Observation and latent posteriors must use one numerical dtype."""
        with pytest.raises(ValueError, match="identical dtypes"):
            GFAVariationalState(
                observation_posterior=_make_observation_posterior(),
                latent_posterior=_make_latent_posterior(dtype=torch.float64),
            )

    def test_rejects_mismatched_device(self) -> None:
        """Observation and latent posteriors must reside on one device."""
        with pytest.raises(ValueError, match="same device"):
            GFAVariationalState(
                observation_posterior=_make_observation_posterior(),
                latent_posterior=_make_latent_posterior(device="meta"),
            )
