"""Tests for PPCA fit tracking, flags, and state serialization."""

from dataclasses import fields

import numpy as np

from latents.observation import ObsParamsPoint
from latents.ppca.config import PPCAFitConfig
from latents.ppca.tracking import (
    PPCAFitFlags,
    PPCAFitTracker,
    load_ppca_state,
    save_ppca_state,
)
from latents.state import LatentsPosteriorStatic


class TestPPCAFitFlags:
    """Tests for PPCAFitFlags."""

    def test_fields(self):
        """Test PPCA exposes only converged and decreasing_lb."""
        assert [f.name for f in fields(PPCAFitFlags)] == ["converged", "decreasing_lb"]
        assert not hasattr(PPCAFitFlags(), "private_var_floor")

    def test_display(self, capsys):
        """Test display prints both flags in log-likelihood terms."""
        PPCAFitFlags(converged=True, decreasing_lb=False).display()
        out = capsys.readouterr().out
        assert out == "Converged: True\nDecreasing log likelihood: False\n"

    def test_save_load_roundtrip(self, tmp_path):
        """Test flags survive a save/load round trip."""
        path = tmp_path / "state.safetensors"
        flags = PPCAFitFlags(converged=True, decreasing_lb=True)
        save_ppca_state(path, PPCAFitConfig(), flags=flags)
        *_, loaded = load_ppca_state(path)
        assert loaded == flags


class TestSaveLoadState:
    """Round-trip tests for save_ppca_state / load_ppca_state."""

    Y_DIM, X_DIM, N_SAMPLES, N_ITER = 6, 2, 8, 4

    def _state(self):
        """Construct a full PPCA state without fitting."""
        rng = np.random.default_rng(0)
        config = PPCAFitConfig(
            x_dim=self.X_DIM,
            fit_tol=1e-6,
            max_iter=50,
            save_x=True,
            save_fit_progress=True,
            random_seed=7,
        )
        obs_params = ObsParamsPoint(
            C=rng.standard_normal((self.Y_DIM, self.X_DIM)),
            d=rng.standard_normal(self.Y_DIM),
            phi=np.full(self.Y_DIM, 2.5),
            y_dims=np.array([self.Y_DIM]),
            x_dim=self.X_DIM,
        )
        cov = np.eye(self.X_DIM) * 0.3
        mean = rng.standard_normal((self.X_DIM, self.N_SAMPLES))
        latents_posterior = LatentsPosteriorStatic(
            mean=mean, cov=cov, moment=cov + mean @ mean.T
        )
        tracker = PPCAFitTracker(
            lb=np.cumsum(rng.random(self.N_ITER)) - 100.0,
            iter_time=rng.random(self.N_ITER),
            lb_base=-100.0,
        )
        flags = PPCAFitFlags(converged=True, decreasing_lb=False)
        return config, obs_params, latents_posterior, tracker, flags

    def test_full_state_roundtrip(self, tmp_path):
        """A loaded state matches the saved state exactly."""
        path = tmp_path / "state.safetensors"
        config, obs_params, latents_posterior, tracker, flags = self._state()
        save_ppca_state(
            path,
            config=config,
            obs_params=obs_params,
            latents_posterior=latents_posterior,
            tracker=tracker,
            flags=flags,
        )
        l_config, l_obs, l_lat, l_tracker, l_flags = load_ppca_state(path)

        assert l_config == config
        for name in ("C", "d", "phi", "y_dims"):
            np.testing.assert_array_equal(
                getattr(l_obs, name), getattr(obs_params, name)
            )
        assert l_obs.x_dim == obs_params.x_dim
        for name in ("mean", "cov", "moment"):
            np.testing.assert_array_equal(
                getattr(l_lat, name), getattr(latents_posterior, name)
            )
        np.testing.assert_array_equal(l_tracker.lb, tracker.lb)
        np.testing.assert_array_equal(l_tracker.iter_time, tracker.iter_time)
        assert l_tracker.lb_base == tracker.lb_base
        assert l_flags == flags

    def test_config_only_roundtrip(self, tmp_path):
        """An unfitted state loads with None for everything but config."""
        path = tmp_path / "state.safetensors"
        config = PPCAFitConfig(x_dim=3)
        save_ppca_state(path, config=config)
        assert load_ppca_state(path) == (config, None, None, None, None)
