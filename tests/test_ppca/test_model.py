"""Test the PPCAModel class."""

from __future__ import annotations

import pytest

from latents.ppca import PPCAFitConfig, PPCAModel


# --- Fixtures ---


@pytest.fixture
def unfitted_model():
    """Create an unfitted PPCAModel with non-default config."""
    config = PPCAFitConfig(
        x_dim=15,
        fit_tol=1e-6,
        max_iter=500,
    )

    return PPCAModel(config=config)


@pytest.mark.fit
class TestSaveLoad:
    """Tests for PPCAModel.save() and PPCAModel.load().

    Uses tmp_path fixture (built-in pytest fixture) for temporary files.
    Uses assert_array_equal for exact equality since safetensors produces
    bit-exact round trips (no floating-point computation).
    """

    def test_save_load_unfitted(self, unfitted_model: PPCAModel, tmp_path):
        """Test round-trip for unfitted model preserves config."""
        path = tmp_path / "unfitted.safetensors"

        unfitted_model.save(path)
        loaded = PPCAModel.load(path)

        # Config preserved
        assert loaded.config == unfitted_model.config
        assert loaded.config.fit_tol == unfitted_model.config.fit_tol
        assert loaded.config.max_iter == unfitted_model.config.max_iter

        # Posteriors not present
        assert loaded.obs_params is None
        assert loaded.latents_posterior is None
        assert loaded.tracker is None
        assert loaded.flags is None
