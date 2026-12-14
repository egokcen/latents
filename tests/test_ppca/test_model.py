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


class TestUnfitted:
    """Behavior of a model that has not been fitted."""

    def test_repr(self, unfitted_model):
        """Test repr names the model class."""
        assert "PPCAModel" in repr(unfitted_model)

    def test_starts_empty(self, unfitted_model):
        """Test a new model holds no fit state."""
        assert unfitted_model.obs_params is None
        assert unfitted_model.latents_posterior is None
        assert unfitted_model.tracker is None
        assert unfitted_model.flags is None

    @pytest.mark.parametrize(
        ("method", "match"),
        [
            ("infer_latents", "must be fitted before inferring"),
            ("recompute_latents", "must be fitted before recomputing"),
            ("resume_fit", "No fit to resume"),
        ],
    )
    def test_requires_fit(self, unfitted_model, method, match):
        """Test methods that need a fitted model raise before fitting."""
        with pytest.raises(ValueError, match=match):
            getattr(unfitted_model, method)(None)

    def test_clear_fit_returns_self(self, unfitted_model):
        """Test clear_fit returns the model for chaining."""
        assert unfitted_model.clear_fit() is unfitted_model

    def test_fit_not_implemented(self, unfitted_model):
        """Test fit raises until EM inference is implemented."""
        with pytest.raises(NotImplementedError):
            unfitted_model.fit(None)
