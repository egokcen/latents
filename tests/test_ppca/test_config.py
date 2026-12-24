"""Test configuration validation for PPCA module."""

import pytest
from dataclasses import FrozenInstanceError


from latents.ppca import PPCAFitConfig
from latents.ppca.config import PPCASimConfig


class TestPPCAFitConfig:
    """Tests for PPCAFitConfig dataclass."""

    def test_defaults(self):
        """Test default values are set correctly."""
        config = PPCAFitConfig()
        assert config.x_dim == 5
        assert config.fit_tol == 1e-8
        assert config.max_iter == 1_000_000
        assert config.save_x is False
        assert config.save_fit_progress is True
        assert config.random_seed is None

    def test_custom_values(self):
        """Test custom values are accepted."""
        config = PPCAFitConfig(
            x_dim=10,
            fit_tol=1e-6,
            max_iter=5000,
            save_x=True,
            save_fit_progress=False,
            random_seed=42,
        )
        assert config.x_dim == 10
        assert config.fit_tol == 1e-6
        assert config.max_iter == 5000
        assert config.save_x is True
        assert config.save_fit_progress is False
        assert config.random_seed == 42

    def test_frozen(self):
        """Test that config is immutable."""
        config = PPCAFitConfig()
        with pytest.raises(FrozenInstanceError):
            config.x_dim = 10

    def test_x_dim_validation(self):
        """Test x_dim must be integer >= 1."""
        with pytest.raises(ValueError, match="x_dim must be an integer >= 1"):
            PPCAFitConfig(x_dim=0)
        with pytest.raises(ValueError, match="x_dim must be an integer >= 1"):
            PPCAFitConfig(x_dim=-1)
        with pytest.raises(ValueError, match="x_dim must be an integer >= 1"):
            PPCAFitConfig(x_dim=1.5)

    def test_fit_tol_validation(self):
        """Test fit_tol must be > 0."""
        with pytest.raises(ValueError, match="fit_tol must be > 0"):
            PPCAFitConfig(fit_tol=0)
        with pytest.raises(ValueError, match="fit_tol must be > 0"):
            PPCAFitConfig(fit_tol=-1e-8)

    def test_max_iter_validation(self):
        """Test max_iter must be integer >= 1."""
        with pytest.raises(ValueError, match="max_iter must be an integer >= 1"):
            PPCAFitConfig(max_iter=0)
        with pytest.raises(ValueError, match="max_iter must be an integer >= 1"):
            PPCAFitConfig(max_iter=-100)
        with pytest.raises(ValueError, match="max_iter must be an integer >= 1"):
            PPCAFitConfig(max_iter=100.5)

    def test_random_seed_validated(self):
        """Test random_seed is checked by the shared validation helper.

        Full coverage of the helper lives in tests/test_internal/test_validation.py.
        """
        config = PPCAFitConfig(random_seed=[0, 1, 42])
        assert config.random_seed == [0, 1, 42]
        with pytest.raises(ValueError, match="non-negative"):
            PPCAFitConfig(random_seed=-1)


def _sim_config(**overrides):
    """Build a valid PPCASimConfig, overriding selected fields."""
    kwargs = {"n_samples": 50, "x_dim": 3, "y_dim": 10}
    kwargs.update(overrides)
    return PPCASimConfig(**kwargs)


class TestPPCASimConfig:
    """Tests for PPCASimConfig input validation."""

    def test_defaults(self):
        """Test construction without snr or random_seed uses their defaults."""
        config = _sim_config()
        assert config.snr == 1.0
        assert config.random_seed is None

    def test_custom_values(self):
        """Test custom values are accepted."""
        config = _sim_config(snr=2.5, random_seed=42)
        assert config.n_samples == 50
        assert config.x_dim == 3
        assert config.y_dim == 10
        assert config.snr == 2.5
        assert config.random_seed == 42

    def test_frozen(self):
        """Test that config is immutable."""
        config = _sim_config()
        with pytest.raises(FrozenInstanceError):
            config.x_dim = 10

    @pytest.mark.parametrize("n_samples", [0, -1, 1.5, "50"])
    def test_n_samples_invalid(self, n_samples):
        """Test n_samples must be an integer >= 1."""
        with pytest.raises(ValueError, match="n_samples must be an integer >= 1"):
            _sim_config(n_samples=n_samples)

    @pytest.mark.parametrize("x_dim", [0, -1, 1.5, "3"])
    def test_x_dim_invalid(self, x_dim):
        """Test x_dim must be an integer >= 1."""
        with pytest.raises(ValueError, match="x_dim must be an integer >= 1"):
            _sim_config(x_dim=x_dim)

    @pytest.mark.parametrize("y_dim", [10.0, "10", None])
    def test_y_dim_type_invalid(self, y_dim):
        """Test y_dim must be an integer."""
        with pytest.raises(ValueError, match="y_dim must be an integer >= x_dim"):
            _sim_config(y_dim=y_dim)

    @pytest.mark.parametrize(("x_dim", "y_dim"), [(1, 1), (3, 3), (3, 4)])
    def test_y_dim_at_least_x_dim_valid(self, x_dim, y_dim):
        """Test y_dim >= x_dim is accepted, including the y_dim == x_dim boundary."""
        config = _sim_config(x_dim=x_dim, y_dim=y_dim)
        assert config.y_dim >= config.x_dim

    @pytest.mark.parametrize(("x_dim", "y_dim"), [(2, 1), (3, 2), (10, 3)])
    def test_y_dim_less_than_x_dim_invalid(self, x_dim, y_dim):
        """Test y_dim < x_dim is rejected, with both values in the message."""
        match = f"y_dim must be an integer >= x_dim, got y_dim={y_dim}, x_dim={x_dim}"
        with pytest.raises(ValueError, match=match):
            _sim_config(x_dim=x_dim, y_dim=y_dim)

    @pytest.mark.parametrize("snr", [1, 0.5, 100.0])
    def test_snr_valid(self, snr):
        """Test snr accepts positive floats and ints."""
        assert _sim_config(snr=snr).snr == snr

    @pytest.mark.parametrize("snr", [0, 0.0, -1, -0.5])
    def test_snr_nonpositive_invalid(self, snr):
        """Test snr must be > 0."""
        with pytest.raises(ValueError, match="snr must be > 0"):
            _sim_config(snr=snr)

    @pytest.mark.parametrize("snr", ["1.0", None, [1.0]])
    def test_snr_type_invalid(self, snr):
        """Test snr must be a float or int."""
        with pytest.raises(TypeError, match="snr must be float or int"):
            _sim_config(snr=snr)

    def test_random_seed_validated(self):
        """Test random_seed is checked by the shared validation helper."""
        assert _sim_config(random_seed=[0, 1, 42]).random_seed == [0, 1, 42]
        with pytest.raises(ValueError, match="must not be empty"):
            _sim_config(random_seed=[])
