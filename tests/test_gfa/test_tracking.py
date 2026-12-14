"""Tests for GFA fit flags."""

from dataclasses import fields

from latents.gfa import GFAFitConfig
from latents.gfa.tracking import GFAFitFlags, load_gfa_state, save_gfa_state
from latents.observation import ObsParamsHyperPrior
from latents.tracking import FitFlags


class TestGFAFitFlags:
    """Tests for GFAFitFlags."""

    def test_base_has_no_floor_flag(self):
        """Test the shared base keeps only method-agnostic flags."""
        assert [f.name for f in fields(FitFlags)] == ["converged", "decreasing_lb"]

    def test_fields(self):
        """Test GFA declares the floor flag, in its original field order."""
        assert [f.name for f in fields(GFAFitFlags)] == [
            "converged",
            "decreasing_lb",
            "private_var_floor",
            "x_dims_removed",
        ]
        assert GFAFitFlags().private_var_floor is False

    def test_display(self, capsys):
        """Test display still reports the private variance floor."""
        GFAFitFlags(private_var_floor=True, x_dims_removed=2).display()
        out = capsys.readouterr().out
        assert "Private variance floor: True" in out
        assert "Latent dimensions removed: 2" in out

    def test_save_load_roundtrip(self, tmp_path):
        """Test the floor flag survives a save/load round trip."""
        path = tmp_path / "state.safetensors"
        flags = GFAFitFlags(
            converged=True,
            decreasing_lb=False,
            private_var_floor=True,
            x_dims_removed=3,
        )
        save_gfa_state(path, GFAFitConfig(), ObsParamsHyperPrior(), flags=flags)
        *_, loaded = load_gfa_state(path)
        assert loaded == flags
