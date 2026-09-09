"""Test Group Factor Analysis fit result objects."""

from typing import Literal

import pytest
import torch

from latents.gfa._results import GFAFitHistory, GFAFitResult, GFAFitStatus
from latents.state import StaticLatentPosterior


def _make_history(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> GFAFitHistory:
    """Construct an evidence lower bound history for two iterations."""
    return GFAFitHistory(
        elbo=torch.tensor([-10.0, -8.0, -7.5], dtype=dtype, device=device)
    )


def _make_status(
    *,
    stop_reason: Literal["converged", "max_iterations"] = "converged",
) -> GFAFitStatus:
    """Construct status metadata for two iterations."""
    return GFAFitStatus(
        completed_iterations=2,
        stop_reason=stop_reason,
        elbo_decreased=False,
        private_variance_floor_applied=True,
    )


def _make_training_posterior(
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> StaticLatentPosterior:
    """Construct a posterior over three training samples."""
    return StaticLatentPosterior(
        mean=torch.zeros(3, 2, dtype=dtype, device=device),
        covariance_cholesky=torch.eye(2, dtype=dtype, device=device),
    )


class TestGFAFitResult:
    """Tests for composed fit outputs."""

    def test_preserves_history_status_and_training_posterior(self) -> None:
        """A fit result retains its three distinct output components."""
        history = _make_history()
        status = _make_status()
        training_posterior = _make_training_posterior()

        result = GFAFitResult(
            history=history,
            status=status,
            training_posterior=training_posterior,
        )

        assert result.history is history
        assert result.status is status
        assert result.training_posterior is training_posterior

    @pytest.mark.parametrize(
        ("stop_reason", "converged"),
        [("converged", True), ("max_iterations", False)],
    )
    def test_status_derives_convergence(
        self,
        stop_reason: Literal["converged", "max_iterations"],
        converged: bool,
    ) -> None:
        """Convergence follows the recorded stopping reason."""
        assert _make_status(stop_reason=stop_reason).converged is converged


class TestGFAFitResultValidation:
    """Tests for fit result structural invariants."""

    @pytest.mark.parametrize(
        ("elbo", "error"),
        [
            (None, TypeError),
            (torch.ones(3, dtype=torch.int64), TypeError),
            (torch.tensor(1.0), ValueError),
            (torch.empty(0), ValueError),
            (torch.ones(2, 2), ValueError),
        ],
    )
    def test_rejects_invalid_history(
        self, elbo: object, error: type[Exception]
    ) -> None:
        """Evidence lower bound history must be a nonempty floating vector."""
        with pytest.raises(error, match="elbo"):
            GFAFitHistory(elbo=elbo)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("field", "value", "error"),
        [
            ("completed_iterations", True, TypeError),
            ("completed_iterations", 0, ValueError),
            ("stop_reason", 1, TypeError),
            ("stop_reason", "interrupted", ValueError),
            ("elbo_decreased", 0, TypeError),
            ("private_variance_floor_applied", 1, TypeError),
        ],
    )
    def test_rejects_invalid_status(
        self,
        field: str,
        value: object,
        error: type[Exception],
    ) -> None:
        """Fit status fields obey their documented types and ranges."""
        parameters = {
            "completed_iterations": 2,
            "stop_reason": "converged",
            "elbo_decreased": False,
            "private_variance_floor_applied": False,
        }
        parameters[field] = value

        with pytest.raises(error, match=field):
            GFAFitStatus(**parameters)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["history", "status", "training_posterior"])
    def test_rejects_invalid_result_components(self, field: str) -> None:
        """Fit results require the prescribed typed components."""
        parameters = {
            "history": _make_history(),
            "status": _make_status(),
            "training_posterior": _make_training_posterior(),
        }
        parameters[field] = object()

        with pytest.raises(TypeError, match=field):
            GFAFitResult(**parameters)  # type: ignore[arg-type]

    def test_rejects_history_length_inconsistent_with_status(self) -> None:
        """History contains one initial value and one per completed iteration."""
        with pytest.raises(ValueError, match="one value per iteration"):
            GFAFitResult(
                history=GFAFitHistory(elbo=torch.ones(2)),
                status=_make_status(),
                training_posterior=_make_training_posterior(dtype=torch.float32),
            )

    @pytest.mark.parametrize("mismatch", ["dtype", "device"])
    def test_rejects_history_incompatible_with_training_posterior(
        self, mismatch: str
    ) -> None:
        """History and training posterior share one dtype and device."""
        history = _make_history()
        if mismatch == "dtype":
            training_posterior = _make_training_posterior(dtype=torch.float32)
        else:
            training_posterior = _make_training_posterior(device="meta")

        with pytest.raises(ValueError, match=mismatch):
            GFAFitResult(
                history=history,
                status=_make_status(),
                training_posterior=training_posterior,
            )
