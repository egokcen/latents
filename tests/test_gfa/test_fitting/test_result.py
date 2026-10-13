"""Test group factor analysis fit result objects."""

from typing import Literal

import pytest
import torch

from latents.gfa.fitting.result import GFAFitHistory, GFAFitResult, GFAFitStatus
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
    stop_reason: Literal["interrupted", "converged", "max_iterations"]
    | None = "converged",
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


class TestGFAFitHistory:
    """Tests for evidence lower bound history."""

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


class TestGFAFitStatus:
    """Tests for fitting progress and termination metadata."""

    @pytest.mark.parametrize(
        "stop_reason", [None, "interrupted", "converged", "max_iterations"]
    )
    def test_accepts_supported_stop_reasons(
        self,
        stop_reason: Literal["interrupted", "converged", "max_iterations"] | None,
    ) -> None:
        """Status represents active, interrupted, and normally stopped fits."""
        status = GFAFitStatus(
            completed_iterations=2,
            stop_reason=stop_reason,
            elbo_decreased=False,
            private_variance_floor_applied=False,
        )

        assert status.stop_reason == stop_reason

    def test_accepts_zero_completed_iterations(self) -> None:
        """An active snapshot may precede the first coordinate cycle."""
        status = GFAFitStatus(
            completed_iterations=0,
            stop_reason=None,
            elbo_decreased=False,
            private_variance_floor_applied=False,
        )

        assert status.completed_iterations == 0

    @pytest.mark.parametrize(
        ("stop_reason", "converged"),
        [
            (None, False),
            ("interrupted", False),
            ("converged", True),
            ("max_iterations", False),
        ],
    )
    def test_status_derives_convergence(
        self,
        stop_reason: Literal["interrupted", "converged", "max_iterations"] | None,
        converged: bool,
    ) -> None:
        """Convergence follows the recorded stopping reason."""
        assert _make_status(stop_reason=stop_reason).converged is converged

    @pytest.mark.parametrize(
        ("field", "value", "error"),
        [
            ("completed_iterations", True, TypeError),
            ("completed_iterations", -1, ValueError),
            ("stop_reason", 1, TypeError),
            ("stop_reason", "failed", ValueError),
            ("elbo_decreased", 0, TypeError),
            ("private_variance_floor_applied", 1, TypeError),
        ],
    )
    def test_rejects_invalid_fields(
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

    def test_accepts_interrupted_fit(self) -> None:
        """A result may expose outputs committed before an interruption."""
        result = GFAFitResult(
            history=_make_history(),
            status=_make_status(stop_reason="interrupted"),
            training_posterior=_make_training_posterior(),
        )

        assert result.status.stop_reason == "interrupted"


class TestGFAFitResultValidation:
    """Tests for fit result structural invariants."""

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

    def test_rejects_result_for_active_fit(self) -> None:
        """User-facing fit results require fitting to have stopped."""
        with pytest.raises(ValueError, match="stopped fit"):
            GFAFitResult(
                history=_make_history(),
                status=_make_status(stop_reason=None),
                training_posterior=_make_training_posterior(),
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
