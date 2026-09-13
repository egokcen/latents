"""Logging infrastructure for the Latents package.

This module provides structured event logging. Users configure the logger
to see output:

    import logging
    logging.basicConfig(level=logging.INFO)

Or for more control:

    logger = logging.getLogger("latents")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(logging.FileHandler("fit.log"))
"""

import logging


class FitEvent:
    """Event name constants for structured logging.

    Attributes
    ----------
    STARTED : str
        Fitting has begun.
    CONVERGED : str
        Fitting converged (lower bound change below tolerance).
    MAX_ITER : str
        Maximum iterations reached without convergence.
    NO_LATENTS : str
        All latent dimensions were pruned.
    X_DIM_PRUNED : str
        Latent dimensions were pruned during fitting.
    FLAG_CHANGED : str
        A fit flag changed state.
    CHECKPOINT_SAVED : str
        A checkpoint was saved.
    INTERRUPTED : str
        Fitting was interrupted (e.g., by keyboard interrupt).

    Examples
    --------
    >>> import logging
    >>> from latents._internal.logging import FitEvent, log_event
    >>> logger = logging.getLogger(__name__)
    >>> log_event(logger, FitEvent.STARTED, n_samples=1000, x_dim=10)
    """

    STARTED = "fit.started"
    CONVERGED = "fit.converged"
    MAX_ITER = "fit.max_iter"
    NO_LATENTS = "fit.no_latents"
    X_DIM_PRUNED = "fit.x_dim_pruned"
    FLAG_CHANGED = "fit.flag_changed"
    CHECKPOINT_SAVED = "fit.checkpoint_saved"
    INTERRUPTED = "fit.interrupted"


def log_event(
    event_logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **context: object,
) -> None:
    """Log a structured event with context.

    Parameters
    ----------
    event_logger : logging.Logger
        Logger that emits the event.
    event : str
        Stable event name.
    level : int, default logging.INFO
        Logging level (DEBUG, INFO, WARNING, ERROR).
    **context
        Key-value pairs included in the log message. None values are omitted.

    Examples
    --------
    >>> import logging
    >>> from latents._internal.logging import FitEvent
    >>> logger = logging.getLogger(__name__)
    >>> log_event(logger, FitEvent.STARTED, n_samples=1000, x_dim=10)
    >>> log_event(logger, FitEvent.FLAG_CHANGED, level=logging.WARNING,
    ...           flag="decreasing_lb", value=True, iteration=150)
    """
    filtered_context = {
        key: value for key, value in context.items() if value is not None
    }
    # Scientific notation keeps objective values readable without converting
    # the corresponding structured fields from numbers to strings.
    context_text = "; ".join(
        f"{key}={value:.6e}" if isinstance(value, float) else f"{key}={value}"
        for key, value in filtered_context.items()
    )
    message = f"{event} [{context_text}]" if context_text else event
    event_logger.log(
        level,
        message,
        extra={
            "latents_event": event,
            "latents_context": filtered_context,
        },
    )
