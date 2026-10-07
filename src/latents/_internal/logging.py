"""Shared structured-logging support for Latents callbacks."""

import logging


def log_event(
    event_logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **context: object,
) -> None:
    """Log a structured event with contextual values.

    Parameters
    ----------
    event_logger : logging.Logger
        Logger that emits the event.
    event : str
        Stable event name.
    level : int, default logging.INFO
        Standard-library logging level.
    **context
        Key-value pairs included in the log message. Values equal to `None` are
        omitted.

    Examples
    --------
    >>> import logging
    >>> from latents._internal.logging import log_event
    >>> logger = logging.getLogger(__name__)
    >>> log_event(logger, "gfa.cavi.started", n_samples=1000, latent_dim=10)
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
