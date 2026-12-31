"""Test shared logging infrastructure."""

import logging

import pytest

from latents._internal.logging import log_event

_LOGGER_NAME = "latents.test.logging"


def test_emits_readable_and_structured_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Context is available as both readable text and typed record fields."""
    logger = logging.getLogger(_LOGGER_NAME)

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        log_event(logger, "test.event", count=2, value=1.25, omitted=None)

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.name == _LOGGER_NAME
    assert record.getMessage() == "test.event [count=2; value=1.250000e+00]"
    assert record.latents_event == "test.event"
    assert record.latents_context == {"count": 2, "value": 1.25}


def test_emits_event_without_context(caplog: pytest.LogCaptureFixture) -> None:
    """An event without context has no empty bracket suffix."""
    logger = logging.getLogger(_LOGGER_NAME)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        log_event(logger, "test.warning", level=logging.WARNING)

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "test.warning"
    assert record.latents_context == {}
