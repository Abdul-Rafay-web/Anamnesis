"""Structured logging setup with automatic correlation IDs and zero-PHI firewall."""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

from anamnesis.observability.context import get_actor_id, get_request_id, get_session_id
from anamnesis.security.phi_logging import scrub_event_dict, scrub_phi_text


def inject_correlation_context(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Attach active request_id, session_id, and actor_id from contextvars."""
    if (req_id := get_request_id()) is not None:
        event_dict.setdefault("request_id", req_id)
    if (sess_id := get_session_id()) is not None:
        event_dict.setdefault("session_id", sess_id)
    if (actor_id := get_actor_id()) is not None:
        event_dict.setdefault("actor_id", actor_id)
    return event_dict


class ZeroPhiStdlibFilter(logging.Filter):
    """Fallback filter ensuring third-party stdlib loggers also scrub PHI patterns."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, dict):
            return True
        message = record.getMessage()
        record.msg = scrub_phi_text(message)
        record.args = ()
        if record.exc_info:
            scrubbed_event: dict[str, Any] = {"exc_info": record.exc_info}
            scrub_event_dict(None, "error", scrubbed_event)
            record.exc_text = str(scrubbed_event.get("exception", ""))
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = scrub_phi_text(record.exc_text)
        return True


def configure_logging(*, level: str = "INFO", json_output: bool = True) -> None:
    """Configure structlog and root stdlib logging with the Zero-PHI firewall."""
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        inject_correlation_context,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        scrub_event_dict,
    ]

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            scrub_event_dict,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(ZeroPhiStdlibFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
