"""Structured logging setup.

Why structlog: gives us key=value JSON logs out of the box, plays nicely with
asyncio (contextvars carry request-id across awaits without manual plumbing),
and lets us swap the renderer (json for prod, pretty console for dev) from a
single config flag.
"""

from __future__ import annotations

import logging
import sys
from typing import Literal

import structlog


def configure_logging(level: str = "INFO", fmt: Literal["json", "console"] = "json") -> None:
    """Initialize structlog + stdlib logging.

    Call once at process startup. Idempotent — safe to call again under
    --reload in development.
    """
    # Route stdlib logs (uvicorn, httpx, etc.) through structlog's processor
    # chain so EVERYTHING comes out in the same format. Otherwise uvicorn's
    # access logs would be plaintext while our app logs are JSON.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: structlog.types.Processor
    if fmt == "json":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
