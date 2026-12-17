"""Shared logging setup for every stage.

A stage's ``main()`` calls :func:`setup_logging` once to install a single stderr
handler with a consistent, timestamped format. The level comes from
``LFVQA_LOG_LEVEL`` (default ``INFO``); set it to ``DEBUG`` for per-unit tracing —
every page parse, every (character, scene) belief update, every shot caption, and
every vLLM request/response::

    LFVQA_LOG_LEVEL=DEBUG python -m lfvqa.dataset.beliefs.run ...

INFO keeps the output to stage/scene boundaries and counts so the tqdm progress
bars (written to stderr by ``lfvqa.common.concurrency.parallel_map``) stay readable;
DEBUG lines interleave with the bars, which is the right trade-off when debugging.

Use :func:`get_logger` in library modules to grab a named child logger without
reconfiguring handlers.
"""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False

# What the level env var gets mapped to when unset / unrecognised.
_DEFAULT_LEVEL = "INFO"

# ``LFVQA_LOG_LEVEL`` is the name; the two stage-specific predecessors still work so
# an existing sbatch or shell alias doesn't silently lose its DEBUG setting.
_LEVEL_VARS = ("LFVQA_LOG_LEVEL", "BELIEF_LOG_LEVEL", "SCRIPT_PARSING_LOG_LEVEL")

# HTTP-plumbing loggers that log one INFO line per request (e.g. httpx's
# "HTTP Request: POST .../chat/completions 200 OK"). At our INFO level that
# floods the output — one line per vLLM call — and buries the stage/scene
# lines and tqdm bars. Pin them to WARNING so per-request chatter is dropped
# but genuine problems (timeouts, retries, non-2xx) still surface.
_NOISY_LOGGERS = ("httpx", "httpcore", "openai")


def _resolve_level() -> int:
    for var in _LEVEL_VARS:
        raw = os.environ.get(var)
        if raw:
            return getattr(logging, raw.upper(), logging.INFO)
    return getattr(logging, _DEFAULT_LEVEL, logging.INFO)


def setup_logging(name: str | None = None) -> logging.Logger:
    """Install the shared stderr handler (once) and return a logger.

    Idempotent: repeated calls only refresh the level, never stack handlers.
    Pass a ``name`` (typically the stage script's name) to tag the returned
    logger; library modules should use :func:`get_logger` instead.
    """
    global _CONFIGURED
    level = _resolve_level()
    root = logging.getLogger()
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        ))
        # Replace any pre-existing handlers so we don't double-print.
        root.handlers.clear()
        root.addHandler(handler)
        _CONFIGURED = True
    root.setLevel(level)
    # Quiet the per-request HTTP loggers so warnings/errors still propagate but
    # their INFO chatter does not. Skipped at DEBUG, where the whole point is to
    # see every request/response (see module docstring).
    noisy_level = logging.WARNING if level > logging.DEBUG else level
    for noisy in _NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(noisy_level)
    return logging.getLogger(name) if name else root


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Honours the shared level even before setup.

    Library modules call this at import time; they get a logger whose effective
    level follows the root once :func:`setup_logging` runs in the stage's
    ``main()``.
    """
    logging.getLogger().setLevel(_resolve_level())
    return logging.getLogger(name)
