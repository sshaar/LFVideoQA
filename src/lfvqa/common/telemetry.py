"""Append-only token-usage log for LLM calls.

Why this exists: ``lfvqa.common.cache`` stores only the parsed response payload, so
``response.usage`` — the one place reasoning-token and cached-token counts
appear — was discarded on every call. Reasoning tokens bill at the *output*
rate and are the only thing ``reasoning.effort`` moves, so without this file
there is no way to tell what an effort setting costs, or whether prompt
caching is landing at all.

Deliberately a **sidecar**, not a change to the cache entry format: the cache
holds ~1M entries and is keyed by content, so widening the stored payload
would risk invalidating them. Nothing here reads or writes the cache.

Location: unlike the cache, this does *not* go on node-local ``/scratch``.
It is one short line per API call (not 1M files), and it is the measurement
record — losing it on a node move would defeat the purpose. Set
``LLM_USAGE_LOG`` to relocate it, or to ``off`` to disable recording.

Only real API calls are recorded. A cache hit spends nothing, so logging it
would understate the measured cost per call.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

_DEFAULT_LOG = Path(__file__).resolve().parent.parent / ".usage" / "usage.jsonl"

_log_path: Path | None = None
_dir_ready = False


def usage_log_path() -> Path | None:
    """Where usage lines are appended, or ``None`` when recording is off."""
    global _log_path
    if _log_path is None:
        raw = os.environ.get("LLM_USAGE_LOG", "")
        if raw.strip().lower() in {"off", "0", "false", "none"}:
            return None
        _log_path = Path(raw) if raw else _DEFAULT_LOG
    return _log_path


def _normalize(usage: object) -> dict:
    """Flatten either API's usage object into one shape.

    The two endpoints disagree: /v1/responses reports ``input_tokens`` /
    ``output_tokens`` with ``*_tokens_details``, while /v1/chat/completions
    reports ``prompt_tokens`` / ``completion_tokens`` with ``*_tokens_details``.
    Local vLLM servers often omit the details entirely, so every nested read
    falls back to 0 rather than assuming the field is there.
    """
    def g(obj: object, *names: str, default: int = 0) -> int:
        for name in names:
            val = getattr(obj, name, None)
            if val is None and isinstance(obj, dict):
                val = obj.get(name)
            if val is not None:
                return val
        return default

    inp = g(usage, "input_tokens", "prompt_tokens")
    out = g(usage, "output_tokens", "completion_tokens")
    in_details = g(usage, "input_tokens_details", "prompt_tokens_details", default=None)
    out_details = g(usage, "output_tokens_details", "completion_tokens_details", default=None)
    cached = g(in_details, "cached_tokens") if in_details is not None else 0
    reasoning = g(out_details, "reasoning_tokens") if out_details is not None else 0
    return {
        "input_tokens": int(inp or 0),
        "cached_input_tokens": int(cached or 0),
        "output_tokens": int(out or 0),
        "reasoning_tokens": int(reasoning or 0),
    }


def record_usage(stage: str, model: str, usage: object, **meta) -> None:
    """Append one usage line. Never raises — telemetry must not break a run.

    ``stage`` is a free-form label used to group the report (e.g. ``qagen-s1``,
    ``dvu-agent``). Extra keyword args are stored alongside for slicing.
    """
    path = usage_log_path()
    if path is None or usage is None:
        return
    try:
        counts = _normalize(usage)
        if not counts["input_tokens"] and not counts["output_tokens"]:
            # Nothing parsed — an unrecognised usage shape. Recording a row of
            # zeros would silently inflate the call count and drag the averages
            # toward zero, which is worse than having no row at all.
            return
        row = {"ts": round(time.time(), 3), "stage": stage, "model": model}
        row.update(counts)
        row.update(meta)
        line = json.dumps(row, separators=(",", ":")) + "\n"
        global _dir_ready
        if not _dir_ready:
            path.parent.mkdir(parents=True, exist_ok=True)
            _dir_ready = True
        # O_APPEND + a single write() keeps concurrent workers from interleaving:
        # qagen runs 8 of them, and a torn line would corrupt the record silently.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except Exception:
        pass
