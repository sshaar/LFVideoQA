"""Content-addressed JSON cache for tool/LLM responses.

Same spirit as the Code repo's ``utils/cache.py``: dev re-runs shouldn't re-hit
a GPU when the (tool, args) pair is unchanged. Keyed by a stable hash of the
namespace + payload. Safe to disable with ``LFVQA_NO_CACHE=1``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from lfvqa.paths import CACHE_DIR

_DISABLED = os.environ.get("LFVQA_NO_CACHE", "") not in ("", "0", "false", "False")


def _key(namespace: str, payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(f"{namespace}\0{blob}".encode()).hexdigest()[:32]
    return digest


def cache_path(namespace: str, payload: Any) -> Path:
    return CACHE_DIR / namespace / f"{_key(namespace, payload)}.json"


def get(namespace: str, payload: Any) -> Optional[Any]:
    """The cached value, or None — also None for an entry that does not parse,
    which is then removed so the next writer replaces it. A corrupt entry is
    what eight rollouts left behind on 2026-09-10 when they all wrote the same
    whole-film browse at once with a plain write_text: every later reader of
    that key raised "Extra data: line 1 column 4019" and the tool call failed."""
    if _DISABLED:
        return None
    p = cache_path(namespace, payload)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        try:
            p.unlink()
        except OSError:
            pass
        return None


def put(namespace: str, payload: Any, value: Any) -> None:
    """Atomic: written to a private temp file in the same directory and renamed
    into place, so a concurrent reader sees either nothing or a whole entry, and
    two concurrent writers of one key leave the last complete write, never an
    interleaving of both."""
    if _DISABLED:
        return
    p = cache_path(namespace, payload)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, default=str))
    os.replace(tmp, p)


def memoize(namespace: str, payload: Any, compute: Callable[[], Any]) -> Any:
    """Return cached value for (namespace, payload) or compute, store, return."""
    hit = get(namespace, payload)
    if hit is not None:
        return hit
    value = compute()
    put(namespace, payload, value)
    return value
