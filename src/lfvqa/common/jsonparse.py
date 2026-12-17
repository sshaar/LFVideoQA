"""Lenient JSON extraction from LLM output.

Models wrap JSON in prose or ```json fences. ``extract_json`` returns the first
balanced ``{...}`` / ``[...]`` substring (string-aware, so braces inside strings
don't confuse it); ``loads_lenient`` parses it or returns None.
"""

from __future__ import annotations

import json
from typing import Any, Optional


def extract_json(s: str) -> Optional[str]:
    """First balanced {...} or [...] substring, or None."""
    start = next((i for i, c in enumerate(s) if c in "{["), None)
    if start is None:
        return None
    depth, in_str, esc = 0, False, False
    for j in range(start, len(s)):
        c = s[j]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return s[start:j + 1]
    return None


def loads_lenient(s: str) -> Optional[Any]:
    blob = extract_json(s or "")
    if blob is None:
        return None
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return None
