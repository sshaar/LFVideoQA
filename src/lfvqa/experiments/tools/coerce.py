"""Repair tool arguments the *transport* mangled, before they reach validation.

A tool call crosses a serving stack on its way here, and the stack has opinions.
Qwen3.5's chat template emits calls as XML — ``<parameter=in_range>...</parameter>``
— and vLLM's ``qwen3_xml`` parser hands every parameter back as **text**, so a
structured argument arrives as the *string* ``'[{"t_start": 10, "t_end": 20}]'``
rather than as a list. Pydantic then rejects it, the router records an error step,
and the policy is charged budget for a quirk of the parser.

Measured on the first zero-shot sweep: **48 of 61 failed calls (79%)** were this,
a quarter of the entire tool budget. A number produced under that is not measuring
the policy's ability to use tools; it is measuring a serialization mismatch.

So transport damage is repaired, and *only* transport damage:

* a JSON string where a list or object belongs, from the XML parser;
* the shorthands a model reaches for when a schema wants a list of objects — a
  bare ``[t0, t1]`` pair, a single object instead of a one-element list, or the
  parameter re-wrapped in its own name.

What is deliberately **not** repaired is anything semantic: a `transcribe` span
over 300s, a `vqa` clip over 90s, a `character_presence` window over 120s, a name
the cast does not contain. Those are the agent misusing a tool it was told the
limits of, they are what the anti-collapse budget exists to enforce (CRITIQUE D2),
and silently fixing them would train a policy that never learns the limits — and
would make the RL reward payable for calls the deployed system would reject.

The repaired args are what the trail records, because they are what actually ran.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Set

from pydantic import BaseModel

from lfvqa.common.logging import get_logger

log = get_logger("lfvqa.experiments.tools.coerce")

#: Argument names whose schema is a list of range/hint objects. Listed rather than
#: derived so that widening this stays a decision: coercing an argument the schema
#: did not describe as structured is how a repair turns into a guess.
_RANGE_FIELDS = ("in_range",)


def _maybe_json(value: Any) -> Any:
    """Parse a string that is actually JSON; leave every other string alone.

    A `query` of ``"null"`` or ``"[1,2]"`` is a legitimate search string, so only
    values for structured fields reach this — never free text.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _as_range_list(value: Any, field: str) -> Any:
    """Normalize the shapes a model offers for a list-of-ranges argument."""
    value = _maybe_json(value)

    # {"in_range": [...]} — the parameter wrapped in its own name.
    if isinstance(value, dict) and field in value:
        value = value[field]
        value = _maybe_json(value)

    # {"t_start": .., "t_end": ..} — one range, not wrapped in a list.
    if isinstance(value, dict):
        value = [value]

    if not isinstance(value, list):
        return value

    # [t0, t1] — a bare pair of numbers meaning one span. Ambiguous only in
    # principle: the schema has no numeric member, so a two-number list cannot be
    # anything else.
    if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        lo, hi = sorted(float(v) for v in value)
        return [{"t_start": lo, "t_end": hi}]

    return [_maybe_json(v) for v in value]


def coerce_args(args_model: type[BaseModel], args: Dict[str, Any]) -> Dict[str, Any]:
    """Repair transport-level damage in ``args``. Pure; returns a new dict."""
    if not isinstance(args, dict):
        return args
    fields: Set[str] = set(getattr(args_model, "model_fields", {}) or {})
    out = dict(args)
    for field in _RANGE_FIELDS:
        if field in fields and field in out and out[field] is not None:
            fixed = _as_range_list(out[field], field)
            if fixed != out[field]:
                log.debug("coerced %s: %r -> %r", field, out[field], fixed)
                out[field] = fixed
    return out
