"""Uniform observation size caps (CRITIQUE D2).

Every realization's observation passes through :func:`apply_obs_caps` at the tool
client, so caps are enforced *once, uniformly*, regardless of which granularity
(gold / regular / fast) produced the obs. When a cap trims anything
the call is flagged ``truncated`` so :class:`~lfvqa.experiments.schemas.ObsMeta` can record it
and the agent knows the window held more than it was shown.

Two layers:
  * **per-field list caps** — e.g. ``transcribe`` <= 40 segments, ``subtitle_search``
    <= 10 hits (so a wide window can't dump the whole film through one call);
  * **a global byte cap** — the serialized obs must be <= ``MAX_OBS_BYTES``, so no
    single observation can blow up the replayed context.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Tuple

from lfvqa.experiments.schemas import ToolName
from lfvqa.experiments.tools.inventory import spec_for

#: default ceiling on a single serialized observation, for a spec that sets no
#: override. Per-tool overrides exist because one budget for every tool meant
#: that ``transcribe``, which exists to return text, got the same room as a
#: tool that returns three floats — and 65% of its calls were cut.
MAX_OBS_BYTES = 2048


def caps_for(tool: ToolName) -> Tuple[Dict[str, int], Dict[str, int], int]:
    """``(list_caps, text_caps, max_bytes)`` for one tool, from its spec."""
    spec = spec_for(tool)
    if spec is None:
        return {}, {}, MAX_OBS_BYTES
    return dict(spec.list_caps), dict(spec.text_caps), spec.max_obs_bytes


def _nbytes(obs: Dict[str, Any]) -> int:
    return len(json.dumps(obs, default=str))


def apply_obs_caps(tool: ToolName, obs: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Return ``(capped_obs, truncated)``. Pure; does not mutate the input."""
    obs = copy.deepcopy(obs)
    list_caps, text_caps, max_bytes = caps_for(tool)
    truncated = False

    for field, cap in list_caps.items():
        if isinstance(obs.get(field), list) and len(obs[field]) > cap:
            obs[field] = obs[field][:cap]
            truncated = True

    for field, cap in text_caps.items():
        if cap and isinstance(obs.get(field), str) and len(obs[field]) > cap:
            obs[field] = obs[field][:cap].rstrip() + "\u2026"
            truncated = True

    # global byte cap: pop from the longest list, then trim the longest string
    while _nbytes(obs) > max_bytes:
        lists = [(k, v) for k, v in obs.items() if isinstance(v, list) and v]
        if lists:
            k, v = max(lists, key=lambda kv: len(kv[1]))
            v.pop()
            truncated = True
            continue
        strings = [(k, v) for k, v in obs.items() if isinstance(v, str) and len(v) > 40]
        if strings:
            k, v = max(strings, key=lambda kv: len(kv[1]))
            obs[k] = v[: max(40, len(v) // 2)].rstrip() + "\u2026"
            truncated = True
            continue
        break  # nothing left to trim
    return obs, truncated
