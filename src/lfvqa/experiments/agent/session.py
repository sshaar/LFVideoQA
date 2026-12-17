"""Per-rollout policy state (CRITIQUE D8).

The router used to keep policy counters (e.g. ``global_browse`` used) on the
router instance, which races when GRPO runs G=8–16 *concurrent* rollouts of the
same question through one router. All per-rollout state now lives here and is
threaded through :meth:`~lfvqa.experiments.tools.router.ToolRouter.dispatch`, so
the router is stateless across rollouts and two sessions never share a counter.

It holds the ``film_id``, the tool-call budget (CRITIQUE D5 — ``max_steps``
counts *executed tool calls*, not turns), and the ``browse_timeline`` rate limit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from lfvqa.experiments.schemas import ToolName

#: default tool-call budget for a rollout (also the SFT render cap, so the budget
#: line trained on matches the one served — Invariant 2).
DEFAULT_MAX_TOOL_CALLS = 16

#: browse_timeline used to be a fixed 3-level zoom, and 2 calls covered every use of
#: it. It is now "describe this window", where zooming in *means* re-calling on a
#: sub-window, so a cap of 2 would forbid the navigation the tool is for. The cap
#: stays — an all-browse trail is still a degenerate trail — but sized for a few
#: descend-and-check threads rather than for one look.
MAX_BROWSE_CALLS = 6


@dataclass
class RolloutSession:
    film_id: str
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    max_browse_calls: int = MAX_BROWSE_CALLS
    tool_calls_made: int = 0
    browse_calls_made: int = 0
    #: (tool, args as sent) -> the step that made that exact call. A verbatim
    #: resend is refused (16% of rollouts in the first gold sweep held one, 602
    #: calls, mostly a refused call re-sent unchanged), with a pointer to the
    #: step whose result is already in the context.
    seen_calls: Dict[str, int] = field(default_factory=dict)

    def remaining(self) -> int:
        """Tool calls still allowed in this rollout."""
        return max(0, self.max_tool_calls - self.tool_calls_made)

    def exhausted(self) -> bool:
        return self.remaining() <= 0

    def record_call(self, tool: ToolName) -> None:
        """Account one *successful* tool call (called by the router post-dispatch)."""
        self.tool_calls_made += 1
        if tool == ToolName.browse_timeline:
            self.browse_calls_made += 1

    def record_error(self) -> None:
        """Account one *failed* call: it consumed budget (so the model can't loop
        on errors forever) but not the per-tool quota (the loop calls this)."""
        self.tool_calls_made += 1

    def browse_allowed(self) -> bool:
        return self.browse_calls_made < self.max_browse_calls

    @staticmethod
    def call_signature(tool: str, args: Dict[str, Any]) -> str:
        return f"{tool}:{json.dumps(args or {}, sort_keys=True, default=str)}"

    def earlier_identical(self, tool: str, args: Dict[str, Any]) -> Optional[int]:
        """The step index of an identical earlier call, if any."""
        return self.seen_calls.get(self.call_signature(tool, args))

    def remember_call(self, tool: str, args: Dict[str, Any], step_idx: int) -> None:
        self.seen_calls.setdefault(self.call_signature(tool, args), step_idx)
