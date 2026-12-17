"""Per-episode agent state.

Counters kept on a shared router instance would race when several *concurrent*
episodes run through one router. All per-episode state lives here and is
threaded through :meth:`~lfvqa.experiments.tools.router.ToolRouter.dispatch`, so
the router is stateless across episodes and two sessions never share a counter.

It holds the ``film_id``, the tool-call budget (``max_steps`` counts *executed
tool calls*, not turns), and the ``browse_timeline`` rate limit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from lfvqa.experiments.schemas import ToolName

#: default tool-call budget for an episode (also the cap the trail converter
#: renders, so a stored trail's budget line matches the one served).
DEFAULT_MAX_TOOL_CALLS = 16

#: browse_timeline is "describe this window", where zooming in *means* re-calling
#: on a sub-window, so a very small cap would forbid the navigation the tool is
#: for. The cap exists — an all-browse trail is a degenerate trail — but is sized
#: for a few descend-and-check threads rather than for one look.
MAX_BROWSE_CALLS = 6


@dataclass
class RolloutSession:
    film_id: str
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    max_browse_calls: int = MAX_BROWSE_CALLS
    tool_calls_made: int = 0
    browse_calls_made: int = 0
    #: (tool, args as sent) -> the step that made that exact call. A verbatim
    #: resend (most often a refused call re-sent unchanged) is refused, with a
    #: pointer to the step whose result is already in the context.
    seen_calls: Dict[str, int] = field(default_factory=dict)

    def remaining(self) -> int:
        """Tool calls still allowed in this episode."""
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
