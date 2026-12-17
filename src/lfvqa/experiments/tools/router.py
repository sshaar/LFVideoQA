"""Dispatch a tool call to the right tool, validate, and shape it as a Step.

The router is the single choke point between the agent loop and the tools
(Invariant 3): it enforces per-question policy (e.g. ``browse_timeline`` at most
:data:`~lfvqa.experiments.agent.session.MAX_BROWSE_CALLS` times) against a
per-rollout :class:`~lfvqa.experiments.agent.session.RolloutSession`, runs the
call, stamps grounding :class:`~lfvqa.experiments.schemas.ObsMeta` onto the
observation, and emits a :class:`~lfvqa.experiments.schemas.Step` ready to append
to a trail.

The router keeps **no** cross-rollout state (CRITIQUE D8): all policy counters
live on the session passed to :meth:`dispatch`, so G concurrent rollouts of the
same question never share a counter.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from lfvqa.common.logging import get_logger
from lfvqa.experiments.agent.session import RolloutSession
from lfvqa.experiments.schemas import ObsMeta, Step, ToolName
from lfvqa.experiments.tools.base import Tool

log = get_logger("lfvqa.experiments.router")


class ToolPolicyError(RuntimeError):
    """Raised when a call violates inventory policy (returned to the agent)."""


class ToolRouter:
    def __init__(self, tools: Dict[ToolName, Tool],
                 use_cache: bool = True) -> None:
        self.tools = tools
        self.use_cache = use_cache

    def openai_tools(self) -> list[dict]:
        return [t.openai_schema() for t in self.tools.values()]

    def dispatch(self, session: RolloutSession, tool: str, args: Dict[str, Any],
                 step_idx: int = 0, thought: str = "", reasoning: str = "") -> Step:
        name = ToolName(tool)
        if name not in self.tools:
            raise ToolPolicyError(f"tool {tool!r} is not enabled for this run")

        if name == ToolName.browse_timeline and not session.browse_allowed():
            raise ToolPolicyError(
                f"browse_timeline may be called at most {session.max_browse_calls} "
                f"times per question")

        result = self.tools[name].run(session.film_id, args, use_cache=self.use_cache)
        session.record_call(name)

        meta = ObsMeta(
            granularity=result.provenance.granularity,
            source=result.provenance.source,
            model=result.provenance.model,
            truncated=result.truncated,
        )
        log.debug("step %d: %s(%s) -> %s [%s/%s]", step_idx, tool, args, result.obs,
                  meta.granularity, meta.source)
        # The step records the args the tool RAN on (repaired + validated), so a
        # trail replays and trains on what happened, not on the parser's text.
        return Step(step=step_idx, thought=thought, reasoning=reasoning,
                    tool=name, args=result.args, observation=result.obs, meta=meta)
