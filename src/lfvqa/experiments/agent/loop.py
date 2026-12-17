"""The agentic loop: (thought -> tool call -> observation)* -> answer.

At inference the agent sees only the question and the fixed tool inventory — no
script, no metadata. It iterates: the client proposes the next turn (a tool call or
a final answer), the environment executes the call, and the observation is appended
to history. The loop ends on a final answer or when the tool-call budget is spent.

This is one **driver** of :class:`~lfvqa.experiments.env.VideoQAEnv`, not a second
implementation of it: the environment owns the film, the budget, the browse limit,
the trail and the stop reason, and this module owns only the question of who
produces the next action — here, a chat model over HTTP. The RL rollout worker is
a different driver of the same environment, which is what keeps the two from
drifting on the details that decide a number.

Budget accounting is per *executed tool call*, enforced across multi-call turns
(CRITIQUE D5): even if a turn proposes several calls, the environment stops the
moment the budget is exhausted. The system prompt asks for one call per turn
(simpler GRPO credit assignment), but the loop tolerates more and budgets them
uniformly.
"""

from __future__ import annotations

from typing import Optional

from lfvqa.common.logging import get_logger
from lfvqa.experiments.agent.client import OpenAIToolsClient
from lfvqa.experiments.env import EnvTask, Finish, ToolCall, VideoQAEnv, make_router
from lfvqa.experiments.schemas import Rollout
from lfvqa.experiments.tools.router import ToolRouter

log = get_logger("lfvqa.experiments.agent")


class VideoAgent:
    def __init__(
        self,
        client: Optional[OpenAIToolsClient] = None,
        router: Optional[ToolRouter] = None,
        max_steps: int = 16,
        env: Optional[VideoQAEnv] = None,
    ) -> None:
        self.client = client or OpenAIToolsClient()
        # With neither env nor router given, a default fast-granularity router is
        # built — the cheapest real environment (no screenplay, cache on).
        self.env = env or VideoQAEnv(router=router or make_router(),
                                     max_tool_calls=max_steps)
        self.max_steps = max_steps

    @property
    def router(self) -> ToolRouter:
        return self.env.router

    def run(self, film_id: str, question: str, example_id: str = "",
            system_appendix: str = "") -> Rollout:
        """Run one rollout. ``system_appendix`` is appended to the system prompt.

        Only the S4 privileged teacher passes it (QA_DATAGEN_DESIGN §4, prompt P3):
        the teacher is told *where* the evidence lives so its trail finds the film's
        real moments instead of wandering. It is a run-time argument rather than
        construction state because the appendix is per-question, and because a
        student rollout must be able to reach this loop with no way to receive one.
        Everything else — prompt, tools, budget — is identical for both, which is
        the point: the trail has to be one a student could have produced.
        """
        env = self.env
        task = EnvTask(example_id=example_id or f"{film_id}_run", film_id=film_id,
                       question=question)
        start = env.reset(task, system_appendix=system_appendix)

        # A turn may carry several calls or none, so turns are capped separately
        # from tool calls — generously, since a turn that calls nothing is cheap.
        forced = False
        final_retry = ""
        long_answer = ""
        for _ in range(self.max_steps * 2 + 4):
            if env.done:
                break

            # Budget spent: take the tools away and ask for the answer. Leaving
            # them in place is what produced 0/4 answered on the first real sweep —
            # the policy kept hunting, ran out, and the episode ended silent,
            # scoring zero on evidence it had already gathered. With no schemas the
            # model has nothing to call, and the BUDGET line already reads 0.
            if env.must_answer:
                forced = True
                turn = self.client.final_answer(start.system, film_id, question,
                                                env.trail,
                                                budget_cap=start.max_tool_calls)
                answer = turn.final_answer or ""
                final_retry = getattr(turn, "final_retry", "")
                if answer.strip():
                    long_answer = answer
                    answer = self.client.compact_answer(question, answer)
                    env.step(Finish(answer, thought=turn.thought,
                                    reasoning=turn.reasoning))
                else:
                    env.close("no_answer", note=turn.empty_turn_note())
                break

            turn = self.client.step(start.system, film_id, question, env.trail,
                                    start.tool_schemas,
                                    budget_cap=start.max_tool_calls)

            if turn.is_final:
                # The reply is the long evidence report; the answer that is
                # recorded and graded is its compaction (client.compact_answer).
                # Both are kept: the report as ``long_answer`` in the stats.
                long_answer = turn.final_answer or ""
                answer = (self.client.compact_answer(question, long_answer)
                          if long_answer.strip() else long_answer)
                env.step(Finish(answer, thought=turn.thought,
                                reasoning=turn.reasoning))
                break
            if not turn.calls:
                # No tool call and no content: a reasoning-only or empty turn. Do
                # not surface raw reasoning as the answer (D6) — stop cleanly,
                # but record WHAT came back: finish_reason, token count and the
                # raw content, so an empty turn is diagnosable from the trail.
                env.close("no_answer", note=turn.empty_turn_note())
                break

            for name, args in turn.calls:
                if env.done or env.must_answer:
                    break
                env.step(ToolCall(name, args, thought=turn.thought,
                                  reasoning=turn.reasoning))

        if not env.done:
            env.close("max_turns")
        return env.rollout_record({"main_model": self.client.model,
                                   "forced_answer": forced,
                                   "final_retry": final_retry,
                                   "long_answer": long_answer})
