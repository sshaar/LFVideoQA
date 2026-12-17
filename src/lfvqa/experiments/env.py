"""The simulation environment: one question, one film, seven tools, a budget.

    env = make_env(gran="fast")
    obs = env.reset(EnvTask(example_id="q1", film_id="challengers-2024",
                            question="Who knows Tashi lied about the match?"))
    res = env.step(ToolCall("subtitle_search", {"query": "the match"}))
    ...
    res = env.step(Finish("Art knows, because ..."))
    rollout = env.rollout_record()

**Why this exists when `agent/loop.py` already runs the agent.** The loop *owns*
the policy: it asks the client for a turn, executes it, and returns when the model
stops. That is the right shape for evaluating a chat model over HTTP, and the wrong
shape for training, where the rollout worker owns generation — verl batches
sequences across G rollouts and calls out for an observation between turns. An
environment inverts the control: it holds the film, the budget and the trail, and
answers `step(action)`. Whoever holds the policy drives it.

So this module is the piece the trainer will plug into, and `agent/loop.py` is now
one of its drivers rather than a parallel implementation — which matters because
the two would otherwise drift on exactly the details that decide a number: whether
a failed call costs budget, whether a `browse_timeline` refusal ends the episode,
what `stop_reason` a truncated rollout reports.

**Granularity.** Which realization answers each tool — ``gold`` (the
time-stamped screenplay), ``regular`` (a live VLM over a cut clip) or ``fast``
(precomputed per-film artifacts) — is the router's
:class:`~lfvqa.experiments.tools.host.ToolHost` map, set **per tool** at
construction so ablations can move one tool at a time. The S4 teacher runs the
same environment on an all-gold map; a training sweep typically runs fast with
the tool cache on, so a rollout at step 1 and one at step 5,000 see the same
film.

The environment computes **no reward by default**. A zero-shot sweep grades 519
answers in one parallel pass afterwards, which is both faster and cheaper than a
judge call blocking each episode; RL passes ``reward_fn`` and gets it terminally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from lfvqa.common.logging import get_logger
from lfvqa.experiments.agent.messages import render_system_prompt
from lfvqa.experiments.agent.session import (
    DEFAULT_MAX_TOOL_CALLS, MAX_BROWSE_CALLS, RolloutSession,
)
from lfvqa.experiments.schemas import QAExample, Rollout, Step, ToolName
from lfvqa.experiments.tools.registry import build_tools
from lfvqa.experiments.tools.router import ToolPolicyError, ToolRouter

log = get_logger("lfvqa.experiments.env")


# --------------------------------------------------------------------------- #
# what goes in, what comes out
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class EnvTask:
    """One episode's question. The gold answer is deliberately not here.

    An environment that holds the answer is one refactor away from leaking it into
    an observation. Grading happens outside, against the dataset, keyed by
    ``example_id``.
    """

    example_id: str
    film_id: str
    question: str
    q_type: str = ""

    @classmethod
    def from_example(cls, ex: QAExample) -> "EnvTask":
        return cls(example_id=ex.id, film_id=ex.film_id, question=ex.question,
                   q_type=ex.q_type or "")

    @classmethod
    def from_record(cls, rec: Dict[str, Any]) -> "EnvTask":
        """From a `data/qa/answers/answers.jsonl` row.

        Reads only the question fields. `gold_answer` is right there in the record
        and is never touched — see the class docstring.
        """
        return cls(example_id=str(rec.get("example_id") or ""),
                   film_id=str(rec["film_id"]), question=str(rec["question"]),
                   q_type=str(rec.get("q_type") or ""))


@dataclass(frozen=True)
class ToolCall:
    """Call a tool. ``thought`` is the model's content summary for this turn;
    ``reasoning`` is its native chain of thought, recorded but never replayed."""
    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    thought: str = ""
    reasoning: str = ""


@dataclass(frozen=True)
class Finish:
    """Answer and end the episode."""
    answer: str
    thought: str = ""
    reasoning: str = ""


Action = Union[ToolCall, Finish]


@dataclass(frozen=True)
class Reset:
    """What a policy needs to start: the prompt, the inventory, the budget."""
    system: str
    film_id: str
    question: str
    tool_schemas: List[dict]
    max_tool_calls: int


@dataclass(frozen=True)
class StepResult:
    """Gym-shaped: what the tool returned, whether the episode is over, and why."""

    observation: Dict[str, Any]
    reward: float = 0.0
    done: bool = False
    #: ``step`` index, ``fidelity``, ``truncated``, ``calls_remaining``, and on a
    #: terminal step ``stop_reason``. Telemetry, never part of the prompt.
    info: Dict[str, Any] = field(default_factory=dict)


#: Why an episode ended. ``answer`` is the only one that produced an answer;
#: everything else is a rollout to look at rather than to score as a wrong answer.
STOP_REASONS = ("answer", "budget", "max_turns", "no_answer", "error")

#: Tool calls a driver may attempt after the budget is spent before the episode is
#: ended unanswered. More than a couple means the driver is ignoring
#: :attr:`VideoQAEnv.must_answer`, and spinning is worse than a bad outcome.
MAX_REFUSALS = 2


class EnvClosed(RuntimeError):
    """``step()`` after the episode ended, or before ``reset()``."""


# --------------------------------------------------------------------------- #
# the environment
# --------------------------------------------------------------------------- #

class VideoQAEnv:
    """One film, one question, a tool budget, and the trail that results."""

    def __init__(
        self,
        router: Optional[ToolRouter] = None,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_browse_calls: int = MAX_BROWSE_CALLS,
        reward_fn: Optional[Callable[["VideoQAEnv", str], float]] = None,
    ) -> None:
        self.router = router or ToolRouter()
        self.max_tool_calls = max_tool_calls
        self.max_browse_calls = max_browse_calls
        self.reward_fn = reward_fn

        self.task: Optional[EnvTask] = None
        self.session: Optional[RolloutSession] = None
        self.trail: List[Step] = []
        self.answer: str = ""
        self.stop_reason: str = ""
        self.done: bool = False
        self.refusals: int = 0
        #: reasoning behind the FINAL answer — the one turn that produces no Step.
        self.final_reasoning: str = ""

    # -- lifecycle ----------------------------------------------------------- #

    def tool_schemas(self) -> List[dict]:
        return self.router.openai_tools()

    def system_prompt(self, appendix: str = "") -> str:
        """The system prompt, built from the *live* tool inventory.

        Built from the inventory rather than written out, so an environment serving
        six tools never advertises seven — a policy that calls a tool the env does
        not serve burns budget on error steps and the run reads as a weak policy.
        """
        system = render_system_prompt(self.router.tools)
        return f"{system}\n\n{appendix}" if appendix else system

    def reset(self, task: EnvTask, system_appendix: str = "") -> Reset:
        """Start an episode. Returns everything a policy needs for its first turn.

        ``system_appendix`` is how the privileged S4 teacher is told where the
        evidence lives (QA_DATAGEN_DESIGN §4, prompt P3). It is a reset argument
        rather than construction state so that a student episode can reach this
        environment with no way to receive one, while everything else — prompt,
        inventory, budget, policy — stays identical between the two.
        """
        self.task = task
        self.session = RolloutSession(film_id=task.film_id,
                                      max_tool_calls=self.max_tool_calls,
                                      max_browse_calls=self.max_browse_calls)
        self.trail, self.answer, self.stop_reason, self.done = [], "", "", False
        self.refusals = 0
        self.final_reasoning = ""
        self.empty_turn: Optional[Dict[str, Any]] = None
        return Reset(system=self.system_prompt(system_appendix), film_id=task.film_id,
                     question=task.question, tool_schemas=self.tool_schemas(),
                     max_tool_calls=self.max_tool_calls)

    @property
    def must_answer(self) -> bool:
        """The budget is spent; the only legal action left is :class:`Finish`.

        A spent budget does **not** end the episode. It used to, and the first real
        sweep showed why that is wrong: a 4B policy hunting with find_clips + vqa
        spends all 16 calls and the episode ended with no answer at all — every one
        of them scoring zero regardless of the evidence it had actually assembled.
        That measures the harness, not the policy. Worse for RL: a rollout that
        never answers carries no signal about answering, so the gradient never sees
        the behaviour the reward is defined on.

        So the environment asks for the answer instead of walking away, and the
        driver owes it one final turn (see :meth:`step`).
        """
        return bool(self.session and self.session.exhausted() and not self.done)

    def step(self, action: Action) -> StepResult:
        """Execute one action. A tool call costs budget, success or not.

        Charging failures is what stops a policy from looping on an error for free;
        the error text goes back as the observation so the next turn can correct it
        rather than repeat it.
        """
        if self.session is None:
            raise EnvClosed("call reset() before step()")
        if self.done:
            raise EnvClosed(
                f"episode {self.task.example_id!r} already ended ({self.stop_reason})")

        if isinstance(action, Finish):
            return self._finish(action)

        if self.session.exhausted():
            return self._refuse(action)

        idx = len(self.trail)
        try:
            earlier = self.session.earlier_identical(action.tool, action.args)
            if earlier is not None:
                prior = self.trail[earlier]
                what = (f"it failed: {prior.error}" if prior.error
                        else "its observation is already above")
                raise ToolPolicyError(
                    f"identical to your step {earlier} call — {what}. Change the "
                    f"arguments or use another tool; re-sending the same call "
                    f"only spends budget")
            self.session.remember_call(action.tool, action.args, idx)
            step = self.router.dispatch(self.session, action.tool, action.args,
                                        step_idx=idx, thought=action.thought,
                                        reasoning=action.reasoning)
        except (ToolPolicyError, ValueError, KeyError) as exc:
            log.debug("tool error on %s: %s", action.tool, exc)
            step = _error_step(idx, action.thought, action.tool, action.args, str(exc),
                               reasoning=action.reasoning)
            self.session.record_error()
        self.trail.append(step)

        return StepResult(
            observation=step.observation, reward=0.0, done=False,
            info={"step": idx, "error": step.error,
                  "granularity": step.meta.granularity if step.meta else "",
                  "truncated": bool(step.meta and step.meta.truncated),
                  "calls_remaining": self.session.remaining(),
                  "must_answer": self.must_answer})

    def _refuse(self, action: ToolCall) -> StepResult:
        """A tool call after the budget is spent: refused, not executed.

        Recorded as a step so the refusal is visible in the trail rather than being
        a silent no-op, and counted so a driver that ignores ``must_answer`` cannot
        spin here forever — after :data:`MAX_REFUSALS` the episode ends unanswered,
        which is a real (bad) outcome rather than a hang.
        """
        self.refusals += 1
        msg = ("tool budget spent — no more tool calls. Give your final answer now, "
               "from the observations you already have.")
        step = _error_step(len(self.trail), action.thought, action.tool, action.args, msg,
                           reasoning=getattr(action, "reasoning", ""))
        self.trail.append(step)
        if self.refusals >= MAX_REFUSALS:
            return self._terminate("budget")
        return StepResult(observation=step.observation, reward=0.0, done=False,
                          info={"step": step.step, "error": msg, "granularity": "",
                                "truncated": False, "calls_remaining": 0,
                                "must_answer": True})

    def close(self, reason: str = "max_turns",
              note: Optional[Dict[str, Any]] = None) -> StepResult:
        """End an episode that produced no answer (the driver gave up, or the
        model returned a turn with neither a call nor content).

        ``note`` is what the model's last turn actually returned — finish
        reason, token count, raw content — so an empty turn leaves a record on
        the rollout (``stats.empty_turn``) instead of a bare ``no_answer``."""
        if self.done:
            return StepResult({}, 0.0, True, {"stop_reason": self.stop_reason})
        self.empty_turn = note
        return self._terminate(reason)

    # -- terminal ------------------------------------------------------------ #

    def _finish(self, action: Finish) -> StepResult:
        self.answer = action.answer or ""
        self.final_reasoning = action.reasoning or ""
        self.stop_reason = "answer" if self.answer.strip() else "no_answer"
        self.done = True
        reward = 0.0
        if self.reward_fn is not None and self.answer.strip():
            # A judge failure must not silently pay: let it raise here rather than
            # default to a middling score, which would reward every rollout equally
            # while looking like a plateau.
            reward = float(self.reward_fn(self, self.answer))
        return StepResult({}, reward, True,
                          {"stop_reason": self.stop_reason,
                           "n_tool_calls": self.session.tool_calls_made})

    def _terminate(self, reason: str) -> StepResult:
        self.stop_reason, self.done = reason, True
        return StepResult({}, 0.0, True,
                          {"stop_reason": reason,
                           "n_tool_calls": self.session.tool_calls_made})

    # -- what the episode produced ------------------------------------------- #

    def rollout_record(self, extra_stats: Optional[Dict[str, Any]] = None) -> Rollout:
        """The episode as a :class:`~lfvqa.experiments.schemas.Rollout`.

        Same shape as a gold trail, which is the interoperability invariant that
        lets SFT, process metrics and RL read one object.
        """
        if self.task is None or self.session is None:
            raise EnvClosed("no episode has been run")
        stats: Dict[str, Any] = {
            "n_steps": len(self.trail),
            "n_tool_calls": self.session.tool_calls_made,
            "browse_calls": self.session.browse_calls_made,
            "stop_reason": self.stop_reason or "max_turns",
            "n_errors": sum(1 for s in self.trail if s.error),
            "refusals": self.refusals,
            "granularities": sorted({s.meta.granularity for s in self.trail if s.meta}),
            "final_reasoning": self.final_reasoning,
            "reasoning_chars": sum(len(s.reasoning or "") for s in self.trail),
            "sources": sorted({s.meta.source for s in self.trail if s.meta}),
        }
        if getattr(self, "empty_turn", None):
            stats["empty_turn"] = self.empty_turn
        stats.update(extra_stats or {})
        return Rollout(example_id=self.task.example_id, film_id=self.task.film_id,
                       question=self.task.question, answer=self.answer,
                       trail=list(self.trail), stats=stats)


def _error_step(idx: int, thought: str, tool_name: str, args: dict, err: str,
                reasoning: str = "") -> Step:
    """A failed call, recorded as a step.

    The *attempted* tool name is preserved: a known tool keeps its name, an unknown
    one becomes ``ToolName.invalid`` with the attempted name folded into the error
    (CRITIQUE D5). Mislabeling it would corrupt the tool-call metrics, which are
    computed by name.
    """
    known = tool_name in ToolName._value2member_map_
    tool = ToolName(tool_name) if known else ToolName.invalid
    msg = err if known else f"unknown tool {tool_name!r}: {err}"
    return Step(step=idx, thought=thought, reasoning=reasoning, tool=tool, args=args,
                observation={"error": msg}, error=msg)


# --------------------------------------------------------------------------- #
# construction
# --------------------------------------------------------------------------- #

def make_router(
    gran: str = "fast",
    gran_overrides: Optional[Sequence[str]] = None,
    spec=None,
    tools: Optional[Sequence[str]] = None,
    use_cache: bool = True,
    tool_model: str = "",
    tool_base_url: Optional[str] = None,
    index_root=None,
) -> ToolRouter:
    """A router over one :class:`~lfvqa.experiments.tools.host.ToolHost`.

    ``gran`` names the default granularity; ``gran_overrides`` moves individual
    tools off it (``["find_clips=fast"]``) — the ablation idiom. Build this
    **once per sweep** and share it: sources load lazily per film and the router
    holds no per-rollout state (CRITIQUE D8), so one router serves any number of
    concurrent episodes.
    """
    from lfvqa.experiments.tools.host import ToolHost
    from lfvqa.experiments.tools.spec import parse_granularity

    names = [t.value for t in ToolName if t is not ToolName.invalid]
    gran_map = parse_granularity(gran, list(gran_overrides or []), names)
    host = ToolHost(gran_map, spec=spec, tool_model=tool_model,
                    tool_base_url=tool_base_url, index_root=index_root)
    return ToolRouter(tools=build_tools(host, enabled=list(tools) if tools else None),
                      use_cache=use_cache)


def make_env(
    gran: str = "fast",
    gran_overrides: Optional[Sequence[str]] = None,
    spec=None,
    tools: Optional[Sequence[str]] = None,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    use_cache: bool = True,
    reward_fn: Optional[Callable[["VideoQAEnv", str], float]] = None,
    router: Optional[ToolRouter] = None,
    tool_model: str = "",
    tool_base_url: Optional[str] = None,
) -> VideoQAEnv:
    """One environment. Pass ``router`` to reuse an already-loaded host."""
    router = router or make_router(gran, gran_overrides, spec=spec, tools=tools,
                                   use_cache=use_cache, tool_model=tool_model,
                                   tool_base_url=tool_base_url)
    return VideoQAEnv(router=router, max_tool_calls=max_tool_calls, reward_fn=reward_fn)
