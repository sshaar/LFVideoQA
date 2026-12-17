"""The main-model client: turns the Qwen3.5 orchestrator into a tool-calling agent.

One client, native OpenAI function-calling (Qwen3.5 via vLLM): tool schemas go in
the ``tools=[...]`` field and replies carry structured ``tool_calls``. It owns how
the running history is formatted into messages (via :mod:`lfvqa.experiments.agent.messages`, the
same builder training uses) and how the reply is parsed into an :class:`AgentTurn`.
The agent loop stays identical regardless of the model behind the endpoint.

Thought convention (CRITIQUE D6): the replayed ``thought`` is the model's *content*
summary (capped), not its native reasoning. Native reasoning is sampled at
generation time and kept on the turn for telemetry, but is **never replayed** into
later turns — replaying prior-turn reasoning as assistant content is a distribution
the base model never saw.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace as _replace
from typing import List, Optional, Tuple

import re

from lfvqa.experiments.agent.messages import COMPACT_AFTER_STEPS, cap_thought, trail_to_messages
from lfvqa.experiments.agent.model import GenerationParams, MainModel
from lfvqa.common.logging import get_logger
from lfvqa.experiments.schemas import Step

log = get_logger("lfvqa.experiments.agent.client")

#: Markup that belongs to the *protocol*, not to what the model said. It reaches
#: ``content`` whenever the server is not separating it for us: a think block when
#: vLLM runs without ``--reasoning-parser``, and a ``<tool_call>`` block whenever
#: no tools were sent (so no tool parser ran) but the model tried to call one
#: anyway — which is exactly the situation on the forced final turn.
_THINK = re.compile(r"<think>.*?</think>|^.*?</think>", re.S)
_TOOL_XML = re.compile(r"<tool_call>.*?(?:</tool_call>|\Z)", re.S)


def split_reasoning(text: str) -> tuple:
    """``(prose, reasoning)`` — what the model said vs. what it thought.

    Qwen3.6 closes a think block it never opened: its content arrives as
    ``<reasoning...></think>\n\nprose``, because the chat template emits the
    opening ``<think>`` itself. :func:`clean_content` therefore strips a leading
    run up to ``</think>`` — correct for the replayed history, but it was
    DISCARDING the reasoning entirely, so 198 tokens of "here is why I am
    calling this tool" were generated every turn and kept nowhere. Measured on a
    gold sample: 4 of 84 steps had any thought at all, and all four were "...".

    The reasoning is returned so a trail can RECORD it; it is still never
    replayed into later turns (D6).
    """
    text = text or ""
    m = _THINK.search(text)
    reasoning = ""
    if m:
        block = m.group(0)
        reasoning = block[len("<think>"):] if block.startswith("<think>") else block
        if reasoning.endswith("</think>"):
            reasoning = reasoning[: -len("</think>")]
    return clean_content(text), reasoning.strip()


def clean_content(text: str) -> str:
    """Model prose, with protocol markup removed.

    Without this a rollout's ANSWER can be the tail of a reasoning block followed
    by a half-emitted tool call, recorded verbatim and graded as though the model
    had answered — which is what the first full sweep was producing. Stripping
    here rather than only at the server means the answer is clean regardless of
    which flags the endpoint happens to be running.
    """
    text = _THINK.sub("", text or "", count=1)
    return _TOOL_XML.sub("", text).strip()


@dataclass
class AgentTurn:
    """One model turn, normalized for the loop."""
    thought: str = ""                 # capped content summary (replayed)
    reasoning: str = ""               # raw native CoT (telemetry only, not replayed)
    final_answer: Optional[str] = None
    # (tool_name, args_dict) pairs the model asked to run this turn.
    calls: List[Tuple[str, dict]] = field(default_factory=list)
    #: What the server actually returned, kept so an EMPTY turn (no call, no
    #: content) can be explained after the fact instead of closing the episode
    #: as a bare ``no_answer``. Never replayed.
    finish_reason: str = ""
    completion_tokens: int = 0
    raw_content: str = ""
    #: Set on a forced final turn that had to be re-asked: why the first reply
    #: was not an answer ("tool_call" / "cut_reasoning" / "empty").
    final_retry: str = ""

    def empty_turn_note(self) -> dict:
        """Why this turn produced nothing — recorded on the rollout by the loop."""
        return {"finish_reason": self.finish_reason,
                "completion_tokens": self.completion_tokens,
                "reasoning_chars": len(self.reasoning or ""),
                "raw_content": (self.raw_content or "")[:2000]}

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


class OpenAIToolsClient:
    def __init__(self, transport: Optional[MainModel] = None,
                 params: Optional[GenerationParams] = None) -> None:
        self.transport = transport or MainModel()
        self.params = params or GenerationParams()

    @property
    def model(self) -> str:
        return self.transport.model

    @property
    def base_url(self) -> str:
        return self.transport.base_url

    def step(self, system: str, film_id: str, question: str,
             history: List[Step], tool_schemas: List[dict],
             budget_cap: Optional[int] = None) -> AgentTurn:
        messages = trail_to_messages(system, film_id, question, history,
                                     args_as_dict=False, budget_cap=budget_cap,
                                     compact_after=COMPACT_AFTER_STEPS)
        res = self.transport.chat(messages, tools=tool_schemas, params=self.params)
        content, stripped = split_reasoning(res.content)
        # A server running --reasoning-parser separates it for us; without one it
        # arrives inline and `stripped` is where it lands. Prefer the explicit
        # channel, fall back to what we parsed out.
        reasoning = res.reasoning or stripped
        thought = cap_thought(content)
        if res.tool_calls:
            calls: List[Tuple[str, dict]] = []
            for tc in res.tool_calls:
                try:
                    args = json.loads(tc["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append((tc["name"], args))
            return AgentTurn(thought=thought, reasoning=reasoning, calls=calls,
                             finish_reason=res.finish_reason,
                             completion_tokens=res.completion_tokens,
                             raw_content=res.content)
        # Only treat this as the final answer if there is actual content. With
        # thinking mode on, a turn can be reasoning-only (empty content); routing
        # that to the loop's no-answer path avoids silently answering "" and avoids
        # surfacing raw reasoning as the answer (D6).
        return AgentTurn(thought=thought, reasoning=reasoning,
                         final_answer=content or None,
                         finish_reason=res.finish_reason,
                         completion_tokens=res.completion_tokens,
                         raw_content=res.content)

    def final_answer(self, system: str, film_id: str, question: str,
                     history: List[Step], budget_cap: Optional[int] = None) -> AgentTurn:
        """Ask for the answer, with no tools and an explicit instruction.

        Removing the schemas is not enough on its own. The system prompt is still
        an inventory of tools and the history is still a run of tool calls, so the
        model keeps emitting ``<tool_call>`` XML — and with no tools sent, no tool
        parser runs and that XML lands in ``content``. Saying so in words is what
        actually turns the turn into prose; :func:`clean_content` is the backstop
        for when it does not.
        """
        messages = trail_to_messages(system, film_id, question, history,
                                     args_as_dict=False, budget_cap=budget_cap,
                                     compact_after=COMPACT_AFTER_STEPS)
        messages.append({"role": "user", "content": FINAL_TURN})
        # The final turn is where the thinking runs longest — after a failed
        # hunt the model re-litigates the whole trail — so it gets twice the
        # per-turn cap. Measured 2026-09-10 on a 16-step trail: 3 of 10 replies
        # ran past 4096 tokens.
        params = self.params
        if params.max_tokens is not None:
            params = _replace(params, max_tokens=params.max_tokens * 2)
        res = self.transport.chat(messages, tools=None, params=params)
        turn, why = self._final_turn(res)
        if why:
            # Not an answer. One retry, thinking OFF where the endpoint has the
            # switch: a non-thinking turn writes prose from the evidence instead
            # of a fourth pass over it, and cannot leave a think block open.
            # The nudge names what came back so the model does not repeat it.
            messages.append({"role": "user", "content": FINAL_RETRY[why]})
            again = (GenerationParams.instruct() if params.enable_thinking is not None
                     else params)
            if params.max_tokens is not None:
                again = _replace(again, max_tokens=params.max_tokens)
            res2 = self.transport.chat(messages, tools=None, params=again)
            turn2, _why2 = self._final_turn(res2)
            turn2.final_retry = why
            # keep the first attempt's reasoning: it is the trail's record of
            # what the model thought before it was re-asked.
            turn2.reasoning = turn.reasoning or turn2.reasoning
            return turn2
        return turn

    def compact_answer(self, question: str, draft: str) -> str:
        """The draft as three to five plain sentences; the draft itself if the
        pass returns nothing usable (an empty reply, or a reply that is only
        markup), so a compaction failure never costs the answer."""
        if not (draft or "").strip():
            return draft
        messages = [{"role": "system", "content": COMPACT_SYSTEM},
                    {"role": "user", "content": COMPACT_USER.format(
                        question=question, draft=draft.strip())}]
        params = GenerationParams.instruct()
        if self.params.max_tokens is not None:
            params = _replace(params, max_tokens=min(1024, self.params.max_tokens))
        res = self.transport.chat(messages, tools=None, params=params)
        content, _ = split_reasoning(res.content)
        return content.strip() or draft

    @staticmethod
    def _final_turn(res) -> tuple:
        """``(AgentTurn, why_not_an_answer)`` for a forced final reply.

        Three shapes are not answers, and each looked like something else on the
        first gold smoke (2026-09-10, forced final of a 16-step trail, 10 samples):
        a ``<tool_call>`` sent despite the instruction (4/10 — stripped to "" and
        recorded as no_answer), a think block that hit the token cap before
        ``</think>`` (3/10 — the whole block would have been recorded as a
        16k-char ANSWER, since without the closing tag nothing marks it as
        reasoning), and a bare empty reply.
        """
        raw = res.content or ""
        content, stripped = split_reasoning(raw)
        reasoning = res.reasoning or stripped
        why = ""
        if res.finish_reason == "length" and "</think>" not in raw and not res.reasoning:
            why, reasoning, content = "cut_reasoning", raw.strip(), ""
        elif not content and "<tool_call>" in raw:
            why = "tool_call"
        elif not content:
            why = "empty"
        return AgentTurn(thought=cap_thought(content), reasoning=reasoning,
                         final_answer=content or None,
                         finish_reason=res.finish_reason,
                         completion_tokens=res.completion_tokens,
                         raw_content=raw), why


#: The forced final turn. Deliberately says what to do with a *failed* search, so
#: the model states what it could not establish rather than inventing it — the
#: dominant failure mode measured on the text baseline was fabricated specifics.
#: The compaction pass (2026-09-10, user decision). The agent's final reply is a
#: long evidence report — it cites lines and times because that is what the
#: loop rewards — and the gold answers it is graded against are three or four
#: declarative sentences. So the report stays on the rollout as ``long_answer``
#: and a second, thinking-off turn with NO trail in front of it rewrites the
#: report into the answer. It sees only the question and the draft, so it can
#: drop but never add.
COMPACT_SYSTEM = (
    "You turn a draft answer about a film into its final form. Keep the claims "
    "the draft makes about what characters know, believe, learn, do or say; add "
    "nothing that is not in it. Remove everything that is there as proof rather "
    "than as answer: timestamps, quotations, and phrases such as 'this shows', "
    "'this reveals', 'demonstrating that', 'the dialogue confirms'. Never mention "
    "a text, transcript, draft, tool, observation or search — write as someone "
    "who watched the film. Three to five short declarative sentences, at most "
    "90 words in total, in the order events happen, naming characters by name. "
    "If the draft says something could not be established, write one short "
    "sentence of the form 'The film does not show ...'. No preamble, no "
    "headings, no bullet points, no closing summary sentence."
)
COMPACT_USER = "Question: {question}\n\nDraft answer:\n{draft}\n\nFinal answer:"

#: The one retry after a forced final reply that was not an answer, keyed by
#: what came back. Says what happened so the model does not do it again.
FINAL_RETRY = {
    "tool_call": ("That was a tool call. No tool can run now — the budget is spent "
                  "and none are available. Answer the question in prose, from the "
                  "observations above, right now."),
    "cut_reasoning": ("That reply was reasoning that never reached an answer. Do not "
                      "reason further. State the answer in prose, from the "
                      "observations above, right now."),
    "empty": ("That reply was empty. Answer the question in prose, from the "
              "observations above, right now."),
}

FINAL_TURN = (
    "Your tool-call budget is spent. Do NOT call any tool — none are available "
    "now. Write your final answer to the question, in the Answer format from your "
    "instructions: the answer first, then one short paragraph of what was said or "
    "done that shows it, plain prose, about the film and not about your search. "
    "Use only what the observations above actually established; if something "
    "was not established, say so in one sentence at the end instead of guessing."
)
