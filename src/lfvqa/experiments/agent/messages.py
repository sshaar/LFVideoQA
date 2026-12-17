"""The single source of truth for how a trail becomes a chat conversation.

Both training (``data.convert``) and inference (``agent.client``) build messages
here, so the prompt the model is fine-tuned on is byte-identical to the prompt it
sees at rollout time (Invariant 2). Three rendering policies live here so they
apply identically on both sides:

* **Budget** (CRITIQUE D5): the point the model reads before each decision ends
  with ``BUDGET: you may make N more tool calls.`` — a pure function of the trail
  prefix (``budget_cap`` minus the steps so far; every executed or failed call
  charges, mirroring ``RolloutSession``), so training and inference agree at
  every turn.
* **Thought cap** (CRITIQUE D6): each step's replayed ``thought`` is a short
  summary (native reasoning tokens are sampled at rollout but never replayed);
  capped here so the cap is shared.
* **Observation compaction** (REFACTOR_PLAN II.3): observations older than the
  last ``compact_after`` steps are rendered as a one-line digest. Off by
  default (see :data:`COMPACT_AFTER_STEPS`); available for budgets whose full
  trail would not fit the context window.

The only difference between train and inference rendering is the encoding of
tool-call ``arguments`` (``args_as_dict``): the OpenAI API wants a JSON string, the
Qwen chat template wants a dict; the rendered text is identical either way.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lfvqa.experiments.schemas import Step, ToolName

_PROMPTS = Path(__file__).parent / "prompts"

#: Replay only the last N observations in full; older ones become one-line
#: digests. ``None`` disables compaction, which is the default since
#: 2026-09-09: at 4, the answer turn of a 16-call rollout could still read a
#: median 20% of its observation bytes, and 66% of the dialogue it had fetched
#: was already a one-line digest ("14 lines 600-700s") — the answers were
#: evidence reports because the evidence was gone. Sixteen full observations
#: are ~20k tokens, well inside the 131k window, and a stable prefix is what
#: the server's prefix cache wants; compaction re-rendered old turns every
#: step and defeated it. Set a number for budgets that outgrow the window.
COMPACT_AFTER_STEPS = None

#: cap on a replayed per-step thought (~120 tokens ≈ 600 chars). The final answer
#: is governed by a separate answer-length policy, not this cap.
THOUGHT_CHAR_CAP = 600

#: appended to a rendered observation whose caps dropped content. List caps pop
#: from the END, so what is missing is always the tail of the window.
TRUNCATION_NOTE = " [truncated: the span holds more than shown; the tail was dropped — narrow the window or continue past the last item shown]"


def render_limits(tools: Dict[ToolName, Any]) -> str:
    """One line per enabled tool naming every hard limit, read from the tool
    modules' own constants so the prompt can never drift from the validator.

    Added 2026-09-10: the limits were scattered through prose and the tool
    descriptions, and on the first fast smoke 14 of 107 transcribe calls and 3
    browse calls were still refused for exceeding a cap the prompt had stated
    once, in passing. A refused call costs a budget unit and returns nothing.
    """
    from lfvqa.experiments.agent.session import MAX_BROWSE_CALLS
    from lfvqa.experiments.tools import (browse_timeline, character_presence,
                                       find_clips, subtitle_search, transcribe, vqa)
    per_tool = {
        ToolName.browse_timeline: (
            f"at most {MAX_BROWSE_CALLS} calls per question; returns at most "
            f"{browse_timeline.MAX_SEGMENTS} segments, so zoom by re-calling on a sub-window"),
        ToolName.find_clips: (
            f"k <= {find_clips.MAX_HITS}; query <= {find_clips.MAX_QUERY_WORDS} words; "
            f"ONE in_range window"),
        ToolName.subtitle_search: (
            f"query <= {subtitle_search.MAX_QUERY_WORDS} words, lexical; at most "
            f"{subtitle_search.MAX_HITS} hits; ONE in_range window"),
        ToolName.transcribe: (
            f"t_end - t_start <= {transcribe.MAX_SPAN_S:.0f}s (best <= "
            f"{transcribe.PREFER_SPAN_S:.0f}s) — a browse segment can be longer than "
            f"that, so split it; at most {transcribe.MAX_LINES} lines per call, then "
            f"continue from next_t"),
        ToolName.character_presence: (
            f"EXACTLY ONE of name / (t_start, t_end); a window must be <= "
            f"{character_presence.MAX_WINDOW_S:.0f}s; a name must be one of the "
            f"film's known characters, written in full"),
        ToolName.vqa: (
            f"t_end - t_start <= {vqa.MAX_SPAN_S:.0f}s; narrow with find_clips, "
            f"subtitle_search or browse_timeline first"),
    }
    return "\n".join(f"- {t.value}: {per_tool[t]}" for t in tools if t in per_tool)


def render_system_prompt(tools: Dict[ToolName, Any]) -> str:
    """Fill the ``{{TOOL_LIST}}`` and ``{{LIMITS}}`` placeholders in
    prompts/system.txt from the live tool inventory (so the prose list always
    matches the enabled tools, and the stated limits match the validators)."""
    template = (_PROMPTS / "system.txt").read_text()
    lines = []
    for tool in tools.values():
        sig = tool.args_model.model_json_schema().get("properties", {})
        lines.append(f"- {tool.name.value}({', '.join(sig.keys())}): {tool.description}")
    return (template.replace("{{TOOL_LIST}}", "\n".join(lines))
                    .replace("{{LIMITS}}", render_limits(tools)))


def cap_thought(text: str) -> str:
    text = text or ""
    if len(text) <= THOUGHT_CHAR_CAP:
        return text
    return text[:THOUGHT_CHAR_CAP].rstrip() + "…"


def _range_str(obs_list: Sequence[dict], a: str = "t_start", b: str = "t_end") -> str:
    if not obs_list:
        return ""
    lo = min(r.get(a, 0) for r in obs_list)
    hi = max(r.get(b, r.get(a, 0)) for r in obs_list)
    return f" {lo:.0f}–{hi:.0f}s"


def digest_observation(step: Step) -> str:
    """A one-line digest of a step's observation, for compacted context."""
    if step.error:
        return f"error: {step.error}"
    obs = step.observation or {}
    t = step.tool
    if t == ToolName.find_clips:
        r = obs.get("results", [])
        return f"{len(r)} clips{_range_str(r)}"
    if t == ToolName.subtitle_search:
        return f"{len(obs.get('hits', []))} hits{_range_str(obs.get('hits', []), 't', 't_end')}"
    if t == ToolName.transcribe:
        sp = obs.get("span") or {}
        where = (f" {sp['t_start']:.0f}-{sp['t_end']:.0f}s"
                 if "t_start" in sp and "t_end" in sp else "")
        return f"{len(obs.get('dialogue', []))} lines{where}"
    if t == ToolName.browse_timeline:
        # The span matters more than the count once compacted: an agent that forgets
        # WHERE it has already looked re-browses the same stretch.
        sp = obs.get("span") or {}
        where = (f" {sp['t_start']:.0f}-{sp['t_end']:.0f}s"
                 if "t_start" in sp and "t_end" in sp else "")
        return f"{len(obs.get('segments', []))} segments{where}"
    if t == ToolName.character_presence:
        if obs.get("ranges") is not None:
            return f"{len(obs.get('ranges') or [])} ranges"
        return f"{len(obs.get('faces') or [])} faces"
    if t == ToolName.vqa:
        txt = (obs.get("text") or "").replace("\n", " ")
        return f'"{txt[:80]}"'
    return json.dumps(obs)[:120]


def charges_budget(step: Step) -> bool:
    """Whether this step consumed a unit of the tool-call budget when it ran.

    Must mirror ``RolloutSession.record_call``/``record_error`` exactly: every
    executed or failed call charges. (The old ``note_belief`` exemption left
    with the tool.) If this drifts from the session, the BUDGET line the model
    reads disagrees with the refusals the env enforces.
    """
    return True


def _budget_suffix(budget_cap: Optional[int], calls_so_far: int) -> str:
    if budget_cap is None:
        return ""
    return f"\n\nBUDGET: you may make {max(0, budget_cap - calls_so_far)} more tool calls."


def _assistant_turn(thought: str, tool: str, args: Dict[str, Any], call_id: str,
                    args_as_dict: bool) -> Dict[str, Any]:
    return {
        "role": "assistant",
        "content": cap_thought(thought),
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": tool, "arguments": args if args_as_dict else json.dumps(args)},
        }],
    }


def trail_to_messages(
    system: str,
    film_id: str,
    question: str,
    steps: Sequence[Step],
    final_answer: Optional[str] = None,
    args_as_dict: bool = False,
    budget_cap: Optional[int] = None,
    compact_after: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """system + user(FILM/QUESTION) + (assistant tool_call, tool observation)* [+ final answer].

    ``budget_cap``/``compact_after`` opt into the budget line and observation
    compaction; the loop and the SFT converter pass the same values so the two
    renderings stay byte-identical (Invariant 2)."""
    n = len(steps)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user",
         "content": f"FILM: {film_id}\nQUESTION: {question}" + _budget_suffix(budget_cap, 0)},
    ]
    charged = 0
    for i, st in enumerate(steps):
        call_id = f"call_{i}"
        messages.append(_assistant_turn(st.thought, st.tool.value, st.args, call_id, args_as_dict))
        compact = compact_after is not None and i < n - compact_after
        content = digest_observation(st) if compact else json.dumps(st.observation)
        # A truncated observation must SAY so (issue 5: 65% of transcribe calls
        # were silently cut and the flag lived only in ObsMeta, which the model
        # never sees — so the policy read half a window and concluded the rest
        # was silence). Rendered on both the train and inference side by
        # construction, since both build messages here (Invariant 2).
        if not compact and st.meta is not None and st.meta.truncated:
            content += TRUNCATION_NOTE
        if charges_budget(st):
            charged += 1
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": st.tool.value,
            "content": content + _budget_suffix(budget_cap, charged),
        })
    if final_answer is not None:
        messages.append({"role": "assistant", "content": final_answer})
    return messages
