"""Convert gold trails into SFT chat records (think + tool-use).

A trail becomes a multi-turn conversation built by the **same** code the agent
uses at inference (:func:`lfvqa.experiments.agent.messages.trail_to_messages`), so the model is
fine-tuned on exactly the prompt shape it will see at rollout time:

    system     -> agent system prompt (prompts/system.txt + the live tool list)
    user       -> FILM + QUESTION
    (assistant {thought, tool_call}  ->  tool {observation})*   # one pair per step
    assistant  -> final gold answer

The assistant tool-call turns carry the step's ``thought`` as content (the think
tokens) so the model learns to reason before acting. ``tool_calls[*].arguments``
is a **dict** (the Qwen chat template needs a mapping, not a JSON string).

Each record carries the OpenAI ``tools`` schema list so the tokenizer chat
template renders the same ``<tools>`` inventory the agent is served at inference.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Tuple

from lfvqa.experiments.agent.messages import COMPACT_AFTER_STEPS, render_system_prompt, trail_to_messages
from lfvqa.experiments.agent.session import DEFAULT_MAX_TOOL_CALLS
from lfvqa.experiments.schemas import QAExample


@lru_cache(maxsize=1)
def _system_and_tools() -> Tuple[str, Tuple[dict, ...]]:
    """The agent system prompt + OpenAI tool schemas (cached; built offline —
    constructing the router loads no film sources)."""
    from lfvqa.experiments.env import make_router

    router = make_router()
    return render_system_prompt(router.tools), tuple(router.openai_tools())


def example_to_messages(ex: QAExample) -> List[Dict[str, Any]]:
    system, _ = _system_and_tools()
    # Same budget line + observation compaction the loop renders at inference, so
    # the training prompt is byte-identical to the rollout prompt (Invariant 2).
    return trail_to_messages(
        system, ex.film_id, ex.question, ex.trail,
        final_answer=ex.final_answer, args_as_dict=True,
        budget_cap=DEFAULT_MAX_TOOL_CALLS, compact_after=COMPACT_AFTER_STEPS,
    )


def build_sft_records(examples: List[QAExample]) -> List[Dict[str, Any]]:
    """One ``{messages, tools, id}`` record per QA example (ready for SFTTrainer)."""
    _, tools = _system_and_tools()
    tools_list = list(tools)
    return [{"messages": example_to_messages(ex), "tools": tools_list, "id": ex.id}
            for ex in examples]
