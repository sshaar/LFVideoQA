"""SFT record construction: train/inference parity + grounding + budget/compaction.

These guard the properties the Qwen chat template and assistant-only masking
depend on (verified end-to-end in the SFT smoke run), plus the D5/D6/II.3
rendering policies, without needing a GPU or a model download. The dataset is the
v2-inventory fixture (the shipped sinners data is regenerated in Phase 3)."""
from lfvqa.experiments.agent.messages import (THOUGHT_CHAR_CAP, render_system_prompt,
                                 trail_to_messages)
from lfvqa.experiments.data.convert import build_sft_records
from lfvqa.experiments.env import make_router
from lfvqa.experiments.schemas import Step, ToolName


def test_records_have_messages_and_tools(v2_examples):
    recs = build_sft_records(v2_examples)
    assert recs
    # The rendered tool inventory is exactly what the agent would be served at
    # inference (Invariant 2). Mid-reimplementation that is the implemented
    # subset; it grows back to the full six as each tool lands.
    served = {t.value for t in make_router().tools}
    for r in recs:
        assert set(r) >= {"messages", "tools", "id"}
        assert {t["function"]["name"] for t in r["tools"]} == served
        assert r["messages"][0]["role"] == "system"
        assert r["messages"][-1]["role"] == "assistant"    # final answer turn


def test_tool_call_arguments_are_dicts_not_strings(v2_examples):
    # the Qwen template does ``arguments|items`` -> a JSON string would crash it
    for r in build_sft_records(v2_examples):
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                assert isinstance(tc["function"]["arguments"], dict)


def test_training_system_prompt_matches_inference(v2_examples):
    recs = build_sft_records(v2_examples)
    infer_system = render_system_prompt(make_router().tools)
    assert recs[0]["messages"][0]["content"] == infer_system


# --- budget line (D5): re-rendered from the charged prefix -------------------

def test_budget_line_counts_down_by_position():
    steps = [Step(step=0, tool=ToolName.find_clips, args={"query": "q"}, observation={"results": []}),
             Step(step=1, tool=ToolName.vqa, args={"t_start": 0, "t_end": 5, "question": "?"},
                  observation={"text": "hi"})]
    msgs = trail_to_messages("sys", "film", "q", steps, final_answer="ans",
                             args_as_dict=True, budget_cap=16, compact_after=4)
    # [0]system [1]user [2]asst [3]tool0 [4]asst [5]tool1 [6]final
    assert msgs[1]["content"].endswith("BUDGET: you may make 16 more tool calls.")
    assert msgs[3]["content"].endswith("BUDGET: you may make 15 more tool calls.")
    assert msgs[5]["content"].endswith("BUDGET: you may make 14 more tool calls.")


def test_budget_line_counts_failed_calls_too():
    # Must mirror RolloutSession.record_call/record_error, or the BUDGET line the
    # model reads disagrees with the refusals the env enforces.
    steps = [Step(step=0, tool=ToolName.find_clips, args={"query": "q"}, observation={"results": []}),
             Step(step=1, tool=ToolName.vqa, args={"t_start": 0},
                  observation={"error": "invalid"}, error="invalid")]
    msgs = trail_to_messages("sys", "film", "q", steps, budget_cap=16, compact_after=4)
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert tool_msgs[0]["content"].endswith("15 more tool calls.")   # charged call
    assert tool_msgs[1]["content"].endswith("14 more tool calls.")   # failed call charges


# --- observation compaction (II.3): only the last K stay full ----------------

def test_old_observations_are_compacted():
    steps = [Step(step=i, tool=ToolName.find_clips, args={"query": f"q{i}"},
                  observation={"results": [{"t_start": i * 10.0, "t_end": i * 10 + 5.0, "score": 0.5}]})
             for i in range(6)]
    msgs = trail_to_messages("sys", "f", "q", steps, compact_after=4)
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert "1 clips" in tool_msgs[0]["content"]        # step 0 digested
    assert '"results"' not in tool_msgs[0]["content"]
    assert '"results"' in tool_msgs[5]["content"]      # step 5 (within last K) full


# --- thought cap (D6) --------------------------------------------------------

def test_thought_is_capped_on_render():
    step = Step(step=0, tool=ToolName.find_clips, thought="x" * 1000,
                args={"query": "q"},
                observation={"results": []})
    msgs = trail_to_messages("sys", "f", "q", [step], args_as_dict=True)
    content = msgs[2]["content"]
    assert len(content) <= THOUGHT_CHAR_CAP + 1 and content.endswith("…")


def test_compaction_is_off_by_default_so_the_answer_turn_sees_everything():
    # At 4, the answer turn of a 16-call rollout saw a median 20% of its
    # observation bytes and 66% of its dialogue as one-line digests.
    from lfvqa.experiments.agent.messages import COMPACT_AFTER_STEPS, trail_to_messages
    from lfvqa.experiments.schemas import Step, ToolName
    assert COMPACT_AFTER_STEPS is None
    steps = [Step(step=i, tool=ToolName.transcribe, args={"t_start": i, "t_end": i + 1},
                  observation={"span": {"t_start": i, "t_end": i + 1},
                               "dialogue": [{"t": i, "utterance": f"line {i}"}]})
             for i in range(12)]
    msgs = trail_to_messages("sys", "f", "q", steps, budget_cap=16,
                             compact_after=COMPACT_AFTER_STEPS)
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert all(f"line {i}" in tool_msgs[i]["content"] for i in range(12))


def test_system_prompt_states_every_hard_limit_from_the_constants():
    # The limits block is generated from the tool modules' constants, so a cap
    # change in a validator shows up in the prompt without anyone editing prose.
    from lfvqa.experiments.tools import transcribe, vqa, character_presence
    from lfvqa.experiments.agent.session import MAX_BROWSE_CALLS
    system = render_system_prompt(make_router().tools)
    assert "Hard limits" in system and "{{LIMITS}}" not in system
    assert f"<= {transcribe.MAX_SPAN_S:.0f}s" in system
    assert f"<= {vqa.MAX_SPAN_S:.0f}s" in system
    assert f"<= {character_presence.MAX_WINDOW_S:.0f}s" in system
    assert f"at most {MAX_BROWSE_CALLS} calls per question" in system
    assert f"at most {transcribe.MAX_LINES} lines" in system
