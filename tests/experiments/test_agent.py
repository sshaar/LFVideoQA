"""Agent client/loop: thought convention (D6), budget enforcement (D5), and
error-step labeling (D5)."""
from lfvqa.experiments.agent.client import COMPACT_SYSTEM, FINAL_TURN, AgentTurn, OpenAIToolsClient
from lfvqa.experiments.agent.loop import VideoAgent
from lfvqa.experiments.agent.model import GenerationParams, ChatResult
from lfvqa.experiments.schemas import ToolName
from lfvqa.experiments.tools.registry import build_tools
from lfvqa.experiments.tools.router import ToolRouter


class _FakeHost:
    def implemented(self, tool):
        return True

    def provenance(self, tool, film_id):
        return "fast", "fake", "m", "v1"

    def handle(self, tool, film_id, args):
        return {"text": "a chair"} if tool == ToolName.vqa else {}


def _fake_router(enabled=None):
    return ToolRouter(tools=build_tools(_FakeHost(), enabled=enabled),
                      use_cache=False)


class _FakeTransport:
    model = "fake"
    base_url = "http://x/v1"

    def __init__(self, result):
        self._r = result

    def chat(self, messages, tools=None, params=None):
        return self._r


class _ScriptedClient:
    """Returns preset AgentTurns in order (last one repeats)."""
    model = "fake"

    def __init__(self, turns):
        self.turns = list(turns)
        self.i = 0

    def step(self, *args, **kwargs):
        turn = self.turns[min(self.i, len(self.turns) - 1)]
        self.i += 1
        return turn

    def final_answer(self, *args, **kwargs):
        return self.step(*args, **kwargs)

    def compact_answer(self, question, draft):
        return draft


#: a failing vqa call (missing fields): the budget tests spend through the error
#: path, which charges just like a successful call.
_VQA_BAD = ("vqa", {"t_start": 0.0})


# --- thought convention (D6): thought is content, reasoning is not replayed ---

def test_content_turn_is_final():
    client = OpenAIToolsClient(transport=_FakeTransport(ChatResult(content="the answer", reasoning="r")))
    turn = client.step("sys", "film", "q", [], [])
    assert turn.is_final and turn.final_answer == "the answer"
    assert turn.thought == "the answer" and turn.reasoning == "r"


def test_reasoning_only_turn_is_not_final():
    # thinking-only reply (content empty, reasoning present): not a final answer,
    # thought is the (empty) content, raw reasoning is kept but not replayed.
    client = OpenAIToolsClient(transport=_FakeTransport(ChatResult(content="", reasoning="thinking")))
    turn = client.step("sys", "film", "q", [], [])
    assert not turn.is_final and turn.calls == []
    assert turn.thought == "" and turn.reasoning == "thinking"


def test_loop_reasoning_only_stops_no_answer():
    # a reasoning-only loop must NOT surface raw reasoning as the answer (D6).
    client = OpenAIToolsClient(transport=_FakeTransport(ChatResult(content="", reasoning="my reasoning")))
    roll = VideoAgent(client=client, router=_fake_router(),
                      max_steps=2).run("film", "q")
    assert roll.answer == "" and roll.stats["stop_reason"] == "no_answer"


def test_empty_turn_leaves_a_record_on_the_rollout():
    # Three of 26 rollouts on the 2026-09-10 gold smoke ended `no_answer` with
    # nothing on the trail to say what the server returned. The record is what
    # the transport saw: finish reason, token count, the raw content.
    res = ChatResult(content="<tool_call>garbage</tool_call>", reasoning="",
                     finish_reason="stop", completion_tokens=17)
    client = OpenAIToolsClient(transport=_FakeTransport(res))
    roll = VideoAgent(client=client, router=_fake_router(),
                      max_steps=2).run("film", "q")
    assert roll.stats["stop_reason"] == "no_answer"
    note = roll.stats["empty_turn"]
    assert note["finish_reason"] == "stop" and note["completion_tokens"] == 17
    assert "garbage" in note["raw_content"] and note["reasoning_chars"] == 0
    # An answered rollout carries no such record.
    ok = OpenAIToolsClient(transport=_FakeTransport(ChatResult(content="the answer")))
    assert "empty_turn" not in VideoAgent(client=ok, router=_fake_router(),
                                          max_steps=2).run("film", "q").stats


# --- budget enforced across multi-call turns (D5) ----------------------------

def test_budget_enforced_across_multi_call_turns():
    turn = AgentTurn(thought="t", calls=[_VQA_BAD] * 5)     # 5 charging calls in one turn
    roll = VideoAgent(client=_ScriptedClient([turn]), router=_fake_router(),
                      max_steps=3).run("film", "q")
    assert roll.stats["n_tool_calls"] == 3                  # capped mid-turn at the budget
    assert sum(s.tool == ToolName.vqa for s in roll.trail) == 3
    # A spent budget no longer ends the episode: the loop asks once more, with the
    # tools taken away. This client never answers, so the episode is `no_answer` —
    # a policy that would not answer, rather than one that was never asked.
    assert roll.stats["forced_answer"] and roll.stats["stop_reason"] == "no_answer"


def test_spent_budget_gets_one_toolless_turn_to_answer():
    # The fix for 0/4 answered on the first real sweep: the evidence is already
    # gathered, so the answer must be elicited rather than abandoned.
    turns = [AgentTurn(thought="t", calls=[_VQA_BAD]),
             AgentTurn(final_answer="what I found")]
    roll = VideoAgent(client=_ScriptedClient(turns), router=_fake_router(),
                      max_steps=1).run("film", "q")
    assert roll.answer == "what I found"
    assert roll.stats["stop_reason"] == "answer" and roll.stats["forced_answer"]


# --- error steps keep the attempted tool name (D5) ---------------------------

def test_unknown_tool_becomes_invalid_sentinel():
    turns = [AgentTurn(thought="t", calls=[("frobnicate", {})]),
             AgentTurn(final_answer="done")]
    roll = VideoAgent(client=_ScriptedClient(turns), router=_fake_router(),
                      max_steps=5).run("film", "q")
    err = roll.trail[0]
    assert err.tool == ToolName.invalid and "frobnicate" in err.error
    assert roll.answer == "done"


def test_known_tool_error_keeps_its_name():
    # a bad vqa span is a validation error; the step keeps tool=vqa (not invalid).
    bad = ("vqa", {"t_start": 0, "t_end": 500, "question": "?"})
    turns = [AgentTurn(thought="t", calls=[bad]), AgentTurn(final_answer="done")]
    roll = VideoAgent(client=_ScriptedClient(turns), router=_fake_router(),
                      max_steps=5).run("film", "q")
    err = roll.trail[0]
    assert err.tool == ToolName.vqa and err.error


# --- protocol markup must never become the answer ----------------------------

def test_think_block_is_stripped_from_content():
    # vLLM without --reasoning-parser leaves the whole block in content, and
    # cap_thought would then replay the model's raw reasoning into history (D6).
    from lfvqa.experiments.agent.client import clean_content

    assert clean_content("<think>weighing it up</think>The answer.") == "The answer."
    # an unclosed opening (max_tokens hit mid-block) still yields no prose
    assert clean_content("only reasoning, cut off") == "only reasoning, cut off"
    assert clean_content("tail of reasoning</think>\n\nThe answer.") == "The answer."


def test_unparsed_tool_call_xml_is_stripped_from_content():
    # On the forced final turn no tools are sent, so no tool parser runs and the
    # XML lands in content. Recorded verbatim it becomes an "answer" that is a
    # half-emitted function call — which is what the first full sweep produced.
    from lfvqa.experiments.agent.client import clean_content

    assert clean_content(
        "Here is what I found.\n<tool_call>\n<function=find_clips>\n<parameter=qu"
    ) == "Here is what I found."
    assert clean_content(
        "<tool_call><function=x></function></tool_call>") == ""


def test_a_turn_that_is_only_markup_is_not_a_final_answer():
    client = OpenAIToolsClient(
        transport=_FakeTransport(ChatResult(content="<think>hmm</think>")))
    assert not client.step("sys", "film", "q", [], []).is_final


# --- native reasoning is CAPTURED but never replayed (D6) ---------------------

def test_reasoning_is_split_out_not_discarded():
    # Qwen3.6 closes a think block it never opened, because the chat template
    # emits the opener. clean_content strips that run correctly for the replayed
    # history — but it used to throw the reasoning away, so 198 tokens of "why I
    # am calling this tool" were generated every turn and kept nowhere.
    from lfvqa.experiments.agent.client import split_reasoning

    prose, reasoning = split_reasoning(
        "I should search the dialogue first.\n</think>\n\nSearching now.")
    assert prose == "Searching now."
    assert reasoning == "I should search the dialogue first."

    prose, reasoning = split_reasoning("<think>weighing it up</think>The answer.")
    assert prose == "The answer." and reasoning == "weighing it up"

    assert split_reasoning("just prose") == ("just prose", "")


def test_reasoning_reaches_the_step_but_not_the_replayed_history():
    from lfvqa.experiments.agent.messages import trail_to_messages

    turns = [AgentTurn(thought="t", reasoning="RAW_COT", calls=[_VQA_BAD]),
             AgentTurn(final_answer="done", reasoning="FINAL_COT")]
    roll = VideoAgent(client=_ScriptedClient(turns), router=_fake_router(),
                      max_steps=4).run("film", "q")
    assert roll.trail[0].reasoning == "RAW_COT"          # recorded
    assert roll.stats["final_reasoning"] == "FINAL_COT"  # and for the answer turn
    # ...but replaying the trail must not feed the model its own prior CoT.
    blob = str(trail_to_messages("sys", "f", "q", roll.trail, budget_cap=16))
    assert "RAW_COT" not in blob


def test_transport_reads_the_reasoning_channel_under_either_name():
    # vLLM 0.17 returns ``reasoning``; older builds ``reasoning_content``. The
    # loop used to read only the old name and recorded "" from a server that
    # runs a reasoning parser.
    from types import SimpleNamespace
    from lfvqa.experiments.agent.model import MainModel

    def fake_create(**kw):
        msg = SimpleNamespace(content="ok", tool_calls=None, reasoning="why",
                              reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    m = MainModel(model="m", base_url="http://127.0.0.1:1/v1")
    m.client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=fake_create)))
    assert m.chat([{"role": "user", "content": "hi"}]).reasoning == "why"


# --- the forced final turn: guard and one retry (2026-09-10) ------------------

class _SeqTransport:
    """Returns ChatResults in order and records the params of every call."""
    model = "fake"
    base_url = "http://x/v1"

    def __init__(self, results):
        self._r = list(results)
        self.calls = []

    def chat(self, messages, tools=None, params=None):
        self.calls.append((messages, tools, params))
        return self._r.pop(0) if len(self._r) > 1 else self._r[0]


def _spent_then_final(transport, max_steps=1):
    # one charging call spends the budget, then the forced final turn runs.
    client = OpenAIToolsClient(transport=transport,
                               params=GenerationParams(max_tokens=100))
    return VideoAgent(client=client, router=_fake_router(),
                      max_steps=max_steps).run("film", "q")


def test_final_turn_tool_call_is_retried_thinking_off():
    tr = _SeqTransport([
        ChatResult(content="", tool_calls=[{"id": "1", "name": "vqa", "arguments": "{}"}]),
        ChatResult(content="reasoning</think>\n\n<tool_call>\n<function=vqa>\n</function>\n</tool_call>",
                   finish_reason="stop"),
        ChatResult(content="the answer", finish_reason="stop"),
    ])
    roll = _spent_then_final(tr)
    assert roll.answer == "the answer" and roll.stats["stop_reason"] == "answer"
    assert roll.stats["forced_answer"] and roll.stats["final_retry"] == "tool_call"
    assert roll.stats["final_reasoning"] == "reasoning"        # first attempt's, kept
    first, second = tr.calls[1], tr.calls[2]
    assert first[2].max_tokens == 200                           # doubled on the final turn
    assert second[2].enable_thinking is False and second[2].max_tokens == 200
    assert "tool call" in second[0][-1]["content"]              # the nudge names it
    assert second[0][-2]["content"] == FINAL_TURN


def test_final_turn_cut_reasoning_is_not_an_answer():
    long_think = "let me reconsider " * 200                      # no </think> anywhere
    tr = _SeqTransport([
        ChatResult(content="", tool_calls=[{"id": "1", "name": "vqa", "arguments": "{}"}]),
        ChatResult(content=long_think, finish_reason="length"),
        ChatResult(content="the answer", finish_reason="stop"),
    ])
    roll = _spent_then_final(tr)
    assert roll.answer == "the answer" and roll.stats["final_retry"] == "cut_reasoning"
    assert roll.stats["final_reasoning"].startswith("let me reconsider")


def test_final_turn_that_fails_twice_is_no_answer_with_a_record():
    tr = _SeqTransport([
        ChatResult(content="", tool_calls=[{"id": "1", "name": "vqa", "arguments": "{}"}]),
        ChatResult(content="<tool_call>x</tool_call>", finish_reason="stop"),
        ChatResult(content="<tool_call>y</tool_call>", finish_reason="stop"),
    ])
    roll = _spent_then_final(tr)
    assert roll.answer == "" and roll.stats["stop_reason"] == "no_answer"
    assert roll.stats["final_retry"] == "tool_call"
    assert "<tool_call>y" in roll.stats["empty_turn"]["raw_content"]


def test_a_clean_final_turn_is_not_retried():
    tr = _SeqTransport([
        ChatResult(content="", tool_calls=[{"id": "1", "name": "vqa", "arguments": "{}"}]),
        ChatResult(content="r</think>\n\nthe answer", finish_reason="stop"),
    ])
    roll = _spent_then_final(tr)
    assert roll.answer == "the answer" and roll.stats["final_retry"] == ""
    assert len(tr.calls) == 3                                   # step, final, compaction


# --- the compaction pass (2026-09-10) ----------------------------------------

def test_final_reply_is_compacted_and_the_draft_is_kept():
    draft = ("Based on the transcript (approximately 1544-1721s), Hae Sung learns it "
             "when Nora says she never wakes before ten.")
    tr = _SeqTransport([ChatResult(content=draft, finish_reason="stop"),
                        ChatResult(content="Nora tells him she never wakes before ten.",
                                   finish_reason="stop")])
    client = OpenAIToolsClient(transport=tr, params=GenerationParams(max_tokens=4096))
    roll = VideoAgent(client=client, router=_fake_router(), max_steps=2).run("film", "q")
    assert roll.answer == "Nora tells him she never wakes before ten."
    assert roll.stats["long_answer"] == draft
    msgs, tools, params = tr.calls[1]
    assert tools is None and params.enable_thinking is False and params.max_tokens == 1024
    assert msgs[0]["content"] == COMPACT_SYSTEM and draft in msgs[1]["content"]
    assert "q" in msgs[1]["content"] and len(msgs) == 2       # no trail in front of it


def test_an_empty_compaction_falls_back_to_the_draft():
    tr = _SeqTransport([ChatResult(content="the draft", finish_reason="stop"),
                        ChatResult(content="<think>hmm</think>", finish_reason="stop")])
    client = OpenAIToolsClient(transport=tr, params=GenerationParams(max_tokens=4096))
    roll = VideoAgent(client=client, router=_fake_router(), max_steps=2).run("film", "q")
    assert roll.answer == "the draft" and roll.stats["long_answer"] == "the draft"


def test_a_forced_final_is_compacted_too():
    tr = _SeqTransport([
        ChatResult(content="", tool_calls=[{"id": "1", "name": "vqa", "arguments": "{}"}]),
        ChatResult(content="r</think>\n\nlong forced draft", finish_reason="stop"),
        ChatResult(content="short", finish_reason="stop"),
    ])
    roll = _spent_then_final(tr)
    assert roll.answer == "short" and roll.stats["long_answer"] == "long forced draft"
