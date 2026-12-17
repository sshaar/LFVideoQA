"""Router policy, span/size caps, session isolation, cache keys, metric sanity.

Uses a fake host so no film sources, no GPU, and no model endpoint are needed."""
import pytest

from lfvqa.common.toolcache import _key
from lfvqa.experiments.agent.session import RolloutSession
from lfvqa.experiments.eval import metrics
from lfvqa.experiments.schemas import FindClipsArgs, Step, ToolName
from lfvqa.experiments.tools.base import Provenance, build_cache_payload
from lfvqa.experiments.tools.registry import build_tools
from lfvqa.experiments.tools.router import ToolPolicyError, ToolRouter


class FakeHost:
    """Duck-typed ToolHost: serves every tool with a canned observation."""

    def __init__(self, obs_by_tool=None, gran="fast", source="fake"):
        self.obs_by_tool = obs_by_tool or {}
        self.gran = gran
        self.source = source

    def implemented(self, tool) -> bool:
        return True

    def provenance(self, tool, film_id):
        return self.gran, self.source, "m", "v1"

    def handle(self, tool, film_id, args):
        return self.obs_by_tool.get(tool, {})


def _router(obs_by_tool=None, enabled=None, **kw):
    host = FakeHost(obs_by_tool, **kw)
    return ToolRouter(tools=build_tools(host, enabled=enabled), use_cache=False)


def _session(film="film_x", budget=16):
    return RolloutSession(film_id=film, max_tool_calls=budget)


# --- inventory policy --------------------------------------------------------

def test_disabled_tool_rejected():
    router = _router(enabled=["browse_timeline"])
    with pytest.raises(ToolPolicyError):
        router.dispatch(_session(), "vqa", {"t_start": 0, "t_end": 1, "question": "?"})


def test_removed_tools_are_not_tool_names():
    # note_belief and identify_speaker left the inventory (2026-08-31).
    assert "note_belief" not in ToolName._value2member_map_
    assert "identify_speaker" not in ToolName._value2member_map_


# --- uniform span caps (D2) --------------------------------------------------

def test_vqa_clip_cap():
    router = _router()
    with pytest.raises(ValueError):
        router.dispatch(_session(), "vqa", {"t_start": 0, "t_end": 200, "question": "?"})


def test_transcribe_span_cap():
    router = _router()
    with pytest.raises(ValueError):
        router.dispatch(_session(), "transcribe", {"t_start": 0, "t_end": 400})


def test_character_presence_time_span_cap():
    router = _router()
    with pytest.raises(ValueError):
        router.dispatch(_session(), "character_presence", {"t_start": 0, "t_end": 200})


def test_character_presence_needs_exactly_one_key():
    router = _router()
    with pytest.raises(ValueError):        # both keys
        router.dispatch(_session(), "character_presence",
                        {"name": "Annie", "t_start": 0, "t_end": 10})
    with pytest.raises(ValueError):        # neither key
        router.dispatch(_session(), "character_presence", {})


# --- browse_timeline rate limit (policy on the session) ----------------------

def test_browse_timeline_is_capped_but_high_enough_to_descend():
    # Zooming in *means* re-calling on a sub-window now, so the cap has to leave
    # room for a few descend-and-check threads -- but it still has to exist, or an
    # all-browse trail is a legal trail.
    router = _router()
    session = _session()
    for _ in range(session.max_browse_calls):
        assert session.browse_allowed()
        session.record_call(ToolName.browse_timeline)
    assert session.max_browse_calls >= 4
    assert not session.browse_allowed()
    with pytest.raises(ToolPolicyError):
        router.dispatch(session, "browse_timeline", {})


# --- session isolation of concurrent rollouts (D8) ---------------------------

def test_sessions_do_not_share_counters():
    router = _router({ToolName.vqa: {"text": "a chair"}})
    a, b = _session(), _session()
    router.dispatch(a, "vqa", {"t_start": 0, "t_end": 10, "question": "?"})
    router.dispatch(a, "vqa", {"t_start": 0, "t_end": 10, "question": "?"})
    assert a.tool_calls_made == 2
    assert b.tool_calls_made == 0        # the other rollout is untouched


# --- observation caps propagate to ObsMeta -----------------------------------

def test_obs_truncation_flag_and_granularity():
    big = {"span": {"t_start": 0.0, "t_end": 80.0},
           "dialogue": [{"t": float(i), "utterance": "x"} for i in range(80)]}
    router = _router({ToolName.transcribe: big}, gran="fast", source="captions")
    step = router.dispatch(_session(), "transcribe", {"t_start": 0, "t_end": 80})
    assert len(step.observation["dialogue"]) == 40      # capped from 80
    assert step.meta.truncated is True
    assert step.meta.granularity == "fast" and step.meta.source == "captions"


# --- the step records the args that ran, not the parser's text --------------

def test_step_records_repaired_and_validated_args():
    # The qwen3_xml parser hands every parameter over as text. The tool runs on
    # the repaired dict; the trail must hold that dict (33% of steps in the
    # first gold sweep held the raw strings instead).
    router = _router({ToolName.subtitle_search: {"hits": []}})
    step = router.dispatch(_session(), "subtitle_search",
                           {"query": "match", "in_range": '[{"t_start": "10", "t_end": "20"}]'})
    assert step.args["query"] == "match"
    assert step.args["in_range"] == [{"t_start": 10.0, "t_end": 20.0}]
    router = _router({ToolName.vqa: {"text": "x"}})
    step = router.dispatch(_session(), "vqa", {"t_start": "0.0", "t_end": "5", "question": "?"})
    assert step.args == {"t_start": 0.0, "t_end": 5.0, "question": "?"}


def test_a_failed_call_keeps_the_args_as_sent():
    from lfvqa.experiments.env import EnvTask, ToolCall, VideoQAEnv
    env = VideoQAEnv(router=_router(), max_tool_calls=4)
    env.reset(EnvTask(example_id="e", film_id="film_x", question="q"))
    env.step(ToolCall("vqa", {"t_start": "0", "t_end": "500", "question": "?"}))
    assert env.trail[-1].error and env.trail[-1].args["t_end"] == "500"


# --- cache key includes granularity + source (D7) ----------------------------

def test_cache_key_changes_on_granularity_swap():
    args = FindClipsArgs(query="haint")
    p1 = build_cache_payload(ToolName.find_clips, "film_x", args,
                             Provenance(granularity="fast", source="captions",
                                        model="A", version="v1"))
    p2 = build_cache_payload(ToolName.find_clips, "film_x", args,
                             Provenance(granularity="gold", source="script",
                                        model="A", version="v1"))
    p3 = build_cache_payload(ToolName.find_clips, "film_x", args,
                             Provenance(granularity="fast", source="captions",
                                        model="A", version="v2"))
    p1_again = build_cache_payload(ToolName.find_clips, "film_x", args,
                                   Provenance(granularity="fast", source="captions",
                                              model="A", version="v1"))
    ns = "tool/find_clips"
    assert _key(ns, p1) != _key(ns, p2)          # granularity swap changes the key
    assert _key(ns, p1) != _key(ns, p3)          # source rebuild changes the key
    assert _key(ns, p1) == _key(ns, p1_again)    # same identity -> same key


# --- process metrics (telemetry only) ----------------------------------------

def test_tool_f1_and_seqmatch():
    gold = [Step(step=0, tool=ToolName.find_clips, args={"query": "door"}, observation={}),
            Step(step=1, tool=ToolName.vqa, args={"question": "who?", "t_start": 0, "t_end": 5}, observation={})]
    pred = list(gold)
    assert metrics.tool_call_f1(pred, gold)["f1"] == 1.0
    assert metrics.sequence_match(pred, gold) == 1.0
    assert metrics.tool_call_f1([], gold)["f1"] == 0.0
