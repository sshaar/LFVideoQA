"""The tool environment: episode lifecycle, budget, and the honesty rules.

These guard the properties that would otherwise fail silently in a training run —
a budget that is not spent, an error that is not charged, a terminal step that
still accepts actions, and a reward computed for an episode that never answered.

Tools run against a fake host (canned observations), so no film sources, models,
or GPUs are needed.
"""
import pytest

from lfvqa.experiments.env import (
    EnvClosed, EnvTask, Finish, ToolCall, VideoQAEnv,
)
from lfvqa.experiments.schemas import ToolName
from lfvqa.experiments.tools.registry import build_tools
from lfvqa.experiments.tools.router import ToolRouter


class FakeHost:
    def __init__(self, obs_by_tool=None, gran="fast", source="fake"):
        self.obs_by_tool = obs_by_tool or {ToolName.vqa: {"text": "a chair"}}
        self.gran = gran
        self.source = source

    def implemented(self, tool) -> bool:
        return True

    def provenance(self, tool, film_id):
        return self.gran, self.source, "m", "v1"

    def handle(self, tool, film_id, args):
        return self.obs_by_tool.get(tool, {})


_VQA = {"t_start": 0.0, "t_end": 10.0, "question": "what is on screen?"}
_BAD_VQA = {"t_start": 0.0}                      # missing fields -> error step


def _env(max_tool_calls=4, enabled=("vqa",), **kw):
    router = ToolRouter(tools=build_tools(FakeHost(), enabled=list(enabled)),
                        use_cache=False)
    return VideoQAEnv(router=router, max_tool_calls=max_tool_calls, **kw)


def _task():
    return EnvTask(example_id="ex1", film_id="film", question="q")


# --- lifecycle ---------------------------------------------------------------

def test_step_before_reset_raises():
    with pytest.raises(EnvClosed):
        _env().step(ToolCall("vqa", _VQA))


def test_reset_advertises_the_live_inventory_only():
    env = _env()
    start = env.reset(_task())
    assert [t["function"]["name"] for t in start.tool_schemas] == ["vqa"]
    assert start.max_tool_calls == 4 and start.question == "q"


def test_answer_ends_the_episode_and_further_steps_raise():
    env = _env()
    env.reset(_task())
    res = env.step(Finish("the answer"))
    assert res.done and res.info["stop_reason"] == "answer"
    assert env.rollout_record().answer == "the answer"
    with pytest.raises(EnvClosed):
        env.step(ToolCall("vqa", _VQA))


def test_empty_answer_is_no_answer_not_an_answer():
    # D6: a turn with no content must not be recorded as having answered "".
    env = _env()
    env.reset(_task())
    assert env.step(Finish("   ")).info["stop_reason"] == "no_answer"


def test_reset_clears_the_previous_episode():
    env = _env()
    env.reset(_task())
    env.step(ToolCall("vqa", _VQA))
    env.step(Finish("first"))
    env.reset(EnvTask("ex2", "film", "q2"))
    assert env.trail == [] and env.answer == "" and not env.done
    assert env.rollout_record().example_id == "ex2"


# --- budget (CRITIQUE D5) ----------------------------------------------------

def _spend(env):
    """Burn one unit of budget: a *failed* call charges too."""
    return env.step(ToolCall("vqa", _BAD_VQA))


def test_budget_is_spent_per_executed_call():
    env = _env(max_tool_calls=2)
    env.reset(_task())
    assert _spend(env).info["calls_remaining"] == 1
    assert _spend(env).info["calls_remaining"] == 0
    assert env.rollout_record().stats["n_tool_calls"] == 2


def test_every_call_charges_budget():
    # The old note_belief exemption left with the tool: an executed call is an
    # executed call.
    env = _env(max_tool_calls=2)
    env.reset(_task())
    assert env.step(ToolCall("vqa", _VQA)).info["calls_remaining"] == 1
    assert env.step(ToolCall("vqa", _VQA)).info["calls_remaining"] == 0
    assert env.rollout_record().stats["n_tool_calls"] == 2


def test_a_failed_call_still_costs_budget():
    # Otherwise a policy loops on the same bad call for free and never terminates.
    env = _env(max_tool_calls=2)
    env.reset(_task())
    res = env.step(ToolCall("vqa", _BAD_VQA))
    assert res.info["error"] and "observation" not in res.info
    assert res.observation["error"]
    assert env.rollout_record().stats["n_tool_calls"] == 1


def test_unknown_tool_is_recorded_as_invalid_not_as_a_real_tool():
    # D5: mislabeling it would corrupt the tool-call metrics, which key on name.
    env = _env()
    env.reset(_task())
    env.step(ToolCall("teleport", {}))
    step = env.trail[0]
    assert step.tool is ToolName.invalid and "teleport" in step.error


def test_known_tool_error_keeps_its_own_name():
    env = _env()
    env.reset(_task())
    env.step(ToolCall("vqa", _BAD_VQA))
    assert env.trail[0].tool is ToolName.vqa


def test_browse_limit_is_enforced_as_a_policy_error():
    env = _env(max_tool_calls=8, enabled=("browse_timeline", "vqa"),
               max_browse_calls=0)
    env.reset(_task())
    res = env.step(ToolCall("browse_timeline", {}))
    assert "at most 0" in res.observation["error"]


# --- what the episode reports ------------------------------------------------

def test_rollout_record_counts_errors_and_carries_granularity():
    env = _env(max_tool_calls=4)
    env.reset(_task())
    env.step(ToolCall("vqa", _VQA))
    env.step(ToolCall("vqa", _BAD_VQA))                            # invalid
    env.step(Finish("done"))
    roll = env.rollout_record({"main_model": "fake"})
    assert roll.stats["n_errors"] == 1 and roll.stats["n_steps"] == 2
    assert roll.stats["main_model"] == "fake"
    # The successful step carries the granularity that answered it; the error
    # step carries none (nothing observed anything).
    assert roll.stats["granularities"] == ["fast"]
    assert roll.stats["sources"] == ["fake"]


def test_reward_fn_runs_only_on_a_real_answer():
    calls = []
    env = _env(reward_fn=lambda e, a: (calls.append(a), 1.0)[1])
    env.reset(_task())
    assert env.step(Finish("")).reward == 0.0 and calls == []
    env.reset(_task())
    assert env.step(Finish("real")).reward == 1.0 and calls == ["real"]


def test_close_without_an_answer_reports_why():
    env = _env()
    env.reset(_task())
    assert env.close("max_turns").info["stop_reason"] == "max_turns"
    assert env.rollout_record().stats["stop_reason"] == "max_turns"


# --- the budget must not silence the episode ---------------------------------

def test_spent_budget_demands_an_answer_instead_of_ending_the_episode():
    # It used to end it, and the first real sweep answered 0 of 4 questions
    # because of it: the policy spent its calls hunting and was never asked.
    env = _env(max_tool_calls=1)
    env.reset(_task())
    res = _spend(env)
    assert not res.done and res.info["must_answer"] and env.must_answer


def test_a_call_after_the_budget_is_refused_not_executed():
    env = _env(max_tool_calls=1)
    env.reset(_task())
    _spend(env)
    res = env.step(ToolCall("vqa", _VQA))
    assert not res.done and "answer" in res.observation["error"]
    assert env.rollout_record().stats["n_tool_calls"] == 1     # not charged twice


def test_a_driver_that_ignores_must_answer_terminates_rather_than_spinning():
    env = _env(max_tool_calls=1)
    env.reset(_task())
    _spend(env)
    for _ in range(10):
        if env.done:
            break
        env.step(ToolCall("vqa", _VQA))
    assert env.done and env.stop_reason == "budget"


def test_answer_after_a_spent_budget_is_still_an_answer():
    env = _env(max_tool_calls=1)
    env.reset(_task())
    _spend(env)
    assert env.step(Finish("from what I gathered")).info["stop_reason"] == "answer"
    assert env.rollout_record().answer == "from what I gathered"


# --- a verbatim resend is refused, and charged -------------------------------

def test_identical_resend_is_refused_with_a_pointer_to_the_earlier_step():
    env = _env(max_tool_calls=4)
    env.reset(_task())
    env.step(ToolCall("vqa", _VQA))
    res = env.step(ToolCall("vqa", dict(_VQA)))
    assert res.info["error"] and "identical to your step 0" in res.info["error"]
    assert "already above" in res.info["error"]
    assert env.trail[1].error and env.trail[1].tool is ToolName.vqa
    assert res.info["calls_remaining"] == 2                 # it still cost a call


def test_resending_a_failed_call_says_what_failed():
    env = _env(max_tool_calls=4)
    env.reset(_task())
    env.step(ToolCall("vqa", _BAD_VQA))
    res = env.step(ToolCall("vqa", dict(_BAD_VQA)))
    assert "it failed:" in res.info["error"]


def test_a_changed_argument_is_a_new_call():
    env = _env(max_tool_calls=4)
    env.reset(_task())
    env.step(ToolCall("vqa", _VQA))
    res = env.step(ToolCall("vqa", {**_VQA, "t_end": 12.0}))
    assert not res.info["error"]
