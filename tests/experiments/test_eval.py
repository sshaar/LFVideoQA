"""Eval runner refuses gold-granularity trails unless explicitly allowed
(gold observations read the screenplay; a number over them measures the
annotation, not the film)."""
import pytest

from lfvqa.experiments.eval.runner import GoldGranularityError, evaluate
from lfvqa.experiments.schemas import ObsMeta, QAExample, Rollout, Step, ToolName


class _FakeAgent:
    def __init__(self, roll):
        self._roll = roll

    def run(self, film, question, example_id=""):
        return self._roll


class _FakeJudge:
    def grade(self, question, gold, pred):
        return {"correctness": 1.0, "coverage": 1.0, "verdict": "pass", "pass": True}


def _gold_rollout():
    return Rollout(
        example_id="e", film_id="f", question="q", answer="a",
        trail=[Step(step=0, tool=ToolName.find_clips, args={"query": "x"},
                    observation={"results": []},
                    meta=ObsMeta(granularity="gold", source="script-scenes"))])


def _example():
    return QAExample(id="e", film_id="f", question="q", gold_answer="g")


def test_eval_refuses_gold(tmp_path):
    with pytest.raises(GoldGranularityError):
        evaluate([_example()], agent=_FakeAgent(_gold_rollout()), judge=_FakeJudge(),
                 out_dir=tmp_path, allow_gold=False)


def test_eval_allows_gold_for_smoke(tmp_path):
    res = evaluate([_example()], agent=_FakeAgent(_gold_rollout()), judge=_FakeJudge(),
                   out_dir=tmp_path, allow_gold=True)
    assert res["summary"] and (tmp_path / "summary.json").exists()
