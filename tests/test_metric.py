"""The released metric matches the paper's formulas and the table builder."""
import importlib.util
import json
import random
from pathlib import Path

import pytest

from lfvqa.metric import aggregate, score_question
from lfvqa.metric import evaluate as ev

ROOT = Path(__file__).resolve().parents[1]


def _bundle():
    spec = importlib.util.spec_from_file_location(
        "_bundle", ROOT / "tools" / "build_results_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hand_example():
    roles = {"c1": "core", "c2": "core", "c3": "context", "c4": "core"}
    v = {"c1": "asserted", "c2": "contradicted", "c3": "asserted"}   # c4 omitted
    s = score_question(v, roles)
    assert s.recall == pytest.approx(1 / 3)
    assert s.precision == pytest.approx(2 / 3)
    assert s.f1 == pytest.approx(2 * (2 / 3) * (1 / 3) / (2 / 3 + 1 / 3))
    assert s.contradiction == pytest.approx(1 / 4)


def test_empty_answer_scores_zero_not_perfect_precision():
    s = score_question({}, {"c1": "core", "c2": "context"})
    assert (s.recall, s.precision, s.f1, s.contradiction) == (0, 0, 0, 0)


def test_matches_the_paper_table_builder():
    try:
        qratios = _bundle()._qratios
    except Exception as e:  # the builder's own imports may need the data tree
        pytest.skip(f"table builder not importable here: {e}")
    rng = random.Random(0)
    for _ in range(500):
        n = rng.randint(1, 8)
        roles = {f"c{i}": rng.choice(["core", "core", "context"]) for i in range(n)}
        if "core" not in roles.values():
            roles["c0"] = "core"
        v = {c: rng.choice(["asserted", "contradicted", "omitted"]) for c in roles}
        core = [c for c in roles if roles[c] == "core"]
        r = {"nc": len(core), "nk": n,
             "a": sum(v[c] == "asserted" for c in core),
             "cc": sum(v[c] == "contradicted" for c in core),
             "ka": sum(x == "asserted" for x in v.values()),
             "kc": sum(x == "contradicted" for x in v.values())}
        rec, _p, _f, con, prec_all, f1_all = qratios(r)
        s = score_question(v, roles)
        assert s.recall == pytest.approx(rec)
        assert s.precision == pytest.approx(prec_all)
        assert s.f1 == pytest.approx(f1_all)
        assert s.contradiction == pytest.approx(con)


def test_evaluate_end_to_end_with_a_stub_judge(tmp_path, monkeypatch, capsys):
    ds = tmp_path / "ds.jsonl"
    ds.write_text("\n".join(json.dumps(r) for r in [
        {"question_id": "q1", "claims": [{"id": "a", "claim": "x", "role": "core"},
                                         {"id": "b", "claim": "y", "role": "context"}]},
        {"question_id": "q2", "claims": [{"id": "a", "claim": "z", "role": "core"}]},
    ]))
    preds = tmp_path / "p.jsonl"
    preds.write_text(json.dumps({"question_id": "q1", "answer": "x and y"}))
    monkeypatch.setattr(ev, "grade_one", lambda rec, ans, judge, effort:
                        {"a": "asserted", "b": "asserted"} if ans else {})
    assert ev.main(["--dataset", str(ds), "--predictions", str(preds)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n"] == 2 and out["missing_predictions"] == 1
    assert out["recall"] == pytest.approx(0.5)      # q2 unanswered counts as 0
    assert aggregate([])["n"] == 0
