"""Experiment B plumbing (summarygate.py): chunking that never splits a
question, short-id round trip, the two drop policies, and the comparison."""
from __future__ import annotations

import json

from lfvqa.dataset.qa import scriptgate as SG
from lfvqa.dataset.qa import summarygate as SM


def _rec(eid, film, anchor, n_kept, q_type="Q3"):
    claims = [{"id": f"c{i + 1}", "claim": f"{eid} claim {i + 1}", "role": "core",
               "verdict": "entailed"} for i in range(n_kept)]
    return {"example_id": eid, "film_id": film, "q_type": q_type, "holder": "X",
            "anchor": {"scene_id": anchor}, "question": "q?", "gold_answer": "g",
            "claims": claims, "retired": False, "retired_why": None,
            "prose_stale": False, "n_claims": n_kept, "n_kept": n_kept,
            "n_core": n_kept}


def test_chunks_keep_a_question_whole_and_stay_in_anchor_order():
    rows = [_rec("b", "f", "s_020", 3), _rec("a", "f", "s_010", 4),
            _rec("c", "f", "s_030", 5), _rec("z", "g", "s_001", 2)]
    chunks = SM.chunks_for(rows, chunk=7)
    assert [(f, [r["example_id"] for r in recs]) for f, recs in chunks] == [
        ("f", ["a", "b"]),        # 4 + 3 = 7 fits
        ("f", ["c"]),             # 5 would overflow, starts a new chunk
        ("g", ["z"])]


def test_chunks_skip_questions_with_nothing_kept():
    rows = [_rec("a", "f", "s_010", 0), _rec("b", "f", "s_011", 2)]
    assert [[r["example_id"] for r in recs] for _, recs in SM.chunks_for(rows)] == [["b"]]


def test_build_prompt_maps_short_ids_back(monkeypatch):
    monkeypatch.setattr(SM, "film_summary_lines",
                        lambda film: ["s_010 | INT. X | a thing happens"])
    recs = [_rec("a", "f", "s_010", 2), _rec("b", "f", "s_011", 1)]
    user, mapping, digest = SM.build_prompt("f", recs)
    assert mapping == {"k1": ("a", "c1"), "k2": ("a", "c2"), "k3": ("b", "c1")}
    assert "[k3] (anchor s_011; about X; Q3) b claim 1" in user
    assert "SCENE SUMMARIES (1 scenes" in user and len(digest) == 8


def test_policy_mapping():
    raw = {"c1": {"label": "supported", "why": "w"},
           "c2": {"label": "contradicted", "why": "w"},
           "c3": {"label": "undeterminable", "why": "w"}}
    lenient = SM.as_scriptgate_verdicts(raw, "contradiction")
    assert [lenient[c]["label"] for c in ("c1", "c2", "c3")] == [
        "supported", "contradicted", "supported"]
    strict = SM.as_scriptgate_verdicts(raw, "strict")
    assert strict["c3"]["label"] == "unsupported"


def test_gate_chunk_defaults_missing_claims_to_undeterminable(monkeypatch):
    monkeypatch.setattr(SM, "film_summary_lines", lambda film: ["s_010 | H | s"])
    monkeypatch.setattr(SG, "_call", lambda *a, **k: SM.SumOut(verdicts=[
        SM._SumVerdict(id="k1", label="contradicted", why="s_010"),
        SM._SumVerdict(id="k9", label="supported", why="stray")]))
    recs = [_rec("a", "f", "s_010", 2)]
    gates, size = SM.gate_chunk("f", recs, "m", "medium", live=False)
    raw = gates["a"]["raw"]
    assert raw["c1"]["label"] == "contradicted"
    assert raw["c2"]["label"] == "undeterminable"
    assert size > 0


def test_contradiction_policy_only_drops_contradicted():
    rec = _rec("a", "f", "s_010", 3)
    g = {"raw": {"c1": {"label": "undeterminable", "why": ""},
                 "c2": {"label": "contradicted", "why": ""},
                 "c3": {"label": "supported", "why": ""}}}
    g["verdicts"] = SM.as_scriptgate_verdicts(g["raw"], "contradiction")
    g["scenes"], g["p4s_fingerprint"] = [], "x"
    out = SG.apply_gate(rec, g)
    assert out["claims"][0]["verdict"] == "entailed"          # undeterminable kept
    assert out["claims"][1]["verdict"] == "script_contradicted"
    assert not out["retired"]                                 # guarded: 1 of 3 cores
    assert SG.apply_gate(rec, g, policy="strict")["retired"]


def test_compare_counts_overlap(tmp_path, capsys):
    other = tmp_path / "gate.jsonl"
    other.write_text(json.dumps({"example_id": "a", "verdicts": {
        "c1": {"label": "contradicted"}, "c2": {"label": "supported"}}}) + "\n")
    gates = [{"example_id": "a", "q_type": "Q3", "raw": {
        "c1": {"label": "contradicted", "why": ""},
        "c2": {"label": "undeterminable", "why": ""},
        "c3": {"label": "supported", "why": ""}}}]
    SM.compare(gates, other)
    out = capsys.readouterr().out
    assert "2 claim(s) judged by both" in out
    assert "contradictions: both 1, summaries-only 0, script-only 0" in out
