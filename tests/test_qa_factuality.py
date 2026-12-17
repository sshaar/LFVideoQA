"""Factuality scoring: unknown labels never count in an answer's favour, and the
cache key moves with every input the prompt carries."""

from __future__ import annotations

from lfvqa.dataset.qa import factuality as F

REC = {"example_id": "barbie-2023_Q3_KEN_s_001_0", "film_id": "barbie-2023",
       "question": "What does Ken believe?",
       "claims": [{"id": "c1", "claim": "A.", "verdict": "entailed", "role": "core"},
                  {"id": "c2", "claim": "B.", "verdict": "entailed", "role": "core"},
                  {"id": "c3", "claim": "C.", "verdict": "entailed", "role": "context"},
                  {"id": "c4", "claim": "D.", "verdict": "not_entailed", "role": "core"}]}


def test_core_claims_are_kept_and_core():
    assert [c["id"] for c in F.core_claims(REC)] == ["c1", "c2"]


def test_score_counts_and_strict():
    out = {"statements": [{"text": "x", "label": "supported", "why": ""},
                          {"text": "y", "label": "absent", "why": ""},
                          {"text": "z", "label": "???", "why": ""}],
           "claims": [{"id": "c1", "label": "grounded"},
                      {"id": "c2", "label": "ungrounded"}]}
    s = F.score(REC, out)
    assert (s["supported"], s["contradicted"], s["absent"]) == (1, 0, 2)
    assert (s["grounded"], s["ungrounded"], s["n_core"], s["strict"]) == (1, 1, 2, 0)
    clean = {"statements": [{"text": "x", "label": "supported", "why": ""}],
             "claims": [{"id": "c1", "label": "grounded"},
                        {"id": "c2", "label": "grounded"}]}
    assert F.score(REC, clean)["strict"] == 1
    # A claim the judge skipped is not_stated; a refusal is never strict.
    assert F.score(REC, {"statements": [], "claims": []})["strict"] == 0


def test_pool():
    rows = [F.score(REC, {"statements": [{"text": "x", "label": "supported", "why": ""}],
                          "claims": [{"id": "c1", "label": "grounded"}]}),
            F.score(REC, {"statements": [{"text": "y", "label": "contradicted", "why": ""}],
                          "claims": [{"id": "c1", "label": "ungrounded"}]})]
    p = F.pool(rows)
    assert p["factuality"] == 0.5 and p["grounded_recall"] == 0.25
    assert p["stated_recall"] == 0.5 and p["grounded_of_stated"] == 0.5


def test_key_moves_with_answer_and_screenplay(monkeypatch):
    monkeypatch.setattr(F, "screenplay", lambda film: "SCRIPT ONE")
    k1, k2 = F.fact_key(REC, "answer a"), F.fact_key(REC, "answer b")
    assert k1 != k2 and k1.startswith("[qagen-claims-factuality]:")
    monkeypatch.setattr(F, "screenplay", lambda film: "SCRIPT TWO")
    assert F.fact_key(REC, "answer a") != k1
