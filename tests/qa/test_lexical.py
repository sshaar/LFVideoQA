"""Tests for the free lexical proxy (qa/lexical.py).

The proxy's only job is to be *comparable to the paid metric it stands in for*,
so these lock the things that would silently break that: the denominator, which
questions count, and the padding defence. The absolute numbers are not asserted —
they are a proxy and are allowed to move — but the invariants are.
"""
from __future__ import annotations

import json

import pytest

from lfvqa.dataset.qa import claims as C
from lfvqa.dataset.qa import lexical as L


def _rec(example_id="f_Q1_H_s_1_0", film="a-film-2024", question="What does H believe?",
         gold="H believes the letter was forged.", claims=None, retired=False):
    return {
        "example_id": example_id, "film_id": film, "q_type": "Q1",
        "question": question, "gold_answer": gold, "retired": retired,
        "claims": claims if claims is not None else [
            {"id": "c1", "claim": "H believes the letter was forged.",
             "verdict": "entailed", "role": "core"},
            {"id": "c2", "claim": "The letter arrived on Tuesday.",
             "verdict": "entailed", "role": "context"},
        ],
    }


def _write(tmp_path, records):
    p = tmp_path / "claims.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return p


def _answers(tmp_path, rows, name="answers.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# the denominator
# --------------------------------------------------------------------------- #

def test_denominator_is_kept_and_core_not_role_alone(tmp_path):
    """A not_entailed core claim is NOT in the denominator.

    The metric grades `core_ids` = kept AND core. Filtering on role alone picked
    up 992 claims against the metric's 953 on the v2 corpus, which drags every
    free number below the paid one for a reason that is not the answer.
    """
    rec = _rec(claims=[
        {"id": "c1", "claim": "H believes the letter was forged.",
         "verdict": "entailed", "role": "core"},
        {"id": "c2", "claim": "H believes the seal was broken.",
         "verdict": "not_entailed", "role": "core"},     # core but NOT kept
        {"id": "c3", "claim": "The letter arrived on Tuesday.",
         "verdict": "entailed", "role": "context"},      # kept but NOT core
    ])
    corpus = L.load_core_claims(_write(tmp_path, [rec]))
    (core, _), = corpus.values()
    assert core == ["H believes the letter was forged."]
    # and it agrees with the metric's own function, which is the point
    assert {c["claim"] for c in rec["claims"] if c["id"] in C.core_ids(rec)} == set(core)


def test_retired_questions_are_excluded(tmp_path):
    """A retired question grades nobody, exactly as grade_file treats it."""
    src = _write(tmp_path, [_rec(example_id="a", retired=False),
                            _rec(example_id="b", question="Another?", retired=True)])
    assert len(L.load_core_claims(src)) == 1


def test_question_with_no_core_claim_is_dropped(tmp_path):
    """Nothing in the recall denominator means nothing to score."""
    rec = _rec(claims=[{"id": "c1", "claim": "Setup.", "verdict": "entailed",
                        "role": "context"}])
    assert L.load_core_claims(_write(tmp_path, [rec])) == {}


# --------------------------------------------------------------------------- #
# the padding defence
# --------------------------------------------------------------------------- #

def test_coverage_is_sentence_level_not_whole_answer():
    """Scattering a claim's words across sentences must not count as asserting it.

    Whole-answer matching is how a padded answer buys recall — the exact failure
    the claims metric's core/context split exists to stop.
    """
    claim = ["Harriet believes the letter was forged."]
    stated = "Harriet believes the letter was forged."
    scattered = ("Harriet appears briefly. There is a letter on the desk. "
                 "Someone believes something. The word forged appears later.")
    assert L.claim_coverage(stated, claim, 0.7) == (1, 1)
    assert L.claim_coverage(scattered, claim, 0.7) == (0, 1)


def test_empty_answer_covers_nothing():
    claim = ["Harriet believes the letter was forged."]
    assert L.claim_coverage("", claim, 0.5) == (0, 1)


# --------------------------------------------------------------------------- #
# rouge
# --------------------------------------------------------------------------- #

def test_rouge_identity_and_disjoint():
    text = "the letter was forged by her brother"
    assert L.rouge_n(text, text, 1)[2] == pytest.approx(1.0)
    assert L.rouge_l(text, text) == pytest.approx(1.0)
    assert L.rouge_n("zebra xylophone", text, 1)[2] == 0.0


def test_rouge_l_rewards_order():
    """LCS separates same-bag-different-order from a real match, unlike ROUGE-1."""
    ref = "a b c d e"
    ordered, shuffled = "a b c d e", "e d c b a"
    assert L.rouge_n(shuffled, ref, 1)[2] == pytest.approx(1.0)   # unigrams cannot tell
    assert L.rouge_l(ordered, ref) > L.rouge_l(shuffled, ref)     # LCS can


# --------------------------------------------------------------------------- #
# the ceiling and the table
# --------------------------------------------------------------------------- #

def test_gold_row_beats_a_hedging_answer(tmp_path):
    src = _write(tmp_path, [_rec()])
    corpus = L.load_core_claims(src)
    gold = L.gold_row(corpus)
    hedge = L.measure([(k, "The description does not show what H believes.")
                       for k in corpus], corpus)
    assert gold["coverage@0.5"] > hedge["coverage@0.5"]
    assert hedge["hedge_rate"] == 1.0 and gold["hedge_rate"] == 0.0


def test_gold_ceiling_is_reported_below_one(tmp_path):
    """The ceiling is real, not decorative: prose states several claims at once,
    so even the gold does not cover every core claim at the strict threshold."""
    rec = _rec(gold="H believes the letter was forged.", claims=[
        {"id": "c1", "claim": "H believes the letter was forged.",
         "verdict": "entailed", "role": "core"},
        {"id": "c2", "claim": "H believes the courier lied about the delivery date.",
         "verdict": "entailed", "role": "core"},
    ])
    gold = L.gold_row(L.load_core_claims(_write(tmp_path, [rec])))
    assert 0.0 < gold["coverage@0.7"] < 1.0


def test_answers_not_in_the_corpus_are_ignored(tmp_path):
    """An arm answering a different question set joins nothing rather than
    scoring zero — a silent zero reads as a bad arm, not a bad join."""
    corpus = L.load_core_claims(_write(tmp_path, [_rec()]))
    other = _answers(tmp_path, [{"film_id": "other-film-2024",
                                 "question": "Unrelated?", "answer": "Something."}])
    assert L.score_answers(other, corpus) == {"n": 0}


def test_table_never_truncates_two_arms_to_one_label(capsys):
    """Arm ids differ only in their tail, so a fixed-width column would print two
    distinct arms under one name — the same class of mistake as two arms sharing
    a directory."""
    a = "vlm+srt.uniform.video.qwen3.6-35b-a3b.none.qwen3.6-35b-a3b"
    b = "vlm+srt.uniform.video.qwen3.6-35b-a3b.none.qwen3.5-4b"
    row = {"n": 1, "words": 10, "rouge1": 0.1, "rouge2": 0.1, "rougeL": 0.1,
           "claim_rouge1_recall": 0.1, "coverage@0.5": 0.1, "coverage@0.7": 0.1,
           "hedge_rate": 0.0, "core_claims": 1}
    L.print_table([(a, row), (b, row)])
    out = capsys.readouterr().out
    assert a in out and b in out
