"""Tests for the reference-similarity measures (qa/textsim.py).

These measures are reported beside the judge, on the same answers, in three
places (``qa.lexical``, ``qa.claims --grade``, ``zeroshot.score``). What must
hold is therefore not a particular value — they are overlap statistics and are
allowed to move — but that each one measures the thing its column header claims,
that pooling an arm uses the metric's own denominator, and that the three callers
share one implementation.
"""
from __future__ import annotations

import pytest

from lfvqa.dataset.qa import textsim as T


# --------------------------------------------------------------------------- #
# each measure sees what its header says it sees
# --------------------------------------------------------------------------- #

def test_token_f1_folds_inflection_and_drops_grammar():
    """The point of having it beside ROUGE-1: ROUGE keeps stopwords and rewards
    writing fluent English, this one is about content words only."""
    ref = "She believes the letter was forged."
    assert T.token_f1("She believed the letters were forged.", ref) == pytest.approx(1.0)
    # ROUGE-1 cannot: different surface forms, and the stopwords carry the match
    assert T.rouge_n("She believed the letters were forged.", ref, 1)[2] < 1.0


def test_chrf_sees_a_name_the_word_measures_score_at_zero():
    """Half of what an answer on this benchmark must get right is a name, and a
    word-level measure scores a near-miss spelling exactly like a wrong person."""
    assert T.rouge_n("Harriett", "Harriet", 1)[2] == 0.0     # one letter, total miss
    assert T.chrf("Harriett", "Harriet") > 0.7
    assert T.chrf("Harriet", "Gerald") < 0.2


def test_chrf_and_token_f1_are_zero_on_an_empty_answer():
    assert T.chrf("", "anything at all") == 0.0
    assert T.token_f1("", "anything at all") == 0.0


def test_claim_rouge_l_is_graded_where_coverage_is_binary():
    """Coverage answers "did one sentence state this claim"; below the threshold
    it cannot distinguish half a claim from none of it. clmRL can, which is why
    both are reported."""
    claim = ["Harriet believes the letter was forged by her brother."]
    half = "Harriet believes something about the letter."
    none = "The projector broke during the screening."
    assert T.claim_coverage(half, claim, 0.7) == T.claim_coverage(none, claim, 0.7)
    assert T.claim_rouge_l(half, claim) > T.claim_rouge_l(none, claim)


def test_claim_measures_are_sentence_level_not_whole_answer():
    """Scattering a claim's words across sentences is not asserting it — the
    padding defence the whole claim/context split exists to keep."""
    claim = ["Harriet believes the letter was forged."]
    stated = "Harriet believes the letter was forged."
    scattered = ("Harriet appears briefly. There is a letter on the desk. "
                 "Someone believes something. The word forged appears later.")
    assert T.claim_coverage(stated, claim, 0.7) == (1, 1)
    assert T.claim_coverage(scattered, claim, 0.7) == (0, 1)
    assert T.claim_rouge_l(stated, claim) > T.claim_rouge_l(scattered, claim)


def test_rouge_l_rewards_order_where_rouge_1_cannot():
    ref = "a b c d e"
    assert T.rouge_n("e d c b a", ref, 1)[2] == pytest.approx(1.0)
    assert T.rouge_l("a b c d e", ref) > T.rouge_l("e d c b a", ref)


# --------------------------------------------------------------------------- #
# the block, and how an arm is pooled from it
# --------------------------------------------------------------------------- #

def test_similarity_reports_every_declared_column():
    """The table headers are generated from ``COLUMNS``; a block missing one of
    them would print 0.000 for a measure that was never computed."""
    block = T.similarity("An answer.", "A gold answer.", ["A core claim."])
    for key, _, _ in T.COLUMNS:
        assert key in block, key
    assert block["words"] == 2 and block["core_claims"] == 1


def test_pool_micro_averages_coverage_over_claims_not_questions():
    """A six-claim question weighs six times a one-claim question, exactly as
    ``qa.claims`` pools recall. Averaging per-answer ratios instead would let a
    one-claim question swing the arm."""
    many = T.similarity("", "gold", ["claim one here", "claim two here",
                                     "claim three here", "claim four here"])
    one = T.similarity("Claim five here.", "gold", ["Claim five here."])
    pooled = T.pool([many, one])
    assert pooled["core_claims"] == 5
    assert pooled["coverage@0.5"] == pytest.approx(1 / 5)      # micro
    assert pooled["coverage@0.5"] != pytest.approx(1 / 2)      # not macro


def test_pool_of_nothing_is_n_zero_not_a_row_of_zeros():
    """A zero row reads as a measured arm that scored nothing; `n: 0` reads as
    what it is — no answer joined the corpus."""
    assert T.pool([]) == {"n": 0}


def test_gold_against_itself_is_one_on_prose_and_not_on_claims():
    """Why the ceiling row is printed: the prose columns are 1.0 by construction
    and say nothing, while the claim columns are a real ceiling — prose states
    several claims at once, so the gold does not cover its own claim set."""
    gold = "Harriet believes the letter was forged."
    claims = ["Harriet believes the letter was forged.",
              "Harriet believes the courier lied about the delivery date."]
    block = T.similarity(gold, gold, claims)
    assert block["rouge1"] == block["rougeL"] == block["chrf"] == 1.0
    assert block["coverage@0.7"] < 1.0
