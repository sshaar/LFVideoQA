"""The zero-shot arm and its judge-free diagnostics.

The diagnostics are the part that has to be right before any judged number is
worth reading: on this benchmark they have caught more than the rubric has, and
they cost nothing. The arm id is the other: two arms sharing a directory silently
overwrite each other, which this project has already paid for once.
"""
import json

import pytest
from lfvqa import paths

from lfvqa.experiments.film import IndexSpec
from lfvqa.experiments.zeroshot import AgentAnswer, Arm, load_questions
from lfvqa.experiments.zeroshot_score import (
    denies_premise, diagnostics, leads_with_denial, misgenders,
)


def _answer(text, film="challengers-2024", **kw):
    kw.setdefault("question", "q?")
    return AgentAnswer(film_id=film, answer=text, **kw)


# --- the arm names every axis that changes the number ------------------------

def test_every_axis_changes_the_arm_id():
    base = Arm(policy="Qwen/Qwen3.5-4B")
    variants = [
        Arm(policy="Qwen/Qwen3.5-27B"),
        Arm(policy="Qwen/Qwen3.5-4B", budget=8),
        Arm(policy="Qwen/Qwen3.5-4B", gran="gold"),
        Arm(policy="Qwen/Qwen3.5-4B", gran_overrides=("vqa=regular",)),
        Arm(policy="Qwen/Qwen3.5-4B", gran="regular"),
        Arm(policy="Qwen/Qwen3.5-4B", gran="regular", tool_model="Qwen/Qwen3.6-27B"),
        Arm(policy="Qwen/Qwen3.5-4B", thinking=True),
        Arm(policy="Qwen/Qwen3.5-4B", dropped=("subtitle_search", "transcribe")),
        Arm(policy="Qwen/Qwen3.5-4B", spec=IndexSpec(identity_tier="qwen3.6-27b")),
    ]
    ids = [base.id] + [v.id for v in variants]
    assert len(set(ids)) == len(ids), "two arms share a directory"


def test_browse_reaches_the_tool_model_at_every_tier():
    # Since 2026-09-10 browse_timeline is a model summary of the tier's
    # substrate everywhere (script / captions / frames), so the tool model is
    # an axis of every arm; drop browse and fast is precomputed end to end
    # again, and the tool model stops splitting its directory.
    assert Arm(gran="fast").model_backed_tools() == ("browse_timeline", "vqa")
    assert Arm(gran="fast").id != Arm(gran="fast", tool_model="Qwen/Qwen3.6-27B").id
    lean = Arm(gran="fast", dropped=("browse_timeline", "vqa"))
    assert not lean.model_backed_tools()
    assert lean.id == Arm(gran="fast", dropped=("browse_timeline", "vqa"),
                          tool_model="Qwen/Qwen3.6-27B").id
    assert Arm(gran="regular").model_backed_tools() == ("browse_timeline", "vqa")
    assert Arm(gran="gold").model_backed_tools() == ("browse_timeline", "vqa")


def test_dropping_tools_narrows_the_inventory():
    arm = Arm(dropped=("subtitle_search", "transcribe"))
    enabled = arm.enabled_tools()
    assert "subtitle_search" not in enabled and "vqa" in enabled
    assert Arm().enabled_tools() is None          # None means the full inventory


# --- questions ---------------------------------------------------------------

_NO_DATA = pytest.mark.skipif(
    not (paths.QA_DIR / 'claims' / 'dataset.jsonl').exists() if hasattr(paths, 'QA_DIR') else True,
    reason='needs the released dataset under data/qa/claims/')


@_NO_DATA
def test_questions_never_carry_the_gold_answer():
    # The environment must not be able to see it, and the cheapest guarantee is
    # not to load it in the first place.
    rows = load_questions(limit=1)
    assert rows and all("gold_answer" not in r for r in rows)


@_NO_DATA
def test_limit_is_per_film_not_off_the_top():
    # A global head would run one film and report a corpus number; film effects on
    # this benchmark are larger than most arm effects.
    rows = load_questions(limit=2)
    by_film = {}
    for r in rows:
        by_film.setdefault(r["film_id"], []).append(r)
    assert len(by_film) > 1 and all(len(v) <= 2 for v in by_film.values())


# --- premise denial: two different failures ----------------------------------

@pytest.mark.parametrize("text", [
    "The description does not show who was present.",
    "There is no information about what she believed.",
    "It is not possible to tell from the available clips.",
    "This cannot be determined from the observations.",
])
def test_refusals_are_detected(text):
    assert denies_premise(text) and leads_with_denial(text)


def test_an_affirmative_answer_is_not_a_refusal():
    text = ("Art knows Tashi lied, because at 1630s he repeats her account back to "
            "her and she does not correct him.")
    assert not denies_premise(text) and not leads_with_denial(text)


def test_a_qualified_answer_is_separated_from_a_refusal():
    # The agent's characteristic shape, and NOT the baseline's: real content, then
    # a caveat. Counting it as a non-answer would report a partial answer as none.
    text = ("At 2062s Slater says 'I'll walk you out' to Rich. However, the "
            "observations do not show what Frida believed about Jess.")
    assert denies_premise(text)          # comparable to the baseline's measure
    assert not leads_with_denial(text)   # but it did not decline up front


# --- pronoun probe -----------------------------------------------------------

def test_misgendering_the_lead_is_caught():
    assert misgenders("poker-face-101-dead-mans-hand-2023",
                      "Charlie realises he has been lied to.") is True
    assert misgenders("poker-face-101-dead-mans-hand-2023",
                      "Charlie realises she has been lied to.") is False


def test_a_pronoun_for_someone_else_is_not_a_misgendering():
    # Otherwise this measures how many men a film has.
    assert misgenders("poker-face-101-dead-mans-hand-2023",
                      "Charlie watches. Sterling says he was asleep.") is None


def test_films_without_a_probe_return_none():
    assert misgenders("challengers-2024", "Art thinks he won.") is None


# --- the leak the environment exists to prevent ------------------------------

def test_an_answer_with_no_tool_call_is_counted_separately():
    d = diagnostics([
        _answer("Art knows, from the argument at 1630s.", n_tool_calls=0),
        _answer("Patrick knows, from the phone call.", n_tool_calls=5),
    ])
    assert d["zero_tool_answers"] == 1


def test_empty_answers_are_not_counted_as_on_task():
    d = diagnostics([_answer(""), _answer("Art knows.", n_tool_calls=3)])
    assert d["empty"] == 1 and d["on_task"] == 1


# --- a tool that yields nothing is invisible in every error count ------------

def test_tool_yield_separates_empty_from_errored(tmp_path):
    from lfvqa.experiments.zeroshot_score import tool_yield

    trail = [
        {"tool": "subtitle_search", "observation": {"hits": [{"t": 1.0}]}},
        {"tool": "subtitle_search", "observation": {"hits": []}},
        {"tool": "subtitle_search", "observation": {"error": "x"}, "error": "x"},
        {"tool": "find_clips", "observation": {"results": [{"t_start": 1}]}},
    ]
    p = tmp_path / "rollouts.jsonl"
    p.write_text(json.dumps({"trail": trail}) + "\n")
    got = tool_yield(p)
    # zero hits is a well-formed "nothing found" — not an error, but not a result.
    assert got["subtitle_search"] == {"calls": 3, "errors": 1, "empty": 1, "yield": 0.333}
    assert got["find_clips"]["yield"] == 1.0


def test_tool_yield_is_empty_without_trails(tmp_path):
    from lfvqa.experiments.zeroshot_score import tool_yield

    assert tool_yield(tmp_path / "nope.jsonl") == {}


# --- reference overlap, reported beside the free diagnostics ------------------

def _gold_file(tmp_path, *, claims=True, question="q?", film="challengers-2024"):
    rec = {"film_id": film, "question": question,
           "gold_answer": "Art believes Tashi engineered the rematch.",
           "retired": False}
    if claims:
        rec["claims"] = [
            {"id": "c1", "claim": "Art believes Tashi engineered the rematch.",
             "verdict": "entailed", "role": "core"},
            {"id": "c2", "claim": "The rematch is a challenger event.",
             "verdict": "entailed", "role": "context"},
        ]
    else:
        # the S2 shape: a claims list with no ids and no verdicts
        rec["claims"] = [{"claim": "Art believes Tashi engineered the rematch."}]
    p = tmp_path / ("claims.jsonl" if claims else "answers.jsonl")
    p.write_text(json.dumps(rec) + "\n")
    return p


def test_similarity_is_blank_rather_than_zero_when_no_gold_joined(tmp_path):
    """A zero row reads as an arm that reproduced nothing; blank reads as what it
    is — the join missed, which is how "0.0 words vs 0.0 gold" once shipped."""
    src = _gold_file(tmp_path, question="a question the arm never answered?")
    d = diagnostics([_answer("Art knows.")], src)
    assert d["similarity"] is None and d["similarity_gold"] is None


def test_similarity_scores_hedges_too_not_only_the_on_task_answers(tmp_path):
    """The claims metric grades every answer, hedges included. Scoring only the
    attempted ones would report the arm's best answers under the arm's name."""
    src = _gold_file(tmp_path)
    good = _answer("Art believes Tashi engineered the rematch.")
    hedge = _answer("The description does not show what Art believes.")
    both = diagnostics([good, hedge], src)["similarity"]
    alone = diagnostics([good], src)["similarity"]
    assert both["n"] == 2 and alone["n"] == 1
    assert both["rouge1"] < alone["rouge1"]


def test_the_gold_ceiling_covers_the_questions_the_arm_answered(tmp_path):
    """Prose states several claims at once, so the gold does not cover its own
    claim set perfectly — an arm's claim columns are unreadable without its row."""
    src = _gold_file(tmp_path)
    d = diagnostics([_answer("Art believes Tashi engineered the rematch.")], src)
    assert d["similarity_gold"]["n"] == d["similarity"]["n"]
    assert d["similarity_gold"]["rouge1"] == 1.0        # gold against itself
    assert d["similarity"]["core_claims"] == 1          # core only, not context


def test_an_unverified_gold_file_leaves_the_claim_columns_blank(tmp_path):
    """answers.jsonl carries a claims list with no ids or verdicts, so it cannot
    be filtered to the metric's core set. Prose overlap still works; the claim
    columns stay empty rather than being computed over a different denominator."""
    src = _gold_file(tmp_path, claims=False)
    d = diagnostics([_answer("Art believes Tashi engineered the rematch.")], src)
    assert d["similarity"]["rouge1"] == 1.0
    assert d["similarity"]["core_claims"] == 0
