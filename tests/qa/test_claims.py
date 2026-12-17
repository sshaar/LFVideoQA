"""Tests for the claims metric (claims.py + P2-v2's contract). No network:
``run_pass`` is monkeypatched, so these exercise the plumbing the metric's
correctness actually depends on — key shapes, verdict joins, the retirement rule,
and the invariant the whole redesign exists to enforce: the gold scores 1.0.
"""
from __future__ import annotations

import json
from typing import List

import pytest

import lfvqa.dataset.qa.draft as draft_mod
from lfvqa.common.openai import llm
from lfvqa.dataset.qa import claims as C
from lfvqa.dataset.qa.answer import GoldAnswer, GoldClaim, answer_checks


@pytest.fixture(autouse=True)
def _no_client(monkeypatch):
    # _ensure_client wants an API key; nothing here may ever call out.
    monkeypatch.setattr(draft_mod, "_client_ready", True)


class FakeJudge:
    """Scripted run_pass: answers P4 with per-index labels, PJ with per-id labels,
    and records every cache key so key-shape claims are testable."""

    def __init__(self, verify_labels=None, grade_labels=None, roles=None):
        self.verify_labels = verify_labels or {}
        self.grade_labels = grade_labels or {}
        self.roles = roles or {}
        self.keys: List[str] = []

    def __call__(self, system, user, schema, cache_key, model, effort="medium"):
        self.keys.append(cache_key)
        if schema is C.VerifyOut:
            n = user.count("\n[")  # one listing line per claim
            return C.VerifyOut(verdicts=[
                C._VerifyVerdict(index=i,
                                 label=self.verify_labels.get(i, "entailed"),
                                 role=self.roles.get(i, "core"),
                                 why="scripted")
                for i in range(n)])
        if schema is C.GradeOut:
            ids = [line.split("]")[0].lstrip("[")
                   for line in user.splitlines() if line.startswith("[c")]
            return C.GradeOut(verdicts=[
                C._GradeVerdict(id=i, label=self.grade_labels.get(i, "asserted"))
                for i in ids])
        raise AssertionError(f"unexpected schema {schema}")


def ans(claims=None, outline=None) -> dict:
    return {
        "example_id": "film_Q5_ANNIE_s_001_0", "film_id": "film",
        "q_type": "Q5", "holder": "ANNIE",
        "anchor": {"scene_id": "s_001"},
        "question": "In the club, what does Annie take Ivan to believe?",
        "gold_answer": "Annie takes Ivan to believe the deal is real.",
        "answer_outline": outline if outline is not None else
        [{"claim": "Annie takes Ivan to believe the deal is real.",
          "source_path": "x"},
         {"claim": "Annie reads this off Ivan's toast to the partners.",
          "source_path": "y"}],
        **({"claims": claims} if claims is not None else {}),
    }


class TestClaimSet:
    def test_p2v2_claims_win_over_the_outline(self):
        rec = ans(claims=[{"claim": "Final wording.", "outline_index": 1}])
        got = C.claims_of(rec)
        assert [c["claim"] for c in got] == ["Final wording."]
        assert got[0]["id"] == "c1" and got[0]["outline_index"] == 1

    def test_shipped_records_fall_back_to_the_outline(self):
        # The 519 predate the contract; their outline IS the claim set — which is
        # exactly how both hand-grading passes treated them.
        got = C.claims_of(ans())
        assert len(got) == 2 and got[1]["id"] == "c2"

    def test_blank_claims_are_dropped_not_counted(self):
        got = C.claims_of(ans(claims=[{"claim": " ", "outline_index": 0},
                                      {"claim": "Real.", "outline_index": 1}]))
        assert len(got) == 1


class TestVerify:
    def test_entailed_kept_everything_else_dropped(self, monkeypatch):
        fake = FakeJudge(verify_labels={1: "not_entailed"})
        monkeypatch.setattr(llm, "run_pass", fake)
        rec = C.verify_question(ans(), basis=[{"claim": "b"}])
        assert [c["verdict"] for c in rec["claims"]] == ["entailed", "not_entailed"]
        assert rec["n_kept"] == 1

    def test_retirement_below_min_claims(self, monkeypatch):
        # One survivor is a coin flip; S1 already refuses packs that thin, so a
        # question reaching this state is refused here rather than shipped.
        fake = FakeJudge(verify_labels={1: "contradicted"})
        monkeypatch.setattr(llm, "run_pass", fake)
        assert C.verify_question(ans(), basis=[])["retired"] is True
        fake2 = FakeJudge()
        monkeypatch.setattr(llm, "run_pass", fake2)
        assert C.verify_question(ans(), basis=[])["retired"] is False

    def test_missing_verdict_defaults_to_rejection(self, monkeypatch):
        # P4's own stance, applied to transport too: a claim nobody vouched for
        # is not in the metric.
        class Silent(FakeJudge):
            def __call__(self, *a, **k):
                super().__call__(*a, **k)
                return C.VerifyOut(verdicts=[])
        monkeypatch.setattr(llm, "run_pass", Silent())
        rec = C.verify_question(ans(), basis=[])
        assert rec["retired"] and all(c["verdict"] == "not_entailed"
                                      for c in rec["claims"])

    def test_p4_roles_are_stored_and_core_counted(self, monkeypatch):
        # The over-claiming fix end to end: P4 demotes the setup claim, recall's
        # denominator shrinks to the asked-for content, and the gold gate holds
        # the gold only to core.
        fake = FakeJudge(roles={0: "context"})
        monkeypatch.setattr(llm, "run_pass", fake)
        rec = C.verify_question(ans(), basis=[])
        assert [c["role"] for c in rec["claims"]] == ["context", "core"]
        assert rec["n_kept"] == 2 and rec["n_core"] == 1 and rec["thin_core"]
        assert C.core_ids(rec) == {"c2"}
        gate = C.selftest_gold(rec)          # FakeJudge asserts everything
        assert gate["gold_recall"] == 1.0 and not gate["build_error"]

    def test_key_carries_fingerprint_example_id_and_content_digest(self, monkeypatch):
        fake = FakeJudge()
        monkeypatch.setattr(llm, "run_pass", fake)
        C.verify_question(ans(), basis=[{"claim": "b"}])
        key = fake.keys[0]
        assert key.startswith(f"[qagen-claims-verify]:[{C.P4_FINGERPRINT}]")
        assert "film_Q5_ANNIE_s_001_0" in key
        # a basis edit must not replay the old verdicts
        C.verify_question(ans(), basis=[{"claim": "DIFFERENT"}])
        assert fake.keys[1] != key


class TestGrade:
    def _claims_rec(self, monkeypatch, fake):
        monkeypatch.setattr(llm, "run_pass", fake)
        return C.verify_question(ans(), basis=[])

    def test_verdicts_join_on_id_and_holes_are_omitted(self, monkeypatch):
        # A judge that skips a claim must not shrink the denominator — recall is
        # over the claim set, and a hole would quietly inflate it.
        fake = FakeJudge(grade_labels={"c1": "asserted"})
        class Partial(FakeJudge):
            def __call__(self, system, user, schema, cache_key, model, effort="medium"):
                if schema is C.GradeOut:
                    self.keys.append(cache_key)
                    return C.GradeOut(verdicts=[
                        C._GradeVerdict(id="c1", label="asserted")])
                return fake(system, user, schema, cache_key, model, effort)
        rec = self._claims_rec(monkeypatch, fake)
        monkeypatch.setattr(llm, "run_pass", Partial())
        verdicts = C.grade_answer(rec, "some answer")
        assert verdicts == {"c1": "asserted", "c2": "omitted"}

    def test_unknown_ids_from_the_judge_are_ignored(self, monkeypatch):
        fake = FakeJudge()
        rec = self._claims_rec(monkeypatch, fake)
        class Noisy(FakeJudge):
            def __call__(self, system, user, schema, cache_key, model, effort="medium"):
                if schema is C.GradeOut:
                    return C.GradeOut(verdicts=[
                        C._GradeVerdict(id="c1", label="asserted"),
                        C._GradeVerdict(id="c99", label="asserted")])
                return fake(system, user, schema, cache_key, model, effort)
        monkeypatch.setattr(llm, "run_pass", Noisy())
        verdicts = C.grade_answer(rec, "a")
        assert "c99" not in verdicts and verdicts["c2"] == "omitted"

    def test_key_is_example_id_plus_answer_digest(self, monkeypatch):
        # The July collision lesson: the join key must be unable to collide. Two
        # answers to one question are two grading jobs; one answer graded twice
        # is one.
        fake = FakeJudge()
        rec = self._claims_rec(monkeypatch, fake)
        C.grade_answer(rec, "answer A")
        C.grade_answer(rec, "answer B")
        C.grade_answer(rec, "answer A")
        keys = [k for k in fake.keys if "claims-grade" in k]
        assert keys[0] != keys[1] and keys[0] == keys[2]
        assert f"[{C.DEFAULT_JUDGE}]" in keys[0]

    def test_a_reverified_claim_set_does_not_replay_old_verdicts(self, monkeypatch):
        # Same example_id, same answer, different kept claims -> different key.
        fake = FakeJudge()
        monkeypatch.setattr(llm, "run_pass", fake)
        rec_a = C.verify_question(ans(), basis=[])
        rec_b = C.verify_question(
            ans(claims=[{"claim": "Reworded entirely.", "outline_index": 0},
                        {"claim": "Also new.", "outline_index": 1}]), basis=[])
        C.grade_answer(rec_a, "same answer")
        C.grade_answer(rec_b, "same answer")
        keys = [k for k in fake.keys if "claims-grade" in k]
        assert keys[0] != keys[1]

    def test_score_is_two_numbers_never_summed(self):
        recall, contra = C.score({"c1": "asserted", "c2": "contradicted",
                                  "c3": "omitted", "c4": "asserted"})
        assert (recall, contra) == (0.5, 0.25)
        assert C.score({}) == (0.0, 0.0)

    def test_recall_is_over_core_contradiction_over_everything(self):
        # The over-claiming fix: an answer that nails the asked-for content but
        # skips the setup scores full recall; inverting the setup still costs.
        verdicts = {"c1": "omitted",       # context, skipped — free
                    "c2": "asserted",      # core
                    "c3": "contradicted"}  # context, inverted — scored
        recall, contra = C.score(verdicts, core={"c2"})
        assert recall == 1.0
        assert contra == pytest.approx(1 / 3)


class TestGoldGate:
    """The invariant: the gold scores 1.0 by construction, and anything less is a
    BUILD ERROR at S3b — never a scoring-time filter (the rubric's selftest was a
    scoring-time filter, and its output was never applied)."""

    def test_gold_that_asserts_every_claim_passes(self, monkeypatch):
        fake = FakeJudge()
        monkeypatch.setattr(llm, "run_pass", fake)
        rec = C.verify_question(ans(), basis=[])
        got = C.selftest_gold(rec)
        assert got["gold_recall"] == 1.0 and not got["build_error"]

    def test_a_gap_is_a_build_error(self, monkeypatch):
        fake = FakeJudge(grade_labels={"c2": "omitted"})
        monkeypatch.setattr(llm, "run_pass", fake)
        rec = C.verify_question(ans(), basis=[])
        got = C.selftest_gold(rec)
        assert got["build_error"] and got["gold_gaps"] == ["c2"]


class TestAnswerChecks:
    """P2-v2's deterministic contract checks (the prose→claims direction needs a
    judge and belongs to S3b; these are the regex-checkable half)."""

    def _draft(self):
        return {"answer_outline": [{"claim": "a"}, {"claim": "b"},
                                   {"claim": "c"}]}

    def _gold(self, claims, dropped=(), why="", words=90):
        # claims: (text, outline_index) or (text, outline_index, role)
        entries = [(t + ("core",))[:3] for t in claims]
        return GoldAnswer(answer="w " * words, dropped=list(dropped),
                          dropped_why=why,
                          claims=[GoldClaim(claim=c, outline_index=i, role=r)
                                  for c, i, r in entries])

    def test_clean_contract_passes(self):
        gold = self._gold([("A.", 0), ("B.", 1)], dropped=[2], why="ungrounded")
        assert answer_checks(self._draft(), gold) == []

    def test_invented_claim_is_caught(self):
        gold = self._gold([("A.", 0), ("X.", 7)], dropped=[1, 2], why="thin")
        assert "claim_without_provenance" in answer_checks(self._draft(), gold)

    def test_unaccounted_outline_claim_is_caught(self):
        # Kept nor dropped: the outline claim just vanished. Silence is the one
        # disposition the contract forbids.
        gold = self._gold([("A.", 0), ("B.", 1)])
        assert "unaccounted_outline_claim" in answer_checks(self._draft(), gold)

    def test_fanout_is_legal_but_a_silent_drop_still_needs_a_reason(self):
        # Splitting one compound outline claim into two atomic ones is
        # atomization, not invention — the pilot showed S2 doing exactly this,
        # correctly. The missing-reason check is unchanged.
        gold = self._gold([("A.", 0), ("A2.", 0)], dropped=[1, 2])
        got = answer_checks(self._draft(), gold)
        assert "drop_without_reason" in got
        assert "claim_without_provenance" not in got

    def test_too_few_claims(self):
        gold = self._gold([("A.", 0)], dropped=[1, 2], why="thin")
        assert "too_few_claims" in answer_checks(self._draft(), gold)

    def test_context_claims_do_not_count_toward_the_floor(self):
        # Two claims, but one is setup: the question's content is one claim, and
        # the check must say so rather than let context pad the floor.
        gold = self._gold([("Setup.", 0, "context"), ("Core.", 1)],
                          dropped=[2], why="thin")
        assert "too_few_claims" in answer_checks(self._draft(), gold)


class TestJoin:
    def test_join_key_is_film_plus_normalized_question_text(self):
        # q_type is a type, not an id — the 70%-collision lesson, kept.
        a = C._join_key("f", "  In the club,  what does Annie believe? ")
        b = C._join_key("f", "in the club, what does annie believe?")
        assert a == b


class TestClaimStyleChecks:
    """Pilot-learned style rules: compounds made the judge strictly refuse
    half-satisfied claims, locators turned a content match into a contradiction,
    and screenplay capitals leaked from the roster into prose and claims."""

    def _one(self, text, role="core"):
        return GoldAnswer(answer="w " * 90, dropped=[2], dropped_why="thin",
                          claims=[GoldClaim(claim=text, outline_index=0, role=role),
                                  GoldClaim(claim="Frida stays calm.",
                                            outline_index=1, role=role)])

    def test_compound_claim(self):
        gold = self._one("Sterling points at the table while explaining the seat.")
        assert "compound_claim" in answer_checks(self._draft(), gold)

    def test_locator_in_claim(self):
        gold = self._one("On Arthur's phone call, Monk learns of the offer.")
        assert "locator_in_claim" in answer_checks(self._draft(), gold)

    def test_caps_name_in_claim(self):
        gold = self._one("CHARLIE CALE accepts the revised account.")
        assert "caps_name_in_claim" in answer_checks(self._draft(), gold)

    def test_clean_claims_pass_style(self):
        gold = self._one("Monk learns that a publisher offered $750,000.")
        got = answer_checks(self._draft(), gold)
        assert not {"compound_claim", "locator_in_claim",
                    "caps_name_in_claim"} & set(got)

    def _draft(self):
        return {"answer_outline": [{"claim": "a"}, {"claim": "b"}, {"claim": "c"}]}


class TestSimilarityBesideTheJudge:
    """Every graded answer carries reference-overlap numbers as well as verdicts.

    The two halves fail in opposite directions and are only useful together: an
    answer can carry every content word of the gold and assert its negation (high
    overlap, recall 0), and it can state every core claim in its own vocabulary
    (low overlap, recall 1). What these lock is that the free half is computed
    over the *metric's own* denominator and from the *same* (answer, gold, claim
    set) triple the judge graded — a second join is how two numbers about one
    answer quietly become numbers about two.
    """

    def _verified(self, monkeypatch, roles=None):
        monkeypatch.setattr(llm, "run_pass", FakeJudge(roles=roles or {}))
        return C.verify_question(ans(), basis=[])

    def test_similarity_uses_the_metric_s_core_denominator(self, monkeypatch):
        # c2 is context: it must not be in the claim-side denominator, exactly as
        # it is not in recall's.
        rec = self._verified(monkeypatch, roles={1: "context"})
        assert C.core_ids(rec) == {"c1"}
        block = C.similarity_of(rec, "Annie takes Ivan to believe the deal is real.")
        assert block["core_claims"] == 1
        assert block["coverage@0.7"] == 1.0

    def test_grade_file_records_the_block_beside_the_verdicts(self, monkeypatch, tmp_path):
        rec = self._verified(monkeypatch)
        claims_p = tmp_path / "claims.jsonl"
        claims_p.write_text(json.dumps(rec) + "\n")
        answers_p = tmp_path / "answers.jsonl"
        answers_p.write_text(json.dumps({
            "film_id": rec["film_id"], "question": rec["question"],
            "answer": "Annie takes Ivan to believe the deal is real."}) + "\n")

        out = C.grade_file(answers_p, claims_path=claims_p, workers=1)
        row = json.loads(out.read_text().splitlines()[0])
        assert row["recall"] == 1.0                       # the judge's half
        assert row["similarity"]["rouge1"] > 0.5          # and the free half
        assert row["similarity"]["core_claims"] == row["n_core"]

    def test_report_recomputes_the_block_for_grades_written_before_it(
            self, monkeypatch, tmp_path, capsys):
        """An already-paid-for grade file gains the columns for free, rather than
        being graded a second time to get them."""
        rec = self._verified(monkeypatch)
        claims_p = tmp_path / "claims.jsonl"
        claims_p.write_text(json.dumps(rec) + "\n")
        (tmp_path / "answers.jsonl").write_text(json.dumps({
            "film_id": rec["film_id"], "question": rec["question"],
            "answer": "Annie takes Ivan to believe the deal is real."}) + "\n")
        grades = tmp_path / "claim_grades.jsonl"
        grades.write_text(json.dumps({                     # the pre-similarity shape
            "example_id": rec["example_id"], "film_id": rec["film_id"],
            "q_type": rec["q_type"], "question": rec["question"],
            "n_claims": 2, "n_core": 2, "verdicts": {"c1": "asserted", "c2": "asserted"},
            "recall": 1.0, "contradiction": 0.0, "judge": "x"}) + "\n")

        C.report(grades, claims_path=claims_p)
        out = capsys.readouterr().out
        assert "recomputed now from answers.jsonl" in out
        assert "GOLD (ceiling)" in out          # the claim columns are unreadable without it

    def test_report_refuses_a_partial_backfill(self, monkeypatch, tmp_path, capsys):
        """A mean over whichever answers happened to survive is a number about the
        survivors and reads as a number about the arm."""
        rec = self._verified(monkeypatch)
        claims_p = tmp_path / "claims.jsonl"
        claims_p.write_text(json.dumps(rec) + "\n")
        (tmp_path / "answers.jsonl").write_text(json.dumps({
            "film_id": rec["film_id"], "question": "A different question?",
            "answer": "Unrelated."}) + "\n")
        grades = tmp_path / "claim_grades.jsonl"
        grades.write_text(json.dumps({
            "example_id": rec["example_id"], "film_id": rec["film_id"],
            "q_type": rec["q_type"], "question": rec["question"],
            "n_claims": 2, "n_core": 2, "verdicts": {"c1": "asserted"},
            "recall": 1.0, "contradiction": 0.0, "judge": "x"}) + "\n")

        C.report(grades, claims_path=claims_p)
        out = capsys.readouterr().out
        assert "not recorded on these grades" in out
        assert "R1" not in out.split("textual similarity")[-1]

    def test_the_judge_and_the_free_half_disagree_on_an_inverted_answer(
            self, monkeypatch):
        """The measured failure this pairing exists to make visible: the v2 agent
        answer that named both characters, quoted the right subtitles, and
        asserted the opposite belief."""
        monkeypatch.setattr(llm, "run_pass",
                            FakeJudge(grade_labels={"c1": "contradicted",
                                                    "c2": "contradicted"}))
        rec = C.verify_question(ans(), basis=[])
        inverted = "Annie takes Ivan to believe the deal is not real."
        verdicts = C.grade_answer(rec, inverted)
        recall, contradiction = C.score(verdicts, C.core_ids(rec))
        block = C.similarity_of(rec, inverted)
        assert recall == 0.0 and contradiction == 1.0     # the judge sees it
        assert block["rouge1"] > 0.8                      # the overlap cannot
