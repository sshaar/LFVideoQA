"""Tests for the P1-v2 question-shape lints. No network: everything here is pure.

Each rule is tested twice — on a question from the shipped corpus that it exists to
catch, and on the v2 rewrite of that same question, which must come back clean. A
lint that fires on the bad case but also on the good one is worse than no lint: it
would reject every redraft and the drafter would never converge.
"""
from __future__ import annotations

import re

from lfvqa.dataset.qa.exemplars import load_exemplars
from lfvqa.dataset.qa.lints import (ANSWER_OVERLAP_MAX, PREAMBLE_MAX_WORDS,
                                  anchor_of, answer_overlap, lint, polar_tail)


class TestEachRule:
    def test_answer_in_question(self):
        # Shipped poker-face Q4. The question supplies the proposition, both
        # participants and both options; the gold claim is 75% contained in it.
        claim = "Charlie tells Natalie directly that Cliff has apprehended Jerry."
        leaky = ("When Charlie reaches Natalie in the crowded back hallway, how does "
                 "Natalie learn that Jerry has been apprehended—does Charlie tell her "
                 "directly, or does Natalie work it out from what she sees?")
        assert "answer_in_question" in lint(leaky, first_claim=claim)
        clean = ("In the crowded back hallway, what does Natalie come to know about "
                 "Jerry?")
        assert "answer_in_question" not in lint(clean, first_claim=claim)

    def test_answer_overlap_is_a_fraction_of_the_claim(self):
        assert answer_overlap("what does Camilla think about the phones",
                              "Camilla thinks the phone attempt failed") > 0.0
        assert answer_overlap("anything", "") == 0.0

    def test_two_part(self):
        assert "two_part" in lint("At the beach overlook, how does Tashi receive the "
                                  "claim, and what supports that reading?")
        assert "two_part" not in lint("At the beach overlook, how does Tashi receive "
                                      "the claim?")

    def test_long_preamble_counts_words_before_the_first_wh(self):
        long = ("Right after Rory reveals the lawsuit that undercuts Emily's proposal "
                "in the morning meeting, who is mistaken?")
        assert len(anchor_of(long).split()) > PREAMBLE_MAX_WORDS
        assert "long_preamble" in lint(long)
        assert "long_preamble" not in lint("In the morning meeting, who is mistaken?")

    def test_arc_types_may_name_their_span(self):
        # "trace X from the first check-in to the hives" is the type's definition,
        # not a leak — an arc question has to say which arc.
        arc = ("By the time Patrick and Art embrace through the net at the end of the "
               "final match, how has Patrick's understanding developed?")
        assert "long_preamble" in lint(arc, q_type="Q5")
        assert "long_preamble" not in lint(arc, q_type="N1")

    def test_disjunctive(self):
        assert "disjunctive" in lint("In the hallway, does Charlie tell her, or does "
                                     "she work it out from what she sees?")
        assert "disjunctive" not in lint("In the hallway, how does she come to know it?")

    def test_disjunctive_ignores_an_or_in_the_anchor(self):
        # ' or ' before the first comma is scene-setting, not an alternative being
        # offered to the answerer.
        assert "disjunctive" not in lint(
            "In the locker room or the sauna, what does Patrick believe?")

    def test_truth_reveal(self):
        assert "truth_reveal" in lint("On the call, what does Bosco believe Monk "
                                      "feels, and what is actually true?")
        assert "truth_reveal" not in lint("On the call, how does Bosco read Monk's "
                                          "attitude to the title?")

    def test_narrated_anchor(self):
        assert "narrated_anchor" in lint("After the publishers accept Monk's demand, "
                                         "how does Bosco read him?")
        assert "narrated_anchor" not in lint("On the publishers' conference call, how "
                                             "does Bosco read Monk?")

    def test_role_holder(self):
        assert "role_holder" in lint("What does the line judge believe?",
                                     holder="LINE JUDGE")
        assert "role_holder" in lint("What does Stacy believe?", holder="STACY",
                                     forbidden_names=["STACY"])
        assert "role_holder" not in lint("What does Tashi believe?",
                                         holder="TASHI DONALDSON")

    def test_polar_tail_still_works_and_allows_the_wh_head(self):
        assert polar_tail("Does Annie believe him?") == ["polar_tail"]
        assert polar_tail("What does Annie believe is behind the door?") == []


class TestCorpusEvidence:
    def test_a_clean_v2_question_passes_everything(self):
        assert lint("On the publishers' conference call about Monk's book, how does "
                    "John Bosco read Monk's attitude to the title they settle on?",
                    first_claim="John Bosco believes Monk is genuinely proud of the "
                                "provocative new title.",
                    holder="JOHN BOSCO", q_type="Q3") == []

    def test_the_shipped_question_it_replaces_fails_four_ways(self):
        got = lint("Just before the conference call ends, after the publishers accept "
                   "Monk's demand to retitle his book \u201cFuck,\u201d what does John "
                   "Bosco believe Monk feels about the decision, and what does Monk's "
                   "reaction show is actually true?",
                   holder="JOHN BOSCO", q_type="Q3")
        assert {"long_preamble", "narrated_anchor", "two_part", "truth_reveal"} <= set(got)

    def test_every_active_exemplar_is_clean(self):
        # The drafter copies the shots over the prose rules, so a bank that breaks
        # the rules teaches the defect whatever P1 says. This is the guard that
        # keeps the two in agreement.
        bank = load_exemplars()
        dirty = []
        for q_type in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8",
                       "N1", "N2", "N3"):
            for chunk in bank.get(q_type, []):
                m = re.search(r"\bQ:\s*(.+?)\s*(?:Gold:)", " ".join(chunk.split()))
                assert m, f"{q_type}: exemplar has no Q:/Gold: pair"
                hits = lint(m.group(1), q_type=q_type)
                if hits:
                    dirty.append((q_type, hits, m.group(1)[:70]))
        assert not dirty, dirty


class TestThresholds:
    def test_overlap_threshold_is_the_documented_one(self):
        assert ANSWER_OVERLAP_MAX == 0.5

    def test_preamble_budget_is_the_documented_one(self):
        assert PREAMBLE_MAX_WORDS == 12


class TestAmbiguousAnchor:
    """56% of the gate-passing pool shares its anchor location with another scene
    the holder is in — `CORNER SUITE 2` occurs 3 times, `PHIL'S TIRE TOWN
    CHALLENGER` 11. An anchor naming only the place leaves several valid answers.
    The drafter cannot see this (3-scene window out of ~120), so the count comes
    from the pack."""

    SHORT = "In the utility hallway, what does Louis come to know about Jerry?"
    LONG = ("In the utility hallway just after the shift change, what does Louis "
            "come to know about Jerry?")

    def test_a_bare_place_anchor_is_flagged_when_rivals_exist(self):
        assert "ambiguous_anchor" in lint(self.SHORT, location_rivals=2)

    def test_the_same_anchor_is_fine_when_the_place_is_unique(self):
        assert "ambiguous_anchor" not in lint(self.SHORT, location_rivals=0)

    def test_a_disambiguated_anchor_passes(self):
        assert lint(self.LONG, location_rivals=2) == []

    def test_the_budget_stretches_only_when_disambiguation_is_needed(self):
        # 15 anchor words: over the 12-word budget, under the 18-word one.
        q = ("In the crowded utility hallway on the night shift right after the "
             "change of guard, what does Louis know?")
        assert "long_preamble" in lint(q, location_rivals=0)
        assert "long_preamble" not in lint(q, location_rivals=2)

    def test_arc_types_are_exempt(self):
        # An arc anchor is an endpoint marker, not a pinpoint.
        assert "ambiguous_anchor" not in lint(self.SHORT, q_type="N1",
                                              location_rivals=5)
