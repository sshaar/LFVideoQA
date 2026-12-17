"""Tests for S1's prompt assembly. No network: everything here is pure.

The API call itself is one line (`run_pass`); what can silently go wrong is what
goes INTO it — which exemplars, which rules, and whether a cached reply is the reply
those rules produced.
"""
from __future__ import annotations

import sys
from pathlib import Path

from lfvqa.dataset.qa.context import ContextPack
from lfvqa.dataset.qa.draft import (ANSWER_CONTRACT, OUTLINE_MAX, OUTLINE_MIN,
                                  draft_lints, real_claims,
                                  P1_FINGERPRINT, Q_TYPE_SPEC,
                                  P1_SYSTEM, build_user_prompt)
from lfvqa.dataset.qa.lints import lint
from lfvqa.dataset.qa.exemplars import EXEMPLAR_FILM, exemplars_for, load_exemplars


def pack(film_id="anora-2024", q_type="Q4") -> ContextPack:
    return ContextPack(
        film_id=film_id, q_type=q_type, holder="ANI",
        anchor={"scene_id": "s_015", "t_start": 10.0, "t_end": 40.0, "anchored": True},
        basis=[{"about": "IVAN", "claim": "c", "source": "shared_witnessing"}],
        scenes=[{"scene_id": "s_015", "location": "CLUB", "summary": "s",
                 "canonical_events": []}],
        roster={"ANI": [], "IVAN": []}, name_budget=["ANI", "IVAN"],
        forbidden_names=["DAY GUARD"], named_later=[{"name": "KLARA", "named_at": 900.0}],
        notes=[])


class TestExemplars:
    def test_bank_loads_by_q_type(self):
        bank = load_exemplars()
        assert bank, "exemplar doc should parse"
        assert len(exemplars_for("Q4", 2)) == 2

    def test_unknown_q_type_gets_nothing_rather_than_the_wrong_pattern(self):
        # An exemplar teaches the reasoning pattern; the wrong pattern is worse than
        # none, so this must not fall back to another type's.
        assert exemplars_for("Q99", 2) == []


class TestPromptAssembly:
    def test_exemplars_are_injected_for_a_different_film(self):
        prompt = build_user_prompt(pack(film_id="anora-2024"))
        assert "EXEMPLARS" in prompt

    def test_the_exemplar_film_is_never_shown_its_own_exemplars(self):
        # Every exemplar is from bugonia. Drafting a bugonia pack with them would show
        # the drafter worked golds for the very film it is writing about.
        prompt = build_user_prompt(pack(film_id=EXEMPLAR_FILM))
        assert "EXEMPLARS" not in prompt

    def test_pack_and_type_spec_reach_the_prompt(self):
        prompt = build_user_prompt(pack(q_type="Q4"))
        assert "QUESTION_TYPE: Q4" in prompt and "source attribution" in prompt.lower()
        assert "CONTEXT PACK" in prompt and '"name_budget"' in prompt

    def test_naming_lists_reach_the_prompt(self):
        prompt = build_user_prompt(pack())
        assert "DAY GUARD" in prompt      # forbidden
        assert "KLARA" in prompt          # named_later


class TestRules:
    def test_p1_forbids_leaking_the_belief_contents(self):
        # The first run leaked: a Q1 draft recited the false belief it was testing
        # ("still wrongly thinks he has a bleeding leg... that they ran him over").
        # P1-v2 states this as topic-vs-value and adds the strike-the-shared-words
        # self-check, because v1's prose rule was obeyed narrowly — the belief's
        # words stayed out while the answer's whole structure leaked, and 18% of
        # shipped questions ended up containing half their own first gold claim.
        assert "Name what the belief is ABOUT" in P1_SYSTEM
        assert "Never state what it says" in P1_SYSTEM

    def test_p1_bans_the_two_shapes_v1_recommended(self):
        # v1 told the drafter to defeat yes/no tails by posing "a real alternative
        # ('told directly, or worked out from what she sees?')" or by appending
        # "and what earlier moments support that reading?". Those two rules
        # produced 23% disjunctive and 54% two-part questions. v2 bans both.
        assert 'No "A, or B?" alternatives' in P1_SYSTEM
        assert "and what supports that reading?" in P1_SYSTEM
        assert "or does she infer it" not in P1_SYSTEM

    def test_p1_has_a_refusal_path(self):
        # A drafter that must always produce a question will produce one from a
        # pack that cannot carry it.
        assert "REFUSE A THIN PACK" in P1_SYSTEM
        assert 'verdict="thin"' in P1_SYSTEM

    def test_p1_caps_the_anchor_and_the_outline(self):
        assert "At most 12 words before your first question word" in P1_SYSTEM
        assert f"{OUTLINE_MIN} to {OUTLINE_MAX} claims" in P1_SYSTEM

    def test_p1_carries_the_three_way_naming_rule(self):
        for field in ("name_budget", "named_later", "forbidden_names"):
            assert field in P1_SYSTEM

    def test_p1_says_to_trust_the_lists_over_the_scene_prose(self):
        # ~58% of packs contain a name their own lists withhold, because pass1
        # summaries are annotations rather than the film.
        assert "annotation talking" in P1_SYSTEM

    def test_fingerprint_tracks_the_prompt(self):
        # Folded into the cache key: editing P1 must invalidate its own cached drafts
        # rather than replay answers written under the old rules.
        import hashlib
        assert P1_FINGERPRINT == hashlib.sha1(P1_SYSTEM.encode()).hexdigest()[:8]


class TestTypeSpecs:
    """The type spec is injected into every user prompt and is more specific than
    the system rules, so it wins any disagreement. v1's specs dictated the two
    shapes P1-v2 bans — Q4 was literally "told, or inferred from behaviour?" — which
    is how a system prompt forbidding a shape and a corpus full of it coexisted."""

    def test_no_spec_carries_a_banned_shape(self):
        dirty = {}
        for q_type, spec in Q_TYPE_SPEC.items():
            hits = [h for h in lint(spec, q_type=q_type)
                    if h in ("disjunctive", "two_part", "truth_reveal")]
            if hits:
                dirty[q_type] = hits
        assert not dirty, dirty

    def test_q4_no_longer_hands_over_the_alternatives(self):
        assert "told, or inferred" not in Q_TYPE_SPEC["Q4"]
        assert "Never offer the routes as alternatives" in Q_TYPE_SPEC["Q4"]

    def test_q3_no_longer_announces_the_gap(self):
        assert "what is actually true" not in Q_TYPE_SPEC["Q3"]
        assert "Do NOT signal that X is mistaken" in Q_TYPE_SPEC["Q3"]

    def test_the_evidence_requirement_moved_to_the_answer_contract(self):
        # It used to ride on each question ("and on what evidence?"). It now binds
        # every answer and is announced in none of them.
        assert "on what evidence" not in Q_TYPE_SPEC["Q5"]
        assert "names the on-screen basis it rests on" in ANSWER_CONTRACT
        assert "do not restate it in the question text" in ANSWER_CONTRACT

    def test_the_contract_reaches_the_prompt(self):
        assert ANSWER_CONTRACT in build_user_prompt(pack())


class TestPackReading:
    def test_p1_explains_the_joined_target_state(self):
        # The field exists only because context.join_target_state adds it; a pack
        # field the prompt never names is a blob the drafter has to guess at.
        assert "target_state" in P1_SYSTEM
        assert "WHAT THE OTHER PERSON ACTUALLY BELIEVES" in P1_SYSTEM

    def test_p1_points_at_the_witness_lists_as_ground_truth(self):
        assert "participants" in P1_SYSTEM and "witnesses" in P1_SYSTEM


class TestPaddedOutlines:
    """Strict mode always emits every field, so the model pads list fields with
    blanks: 2 of the first 13 P1-v2 drafts came back as four real claims plus a
    fifth {"claim": "", "source_path": ""}. Dropping a null is not repairing a
    question."""

    def _draft(self, n_real, n_blank):
        from lfvqa.dataset.qa.draft import DraftQA, OutlineClaim
        return DraftQA(
            verdict="usable", thin_reason="",
            question="In the hallway, what does Ani take Ivan to know?",
            answer_outline=[OutlineClaim(claim=f"c{i}", source_path="s")
                            for i in range(n_real)]
            + [OutlineClaim(claim="", source_path="") for _ in range(n_blank)],
            scene_anchors=[], names_used=[], distractor="Ivan told her.")

    def test_blank_claims_are_dropped(self):
        assert len(real_claims(self._draft(4, 1))) == 4
        assert len(real_claims(self._draft(2, 3))) == 2

    def test_padding_does_not_trip_outline_size(self):
        assert "outline_size" not in draft_lints(pack(), self._draft(4, 1))

    def test_a_genuinely_oversized_outline_still_trips(self):
        assert "outline_size" in draft_lints(pack(), self._draft(5, 0))
        assert "outline_size" in draft_lints(pack(), self._draft(1, 4))
