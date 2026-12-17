"""Tests for the pack gate and the first-order join. No network: everything is pure.

Two of these encode bugs the gate had on its first run, both of which made it
*over*-refuse. A gate that quietly drops good packs looks exactly like a gate that
is working, so they are pinned:

* case — belief records name characters in the screenplay's uppercase, pass-1
  events name them in title case, and the two are inconsistent across films. An
  exact-match presence check reported 433 packs (8% of the pool) as "the holder
  was not at any cited event", including Art Donaldson in a three-person scene he
  is a participant in.
* Q1's subject — its basis is a cohort, one record per character, each with its own
  ``witnessed_event_ids``, while ``pack.holder`` is only one member. Checking the
  holder against another character's events flagged four leads as absent.
"""
from __future__ import annotations

from lfvqa.dataset.qa.context import ContextPack
from lfvqa.dataset.qa.packgate import (has_tension, refusals, subject_of, warnings)


def make(**kw) -> ContextPack:
    base = dict(
        film_id="challengers-2024", q_type="Q5", holder="ART DONALDSON",
        anchor={"scene_id": "s_023", "t_start": 1.0, "t_end": 9.0, "anchored": True},
        basis=[{"about": "TASHI DONALDSON", "claim": "c", "basis": ["e_023_1"]}],
        scenes=[{"scene_id": "s_023", "location": "ROOM", "summary": "",
                 "canonical_events": [
                     {"event_id": "e_023_1", "description": "d",
                      "participants": ["Art Donaldson"],
                      "witnesses": ["Tashi Donaldson"]}]}],
        roster={"ART DONALDSON": ["ART"], "TASHI DONALDSON": ["TASHI"]},
        name_budget=["ART DONALDSON", "TASHI DONALDSON"],
        forbidden_names=[], named_later=[], notes=[])
    base.update(kw)
    return ContextPack(**base)


class TestPresence:
    def test_case_folded_match_is_not_a_refusal(self):
        # 'ART DONALDSON' in the basis, 'Art Donaldson' in the events.
        assert refusals(make()) == []

    def test_alias_match_counts(self):
        pack = make(scenes=[{"scene_id": "s_023", "location": "R", "summary": "",
                             "canonical_events": [
                                 {"event_id": "e_023_1", "description": "d",
                                  "participants": ["ART"], "witnesses": ["TASHI"]}]}])
        assert "holder_absent_from_cited_events" not in refusals(pack)

    def test_holder_genuinely_absent_is_refused(self):
        # The american-fiction case: Coraline is credited with a realization from
        # events on a beach where only Monk and Agnes are present.
        pack = make(holder="CORALINE WILSON",
                    roster={"CORALINE WILSON": [], "MONK": []},
                    basis=[{"about": "MONK", "claim": "c", "basis": ["e_023_1"]}],
                    scenes=[{"scene_id": "s_023", "location": "BEACH", "summary": "",
                             "canonical_events": [
                                 {"event_id": "e_023_1", "description": "d",
                                  "participants": ["MONK", "AGNES"],
                                  "witnesses": ["MONK"]}]}])
        assert "holder_absent_from_cited_events" in refusals(pack)

    def test_q1_checks_each_records_own_character(self):
        # The cohort record's subject is `character`, not the pack's holder.
        record = {"character": "PATRICK ZWEIG", "knows": True,
                  "witnessed_event_ids": ["e_023_1"]}
        assert subject_of(record, "ART DONALDSON") == "PATRICK ZWEIG"
        assert subject_of({"about": "X"}, "ART DONALDSON") == "ART DONALDSON"

    def test_unwitnessed_basis(self):
        pack = make(scenes=[{"scene_id": "s_023", "location": "R", "summary": "",
                             "canonical_events": [
                                 {"event_id": "e_023_1", "description": "d",
                                  "participants": ["Art Donaldson"],
                                  "witnesses": []}]}])
        assert "unwitnessed_basis" in refusals(pack)

    def test_cited_events_missing(self):
        assert "cited_events_missing" in refusals(
            make(basis=[{"about": "TASHI DONALDSON", "claim": "c",
                         "basis": ["e_999_9"]}]))


class TestHolder:
    def test_role_label_holder(self):
        assert "role_label_holder" in refusals(make(holder="LINE JUDGE"))

    def test_never_named_holder(self):
        assert "holder_never_named" in refusals(
            make(holder="STACY", forbidden_names=["STACY"]))

    def test_a_named_person_passes(self):
        assert "role_label_holder" not in refusals(make(holder="TASHI DONALDSON"))


class TestTension:
    def test_a_bare_meta_record_has_none(self):
        # Pass-2b's {about, claim, type, source, basis, confidence} has no field
        # that could say the belief is false — 38% of the shipped corpus.
        assert has_tension(make()) is False
        assert "no_tension" in warnings(make())

    def test_the_join_supplies_it(self):
        pack = make(basis=[{"about": "TASHI DONALDSON", "claim": "c",
                            "basis": ["e_023_1"],
                            "target_holds_false_belief": True,
                            "target_state": {"about": "TASHI DONALDSON",
                                             "scene_id": "s_023",
                                             "false_beliefs_held": ["x"]}}])
        assert has_tension(pack) is True
        assert "no_tension" not in warnings(pack)

    def test_native_tension_fields_still_count(self):
        assert has_tension(make(q_type="Q3", basis=[{"false_belief": "f",
                                                     "scene_id": "s_023"}])) is True
        assert has_tension(make(q_type="Q7", basis=[{"proposition": "p",
                                                     "believed_by_c": False}])) is True

    def test_tension_is_advisory_not_a_refusal(self):
        # A corpus of only dramatic beliefs is its own bias; this belongs to
        # ranking, and select.score() owns the trade-off.
        assert refusals(make()) == []


class TestCollectiveHolders:
    def test_a_collective_is_not_a_mind(self):
        # The extractor emits these as holders. "What does EVERYBODY believe" has
        # no single holder to be right or wrong about; Q1 asks that properly, per
        # character.
        for who in ("EVERYBODY", "THE GROUP", "FANS", "ANALYSTS", "SIBLINGS"):
            assert "role_label_holder" in refusals(make(holder=who)), who

    def test_the_regex_does_not_eat_real_characters(self):
        # Only the naming refusal is asserted: `make()`'s fixture event has Art
        # Donaldson as its participant, so any other holder is legitimately absent
        # from it and would fail an == [] check for an unrelated reason.
        for who in ("TASHI DONALDSON", "CHARLIE CALE", "MONK", "FRIDA",
                    "ART DONALDSON", "PATRICK ZWEIG"):
            assert "role_label_holder" not in refusals(make(holder=who)), who


class TestAnchorScenePresence:
    """Q3 records are {false_belief, scene_id} and Q7 records name no events either,
    so 385/388 Q3 and 554/561 Q7 packs cite nothing and the cited-event check never
    runs on them. gpt-5.6-sol refused such a pack ("Natalie is neither a participant
    nor a witness in the anchored scene") while this gate passed it."""

    def _q3(self, present):
        who = "Natalie" if present else "Someone Else"
        return make(q_type="Q3", holder="NATALIE",
                    roster={"NATALIE": []},
                    basis=[{"false_belief": "f", "scene_id": "s_023"}],
                    scenes=[{"scene_id": "s_023", "location": "R", "summary": "",
                             "canonical_events": [
                                 {"event_id": "e_023_1", "description": "d",
                                  "participants": [who], "witnesses": [who]}]}])

    def test_absent_from_the_anchor_scene_is_refused(self):
        assert "holder_absent_from_anchor_scene" in refusals(self._q3(False))

    def test_present_in_the_anchor_scene_passes(self):
        assert "holder_absent_from_anchor_scene" not in refusals(self._q3(True))

    def test_a_scene_with_no_events_cannot_convict(self):
        # Absence of evidence is not evidence of absence: some scenes carry a
        # summary and no canonical_events at all.
        pack = make(q_type="Q3", holder="NATALIE", roster={"NATALIE": []},
                    basis=[{"false_belief": "f", "scene_id": "s_023"}],
                    scenes=[{"scene_id": "s_023", "location": "R", "summary": "s",
                             "canonical_events": []}])
        assert "holder_absent_from_anchor_scene" not in refusals(pack)

    def test_arc_types_are_exempt(self):
        # An arc spans the film and thin_arc() drops intermediate moments, so the
        # anchor scene is one surviving beat among many.
        pack = make(q_type="N1", holder="NATALIE", roster={"NATALIE": []},
                    basis=[{"scene_id": "s_023", "revisions": ["r"]}],
                    scenes=[{"scene_id": "s_023", "location": "R", "summary": "",
                             "canonical_events": [
                                 {"event_id": "e_023_1", "description": "d",
                                  "participants": ["Monk"], "witnesses": ["Monk"]}]}])
        assert "holder_absent_from_anchor_scene" not in refusals(pack)
