"""Tests for the §6-A extraction-quality gate.

Synthetic films throughout — the real belief store is gitignored and cluster-local.
Several cases below are regressions for mistakes this checker made against the real
corpus, where a wrong denominator or a conflated finding either flattered the data
or condemned it unfairly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from lfvqa.dataset.qa.integrity import audit, check_presence, check_referential, check_temporal
from lfvqa.dataset.qa.records import FilmRecords


def film(scenes=None, first_order=None, meta=None, roster=("ANNIE", "SMOKE")) -> FilmRecords:
    return FilmRecords(
        film_id="test-film", model="m",
        roster={r: {"canonical_name": r, "aliases": []} for r in roster},
        scenes=scenes if scenes is not None else [scene()],
        first_order=first_order or {}, meta_beliefs=meta or {})


def scene(sid="s_001", present=("ANNIE", "SMOKE"), events=None):
    return {"scene_id": sid, "location": "X", "summary": "y",
            "characters_present": list(present),
            "canonical_events": events if events is not None
            else [{"event_id": f"e_{sid[2:]}_1", "description": "d",
                   "participants": ["ANNIE"], "witnesses": ["ANNIE"]}]}


def update(sid="s_001", presence="on_screen", **kw):
    base = {"scene_id": sid, "presence": presence, "witnessed_event_ids": [],
            "told": [], "inferred": [], "false_beliefs_held": [], "revisions": [],
            "emotional_state": ""}
    base.update(kw)
    return base


def timeline(char="ANNIE", updates=None):
    return {char: {"character_id": char, "initial_beliefs": [], "updates": updates or []}}


def kinds(findings):
    return {f.kind for f in findings}


class TestReferential:
    def test_dangling_event_id(self):
        f = film(first_order=timeline(updates=[update(witnessed_event_ids=["e_099_9"])]))
        assert "dangling_event_id" in kinds(check_referential(f))

    def test_valid_event_id_is_clean(self):
        f = film(first_order=timeline(updates=[update(witnessed_event_ids=["e_001_1"])]))
        assert "dangling_event_id" not in kinds(check_referential(f))

    def test_unknown_character_in_told(self):
        f = film(first_order=timeline(updates=[update(
            told=[{"proposition": "p", "source_character": "NOBODY",
                   "scene_id": "s_001", "believed_by_c": True}])]))
        assert "unknown_character" in kinds(check_referential(f))

    def test_basis_may_cite_a_prior_belief_but_witnessed_may_not(self):
        ok = film(first_order=timeline(updates=[update(
            inferred=[{"claim": "c", "basis": ["B12"], "confidence": "high"}])]))
        assert "belief_ref_not_allowed" not in kinds(check_referential(ok))
        bad = film(first_order=timeline(updates=[update(witnessed_event_ids=["B12"])]))
        assert "belief_ref_not_allowed" in kinds(check_referential(bad))

    def test_unparseable_ref(self):
        f = film(first_order=timeline(updates=[update(
            inferred=[{"claim": "c", "basis": ["the kitchen scene"], "confidence": "low"}])]))
        assert "unparseable_ref" in kinds(check_referential(f))


class TestPresence:
    def test_impossible_perception_is_flagged(self):
        # SMOKE witnesses an event in a scene he is not present in.
        f = film(scenes=[scene(present=["ANNIE"])],
                 first_order=timeline("SMOKE", [update(witnessed_event_ids=["e_001_1"])]))
        found = [x for x in check_presence(f) if x.kind == "witness_while_absent"]
        assert found and found[0].severity == "high"

    def test_pass1_under_listing_is_separated_and_low_severity(self):
        # SMOKE is in the scene; pass1 just didn't list him among the event's
        # witnesses. On bugonia this is 73 of 93 such findings — counting it as a
        # defect would condemn films for someone else's incomplete field.
        f = film(scenes=[scene(present=["ANNIE", "SMOKE"])],
                 first_order=timeline("SMOKE", [update(witnessed_event_ids=["e_001_1"])]))
        found = [x for x in check_presence(f) if x.kind == "witness_not_listed_pass1_gap"]
        assert found and found[0].severity == "low"

    def test_empty_presence_data_is_unverifiable_not_a_violation(self):
        # 7.8% of real pass1 scenes list nobody present. Missing data is not evidence
        # of absence; judging against it once manufactured 29k false findings.
        f = film(scenes=[scene(present=[])],
                 first_order=timeline("SMOKE", [update(witnessed_event_ids=["e_001_1"])]))
        found = [x for x in check_presence(f)
                 if x.kind == "witness_unverifiable_no_presence_data"]
        assert found and found[0].severity == "low"
        assert "witness_while_absent" not in kinds(check_presence(f))

    def test_belief_without_a_channel(self):
        f = film(first_order=timeline("ANNIE", [update(
            presence="absent_unmentioned",
            inferred=[{"claim": "c", "basis": ["e_001_1"], "confidence": "high"}])]))
        assert "belief_without_channel" in kinds(check_presence(f))

    def test_told_is_a_valid_channel_while_offscreen(self):
        f = film(first_order=timeline("ANNIE", [update(
            presence="offscreen_aware",
            told=[{"proposition": "p", "source_character": "SMOKE",
                   "scene_id": "s_001", "believed_by_c": True}])]))
        assert "belief_without_channel" not in kinds(check_presence(f))


class TestTemporal:
    def test_knowledge_before_source(self):
        f = film(scenes=[scene("s_001"), scene("s_005")],
                 first_order=timeline("ANNIE", [update("s_001", told=[
                     {"proposition": "p", "source_character": "SMOKE",
                      "scene_id": "s_005", "believed_by_c": True}])]))
        assert "knowledge_before_source" in kinds(check_temporal(f))

    def test_basis_in_the_future(self):
        f = film(scenes=[scene("s_001"), scene("s_009")],
                 first_order=timeline("ANNIE", [update("s_001", inferred=[
                     {"claim": "c", "basis": ["e_009_1"], "confidence": "high"}])]))
        assert "basis_in_the_future" in kinds(check_temporal(f))

    def test_past_basis_is_fine(self):
        f = film(scenes=[scene("s_001"), scene("s_009")],
                 first_order=timeline("ANNIE", [update("s_009", inferred=[
                     {"claim": "c", "basis": ["e_001_1"], "confidence": "high"}])]))
        assert not check_temporal(f)

    def test_meta_belief_basis_cannot_be_later_than_its_scene(self):
        f = film(scenes=[scene("s_001"), scene("s_009")],
                 meta={"ANNIE": {"character_id": "ANNIE", "target_set": ["SMOKE"],
                                 "updates": [{"scene_id": "s_001", "new_or_changed": [
                                     {"about": "SMOKE", "claim": "c", "type": "about_self",
                                      "source": "d_absence", "basis": ["e_009_1"],
                                      "confidence": "low"}]}]}})
        assert "meta_basis_in_the_future" in kinds(check_temporal(f))


class TestAudit:
    def test_denominator_counts_claims_not_empty_slots(self):
        # pass2a emits one update per (character, scene) and most are empty —
        # bugonia has 9516 slots but only ~1710 real claims. Dividing by slots turned
        # a 15% defect rate into a reassuring "0.01 per update".
        updates = [update(f"s_{i:03d}", presence="absent_unmentioned") for i in range(1, 50)]
        updates.append(update("s_001", witnessed_event_ids=["e_099_9"]))
        f = film(first_order=timeline("ANNIE", updates))
        row = audit(f)
        assert row["slots"] == 50
        assert row["records"] == 1
        assert row["claims"] == 1
        # One bad claim out of one claim must read as 1.0, not 0.02.
        assert row["violations_per_claim"] >= 1.0

    def test_eligibility_keys_off_high_severity_only(self):
        f = film(scenes=[scene(present=["ANNIE", "SMOKE"])],
                 first_order=timeline("SMOKE", [update(witnessed_event_ids=["e_001_1"])]))
        row = audit(f)
        assert row["low"] >= 1 and row["high"] == 0
        assert row["violations_per_claim"] == 0.0      # a pass1 gap must not gate a film
        assert row["all_violations_per_claim"] > 0     # but it is still reported

    def test_vindication_proxy_counts_unrevised_false_beliefs(self):
        f = film(first_order=timeline("ANNIE", [
            update("s_001", false_beliefs_held=["the twin is dead"]),
            update("s_002", false_beliefs_held=["it is a haint"],
                   revisions=[{"prior_belief": "it is a haint", "revised_to": "no",
                               "trigger_event_ids": []}]),
        ]))
        v = audit(f)["vindication"]
        assert v["false_beliefs"] == 2 and v["never_revised"] == 1
