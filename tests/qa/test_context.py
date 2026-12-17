"""Tests for S0 — the context pack.

Synthetic film + timeline: the belief store and the Tier-0 index are both gitignored
and cluster-local, so CI must not need them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from lfvqa.dataset.qa.context import build_pack, enumerate_basis, packs_for
from lfvqa.dataset.qa.records import FilmRecords
from lfvqa.dataset.qa.timeline import Timeline


def film() -> FilmRecords:
    scenes = [
        {"scene_id": "s_001", "location": "FARMHOUSE", "summary": "Annie warns.",
         "characters_present": ["ANNIE"],
         "canonical_events": [{"event_id": "e_001_1", "description": "a warning",
                               "participants": ["ANNIE"], "witnesses": ["ANNIE"]}]},
        {"scene_id": "s_002", "location": "JUKE JOINT", "summary": "Smoke argues.",
         "characters_present": ["ANNIE", "SMOKE"],
         "canonical_events": [{"event_id": "e_002_1", "description": "an argument",
                               "participants": ["SMOKE"], "witnesses": ["ANNIE", "GHOST"]}]},
        {"scene_id": "s_003", "location": "RIVER", "summary": "Quiet.",
         "characters_present": ["GHOST"], "canonical_events": []},
    ]
    first_order = {
        "ANNIE": {"character_id": "ANNIE", "initial_beliefs": [], "updates": [
            {"scene_id": "s_002", "presence": "on_screen", "witnessed_event_ids": ["e_002_1"],
             "told": [
                 {"proposition": "accepted", "source_character": "SMOKE",
                  "scene_id": "s_002", "believed_by_c": True},
                 {"proposition": "the mill is safe", "source_character": "SMOKE",
                  "scene_id": "s_002", "believed_by_c": False},
             ],
             "inferred": [{"claim": "Smoke is lying", "basis": ["e_002_1"], "confidence": "high"}],
             "false_beliefs_held": ["the twin is alive"],
             "revisions": [{"prior_belief": "he is alive", "revised_to": "he is dead",
                            "trigger_event_ids": ["e_002_1"]}],
             "emotional_state": ""}]},
        # Two more present characters so Q1's cohort floor (>=3 chars, >=2 states) is
        # reachable: SMOKE witnesses and knows, GHOST holds a false belief.
        "SMOKE": {"character_id": "SMOKE", "initial_beliefs": [], "updates": [
            {"scene_id": "s_002", "presence": "on_screen", "witnessed_event_ids": ["e_002_1"],
             "told": [], "inferred": [], "false_beliefs_held": [], "revisions": [],
             "emotional_state": ""}]},
        "GHOST": {"character_id": "GHOST", "initial_beliefs": [], "updates": [
            {"scene_id": "s_002", "presence": "on_screen", "witnessed_event_ids": [],
             "told": [], "inferred": [], "false_beliefs_held": ["nothing happened"],
             "revisions": [], "emotional_state": ""}]},
    }
    meta = {"ANNIE": {"character_id": "ANNIE", "target_set": ["SMOKE"], "updates": [
        {"scene_id": "s_002", "new_or_changed": [
            {"about": "SMOKE", "claim": "c", "type": "about_self", "source": "d_absence",
             "basis": ["e_002_1"], "confidence": "low"}]}]}}
    return FilmRecords(
        film_id="test-film", model="m",
        roster={"ANNIE": {"canonical_name": "ANNIE", "aliases": ["ANNE"]},
                "SMOKE": {"canonical_name": "SMOKE", "aliases": []},
                "GHOST": {"canonical_name": "GHOST", "aliases": []}},
        scenes=scenes, first_order=first_order, meta_beliefs=meta)


def timeline(anchored_s002: bool = True) -> Timeline:
    return Timeline(
        film_id="test-film",
        spans={"s_001": {"t_start": 0.0, "t_end": 30.0, "anchored": True},
               "s_002": {"t_start": 30.0, "t_end": 60.0, "anchored": anchored_s002},
               "s_003": {"t_start": 60.0, "t_end": 90.0, "anchored": False}},
        # ANNIE named early, SMOKE named late, GHOST never.
        named_at={"ANNIE": 10.0, "SMOKE": 55.0, "GHOST": None},
        manifest={"index_version": "v1", "alignment": {"lines_anchored_frac": 0.5}})


class TestNameBudget:
    def test_only_names_the_film_has_spoken_are_available(self):
        tl = timeline()
        assert tl.name_budget(20.0) == ["ANNIE"]          # SMOKE not yet named
        assert tl.name_budget(60.0) == ["ANNIE", "SMOKE"]  # GHOST never named

    def test_pack_budget_is_as_of_the_anchor_moment(self):
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002",
                          [{"claim": "Smoke is lying"}])
        # s_002 ends at 60s, by which point both are named.
        assert "SMOKE" in pack.name_budget and "ANNIE" in pack.name_budget

    def test_only_NEVER_named_characters_are_forbidden(self):
        # GHOST is never named aloud: no viewer learns that name however much of the
        # film they watch, so a question using it is unanswerable. Hard forbid.
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert pack.forbidden_names == ["GHOST"]
        assert any("NEVER named" in n and "GHOST" in n for n in pack.notes)

    def test_named_later_is_allowed_and_flagged_not_forbidden(self):
        # SMOKE is named at 55s. At s_001 (ends 30s) the anchor precedes the reveal —
        # but the test-taker watches the WHOLE film, so the name is usable. It is
        # flagged, not forbidden, so S6/S7 can check the name is not itself the twist.
        pack = build_pack(film(), timeline(), "Q4", "ANNIE", "s_001",
                          [{"about": "SMOKE", "claim": "c"}])
        assert "SMOKE" not in pack.forbidden_names
        assert pack.named_later == [{"name": "SMOKE", "named_at": 55.0}]
        assert any("named only AFTER this anchor" in n for n in pack.notes)

    def test_a_name_already_spoken_is_neither_forbidden_nor_flagged(self):
        pack = build_pack(film(), timeline(), "Q4", "ANNIE", "s_002",
                          [{"about": "SMOKE", "claim": "c"}])
        assert "SMOKE" in pack.name_budget
        assert not pack.named_later and "SMOKE" not in pack.forbidden_names

    def test_name_matching_is_case_insensitive_across_the_two_name_spaces(self):
        # The Tier-0 index keys named_at by script-parsing's canonical names (mixed
        # case) while the belief roster is uppercase. On anora only 23/36 matched
        # exactly but 36/36 match case-folded — a case-sensitive test marked a third
        # of the cast "not yet named" long after the film had said their names.
        tl = timeline()
        tl.named_at = {"Annie": 10.0, "Smoke": 55.0, "GHOST": None}   # index casing
        pack = build_pack(film(), tl, "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert "ANNIE" not in pack.forbidden_names
        assert "GHOST" in pack.forbidden_names
        # Emitted in the roster's casing so the budget and the basis agree.
        assert "ANNIE" in pack.name_budget and "Annie" not in pack.name_budget

    def test_a_character_is_named_once_ANY_of_their_forms_is_spoken(self):
        # The index names people however the film says it, so "Michelle" arrives for a
        # roster entry canonicalised as "MICHELLE FULLER". Matching only the canonical
        # form marked her unnamed while the film had been saying her name for an hour.
        tl = timeline()
        tl.named_at = {"Anne": 10.0}          # the alias, not the canonical "ANNIE"
        pack = build_pack(film(), tl, "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert "ANNIE" not in pack.forbidden_names

    def test_budget_collapses_aliases_onto_one_canonical_name(self):
        # Otherwise "MICHELLE FULLER" and "Michelle" both appear, reading as two people.
        tl = timeline()
        tl.named_at = {"Anne": 10.0, "ANNIE": 12.0}
        pack = build_pack(film(), tl, "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert pack.name_budget == ["ANNIE"]

    def test_forbidden_names_are_published_for_the_leak_scrub(self):
        # The pack's own text still names forbidden characters (pass1 summaries name
        # people freely — ~58% of real packs do this), and the basis cannot be scrubbed
        # because gold answers cite it. So the constraint ships as a checkable list
        # rather than as prose S5 has to re-derive.
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert pack.forbidden_names == ["GHOST"]
        assert not set(pack.forbidden_names) & set(pack.name_budget)

    def test_the_flag_clears_once_the_film_speaks_the_name(self):
        early = build_pack(film(), timeline(), "Q4", "ANNIE", "s_001",
                           [{"about": "SMOKE", "claim": "c"}])
        late = build_pack(film(), timeline(), "Q4", "ANNIE", "s_002",
                          [{"about": "SMOKE", "claim": "c"}])
        # SMOKE is named at 55s: flagged named_later at s_001 (ends 30s), plain budget
        # at s_002. Never forbidden either way — only never-named characters are.
        assert [d["name"] for d in early.named_later] == ["SMOKE"]
        assert not late.named_later and "SMOKE" in late.name_budget
        assert "SMOKE" not in early.forbidden_names

    def test_budget_lists_every_spoken_name_not_only_parsed_fields(self):
        # Regression: the budget was intersected with names found in the basis's
        # structured fields, so a claim like "Smoke is lying" — free text — left
        # SMOKE out of the allowed list and the drafter could not name him.
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002",
                          [{"claim": "Smoke is lying"}])
        assert pack.name_budget == ["ANNIE", "SMOKE"]
        assert "GHOST" not in pack.name_budget      # never spoken aloud


class TestAnchoring:
    def test_interpolated_scene_is_refused_by_default(self):
        # An interpolated span localizes a scene to a neighbourhood, not a moment;
        # a question anchored there cannot honestly claim a timestamp.
        assert build_pack(film(), timeline(anchored_s002=False), "Q1", "ANNIE",
                          "s_002", [{"claim": "c"}]) is None

    def test_interpolated_scene_is_allowed_but_flagged_when_asked_for(self):
        pack = build_pack(film(), timeline(anchored_s002=False), "Q1", "ANNIE",
                          "s_002", [{"claim": "c"}], anchored_only=False)
        assert pack is not None
        assert pack.anchor["anchored"] is False
        assert any("INTERPOLATED" in n for n in pack.notes)

    def test_unknown_scene_yields_no_pack(self):
        assert build_pack(film(), timeline(), "Q1", "ANNIE", "s_999", []) is None

    def test_anchor_carries_real_film_clock_times(self):
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert pack.anchor == {"scene_id": "s_002", "t_start": 30.0, "t_end": 60.0,
                               "anchored": True}


class TestArcThinning:
    def _long_arc_film(self, n: int):
        f = film()
        base = f.first_order["ANNIE"]["updates"][0]
        f.first_order["ANNIE"]["updates"] = [
            {**base, "scene_id": f"s_{i:03d}", "inferred": [
                {"claim": f"claim {i}", "basis": ["e_002_1"], "confidence": "high"}]}
            for i in range(1, n + 1)]
        f.scenes = [{"scene_id": f"s_{i:03d}", "location": "X", "summary": "y",
                     "characters_present": ["ANNIE"], "canonical_events": []}
                    for i in range(1, n + 1)]
        return f

    def _long_timeline(self, n: int):
        tl = timeline()
        tl.spans = {f"s_{i:03d}": {"t_start": float(i), "t_end": float(i) + 1,
                                   "anchored": True} for i in range(1, n + 1)}
        return tl

    def test_long_arc_is_capped_and_says_so(self):
        # An uncapped arc reached 84 updates / 127KB (~32k tokens) — more than the
        # served context (MAX_MODEL_LEN=22000), so the pack could never be prompted.
        from lfvqa.dataset.qa.context import ARC_MAX_MOMENTS
        packs = packs_for(self._long_arc_film(84), self._long_timeline(84), "N1")
        assert len(packs) == 1
        assert len(packs[0].basis) == ARC_MAX_MOMENTS
        assert any("THINNED" in n for n in packs[0].notes)

    def test_thinning_keeps_the_ends(self):
        # The ends are the arc: where the character started and where they ended up.
        packs = packs_for(self._long_arc_film(84), self._long_timeline(84), "N1")
        basis = packs[0].basis
        assert basis[0]["scene_id"] == "s_001"
        assert basis[-1]["scene_id"] == "s_084"

    def test_short_arc_is_untouched_and_unflagged(self):
        packs = packs_for(self._long_arc_film(5), self._long_timeline(5), "N1")
        assert len(packs[0].basis) == 5
        assert not any("THINNED" in n for n in packs[0].notes)


class TestPackContents:
    def test_scene_window_is_bounded_not_the_whole_film(self):
        # "Never the full script" — the pack ships a window, so a leak is impossible
        # by construction rather than by instruction.
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert [s["scene_id"] for s in pack.scenes] == ["s_001", "s_002", "s_003"]
        pack_first = build_pack(film(), timeline(), "Q1", "ANNIE", "s_001", [{"claim": "c"}])
        assert [s["scene_id"] for s in pack_first.scenes] == ["s_001", "s_002"]

    def test_roster_slice_carries_aliases_and_only_relevant_people(self):
        pack = build_pack(film(), timeline(), "Q4", "ANNIE", "s_002",
                          [{"about": "SMOKE", "claim": "c"}])
        assert pack.roster["ANNIE"] == ["ANNE"]
        assert "SMOKE" in pack.roster

    def test_events_keep_witnesses(self):
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        scene = next(s for s in pack.scenes if s["scene_id"] == "s_002")
        assert scene["canonical_events"][0]["witnesses"] == ["ANNIE", "GHOST"]

    def test_pack_is_json_serializable(self):
        import json
        pack = build_pack(film(), timeline(), "Q1", "ANNIE", "s_002", [{"claim": "c"}])
        assert json.loads(json.dumps(pack.to_json()))["film_id"] == "test-film"


class TestBasisEnumeration:
    def test_q4_reads_meta_beliefs(self):
        got = list(enumerate_basis(film(), "Q4"))
        assert got and got[0][0] == "ANNIE" and got[0][1] == "s_002"

    def test_q7_mixed_update_keeps_both_polarities(self):
        # ANNIE's update has an accepted tell AND a rejected one — the hearer's
        # sorting of the claims is itself the question, so the basis keeps both
        # sides (in told order). Rejected-only enumeration made every Q7 answer
        # "rejected": 7 of the first run's 9 golds opened with a flat "No", so the
        # question TYPE leaked the polarity.
        holder, scene, basis = next(iter(enumerate_basis(film(), "Q7")))
        assert [b["proposition"] for b in basis] == ["accepted", "the mill is safe"]
        assert [b["believed_by_c"] for b in basis] == [True, False]

    def _accepted_only_film(self, false_beliefs=None, extra_updates=()):
        f = film()
        f.first_order = {"ANNIE": {"character_id": "ANNIE", "initial_beliefs": [],
            "updates": [
                {"scene_id": "s_002", "presence": "on_screen",
                 "witnessed_event_ids": [], "told": [
                     {"proposition": "all is well", "source_character": "SMOKE",
                      "scene_id": "s_002", "believed_by_c": True}],
                 "inferred": [], "false_beliefs_held": false_beliefs or [],
                 "revisions": [], "emotional_state": ""},
                *extra_updates]}}
        return f

    def test_q7_skips_mundane_accepted_only_tells(self):
        # "Any told record" is the §3-vs-summary mistake: 11,543 of the corpus's
        # 22,599 accepted-only updates are plain true tells, and packing them would
        # drown deception detection in non-deception.
        assert list(enumerate_basis(self._accepted_only_film(), "Q7")) == []

    def test_q7_keeps_accepted_tells_when_the_hearer_holds_false_beliefs(self):
        # The contrast class that balances the polarity prior: the hearer buys the
        # claim WHILE provably credulous (false_beliefs_held at the same update).
        got = list(enumerate_basis(
            self._accepted_only_film(false_beliefs=["the twin is alive"]), "Q7"))
        assert len(got) == 1
        assert all(b["believed_by_c"] is True for b in got[0][2])

    def test_q7_keeps_accepted_tells_from_an_elsewhere_rejected_source(self):
        # Mixed-credibility speaker: ANNIE rejects SMOKE once, so an update where
        # she accepts him is a real "did she buy it this time?" question.
        rejecting = {"scene_id": "s_001", "presence": "on_screen",
                     "witnessed_event_ids": [], "told": [
                         {"proposition": "a lie", "source_character": "SMOKE",
                          "scene_id": "s_001", "believed_by_c": False}],
                     "inferred": [], "false_beliefs_held": [], "revisions": [],
                     "emotional_state": ""}
        got = list(enumerate_basis(
            self._accepted_only_film(extra_updates=(rejecting,)), "Q7"))
        scenes = {scene for _, scene, _ in got}
        assert scenes == {"s_001", "s_002"}      # the rejection AND the acceptance

    def test_q3_takes_only_false_beliefs_not_inferences(self):
        holder, scene, basis = next(iter(enumerate_basis(film(), "Q3")))
        assert [b["false_belief"] for b in basis] == ["the twin is alive"]

    def test_q2_reads_revisions(self):
        holder, scene, basis = next(iter(enumerate_basis(film(), "Q2")))
        assert basis[0]["revised_to"] == "he is dead"

    def test_q5_and_q6_split_on_meta_belief_type(self):
        # Q5 = first_order_about_d, Q6 = about_third_party. The fixture's only
        # meta-belief is about_self, so neither should fire — enumerating all meta
        # for both would have yielded it twice.
        assert list(enumerate_basis(film(), "Q5")) == []
        assert list(enumerate_basis(film(), "Q6")) == []

    def test_q1_needs_a_real_cohort(self):
        # >=3 characters in >=2 knowledge states, else it collapses to a witness check.
        got = list(enumerate_basis(film(), "Q1"))
        assert got, "3 characters in 2 states should qualify"
        _, scene_id, cohort = got[0]
        assert scene_id == "s_002" and len(cohort) >= 3
        assert len({c["knows"] for c in cohort}) >= 2

    def test_q1_skips_a_scene_with_no_cohort(self):
        thin = film()
        thin.first_order = {"ANNIE": thin.first_order["ANNIE"]}   # one character only
        assert list(enumerate_basis(thin, "Q1")) == []

    def test_arc_types_need_a_trajectory_not_a_single_moment(self):
        # bugonia's CHRIS has exactly one substantive update; packing it for N1 asked
        # for a film-long epistemic history off a single scene. Q8 ("order these
        # discoveries") is likewise vacuous with one moment.
        for q in ("N1", "Q8"):
            assert list(enumerate_basis(film(), q, timeline())) == [], q

    def test_n3_is_not_a_twin_of_q2(self):
        # N3 is a causal *chain* (inference basis + revision triggers); Q2 is the
        # realization moment (revisions). Taking revisions alone made them
        # byte-identical.
        q2 = next(iter(enumerate_basis(film(), "Q2")))[2]
        n3 = next(iter(enumerate_basis(film(), "N3")))[2]
        assert {r["link"] for r in n3} == {"revision", "inference"}
        assert len(n3) > len(q2)

    def test_arc_type_fires_once_there_are_enough_moments(self):
        multi = film()
        base = multi.first_order["ANNIE"]["updates"][0]
        multi.first_order["ANNIE"]["updates"] = [
            {**base, "scene_id": sid} for sid in ("s_001", "s_002", "s_003")]
        tl = timeline()
        tl.spans["s_003"]["anchored"] = True        # so the arc has an anchor
        got = list(enumerate_basis(multi, "N1", tl))
        assert len(got) == 1
        holder, anchor, basis = got[0]
        assert holder == "ANNIE" and len(basis) == 3
        # Anchored at the END of the arc, where the name budget is widest.
        assert anchor == "s_003"

    def test_n4_is_deferred_and_says_so(self):
        # N4 needs deceiver→deceived records the extractor does not produce.
        with pytest.raises(ValueError, match="deferred"):
            list(enumerate_basis(film(), "N4"))

    def test_packs_for_respects_limit_and_anchoring(self):
        assert len(packs_for(film(), timeline(), "Q1", limit=1)) == 1
        assert packs_for(film(), timeline(anchored_s002=False), "Q1") == []
