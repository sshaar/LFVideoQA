"""Tests for skeleton scoping (targets_of + skeleton_for). Pure, no film data."""
from __future__ import annotations

from lfvqa.dataset.qa.rubric import Targets, skeleton_for, targets_of


def ans_with_paths(*paths: str) -> dict:
    return {"answer_outline": [{"claim": "c", "source_path": p} for p in paths]}


def T(indices=(), scenes=()) -> Targets:
    return Targets(frozenset(indices), frozenset(scenes))


class TestTargetsOf:
    def test_collects_numeric_indices(self):
        ans = ans_with_paths("basis[7].source=x; basis[7].basis=s_047",
                             "basis[2].claim")
        assert targets_of(ans).indices == frozenset({7, 2})

    def test_collects_scene_and_event_refs(self):
        ans = ans_with_paths("s_030; e_030_1–e_030_3", "e_022_6")
        assert targets_of(ans).scenes == frozenset({"s_030", "s_022"})

    def test_no_parseable_refs_returns_none(self):
        assert targets_of(ans_with_paths("the beach argument")) is None
        assert targets_of({"answer_outline": []}) is None


class TestQ7AcceptanceVerdict:
    """The acceptance item must follow believed_by_c, not assume rejection."""

    def item_claims(self, believed):
        basis = [{"source_character": "S", "proposition": "p",
                  "believed_by_c": believed}]
        return [it["claim_raw"] for it in
                skeleton_for(None, "Q7", "C", "s_001", basis)]

    def test_accepted_claim_yields_accepts(self):
        claims = self.item_claims(True)
        assert any("C accepts that claim." == c for c in claims)
        assert not any("does not accept" in c for c in claims)

    def test_rejected_claim_yields_does_not_accept(self):
        assert any("C does not accept that claim." == c for c in self.item_claims(False))

    def test_missing_verdict_yields_no_acceptance_item(self):
        claims = self.item_claims(None)
        assert not any("accept" in c for c in claims)
        assert len(claims) == 1  # the proposition item still stands


class TestSkeletonScoping:
    def told(self, prop):
        # believed_by_c must be present: without it Q7 emits no acceptance item.
        return {"source_character": "STERLING", "proposition": prop,
                "believed_by_c": False}

    def test_q7_keeps_only_targeted_entries_with_original_indices(self):
        basis = [self.told("p0"), self.told("p1"), self.told("p2")]
        items = skeleton_for(None, "Q7", "CHARLIE", "s_050", basis,
                             targets=T(indices={2}))
        assert len(items) == 2  # proposition + believed_by_c for told[2] only
        assert all("told[2]" in it["source"] for it in items)

    def test_scenes_only_citation_leaves_indexed_types_unscoped(self):
        basis = [self.told("p0"), self.told("p1")]
        items = skeleton_for(None, "Q7", "C", "s_001", basis,
                             targets=T(scenes={"s_001"}))
        assert len(items) == 4

    def test_none_targets_means_unscoped(self):
        basis = [self.told("p0"), self.told("p1")]
        assert len(skeleton_for(None, "Q7", "C", "s_001", basis)) == 4

    def test_q1_ignores_targets(self):
        basis = [{"character": "A", "knows": True},
                 {"character": "B", "knows": False}]
        scoped = skeleton_for(None, "Q1", "A", "s_001", basis,
                              targets=T(indices={0}))
        assert len(scoped) == len(skeleton_for(None, "Q1", "A", "s_001", basis))

    def test_chain_steps_match_by_scene(self):
        basis = [{"scene_id": f"s_{i:03d}",
                  "told": [self.told(f"p{i}")]} for i in range(12)]
        items = skeleton_for(None, "N1", "C", "s_001", basis,
                             targets=T(scenes={"s_000", "s_011"}))
        assert len(items) == 2
        assert {it["evidence_scenes"][0] for it in items} == {"s_000", "s_011"}

    def test_chain_steps_match_by_index_or_scene_union(self):
        basis = [{"scene_id": f"s_{i:03d}",
                  "told": [self.told(f"p{i}")]} for i in range(6)]
        items = skeleton_for(None, "N1", "C", "s_001", basis,
                             targets=T(indices={0}, scenes={"s_005"}))
        assert {it["evidence_scenes"][0] for it in items} == {"s_000", "s_005"}

    def test_unidentifiable_chain_step_is_kept(self):
        basis = [{"told": [self.told("p0")]},              # no scene_id
                 {"scene_id": "s_009", "told": [self.told("p1")]}]
        items = skeleton_for(None, "N1", "C", "s_001", basis,
                             targets=T(scenes={"s_002"}))
        assert len(items) == 1  # the unidentifiable step survives, s_009 dropped

    def test_q5_scoping_keeps_index_in_source(self):
        basis = [{"about": "X", "claim": "c0"}, {"about": "Y", "claim": "c1"}]
        items = skeleton_for(None, "Q5", "C", "s_001", basis,
                             targets=T(indices={1}))
        assert len(items) == 1
        assert "new_or_changed[1]" in items[0]["source"]
