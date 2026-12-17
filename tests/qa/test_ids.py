"""Tests for example-id derivation and the collision retrofit. Pure, no files."""
from __future__ import annotations

from lfvqa.dataset.qa.ids import assign_unique_indices, derive, example_id, stamp


def rec(holder="ANI", scene="s_015", idx=0, **extra) -> dict:
    return {"film_id": "anora-2024", "q_type": "Q4", "holder": holder,
            "anchor": {"scene_id": scene, "t_start": 1.0, "t_end": 2.0},
            "draft_index": idx, **extra}


class TestExampleId:
    def test_derivation_matches_legacy_format(self):
        assert derive(rec()) == "anora-2024_Q4_ANI_s_015_0"

    def test_missing_draft_index_derives_as_zero(self):
        r = rec()
        del r["draft_index"]
        assert derive(r).endswith("_0")

    def test_stored_field_wins_over_derivation(self):
        r = rec(example_id="stored-id")
        assert example_id(r) == "stored-id"
        assert example_id(rec()) == derive(rec())

    def test_stamp_puts_id_first_and_agrees_with_derivation(self):
        r = stamp(rec(example_id="stale"))
        assert next(iter(r)) == "example_id"
        assert r["example_id"] == derive(r)


class TestAssignUniqueIndices:
    def test_no_collision_changes_nothing(self):
        records = [rec(idx=0), rec(idx=1), rec(scene="s_016", idx=0)]
        assert assign_unique_indices(records) == []
        assert [r["draft_index"] for r in records] == [0, 1, 0]

    def test_second_claimant_moves_to_next_free_index(self):
        records = [rec(idx=0), rec(idx=0)]
        assert assign_unique_indices(records) == [1]
        assert [r["draft_index"] for r in records] == [0, 1]

    def test_first_claimant_keeps_index_even_when_later_records_hold_gaps(self):
        # [0, 0, 1]: the middle record must not steal index 1 from the third.
        records = [rec(idx=0), rec(idx=0), rec(idx=1)]
        assign_unique_indices(records)
        ids = [derive(r) for r in records]
        assert len(set(ids)) == 3
        assert records[0]["draft_index"] == 0
        assert records[2]["draft_index"] == 1
        assert records[1]["draft_index"] == 2

    def test_slots_are_independent(self):
        records = [rec(idx=0), rec(holder="IVAN", idx=0)]
        assert assign_unique_indices(records) == []
