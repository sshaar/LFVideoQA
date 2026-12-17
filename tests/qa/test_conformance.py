"""Tests for the S3 conformance self-check. Pure, no film data, no network."""
from __future__ import annotations

import pytest

from lfvqa.dataset.qa.conformance import (is_negated, polarity_violations,
                                        record_violations)


def rubric(*items) -> dict:
    return {"example_id": "f_Q7_H_s_001_0", "items": list(items)}


def item(iid, claim, field="believed_by_c", value=True, idx=0) -> dict:
    return {"id": iid, "claim": claim, "kind": "essential", "weight": 3,
            "asserts": {"basis_index": idx, "field": field, "value": value}}


class TestIsNegated:
    @pytest.mark.parametrize("claim", [
        "States that Cliff does not accept Monk's claim.",
        "States that Agnes misunderstands the circumstances.",
        "States that Art Donaldson is misled when Tashi leaves.",
        "Charlie never accepts the sheriff's account.",
        "States that Emily fails to grasp the situation.",
        "Frida rejects the claim that they can leave.",
    ])
    def test_negated_forms(self, claim):
        assert is_negated(claim)

    @pytest.mark.parametrize("claim", [
        "States that Charlie accepts Sterling's account.",
        "States that Anna Mueller knows what is really going on.",
        "Cliff understands the cost of the facility.",
    ])
    def test_affirmative_forms(self, claim):
        assert not is_negated(claim)

    @pytest.mark.parametrize("claim", [
        # P5 writes participial negations that no auxiliary pattern catches;
        # these were false-positived as affirmative on the first real build.
        "Identifies Ani as not knowing what is really happening at Tatiana's.",
        "Identifies Toros as not knowing what is really happening.",
    ])
    def test_participial_negation_is_negated(self, claim):
        assert is_negated(claim)

    def test_negation_inside_the_belief_content_does_not_flip_the_claim(self):
        # The main predicate is "knows"; the "is not" belongs to what is known.
        assert not is_negated(
            "States that Emily knows the engagement ring is not on her finger.")
        assert not is_negated(
            "States that the line judge understands the sequence is not occurring.")

    def test_reporting_frame_is_stripped(self):
        # "States" must not win the first-marker race against the real verb.
        assert is_negated("States that X does not know.")
        assert not is_negated("States that X knows.")


class TestRecordViolations:
    def test_agreement_is_silent(self):
        basis = [{"believed_by_c": True}]
        assert record_violations(rubric(item("r1", "X accepts.", value=True)), basis) == []

    def test_disagreement_is_reported(self):
        basis = [{"believed_by_c": False}]
        bad = record_violations(rubric(item("r1", "X accepts.", value=True)), basis)
        assert [i for i, _ in bad] == ["r1"]

    def test_index_out_of_range_is_reported(self):
        bad = record_violations(rubric(item("r1", "X accepts.", idx=5)), [{}])
        assert "outside" in bad[0][1]

    def test_items_without_assertions_are_skipped(self):
        r = rubric({"id": "r1", "claim": "free prose", "kind": "nuance", "weight": 1})
        assert record_violations(r, []) == []


class TestPolarityViolations:
    def test_polish_preserving_meaning_is_silent(self):
        r = rubric(item("r1", "States that X accepts the claim.", value=True),
                   item("r2", "States that Y does not accept the claim.", value=False))
        assert polarity_violations(r) == []

    def test_polish_flipping_the_claim_is_caught(self):
        # This is the Q7 shape: record says accepted, claim reads as rejection.
        r = rubric(item("r1", "States that X does not accept the claim.", value=True))
        assert [i for i, _ in polarity_violations(r)] == ["r1"]

    def test_non_boolean_assertions_are_skipped(self):
        r = rubric(item("r1", "anything", field="source", value="told"))
        assert polarity_violations(r) == []
