"""Every skeleton branch must agree with the record it compiles from.

The Q7 inversion was a single branch writing claim text that contradicted the
field it cited. This is the standing guard against the *class*: build a skeleton
for each q_type from a known basis and assert the conformance checks are clean,
under both polarities. A new branch that grows a typed assertion is covered the
moment it sets one, and a branch that hardcodes polarity fails here.
"""
from __future__ import annotations

import pytest

from lfvqa.dataset.qa.conformance import polarity_violations, record_violations
from lfvqa.dataset.qa.rubric import skeleton_for


class FakeFilm:
    """Minimal stand-in: event lookups resolve to nothing, which is a valid
    record state (an entry citing no events renders without an evidence
    clause) and keeps the test about polarity rather than prose."""
    scenes: list = []
    scene_ids: list = []
    first_order: dict = {}

    def events_of(self, scene_id):
        return []

    def scene(self, scene_id):
        return {}


def basis_for(q_type, *, truth=True):
    """A one-entry basis per q_type, with the typed booleans set to ``truth``."""
    if q_type == "Q1":
        return [{"character": "ANI", "knows": truth,
                 "false_beliefs_held": ["the deal is real"]}]
    if q_type == "Q2":
        return [{"prior_belief": "p", "revised_to": "q", "trigger_event_ids": []}]
    if q_type == "Q3":
        return [{"false_belief": "the jug holds water", "scene_id": "s_001"}]
    if q_type in ("Q4", "Q5", "Q6"):
        return [{"about": "IVAN", "claim": "c", "source": "observed_d_behavior",
                 "basis": [], "confidence": "high"}]
    if q_type == "Q7":
        return [{"source_character": "STERLING", "proposition": "p",
                 "believed_by_c": truth}]
    if q_type in ("N1", "Q8"):
        return [{"scene_id": "s_001", "told": [{"proposition": "p"}],
                 "inferred": [], "revisions": [], "witnessed_event_ids": []}]
    if q_type == "N2":
        return [{"scene_id": "s_001", "about": "IVAN", "claim": "c"}]
    if q_type == "N3":
        return [{"scene_id": "s_001", "link": "inferred", "claim": "c", "basis": []}]
    raise AssertionError(f"no fixture for {q_type}")


Q_TYPES = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "N1", "N2", "N3"]


def as_rubric(items):
    """Skeleton items in the shape the conformance checks expect."""
    out = []
    for n, it in enumerate(items, 1):
        entry = {"id": f"r{n}", "claim": it["claim_raw"], "kind": it["kind"],
                 "weight": 3, "source": it["source"]}
        if "asserts" in it:
            entry["asserts"] = it["asserts"]
        out.append(entry)
    return {"example_id": "t", "items": out}


@pytest.mark.parametrize("q_type", Q_TYPES)
@pytest.mark.parametrize("truth", [True, False])
def test_skeleton_agrees_with_its_record(q_type, truth):
    basis = basis_for(q_type, truth=truth)
    items = skeleton_for(FakeFilm(), q_type, "ANI", "s_001", basis)
    rubric = as_rubric(items)
    assert record_violations(rubric, basis) == []
    assert polarity_violations(rubric) == []


@pytest.mark.parametrize("q_type", ["Q1", "Q7"])
def test_typed_booleans_actually_carry_an_assertion(q_type):
    # Guards the guard: if a branch stops emitting `asserts`, the checks above
    # would pass vacuously and the Q7 class of bug could return unnoticed.
    items = skeleton_for(FakeFilm(), q_type, "ANI", "s_001", basis_for(q_type))
    assert any("asserts" in it for it in items), f"{q_type} lost its assertion"


@pytest.mark.parametrize("q_type", ["Q1", "Q7"])
def test_flipping_the_record_flips_the_claim(q_type):
    """The real regression: claim text must track the field, not be hardcoded."""
    def acceptance_claims(truth):
        items = skeleton_for(FakeFilm(), q_type, "ANI", "s_001",
                             basis_for(q_type, truth=truth))
        return [it["claim_raw"] for it in items if "asserts" in it]

    yes, no = acceptance_claims(True), acceptance_claims(False)
    assert yes and no and yes != no, f"{q_type} claim text ignores the record"
