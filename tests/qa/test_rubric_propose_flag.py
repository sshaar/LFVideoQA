"""``propose=False`` must skip P5b/P6 and nothing else. No network."""
from __future__ import annotations

import pytest

from lfvqa.dataset.qa import rubric


@pytest.fixture
def answer():
    return {"example_id": "f_Q7_H_s_001_0", "film_id": "f", "q_type": "Q7",
            "holder": "CHARLIE", "anchor": {"scene_id": "s_001"}, "draft_index": 0,
            "question": "q", "gold_answer": "g", "forbidden_names": [],
            "answer_outline": [{"claim": "c", "source_path": "basis[0].x"}]}


@pytest.fixture
def basis():
    return [{"source_character": "STERLING", "proposition": "p",
             "believed_by_c": True}]


class FakeFilm:
    scenes: list = []
    scene_ids: list = []
    first_order: dict = {}

    def events_of(self, scene_id):
        return []

    def scene(self, scene_id):
        return {}


@pytest.fixture
def calls(monkeypatch):
    """Record which prompts were sent; return canned structured replies."""
    seen = []

    def fake_call(system, user, schema, key, model, effort="medium"):
        seen.append(key.split(":")[0].strip("[]"))
        if schema is rubric._RewriteOut:
            return rubric._RewriteOut(items=[])          # P5 drops nothing important
        if schema is rubric._ProposeOut:
            return rubric._ProposeOut(items=[])
        raise AssertionError(f"unexpected schema {schema}")

    monkeypatch.setattr(rubric, "_call", fake_call)
    return seen


def test_propose_false_makes_no_p5b_or_p6_call(answer, basis, calls):
    rubric.compile_rubric(answer, basis, FakeFilm(), propose=False)
    assert calls == ["qagen-s3-p5"]


def test_propose_true_reaches_p5b(answer, basis, calls):
    rubric.compile_rubric(answer, basis, FakeFilm(), propose=True)
    assert "qagen-s3-p5b" in calls


def test_skipping_propose_keeps_every_skeleton_item(answer, basis, calls):
    with_nuance = rubric.compile_rubric(answer, basis, FakeFilm(), propose=True)
    without = rubric.compile_rubric(answer, basis, FakeFilm(), propose=False)
    # P5b returned nothing here, so the two must agree item-for-item: skipping
    # the nuance layer may not disturb essentials or pitfalls.
    assert [i["claim"] for i in without["items"]] == [i["claim"] for i in with_nuance["items"]]
    assert without["n_positive"] == with_nuance["n_positive"]


def test_flag_is_recorded_so_empty_is_distinguishable_from_unrun(answer, basis, calls):
    assert rubric.compile_rubric(answer, basis, FakeFilm(), propose=False)["proposed_ran"] is False
    assert rubric.compile_rubric(answer, basis, FakeFilm(), propose=True)["proposed_ran"] is True
