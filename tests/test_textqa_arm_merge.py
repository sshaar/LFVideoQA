"""An arm file holds every film; a --film run only re-answers some of them.

This is the failure that has no exception attached to it. `textqa.run --film X`
used to rewrite `answers.jsonl` with only X's records, so every other film's
answers vanished — and when the run answered nothing at all (a dead endpoint,
which reports per-question errors and then exits 0) the file was truncated to
zero. Both look like success in the log.

Observed: a run against the wrong port destroyed 107 previously-answered
questions and reported "0 answer(s) -> answers.jsonl".
"""

from __future__ import annotations

import json

from lfvqa.baselines.schemas import BaselineAnswer, read_jsonl, write_jsonl


def _answer(film: str, q: str) -> BaselineAnswer:
    return BaselineAnswer(
        film_id=film, q_type="Q1", draft_index=0, question=q, answer=f"a:{q}",
        strategy="uniform", mode="video", caption_model="m", answer_model="m",
        context_strategy="full", transcript_chars=10)


def _merge(existing, records, films):
    """The contract run_arm implements: covered+answered replaced, rest kept."""
    covered, answered = set(films), {r.film_id for r in records}
    stale = covered & answered
    return [r for r in existing if r.film_id not in stale] + records


class TestArmMerge:
    def test_a_film_run_keeps_other_films(self):
        existing = [_answer("film-a", "q1"), _answer("film-b", "q2")]
        merged = _merge(existing, [_answer("film-b", "q2-new")], ["film-b"])
        assert {r.film_id for r in merged} == {"film-a", "film-b"}
        assert [r.answer for r in merged if r.film_id == "film-b"] == ["a:q2-new"]

    def test_an_empty_run_does_not_truncate(self):
        """The dead-endpoint case: every question errored, records is empty."""
        existing = [_answer("film-a", "q1"), _answer("film-b", "q2")]
        merged = _merge(existing, [], ["film-a", "film-b"])
        assert len(merged) == 2, "an arm that answered nothing must keep what was there"

    def test_a_new_film_is_added_not_swapped_in(self):
        existing = [_answer("film-a", "q1")]
        merged = _merge(existing, [_answer("film-c", "q3")], ["film-c"])
        assert {r.film_id for r in merged} == {"film-a", "film-c"}

    def test_the_merge_round_trips_through_the_arm_file(self, tmp_path):
        out = tmp_path / "answers.jsonl"
        write_jsonl(out, [_answer("film-a", "q1"), _answer("film-b", "q2")])
        existing = list(read_jsonl(out, BaselineAnswer))
        write_jsonl(out, _merge(existing, [_answer("film-b", "q2b")], ["film-b"]))
        films = [json.loads(l)["film_id"] for l in out.read_text().splitlines() if l.strip()]
        assert sorted(films) == ["film-a", "film-b"]
