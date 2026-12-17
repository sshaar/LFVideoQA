"""Closed-book arms: own sources, own ids, own cache namespace.

The failure these guard against has no exception attached: a new arm whose key
collides with an old one replays the old answers, and an arm that inherits the
VLM axes looks on disk as if it read captions.
"""

from __future__ import annotations

import json

import pytest

from lfvqa.baselines.arms import (ALL_SOURCES, CLOSED_BOOK_SOURCES, SOURCES, Arm)
from lfvqa.baselines.textqa import closedbook, prompts


def test_closed_book_sources_are_not_in_the_matrix_sources():
    assert not set(CLOSED_BOOK_SOURCES) & set(SOURCES)
    assert set(ALL_SOURCES) == set(SOURCES) | set(CLOSED_BOOK_SOURCES)
    assert not any(s.startswith("vlm") for s in CLOSED_BOOK_SOURCES)


@pytest.mark.parametrize("src", CLOSED_BOOK_SOURCES)
def test_vlm_axes_are_neutralised(src):
    a = Arm(source=src, answerer="qwen3.8-27b", captioner="keye-vl-1.5-8b",
            identity="speakers", strategy="uniform", mode="keyframes")
    b = Arm(source=src, answerer="qwen3.8-27b")
    assert a == b
    assert a.id == f"{src}.qwen3.8-27b"
    assert not a.needs_vlm and not a.reads_script and a.closed_book


def test_existing_arm_ids_and_keys_unchanged():
    arm = Arm(source="srt", answerer="qwen3.8-27b")
    assert arm.id == "srt.qwen3.8-27b"
    assert prompts.answer_key("q", arm.cache_tag()) == \
        "[baseline-textqa-v2]:[qwen3.8-27b:srt]:[q]"


def test_closed_book_keys_live_in_their_own_namespace():
    t = Arm(source="title", answerer="qwen3.8-27b")
    s = Arm(source="title-summary", answerer="qwen3.8-27b")
    kt, ks = closedbook.answer_key("q", t), closedbook.answer_key("q", s, "SUMMARY")
    assert kt != ks
    for k in (kt, ks):
        assert not k.startswith("[baseline-textqa-")
    assert closedbook.summary_key("barbie-2023", "qwen3.8-27b") != \
        closedbook.summary_key("barbie-2023", "gemma4-26b-a4b")


def test_title_prompt_does_not_forbid_prior_knowledge():
    system, user = closedbook.build_title_prompt("barbie-2023", "Who is Ken?")
    assert "prior knowledge" not in system and "ONLY" not in system
    assert "Barbie (2023)" in user and "Who is Ken?" in user


def test_question_arm_names_no_film():
    """The whole point of the arm: nothing but the question reaches the model."""
    arm = Arm(source="question", answerer="qwen3.8-27b")
    assert closedbook.document("barbie-2023", arm) == ""
    system, user = closedbook.build_prompt(arm, "barbie-2023", "Who is Ken?", "")
    assert user == "QUESTION:\nWho is Ken?"
    assert "Barbie" not in system + user and "2023" not in system + user
    # Same instruction as title apart from the sentence about what is given.
    assert system.split(". ")[-2:] == closedbook.SYSTEM_TITLE.split(". ")[-2:]
    kq = closedbook.answer_key("q", arm)
    assert kq != closedbook.answer_key("q", Arm(source="title", answerer="qwen3.8-27b"))
    assert kq.startswith("[baseline-closedbook-v1]:")


def test_summary_qa_prompt_is_the_grounded_shape():
    system, user = closedbook.build_summary_qa_prompt("Q?", "SUMMARY TEXT")
    assert system == prompts.SYSTEM.replace(
        "the shot-by-shot description below", "the plot summary below").replace(
        "the description does", "the summary does")
    assert user == "PLOT SUMMARY:\nSUMMARY TEXT\n\nQUESTION:\nQ?"


def test_every_dataset_film_has_a_title():
    from lfvqa import paths
    src = paths.CLAIMS_DIR / "dataset.jsonl"
    if not src.exists():
        pytest.skip("dataset not on this machine")
    films = {json.loads(l)["film_id"] for l in open(src) if l.strip()}
    for f in films:
        assert closedbook.title_line(f)


# --------------------------------------------------------------------------- #
# Summary storage: cache and disk stay in step; truncation is recorded.
# --------------------------------------------------------------------------- #

class _FakeClient:
    def __init__(self, text="A SUMMARY.", ctoks=100, fail=False):
        self.text, self.ctoks, self.fail, self.calls = text, ctoks, fail, 0

    def chat(self, messages, params=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("connection reset")
        return self.text, {"completion_tokens": self.ctoks}


@pytest.fixture
def store(monkeypatch, tmp_path):
    cache = {}
    monkeypatch.setattr(closedbook, "get_cached_response", cache.get)
    monkeypatch.setattr(closedbook, "save_to_cache",
                        lambda k, v: cache.__setitem__(k, dict(v)))
    monkeypatch.setattr(closedbook, "summary_paths",
                        lambda f, a, r=None: (tmp_path / f"{f}.txt",
                                              tmp_path / f"{f}.json"))
    return cache, tmp_path


def test_answer_key_carries_the_summary_hash():
    s = Arm(source="title-summary", answerer="qwen3.8-27b")
    assert closedbook.answer_key("q", s, "one") != closedbook.answer_key("q", s, "two")
    with pytest.raises(ValueError):
        closedbook.answer_key("q", s)


def test_summary_written_json_and_txt_and_flagged(store):
    cache, d = store
    c = _FakeClient(ctoks=closedbook.SUMMARY_MAX_TOKENS)
    text = closedbook.get_or_make_summary("barbie-2023", "qwen3.8-27b", c)
    meta = json.loads((d / "barbie-2023.json").read_text())
    assert text == "A SUMMARY." and c.calls == 1
    assert (d / "barbie-2023.txt").read_text().strip() == text
    assert meta["truncated"] is True and meta["completion_tokens"] == c.ctoks
    assert meta["summary_sha"] == closedbook.summary_sha(text)
    # Replays from the cache, no second call.
    assert closedbook.get_or_make_summary("barbie-2023", "qwen3.8-27b", c) == text
    assert c.calls == 1


def test_stale_or_missing_disk_copy_is_repaired(store):
    cache, d = store
    closedbook.get_or_make_summary("barbie-2023", "qwen3.8-27b", _FakeClient())
    (d / "barbie-2023.txt").write_text("STALE\n")
    (d / "barbie-2023.json").unlink()
    closedbook.get_or_make_summary("barbie-2023", "qwen3.8-27b", _FakeClient())
    assert (d / "barbie-2023.txt").read_text().strip() == "A SUMMARY."
    assert json.loads((d / "barbie-2023.json").read_text())["summary"] == "A SUMMARY."


def test_failed_summary_film_is_skipped_not_fatal(store, monkeypatch, tmp_path):
    """A film whose step-1 call raises is logged and skipped; the arm still
    writes its answers file (run_arm must not re-call the model uncaught)."""
    import lfvqa.common.qwen.client as qc
    from lfvqa.baselines.textqa import run as trun
    fake = _FakeClient(fail=True)
    monkeypatch.setattr(qc, "VLLMClient", lambda **kw: fake)
    written = {}
    monkeypatch.setattr(trun, "write_jsonl",
                        lambda path, recs: written.setdefault("n", len(list(recs))))
    monkeypatch.setattr(trun, "out_path", lambda arm, run: tmp_path / "answers.jsonl")
    arm = Arm(source="title-summary", answerer="qwen3.8-27b")
    qs = {"barbie-2023": [{"film_id": "barbie-2023", "question": "Q?",
                           "question_id": "Q1"}]}
    assert trun.run_arm(["barbie-2023"], qs, arm, answerer="local",
                        concurrency=1, run_name="t") == 0
    assert fake.calls == 1 and written["n"] == 0
