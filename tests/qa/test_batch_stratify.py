"""Stratified subset selection for pilot batches. Pure."""
from __future__ import annotations

import collections
import importlib

batch = importlib.import_module("lfvqa.dataset.qa.batch")


def answers(spec):
    """spec: {q_type: count} -> answer dicts."""
    out = []
    for q, n in spec.items():
        out += [{"q_type": q, "film_id": "f", "example_id": f"{q}_{i}"} for i in range(n)]
    return out


class TestStratified:
    def test_spreads_evenly_across_q_types(self):
        got = batch._stratified(answers({"Q1": 50, "Q4": 50, "N2": 50}), 9)
        assert collections.Counter(a["q_type"] for a in got) == {"Q1": 3, "Q4": 3, "N2": 3}

    def test_thin_type_does_not_block_the_others(self):
        # Q3 has only 1; the remainder must still fill from the deeper buckets.
        got = batch._stratified(answers({"Q1": 10, "Q3": 1}), 6)
        counts = collections.Counter(a["q_type"] for a in got)
        assert len(got) == 6 and counts["Q3"] == 1 and counts["Q1"] == 5

    def test_asking_for_more_than_exists_returns_everything_once(self):
        pool = answers({"Q1": 2, "Q7": 3})
        got = batch._stratified(pool, 99)
        assert len(got) == 5
        assert len({a["example_id"] for a in got}) == 5

    def test_a_prefix_would_have_skewed_by_type(self):
        # Guards the reason this exists: file order is generation order.
        pool = answers({"Q1": 20, "Q7": 20})
        assert collections.Counter(a["q_type"] for a in pool[:10]) == {"Q1": 10}
        assert len(collections.Counter(a["q_type"] for a in batch._stratified(pool, 10))) == 2


# --------------------------------------------------------------------------- #
# submit — send what create --no-submit built, and only that
# --------------------------------------------------------------------------- #

def test_submit_sends_only_the_files_not_yet_in_batch_ids(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from lfvqa.dataset.qa import batch as B

    inp = tmp_path / "input-files"
    inp.mkdir()
    (inp / "manifest-scriptgate-1.jsonl").write_text(json.dumps(
        {"custom_id": "a", "cache_key": "k", "namespace_model": "gpt-5.6-sol",
         "stage": "scriptgate", "model": "gpt-5.6-sol"}) + "\n")
    for name in ("qagen-scriptgate-1_001.jsonl", "qagen-scriptgate-1_002.jsonl",
                 "qagen-scriptgate-2_001.jsonl"):
        (inp / name).write_text('{"custom_id": "a"}\n')
    (inp / "qagen-scriptgate-2_002.jsonl").write_text("")          # empty: skipped
    (tmp_path / "batch_ids.jsonl").write_text(json.dumps(
        {"id": "batch_x", "batch_file": "data/qa/d/input-files/qagen-scriptgate-1_001.jsonl"}) + "\n")

    sent = []
    monkeypatch.setattr("lfvqa.common.openai.batch.submit_batch",
                        lambda fp, ids, rate_limiter=None: sent.append((fp.name, rate_limiter)))
    monkeypatch.setattr("lfvqa.dataset.qa.draft._ensure_client", lambda: None)
    args = SimpleNamespace(batch_dir=tmp_path, model=None, no_rate_limit=True)
    assert B.cmd_submit(args) == 0
    assert [n for n, _ in sent] == ["qagen-scriptgate-1_002.jsonl", "qagen-scriptgate-2_001.jsonl"]
    assert all(rl is None for _, rl in sent)                        # --no-rate-limit honoured

    # nothing left once every file is recorded
    (tmp_path / "batch_ids.jsonl").write_text("".join(json.dumps(
        {"id": f"b{i}", "batch_file": f"x/{n}"}) + "\n" for i, n in enumerate(
        ["qagen-scriptgate-1_001.jsonl", "qagen-scriptgate-1_002.jsonl", "qagen-scriptgate-2_001.jsonl"])))
    assert B.unsubmitted_files(tmp_path) == []


def test_prompt_cache_hint_is_per_film_for_the_script_gate():
    from lfvqa.dataset.qa import batch as B
    key = "[qagen-claims-scriptgate]:[fa32d5a4]:[hamnet-2025_Q2_HAMLET_s_126_0]:[9b54c05e]"
    assert B.prompt_cache_key_for("scriptgate", key) == "qagen-scriptgate-hamnet-2025"
    key = "[qagen-claims-draftgate]:[328b994a]:[the-persian-version-2023_Q2_YOUNG LEILA_s_019_0]:[1]"
    assert B.prompt_cache_key_for("scriptgate", key) == "qagen-scriptgate-the-persian-version-2023"
    assert B.prompt_cache_key_for("s2", "[qagen-s2]:[x]:[y]") == "qagen-s2"
