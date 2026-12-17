"""The baseline's pure logic: segmentation, sampling, transcript, context planning.

Everything here runs without a model, a GPU or a network. The stages that need
video are covered by ``tests/test_baselines_video.py``, which builds a tiny
synthetic film with ffmpeg and skips when ffmpeg is absent.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from lfvqa.baselines import models
from lfvqa.baselines.arms import Arm
from lfvqa.baselines.schemas import Caption, Segment, read_jsonl, write_jsonl
from lfvqa.baselines.segments.detect import _merge_short, detect_uniform
from lfvqa.baselines.segments.media import sample_times
from lfvqa.baselines.textqa import prompts
from lfvqa.baselines.textqa.transcript import merge_adjacent, render, timecode


def segment(index: int, t_start: float, t_end: float, strategy: str = "uniform") -> Segment:
    return Segment(segment_id=f"seg_{index:05d}", index=index,
                   t_start=t_start, t_end=t_end, strategy=strategy)


def caption(segment_id: str, t_start: float, t_end: float, text: str) -> Caption:
    return Caption(segment_id=segment_id, t_start=t_start, t_end=t_end, text=text,
                   model="test", strategy="uniform", mode="video")


class TestTimecode:
    def test_seconds_to_hms(self):
        assert timecode(0) == "00:00:00"
        assert timecode(4523.1) == "01:15:23"
        assert timecode(59.9) == "00:00:59"

    def test_negative_clamps_rather_than_wrapping(self):
        assert timecode(-5) == "00:00:00"


class TestMergeShort:
    def test_a_short_span_folds_into_its_predecessor(self):
        merged = _merge_short([(0.0, 5.0), (5.0, 5.2), (5.2, 10.0)], 0.5)
        assert merged == [(0.0, 5.2), (5.2, 10.0)]

    def test_a_leading_short_span_folds_into_its_successor(self):
        """It has no predecessor, and dropping it would leave a gap at t=0."""
        merged = _merge_short([(0.0, 0.2), (0.2, 5.0)], 0.5)
        assert merged == [(0.0, 5.0)]

    def test_coverage_is_preserved(self):
        spans = [(0.0, 3.0), (3.0, 3.1), (3.1, 3.2), (3.2, 9.0)]
        merged = _merge_short(spans, 0.5)
        assert merged[0][0] == 0.0 and merged[-1][1] == 9.0


class TestUniformSegmentation:
    def test_windows_tile_the_runtime_without_gaps(self, monkeypatch):
        monkeypatch.setattr("lfvqa.baselines.segments.detect.video_duration",
                            lambda _p: 45.0)
        segments = detect_uniform("ignored.mp4", window=10.0)
        assert [(s.t_start, s.t_end) for s in segments] == [
            (0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, 45.0)]

    def test_ids_sort_temporally_as_strings(self):
        """A lot of downstream grouping is a plain string sort."""
        ids = [f"seg_{i:05d}" for i in (2, 10, 1)]
        assert sorted(ids) == ["seg_00001", "seg_00002", "seg_00010"]

    def test_a_trailing_sliver_merges_rather_than_becoming_its_own_segment(self, monkeypatch):
        monkeypatch.setattr("lfvqa.baselines.segments.detect.video_duration",
                            lambda _p: 40.2)
        segments = detect_uniform("ignored.mp4", window=10.0, min_seconds=0.5)
        assert segments[-1].t_end == 40.2
        assert len(segments) == 4


class TestSampleTimes:
    def test_frames_land_strictly_inside_the_segment(self):
        """Endpoints sit on the cut — often a dissolve or a blurred half-frame."""
        s = segment(0, 10.0, 20.0)
        times = sample_times(s, 3)
        assert times == [12.5, 15.0, 17.5]
        assert all(s.t_start < t < s.t_end for t in times)

    def test_one_frame_lands_mid_segment(self):
        assert sample_times(segment(0, 0.0, 10.0), 1) == [5.0]

    def test_zero_or_negative_yields_nothing(self):
        assert sample_times(segment(0, 0.0, 10.0), 0) == []
        assert sample_times(segment(0, 0.0, 10.0), -1) == []


class TestTranscript:
    def test_identical_consecutive_captions_collapse(self):
        """A shot/reverse-shot conversation is one described situation, not twelve."""
        caps = [caption("seg_00000", 0, 2, "Two people talk at a table."),
                caption("seg_00001", 2, 4, "Two people talk at a table."),
                caption("seg_00002", 4, 6, "Two people talk at a table.")]
        merged = merge_adjacent(caps)
        assert len(merged) == 1
        assert (merged[0].t_start, merged[0].t_end) == (0, 6)

    def test_different_text_does_not_merge(self):
        caps = [caption("seg_00000", 0, 2, "A car drives."),
                caption("seg_00001", 2, 4, "A door opens.")]
        assert len(merge_adjacent(caps)) == 2

    def test_a_gap_blocks_the_merge_unless_allowed(self):
        caps = [caption("seg_00000", 0, 2, "Same view."),
                caption("seg_00001", 30, 32, "Same view.")]
        assert len(merge_adjacent(caps)) == 2
        assert len(merge_adjacent(caps, gap=60)) == 1

    def test_empty_captions_are_dropped(self):
        caps = [caption("seg_00000", 0, 2, "   "),
                caption("seg_00001", 2, 4, "A car drives.")]
        assert len(merge_adjacent(caps)) == 1

    def test_each_segment_is_one_timecoded_line(self):
        caps = [caption("seg_00000", 0, 2, "A car drives."),
                caption("seg_00001", 4523, 4530, "A door opens.")]
        lines = render(merge_adjacent(caps)).splitlines()
        assert lines[0] == "[00:00:00-00:00:02] A car drives."
        assert lines[1] == "[01:15:23-01:15:30] A door opens."


class TestModelRegistry:
    def test_slug_matches_the_dataset_pipelines_convention(self):
        assert models.slug("Qwen/Qwen3.6-27B") == "qwen3.6-27b"
        assert models.slug("gpt-5.4") == "gpt-5.4"

    def test_an_unknown_model_gets_conservative_defaults(self):
        """You may well be serving something the registry never heard of."""
        spec = models.resolve("some-org/Brand-New-9B")
        assert spec.video is False and spec.images is True

    def test_video_mode_is_refused_for_an_image_only_model(self):
        """An unregistered model gets the conservative image-only default, so
        asking it for video fails at startup rather than at call 4,000 — vLLM
        drops a modality the model has no encoder for without erroring."""
        with pytest.raises(SystemExit, match="does not accept video"):
            models.check_supports("some-org/Image-Only-7B", "video")

    def test_video_mode_is_allowed_for_a_video_model(self):
        for key in ("qwen3.6-27b", "qwen3.5-27b", "qwen3.5-4b"):
            models.check_supports(key, "video")
            models.check_supports(key, "keyframes")

    def test_resolve_accepts_a_key_or_an_hf_id(self):
        assert models.resolve("qwen3.6-27b").hf_id == "Qwen/Qwen3.6-27B"
        assert models.resolve("Qwen/Qwen3.6-27B").hf_id == "Qwen/Qwen3.6-27B"


class TestContextPlan:
    def test_a_short_transcript_is_one_full_call(self):
        plan = prompts.plan_context("[00:00:00-00:00:02] A car drives.", "gpt-5.4")
        assert plan.label == "full" and not plan.chunked

    def test_a_budget_override_forces_chunking_below_the_real_window(self):
        """So a long-context model can still be compared against map-reduce."""
        line = "[00:00:00-00:00:02] Two people talk at a table.\n"
        assert prompts.plan_context(line * 500, "gpt-5.4").label == "full"
        assert prompts.plan_context(line * 500, "gpt-5.4", budget=1_000).chunked

    def test_a_long_transcript_chunks_rather_than_truncating(self):
        """Truncation would make third-act questions unanswerable in a way the
        score cannot tell apart from the baseline simply being weak."""
        line = "[00:00:00-00:00:02] Two people talk at a table in a dim room.\n"
        transcript = line * 4000
        plan = prompts.plan_context(transcript, "qwen3.5-27b", budget=5_000)
        assert plan.chunked
        assert plan.label.startswith("chunked:")
        # Nothing is lost: every line survives somewhere.
        assert sum(c.count("\n") + 1 for c in plan.chunks) >= transcript.count("\n")

    def test_chunks_split_on_line_boundaries(self):
        line = "[00:00:00-00:00:02] Something happens here in the room.\n"
        plan = prompts.plan_context(line * 3000, "qwen3.5-27b", budget=5_000)
        for chunk in plan.chunks:
            for chunk_line in chunk.splitlines():
                assert chunk_line.startswith("[00:00:00")


class TestCacheKeys:
    ARM = Arm(source="vlm", strategy="scenedetect", mode="video",
              captioner="qwen3.6-27b", answerer="gpt-5.4")

    def test_two_arms_never_share_a_key(self):
        """Sharing would make the second arm replay the first, and the
        'comparison' would be a run against itself."""
        keys = {prompts.answer_key("f|Q1|0|abc", a.cache_tag()) for a in (
            self.ARM,
            replace(self.ARM, strategy="uniform"),
            replace(self.ARM, mode="keyframes"),
            replace(self.ARM, answerer="qwen3.6-27b"),
            replace(self.ARM, captioner="qwen3.5-27b"),
            replace(self.ARM, identity="identify"),
            replace(self.ARM, source="vlm+srt"),
        )}
        assert len(keys) == 7

    def test_chunk_and_reduce_keys_are_distinct_from_the_answer_key(self):
        tag = self.ARM.cache_tag()
        base = prompts.answer_key("f|Q1|0|abc", tag)
        assert prompts.extract_key("f|Q1|0|abc", 0, tag) != base
        assert prompts.extract_key("f|Q1|0|abc", 1, tag) != \
               prompts.extract_key("f|Q1|0|abc", 0, tag)
        assert prompts.synthesize_key("f|Q1|0|abc", 3, tag) != base

    def test_question_id_is_unique_per_question_not_per_bucket(self):
        """This test previously asserted ``sinners-2025|Q4|2`` — the collision that
        cost every baseline number on disk. (film, q_type, draft_index) is a
        BUCKET holding up to eleven distinct questions, and because the id is the
        answer cache key, 70% of the corpus replayed a neighbour's answer and was
        then graded against its own rubric. Scored 0, raised nothing, and read as
        a weak baseline.

        The readable prefix is kept so a key stays greppable; the digest is what
        makes it an id."""
        bucket = {"film_id": "sinners-2025", "q_type": "Q4", "draft_index": 2}
        a = prompts.question_id({**bucket, "question": "What does Smoke know?"})
        b = prompts.question_id({**bucket, "question": "What does Stack know?"})
        assert a != b
        assert a.startswith("sinners-2025|Q4|2|")


class TestJsonl:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "segments.jsonl"
        segments = [segment(i, i * 2.0, i * 2.0 + 2.0) for i in range(3)]
        assert write_jsonl(path, segments) == 3
        assert [s.segment_id for s in read_jsonl(path, Segment)] == \
               ["seg_00000", "seg_00001", "seg_00002"]

    def test_a_missing_file_yields_nothing(self, tmp_path):
        assert list(read_jsonl(tmp_path / "absent.jsonl", Segment)) == []

    def test_a_truncated_final_line_is_skipped_not_raised(self, tmp_path):
        """A job killed mid-write must leave a resumable file, not a crash."""
        path = tmp_path / "segments.jsonl"
        write_jsonl(path, [segment(0, 0.0, 2.0), segment(1, 2.0, 4.0)])
        with open(path, "a") as f:
            f.write('{"segment_id": "seg_00002", "index": 2, "t_st')
        assert len(list(read_jsonl(path, Segment))) == 2


class TestWritesAreAtomic:
    """A reader must never see a half-written stage file.

    Every reader here is ``read_jsonl``, which SKIPS a malformed line rather than
    raising, so an in-place truncating write fails silently and looks exactly like
    a short run: a captioning pass that read the segments file mid-rewrite captions
    what it happened to see and reports that count as though it were the film.

    Not hypothetical for this pipeline — two captioner lanes read one segments tree
    while ``segments.media`` rewrites it to record what it extracted.
    """

    @staticmethod
    def _segs(n: int):
        return [segment(i, i * 10.0, i * 10.0 + 10.0) for i in range(n)]

    def test_a_concurrent_reader_never_sees_a_short_file(self, tmp_path):
        import threading

        path = tmp_path / "segments.uniform.jsonl"
        segs = self._segs(2000)
        write_jsonl(path, segs)

        seen, stop = [], threading.Event()

        def reader():
            while not stop.is_set():
                seen.append(len(list(read_jsonl(path, Segment))))

        t = threading.Thread(target=reader)
        t.start()
        try:
            for _ in range(30):
                write_jsonl(path, segs)
        finally:
            stop.set()
            t.join()

        assert seen, "the reader never ran; the test proves nothing"
        assert {n for n in seen} == {len(segs)}, \
            f"reader saw truncated files: {sorted({n for n in seen if n != len(segs)})[:5]}"

    def test_a_failed_write_leaves_the_previous_file_intact(self, tmp_path):
        """A partial write must not become the record."""
        path = tmp_path / "captions.jsonl"
        write_jsonl(path, self._segs(5))

        def exploding():
            yield from self._segs(2)
            raise RuntimeError("disk full, say")

        with pytest.raises(RuntimeError):
            write_jsonl(path, exploding())
        assert len(list(read_jsonl(path, Segment))) == 5

    def test_a_failed_write_leaves_no_temp_debris(self, tmp_path):
        path = tmp_path / "captions.jsonl"
        write_jsonl(path, self._segs(3))

        def exploding():
            yield from self._segs(1)
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            write_jsonl(path, exploding())
        assert list(tmp_path.glob("*.tmp")) == []


class TestTranscriptCoverageGate:
    """A transcript with the middle of the film missing must not become a number.

    The answering prompt states the document is "the complete record available to
    you", so a gap does not read as a gap — it reads as "nothing happened between
    00:50 and 01:42", stated confidently, and the score blames the captioner.

    The gate lives in ``transcript.build`` rather than in its callers because there
    are three of them (the sync path, the Batch-API path, and the sweep's discovery
    loop) and a check in one is a check in none. The sweep globs caption files, so a
    ``--limit`` smoke test that left 300 of 616 captions on disk would otherwise be
    ranked beside the complete arms.
    """

    def _film(self, tmp_path, monkeypatch, n_segments, n_captions):
        from lfvqa.baselines.arms import Arm
        from lfvqa.baselines.textqa import transcript as T

        monkeypatch.setattr(T.paths, "SEGMENTS_DIR", tmp_path / "segments")
        monkeypatch.setattr(T.paths, "CAPTIONS_DIR", tmp_path / "captions")
        monkeypatch.setattr(T.paths, "segments_file",
                            lambda f, s: tmp_path / "segments" / f / f"segments.{s}.jsonl")
        monkeypatch.setattr(T.paths, "captions_file",
                            lambda f, s, m, mod, tier="none":
                            tmp_path / "captions" / f / f"captions.{s}.{m}.{mod}.{tier}.jsonl")
        arm = Arm(source="vlm", captioner="m", identity="none")
        write_jsonl(tmp_path / "segments" / "f" / "segments.uniform.jsonl",
                    [segment(i, i * 10.0, i * 10.0 + 10.0) for i in range(n_segments)])
        write_jsonl(tmp_path / "captions" / "f" / "captions.uniform.video.m.none.jsonl",
                    [caption(f"seg_{i:05d}", i * 10.0, i * 10.0 + 10.0, f"shot {i}")
                     for i in range(n_captions)])
        return T, arm

    def test_a_half_missing_transcript_is_refused(self, tmp_path, monkeypatch):
        T, arm = self._film(tmp_path, monkeypatch, 616, 300)
        with pytest.raises(SystemExit, match="300 of 616"):
            T.build("f", arm)

    def test_a_complete_transcript_builds(self, tmp_path, monkeypatch):
        T, arm = self._film(tmp_path, monkeypatch, 20, 20)
        assert T.build("f", arm).count("\n") == 19

    def test_a_handful_of_transient_failures_still_builds(self, tmp_path, monkeypatch):
        """A couple of segments lost to a server hiccup should not block a corpus
        run — it warns instead. Past 2% the gaps are structural, not transient."""
        T, arm = self._film(tmp_path, monkeypatch, 700, 695)
        assert T.build("f", arm)
