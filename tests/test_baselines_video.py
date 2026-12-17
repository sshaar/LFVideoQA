"""End-to-end video handling, against a synthetic film built by ffmpeg.

The one property worth testing with real media is that **a segment's media is
cut where its record says it is**. Everything downstream believes that
timestamp: a clip that starts a second early describes a moment the transcript
points elsewhere, and no later stage can detect it.

The fixture is six 10-second blocks of a distinct flat colour, so "did we cut at
the right time" reduces to "is this clip the right colour" — checkable without a
model. Skipped wherever ffmpeg is absent.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("scenedetect")
pytest.importorskip("av")
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not on PATH")

from lfvqa.baselines.schemas import Segment, read_jsonl, write_jsonl  # noqa: E402
from lfvqa.baselines.segments import detect as detect_mod             # noqa: E402
from lfvqa.baselines.segments import media as media_mod               # noqa: E402

#: (name, expected RGB), one per 10s block.
COLORS = [("red", (0xFF, 0x00, 0x00)), ("green", (0x00, 0x80, 0x00)),
          ("blue", (0x00, 0x00, 0xFF)), ("yellow", (0xFF, 0xFF, 0x00)),
          ("magenta", (0xFF, 0x00, 0xFF)), ("cyan", (0x00, 0xFF, 0xFF))]
BLOCK_SECONDS = 10


@pytest.fixture(scope="module")
def film(tmp_path_factory) -> Path:
    """A 60s film: six hard cuts between flat colours, each labelled."""
    out = tmp_path_factory.mktemp("video") / "testfilm-2026.mp4"
    inputs, filters, joins = [], [], []
    for i, (color, _rgb) in enumerate(COLORS):
        inputs += ["-f", "lavfi", "-t", str(BLOCK_SECONDS),
                   "-i", f"color=c={color}:s=320x180:r=12"]
        filters.append(f"[{i}:v]drawtext=text='SCENE {i + 1}':fontsize=24:"
                       f"fontcolor=white:x=10:y=10[v{i}]")
        joins.append(f"[v{i}]")
    graph = ";".join(filters) + ";" + "".join(joins) + f"concat=n={len(COLORS)}:v=1:a=0[out]"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *inputs,
                    "-filter_complex", graph, "-map", "[out]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def dominant_rgb(media: Path) -> tuple:
    """The average colour of a clip's or still's first frame."""
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(media), "-frames:v", "1",
         "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    return tuple(raw[:3])


def close_to(actual: tuple, expected: tuple, tol: int = 40) -> bool:
    return all(abs(a - e) <= tol for a, e in zip(actual, expected))


class TestDuration:
    def test_reads_the_runtime_without_decoding(self, film):
        assert detect_mod.video_duration(film) == pytest.approx(60.0, abs=0.5)


class TestSegmentation:
    def test_scenedetect_finds_the_hard_cuts(self, film):
        segments = detect_mod.detect_scenedetect(film)
        # 6 blocks, but two adjacent saturated colours can fall under threshold,
        # so assert the structure rather than an exact count.
        assert 3 <= len(segments) <= len(COLORS)
        assert all(s.strategy == "scenedetect" for s in segments)

    def test_segments_are_contiguous_and_cover_the_runtime(self, film):
        for strategy in ("scenedetect", "uniform"):
            segments = detect_mod.detect_segments(film, strategy)
            assert segments[0].t_start == pytest.approx(0.0, abs=0.1)
            assert segments[-1].t_end == pytest.approx(60.0, abs=0.5)
            for a, b in zip(segments, segments[1:]):
                assert a.t_end == pytest.approx(b.t_start, abs=0.01), "gap between segments"

    def test_uniform_windows_are_the_requested_length(self, film):
        segments = detect_mod.detect_uniform(film, window=10.0)
        assert len(segments) == 6
        assert all(s.duration == pytest.approx(10.0, abs=0.1) for s in segments)


class TestMediaExtraction:
    """The load-bearing property: media matches the timestamps on its record."""

    def test_each_clip_is_cut_at_its_records_timestamps(self, film, tmp_path, monkeypatch):
        monkeypatch.setattr("lfvqa.paths.MEDIA_DIR", tmp_path / "media")
        monkeypatch.setattr("lfvqa.baselines.segments.media.paths.MEDIA_DIR", tmp_path / "media")
        segments = detect_mod.detect_uniform(film, window=10.0)
        for segment, (_name, expected) in zip(segments, COLORS):
            out = media_mod.clip_path("testfilm-2026", "uniform", segment.segment_id)
            media_mod.extract_clip(film, segment, out)
            assert out.exists()
            assert close_to(dominant_rgb(out), expected), (
                f"{segment.segment_id} ({segment.t_start}-{segment.t_end}s) is not "
                f"{_name}: the clip is cut at the wrong timestamp")

    def test_clip_duration_matches_the_segment(self, film, tmp_path, monkeypatch):
        monkeypatch.setattr("lfvqa.baselines.segments.media.paths.MEDIA_DIR", tmp_path / "media")
        segment = Segment(segment_id="seg_00002", index=2, t_start=20.0, t_end=30.0,
                          strategy="uniform")
        out = media_mod.clip_path("testfilm-2026", "uniform", segment.segment_id)
        media_mod.extract_clip(film, segment, out)
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip())
        assert duration == pytest.approx(10.0, abs=0.6)

    def test_stills_are_sampled_from_inside_the_segment(self, film, tmp_path, monkeypatch):
        monkeypatch.setattr("lfvqa.baselines.segments.media.paths.MEDIA_DIR", tmp_path / "media")
        # 30-40s is the yellow block; all three stills must be yellow.
        segment = Segment(segment_id="seg_00003", index=3, t_start=30.0, t_end=40.0,
                          strategy="uniform")
        times = media_mod.extract_stills(film, segment, "testfilm-2026", per_segment=3)
        assert len(times) == 3
        for i in range(3):
            still = media_mod.still_path("testfilm-2026", "uniform", segment.segment_id, i)
            assert close_to(dominant_rgb(still), (0xFF, 0xFF, 0x00)), \
                f"still {i} is outside its segment"

    def test_clips_are_downscaled(self, film, tmp_path, monkeypatch):
        """Full-resolution frames cost image tokens for detail no captioner uses."""
        monkeypatch.setattr("lfvqa.baselines.segments.media.paths.MEDIA_DIR", tmp_path / "media")
        segment = Segment(segment_id="seg_00000", index=0, t_start=0.0, t_end=5.0,
                          strategy="uniform")
        out = media_mod.clip_path("testfilm-2026", "uniform", segment.segment_id)
        media_mod.extract_clip(film, segment, out, long_edge=160)
        width = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width", "-of", "csv=p=0", str(out)],
            capture_output=True, text=True).stdout.strip()
        assert int(width) <= 160
