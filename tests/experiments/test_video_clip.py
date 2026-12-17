"""The regular tier's clip cutter: seek-sampled when sparse, atomic on disk."""

from pathlib import Path

import pytest

from lfvqa.experiments import video as v


def _fake_ffmpeg(calls):
    """Stand-in for ffmpeg: records the command and writes the output it names."""
    def run(cmd):
        calls.append(cmd)
        out = Path(cmd[-1])
        if "%04d" in out.name:                      # never an output
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\0" * 4096)
    return run


@pytest.fixture
def reader(tmp_path, monkeypatch):
    monkeypatch.setattr(v.paths, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(v.paths, "video_file", lambda film: tmp_path / "film.mkv")
    calls = []
    monkeypatch.setattr(v, "_ffmpeg", _fake_ffmpeg(calls))
    monkeypatch.setattr(v, "proxy_segments", lambda film: None)   # no proxies: source paths
    monkeypatch.setattr(v, "_decodable", lambda clip: True)
    return v.VideoReader(model="m", base_url="http://x/v1"), calls


@pytest.fixture
def proxied(tmp_path, monkeypatch):
    """A film with uniform proxy clips: 10 s each over 100 s."""
    monkeypatch.setattr(v.paths, "MEDIA_DIR", tmp_path / "media")
    monkeypatch.setattr(v.paths, "video_file", lambda film: tmp_path / "film.mkv")
    calls = []
    monkeypatch.setattr(v, "_ffmpeg", _fake_ffmpeg(calls))
    monkeypatch.setattr(v, "_decodable", lambda clip: True)
    segs = []
    for i in range(10):
        p = tmp_path / "uniform" / f"seg_{i:05d}.mp4"
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"x")
        segs.append((10.0 * i, 10.0 * i + 10.0, p))
    monkeypatch.setattr(v, "proxy_segments", lambda film: segs)
    return v.VideoReader(model="m", base_url="http://x/v1"), calls, segs


def test_sample_times_are_bin_midpoints():
    assert v.sample_times(0.0, 10.0, 5) == [1.0, 3.0, 5.0, 7.0, 9.0]
    assert v.sample_times(100.0, 104.0, 1) == [102.0]


def test_a_wide_window_is_cut_by_seeking_not_decoding(reader):
    r, calls = reader
    out = r.clip("film", 0.0, 7882.6, max_frames=64)
    grabs = [c for c in calls if "-frames:v" in c]
    assert len(grabs) == 64                             # one seek per frame
    assert all(c.index("-ss") < c.index("-i") for c in grabs)   # input seeking
    assert not any("fps=" in " ".join(c) for c in calls)       # no span decode
    assert calls[-1][-1].endswith(".part.mp4") and out.exists()
    assert not list(out.parent.glob("*.part.mp4")) and not list(out.parent.glob(".*frames"))


def test_a_dense_window_keeps_the_single_decode(reader):
    r, calls = reader
    r.clip("film", 100.0, 190.0, max_frames=128, max_fps=2.0)
    assert len(calls) == 1 and "fps=1.4" in " ".join(calls[0])
    assert "-frames:v" not in calls[0]


def test_a_partial_cached_clip_is_recut(reader):
    r, calls = reader
    out = r.clip("film", 100.0, 190.0, max_frames=128)
    out.write_bytes(b"\0" * 336)                      # what the dead cut left
    r.clip("film", 100.0, 190.0, max_frames=128)
    assert len(calls) == 2 and out.stat().st_size >= v.MIN_CLIP_BYTES
    r.clip("film", 100.0, 190.0, max_frames=128)       # a good clip is cached
    assert len(calls) == 2


def test_proxy_clips_are_preferred_and_only_the_covering_ones_are_read(proxied):
    r, calls, segs = proxied
    out = r.clip("film", 25.0, 47.0, max_frames=128, max_fps=2.0)
    assert len(calls) == 1 and "concat" in calls[0]
    listing = Path(calls[0][calls[0].index("-i") + 1])
    # the listing was read by ffmpeg and removed afterwards; rebuild what it held
    assert not listing.exists()
    i = calls[0].index("-ss")
    assert calls[0][i + 1] == "5.000"                   # offset into seg_00002 (20-30s)
    assert calls[0][calls[0].index("-t") + 1] == "22.000"
    assert "fps=2.0" in " ".join(calls[0]) and out.exists()


def test_without_proxies_the_source_is_cut(reader):
    r, calls = reader
    r.clip("film", 25.0, 47.0, max_frames=128, max_fps=2.0)
    assert len(calls) == 1 and "concat" not in calls[0] and "-frames:v" not in calls[0]


def test_proxy_segments_needs_every_listed_clip(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(v.paths, "segments_file", lambda film, strat: tmp_path / "segs.jsonl")
    import lfvqa.baselines.segments.media as media
    monkeypatch.setattr(media, "clip_path", lambda film, strat, sid: tmp_path / f"{sid}.mp4")
    (tmp_path / "segs.jsonl").write_text(
        json.dumps({"segment_id": "seg_00000", "index": 0, "t_start": 0.0, "t_end": 10.0}) + "\n"
        + json.dumps({"segment_id": "seg_00001", "index": 1, "t_start": 10.0, "t_end": 20.0}) + "\n")
    (tmp_path / "seg_00000.mp4").write_bytes(b"x")
    assert v.proxy_segments("film") is None                # seg_00001 missing
    (tmp_path / "seg_00001.mp4").write_bytes(b"x")
    assert [(a, b) for a, b, _p in v.proxy_segments("film")] == [(0.0, 10.0), (10.0, 20.0)]


def test_a_cached_clip_that_does_not_decode_is_recut(reader, monkeypatch):
    r, calls = reader
    out = r.clip("film", 100.0, 190.0, max_frames=128)
    assert len(calls) == 1
    # The cached file is complete in size and garbage inside; the recut is fine.
    # Keyed on the path rather than on call order, because `clip` probes the
    # cached file TWICE — once before taking the cut lock and once after, so
    # that the rollout which loses the race finds the winner's clip instead of
    # cutting its own. A corrupt file is corrupt on both probes; only the fresh
    # `.part.` cut decodes.
    monkeypatch.setattr(v, "_decodable", lambda clip: ".part." in clip.name)
    r.clip("film", 100.0, 190.0, max_frames=128)
    assert len(calls) == 2 and out.exists()


def test_a_fresh_cut_that_does_not_decode_is_an_error_not_a_cache_entry(reader, monkeypatch):
    r, calls = reader
    monkeypatch.setattr(v, "_decodable", lambda clip: False)
    with pytest.raises(RuntimeError, match="does not decode"):
        r.clip("film", 100.0, 190.0, max_frames=128)
    assert not list((v.paths.MEDIA_DIR / "env" / "film").glob("*.mp4"))
