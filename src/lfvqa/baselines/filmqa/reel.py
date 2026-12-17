"""Stage B2d — transcode one film into the *reel* the model actually watches.

A 2-hour film is 170k frames at 4K. The model sees a few thousand at 288p, and
which few thousand is the experiment. This stage does that reduction **once per
film**, with ffmpeg, and writes the result to scratch.

Doing it here rather than letting vLLM sample the source is not an optimisation
detail, it is what makes the baseline reproducible and affordable:

* **Reproducible.** vLLM's frame sampling depends on the decoder, the container
  and the processor defaults. A reel is a file: the same bytes go to the server
  on every request and in every re-run, so two runs of one arm cannot silently
  watch different frames.
* **Affordable.** The reel is the *prefix* of all ~70 of a film's questions, and
  vLLM only reuses a cached prefix when the multimodal input hashes the same.
  One file, one hash, one prefill. Handing vLLM the source ``.mkv`` and asking it
  to sample would re-decode two hours of video per question.
* **Checkable.** Frame count and resolution come back from ffprobe, so the token
  cost is *computed* from the reel that exists, not estimated from the film's
  runtime. ``plan`` refuses an over-budget reel before a GPU is held rather than
  after the queue wait.

The audio is dropped (``-an``). Every open-weights video model that can hold a
two-hour context is vision+text only, so there is nothing to feed it; the
dialogue reaches the model as subtitle text instead, when the arm asks for it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

log = get_logger(__name__)

#: Qwen3-VL's visual grid: ``patch_size`` 16 with ``spatial_merge_size`` 2, so one
#: visual token covers a 32x32 pixel block, and ``temporal_patch_size`` 2, so two
#: consecutive frames share one temporal slot. Read from the checkpoint's own
#: config, not from a blog post — see the module docstring of ``arms``.
PIXELS_PER_TOKEN = 32
FRAMES_PER_SLOT = 2


@dataclass(frozen=True)
class ReelSpec:
    """What the model is shown: a frame rate and a frame size.

    These two numbers *are* the experiment on this axis. 1 fps at 288p and 0.5
    fps at 288p are different arms that will score differently, so the spec is
    part of the reel's filename, part of the arm id, and part of every answer
    record. It is never a default someone can change without renaming the run.
    """

    fps: float = 1.0
    #: Frame height in pixels. Rounded to a multiple of 32 so the visual grid
    #: divides exactly and the processor has no reason to resize — an internal
    #: resize would make the token count we computed a fiction.
    height: int = 288

    def __post_init__(self) -> None:
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if self.height % PIXELS_PER_TOKEN:
            raise ValueError(
                f"height {self.height} is not a multiple of {PIXELS_PER_TOKEN}; "
                f"use {round(self.height / PIXELS_PER_TOKEN) * PIXELS_PER_TOKEN}")

    @property
    def id(self) -> str:
        """``1.0fps.288p`` — the reel's name on disk and inside the arm id."""
        return f"{self.fps:g}fps.{self.height}p"

    def width_for(self, src_w: int, src_h: int) -> int:
        """Width that preserves the source aspect, snapped to the token grid."""
        exact = src_w * self.height / src_h
        w = int(round(exact / PIXELS_PER_TOKEN)) * PIXELS_PER_TOKEN
        return max(w, PIXELS_PER_TOKEN)


#: Prompt tokens each temporal slot costs on top of its visual tokens: Qwen3-VL
#: writes a ``<NNNN.N seconds>`` marker before every slot, plus a vision-start and
#: a vision-end token (``qwen3_vl.get_video_repl``). Measured against the
#: checkpoint's own tokenizer: 6 tokens at ``<0.5 seconds>`` rising to 9 at
#: ``<8399.5 seconds>``, so 9 + 2 is the worst case a feature can reach.
#:
#: It is not a rounding error. A two-hour reel at 1 fps is 3,600 slots, which is
#: ~40k tokens — a sixth of the window — and it is invisible in every calculation
#: that starts from "tokens per frame". EVS does not reduce it: pruning drops
#: visual tokens within a slot, and the slots remain.
TOKENS_PER_SLOT_OVERHEAD = 11


def slots_for(n_frames: int) -> int:
    """Temporal slots a reel occupies. Two frames merge into one."""
    return math.ceil(n_frames / FRAMES_PER_SLOT)


def timestamp_tokens(n_frames: int) -> int:
    """Prompt tokens the per-slot timestamps and vision markers cost."""
    return slots_for(n_frames) * TOKENS_PER_SLOT_OVERHEAD


def tokens_for(width: int, height: int, n_frames: int, *, pruning: float = 0.0) -> int:
    """Visual tokens one reel costs, not counting the per-slot markers.

    ``(W/32) * (H/32)`` tokens per frame, two frames per temporal slot, then EVS
    keeps the highest-dissimilarity fraction of what is left.

    This figure is **exact, not an estimate**. vLLM's EVS retains
    ``max(tokens_per_frame, int(total * (1 - q)))`` — a fixed top-k over the
    dissimilarity ranking (``vllm/multimodal/evs.py``), not a threshold. Content
    decides *which* tokens survive, never how many, so a budget computed here is
    the budget the server will use.

    Add ``timestamp_tokens`` for what the prompt actually costs.
    """
    per_frame = math.ceil(width / PIXELS_PER_TOKEN) * math.ceil(height / PIXELS_PER_TOKEN)
    return int(per_frame * slots_for(n_frames) * (1.0 - pruning))


# --------------------------------------------------------------------------- #
# ffprobe / ffmpeg
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Probe:
    width: int
    height: int
    n_frames: int
    duration: float


def _require(tool: str) -> str:
    found = shutil.which(tool)
    if not found:
        raise SystemExit(
            f"{tool} is not on PATH — it is needed to BUILD a reel. Reading an "
            f"existing reel does not need it: probing falls back to PyAV, which "
            f"is the same FFmpeg libraries in-process.")
    return found


def _probe_pyav(path: Path, *, count_frames: bool) -> Probe:
    """``probe`` without the ffprobe binary, through PyAV's in-process FFmpeg.

    Not a nicety. On 2026-09-02 ``/usr/bin/ffprobe`` disappeared from the compute
    node **between two films of a running sweep** — 14:28 it was there, 14:35 it
    was not — and the stage skipped its last five films with a warning while
    still exiting 0. The reels were all sitting on scratch, fully built; the only
    thing missing was the binary that measures them. A whole arm came back 588
    answers short for want of a frame count.

    PyAV ships the FFmpeg libraries inside the wheel, so it cannot be removed
    out from under a run by a system package change. Transcoding still needs the
    binary — that is a much bigger job than this fallback should attempt — but
    *reading* a reel now has no external dependency at all.

    ``count_frames`` decodes the whole file, which is the exact count and the one
    that matters: it sets the visual-token budget, and a wrong count is a 400
    from the server in the middle of a film rather than an error at startup.
    ``stream.frames`` is a container hint and is deliberately not trusted, for
    the same reason ffprobe is asked for ``nb_read_frames`` over ``nb_frames``.
    """
    import av

    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise SystemExit(f"no video stream in {path}")
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        duration = 0.0
        if container.duration:
            duration = float(container.duration) / av.time_base
        elif stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        n_frames = sum(1 for _ in container.decode(stream)) if count_frames else 0
    return Probe(width=width, height=height, n_frames=n_frames, duration=duration)


def probe(path: Path) -> Probe:
    """Resolution, frame count and duration of a video file.

    ``nb_read_frames`` (an exact count, from ``-count_frames``) is preferred over
    ``nb_frames`` (a container hint that is routinely absent or wrong). The cost
    is a full decode, which is seconds for a reel and minutes for a source film —
    so the exact count is only asked for on reels, where the number is used for
    the token budget and being wrong means a 400 mid-run.
    """
    if shutil.which("ffprobe") is None:
        return _probe_pyav(path, count_frames=True)
    out = subprocess.run(
        [_require("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_frames,nb_read_frames,duration",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    doc = json.loads(out)
    stream = (doc.get("streams") or [{}])[0]
    duration = float(stream.get("duration")
                     or doc.get("format", {}).get("duration") or 0.0)
    n = stream.get("nb_read_frames") or stream.get("nb_frames") or 0
    return Probe(width=int(stream.get("width") or 0),
                 height=int(stream.get("height") or 0),
                 n_frames=int(n), duration=duration)


def _probe_source(path: Path) -> Probe:
    """Source geometry only — no ``-count_frames``, which would decode the film."""
    if shutil.which("ffprobe") is None:
        return _probe_pyav(path, count_frames=False)
    out = subprocess.run(
        [_require("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    doc = json.loads(out)
    stream = (doc.get("streams") or [{}])[0]
    return Probe(width=int(stream.get("width") or 0),
                 height=int(stream.get("height") or 0), n_frames=0,
                 duration=float(doc.get("format", {}).get("duration") or 0.0))


#: Container extensions ``paths.video_file`` will resolve. Kept beside the scan
#: that uses them so "which films have video" has exactly one answer.
VIDEO_SUFFIXES = (".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm")


def films_with_video() -> List[str]:
    """Corpus slugs with a film on disk, sorted.

    ``paths.films_with`` scans per-film directories; ``data/video`` holds one
    file per film, so it has no entry there and this stage does its own scan.
    """
    if not paths.VIDEO_DIR.is_dir():
        return []
    return sorted(f.stem for f in paths.VIDEO_DIR.iterdir()
                  if f.suffix.lower() in VIDEO_SUFFIXES)


def reel_path(film: str, spec: ReelSpec) -> Path:
    """Where one film's reel lives: ``data/filmreel/<film>/<spec>.mp4``."""
    return paths.FILMREEL_DIR / film / f"{spec.id}.mp4"


def build(film: str, spec: ReelSpec, *, force: bool = False) -> Path:
    """Transcode ``film`` to its reel, or return the one already on disk.

    Written to a temp file and renamed, for the same reason ``write_jsonl`` is
    atomic: a half-written reel is a decodable video file with the wrong number
    of frames in it, and nothing downstream would notice.
    """
    src = paths.video_file(film)
    if src is None:
        raise SystemExit(
            f"no video for {film} in {paths.VIDEO_DIR} — the full-film baseline "
            f"needs the film itself, not its segments.")
    out = reel_path(film, spec)
    if out.exists() and not force:
        log.info("%s: reel exists -> %s", film, out)
        return out

    geom = _probe_source(src)
    if not geom.width or not geom.height:
        raise SystemExit(f"ffprobe could not read a video stream from {src}")
    width = spec.width_for(geom.width, geom.height)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp.mp4")
    cmd = [
        _require("ffmpeg"), "-y", "-nostdin", "-loglevel", "error",
        "-i", str(src),
        "-an",                                   # vision-only models: no audio
        "-vf", f"fps={spec.fps},scale={width}:{spec.height}:flags=bicubic",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-pix_fmt", "yuv420p",
        # One keyframe per second of reel keeps the file seekable and the decoder
        # cheap; the reel is watched start to finish, so nothing else needs GOPs.
        "-g", "30", "-movflags", "+faststart",
        str(tmp),
    ]
    log.info("%s: %dx%d -> %dx%d @ %g fps (%.0f min source)", film,
             geom.width, geom.height, width, spec.height, spec.fps,
             geom.duration / 60)
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    got = probe(out)
    log.info("%s: reel %d frames, %dx%d, %.1f MB -> %s", film, got.n_frames,
             got.width, got.height, out.stat().st_size / 1e6, out)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def add_reel_args(p: argparse.ArgumentParser) -> None:
    """The reel axes, shared by ``filmqa.reel`` and ``filmqa.run``.

    One function rather than two copies, so the run can never ask for a reel the
    prepare stage did not build — the failure mode that would otherwise transcode
    a second reel silently and answer from it under the first one's arm id.
    """
    p.add_argument("--fps", type=float, default=1.0,
                   help="Frames per second the model sees. The headline knob: at "
                        "1 fps a 2h film is ~7200 frames, and halving this halves "
                        "the token cost and the arm's temporal resolution.")
    p.add_argument("--height", type=int, default=288,
                   help="Frame height. Must be a multiple of 32 (the visual grid), "
                        "or the processor resizes and the token budget is fiction.")


def spec_from_args(args) -> ReelSpec:
    return ReelSpec(fps=args.fps, height=args.height)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Transcode each film into the reel the full-film baseline watches.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--film", nargs="+", help="Film slug(s). Default: every film with video.")
    add_reel_args(p)
    p.add_argument("--force", action="store_true", help="Rebuild reels that already exist.")
    args = p.parse_args()
    setup_logging("filmqa.reel")

    spec = spec_from_args(args)
    films: List[str] = args.film or films_with_video()
    if not films:
        raise SystemExit(f"no films in {paths.VIDEO_DIR}")

    built = 0
    for film in films:
        try:
            path = build(film, spec, force=args.force)
        except SystemExit as exc:
            log.warning("%s: %s", film, exc)
            continue
        got = probe(path)
        log.info("%s: %d visual tokens unpruned (%d at EVS 0.75)", film,
                 tokens_for(got.width, got.height, got.n_frames),
                 tokens_for(got.width, got.height, got.n_frames, pruning=0.75))
        built += 1
    sys.exit(0 if built else 1)


if __name__ == "__main__":
    main()
