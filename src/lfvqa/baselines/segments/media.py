"""Stage B2 — extract the media the captioner will see, one item per segment.

    lfvqa segments.media --film sinners-2025 --mode video       # a clip per segment
    lfvqa segments.media --film sinners-2025 --mode keyframes   # N stills per segment

Writes under ``lfvqa.paths.media_dir(film, strategy)`` (node-local scratch: many
thousands of files per film, all regenerable) and records what it wrote back into
``segments.<strategy>.jsonl``.

Which mode you want depends on the captioner. A video-capable VLM
(``Qwen/Qwen3.6-27B``) should be shown the clip: motion, continuity and
who-moves-where survive, and there is no frames-per-segment to tune. An
image-only model gets stills. ``lfvqa.baselines.models`` knows which is which and
the captioner refuses the mismatch.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

from lfvqa import paths
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging

from ..schemas import Segment, read_jsonl, write_jsonl
from .detect import STRATEGIES

log = get_logger(__name__)

MODES = ("video", "keyframes")

#: Frames sampled per segment in keyframe mode. One misses anything that happens
#: mid-segment; beyond about three multiplies cost without adding much, since a
#: detected shot is by definition one continuous view.
DEFAULT_PER_SEGMENT = 3

#: Long edge of an extracted still or clip, in pixels. Qwen3-VL patches at 16px
#: with a 2x merge, so 768 is ~24x24 visual tokens per frame — plenty for "who is
#: in frame, doing what". Full 1080p costs ~6x the image tokens for detail no
#: captioner uses, and at 15k segments that difference is the whole budget.
DEFAULT_LONG_EDGE = 768

#: Frames per second to keep in an extracted clip. Qwen3-VL samples frames from a
#: video anyway; handing it 24fps of a 10s window is 240 frames it will discard.
#: 2fps preserves motion and gesture at a twentieth of the decode and transfer.
DEFAULT_CLIP_FPS = 2.0


def sample_times(segment: Segment, per_segment: int) -> List[float]:
    """Evenly spaced timestamps strictly inside ``segment``.

    Interior, not endpoints: the first and last frames of a detected shot sit on
    the cut and are frequently a dissolve or a motion-blurred half-frame of the
    neighbouring shot. Sampling at ``(i+1)/(n+1)`` of the way through keeps every
    frame representative of *this* segment.
    """
    if per_segment < 1:
        return []
    span = segment.t_end - segment.t_start
    return [round(segment.t_start + span * (i + 1) / (per_segment + 1), 3)
            for i in range(per_segment)]


def clip_path(film: str, strategy: str, segment_id: str) -> Path:
    return paths.media_dir(film, strategy) / f"{segment_id}.mp4"


def still_path(film: str, strategy: str, segment_id: str, index: int) -> Path:
    return paths.media_dir(film, strategy) / f"{segment_id}_{index}.jpg"


def _run(cmd: List[str]) -> None:
    """Run ffmpeg, surfacing its stderr on failure.

    ffmpeg reports the actual reason (bad timestamp, unsupported codec) on
    stderr and exits non-zero with nothing on stdout, so a bare check=True
    raises a CalledProcessError that says only "returned 1".
    """
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tail = (res.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError(" | ".join(tail) or f"ffmpeg exited {res.returncode}")


def extract_clip(video: Path, segment: Segment, out: Path, *,
                 fps: float = DEFAULT_CLIP_FPS,
                 long_edge: int = DEFAULT_LONG_EDGE) -> None:
    """Cut one segment into a small re-encoded mp4.

    Re-encoded, not stream-copied. A stream copy is far faster but can only cut
    on keyframes, so the clip silently starts up to a GOP early — a second or
    two, which at these segment lengths can be an entirely different shot. The
    caption would then describe a moment the timestamp does not point at, which
    is the one error the transcript cannot survive.

    ``-ss`` before ``-i`` seeks the container first (fast) and ffmpeg then
    decodes from the preceding keyframe to land the cut exactly.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-ss", f"{segment.t_start:.3f}", "-t", f"{segment.duration:.3f}",
        "-i", str(video),
        "-an",                                   # the captioner sees, it does not hear
        "-vf", f"fps={fps},scale='min({long_edge},iw)':-2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
        "-movflags", "+faststart",
        str(out),
    ])


def extract_stills(video: Path, segment: Segment, film: str, *,
                   per_segment: int = DEFAULT_PER_SEGMENT,
                   long_edge: int = DEFAULT_LONG_EDGE,
                   force: bool = False) -> List[float]:
    """Write one still per sampled timestamp. Returns the timestamps written."""
    times = sample_times(segment, per_segment)
    written: List[float] = []
    for i, t in enumerate(times):
        out = still_path(film, segment.strategy, segment.segment_id, i)
        if out.exists() and not force:
            written.append(t)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        _run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
            "-vf", f"scale='min({long_edge},iw)':-2", "-q:v", "3",
            str(out),
        ])
        written.append(t)
    return written


def run_film(film: str, strategy: str, mode: str, *, per_segment: int,
             long_edge: int, fps: float, workers: int, force: bool) -> int:
    """Extract media for one (film, strategy). Returns segments processed."""
    src = paths.segments_file(film, strategy)
    segments = list(read_jsonl(src, Segment))
    if not segments:
        log.warning("%s/%s: no segments at %s — run `lfvqa segments.detect` first",
                    film, strategy, src)
        return 0
    video = paths.video_file(film)
    if video is None:
        log.warning("%s: no video in %s — skipping", film, paths.VIDEO_DIR)
        return 0

    def one(segment: Segment) -> Segment:
        if mode == "video":
            out = clip_path(film, strategy, segment.segment_id)
            if force or not out.exists():
                extract_clip(video, segment, out, fps=fps, long_edge=long_edge)
            return segment.model_copy(update={"clip": out.name})
        times = extract_stills(video, segment, film, per_segment=per_segment,
                               long_edge=long_edge, force=force)
        return segment.model_copy(update={"keyframes": times})

    # ffmpeg is a subprocess per item, so this is process-parallel work bounded by
    # disk and CPU rather than by a rate limit — hence a much higher default than
    # the model-calling stages use.
    updated = parallel_map(one, segments, concurrency=workers,
                           desc=f"{mode} {film}/{strategy}")
    write_jsonl(src, updated)
    target = paths.media_dir(film, strategy)
    log.info("%s/%s: %d segment(s) -> %s", film, strategy, len(updated), target)
    return len(updated)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Extract per-segment clips or stills for the captioner.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--film", nargs="+", help="Film slug(s). Default: every film with segments.")
    p.add_argument("--strategy", choices=STRATEGIES, action="append", default=None,
                   help="Repeatable. Default: every strategy already detected.")
    p.add_argument("--mode", choices=MODES, default="video",
                   help="video: one clip per segment (needs a video-capable VLM). "
                        "keyframes: N stills per segment (image-only models).")
    p.add_argument("--per-segment", type=int, default=DEFAULT_PER_SEGMENT,
                   help="keyframes mode: stills per segment.")
    p.add_argument("--long-edge", type=int, default=DEFAULT_LONG_EDGE,
                   help="Downscale so the long edge is at most this many pixels.")
    p.add_argument("--fps", type=float, default=DEFAULT_CLIP_FPS,
                   help="video mode: frames per second kept in each clip.")
    p.add_argument("--workers", type=int, default=8,
                   help="Concurrent ffmpeg processes.")
    p.add_argument("--force", action="store_true", help="Re-extract media that exists.")
    args = p.parse_args()
    setup_logging("segments.media")

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not on PATH; it does every extraction here.")

    films = args.film or paths.films_with("segments")
    if not films:
        raise SystemExit(
            f"No films have segments yet (looked in {paths.SEGMENTS_DIR}). "
            "Run `lfvqa segments.detect` first.")

    total = 0
    for film in films:
        strategies = args.strategy or [
            s for s in STRATEGIES if paths.segments_file(film, s).exists()]
        if not strategies:
            log.warning("%s: no segment files — run `lfvqa segments.detect` first", film)
            continue
        for strategy in strategies:
            total += run_film(film, strategy, args.mode,
                              per_segment=args.per_segment, long_edge=args.long_edge,
                              fps=args.fps, workers=args.workers, force=args.force)

    log.info("%d segment(s) across %d film(s)", total, len(films))
    sys.exit(0 if total else 1)


if __name__ == "__main__":
    main()
