"""Stage B1 — cut a film into segments.

    lfvqa segments.detect --film sinners-2025                      # both strategies
    lfvqa segments.detect --film sinners-2025 --strategy uniform --window 10
    lfvqa segments.detect --all --strategy scenedetect --threshold 30

Writes ``data/segments/<film>/segments.<strategy>.jsonl``.

Two strategies, and the comparison between them is the point:

``scenedetect``  Content-aware boundaries via PySceneDetect. Each segment is one
                 continuous view, so a caption describes a single situation — but
                 the segment count is film-dependent, and an edit-heavy action
                 sequence costs far more captions than a dialogue scene.
``uniform``      Fixed-length windows. Blind to the edit, so a window can span a
                 cut and the caption then describes two places at once. In
                 exchange the cost is exactly runtime/window, known in advance,
                 and there is no threshold to tune.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

from ..schemas import Segment, write_jsonl

log = get_logger(__name__)

STRATEGIES = ("scenedetect", "uniform")

#: PySceneDetect content-detector threshold. Lower splits more eagerly. 27 is its
#: default and errs toward over-segmentation, which is the safe direction: two
#: captions of one take costs tokens, but a missed cut silently merges two
#: locations into one caption and the transcript then asserts something false.
DEFAULT_THRESHOLD = 27.0

#: Uniform window length. 10s is a few shots of dialogue or one of action — long
#: enough that a caption has something to say, short enough to localise an answer
#: to roughly the right moment.
DEFAULT_WINDOW = 10.0

#: Segments below this are detector noise (a flash frame, a cut on motion blur).
#: Captioning one wastes a VLM call on nothing.
MIN_SEGMENT_SECONDS = 0.5


def _mk(index: int, t_start: float, t_end: float, strategy: str) -> Segment:
    return Segment(segment_id=f"seg_{index:05d}", index=index,
                   t_start=round(t_start, 3), t_end=round(t_end, 3),
                   strategy=strategy)


def _merge_short(spans: List[tuple], min_seconds: float) -> List[tuple]:
    """Fold sub-``min_seconds`` spans into a neighbour.

    Merged, not dropped: the transcript's timeline has to stay gapless, and a
    dropped span would leave a hole that reads as "nothing happened here".
    """
    out: List[tuple] = []
    for start, end in spans:
        if out and (end - start) < min_seconds:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    # A leading short span has no predecessor; give it to its successor instead.
    if len(out) > 1 and (out[0][1] - out[0][0]) < min_seconds:
        out[1] = (out[0][0], out[1][1])
        out.pop(0)
    return out


def video_duration(video: Path) -> float:
    """Runtime in seconds, read from the container without decoding it."""
    import av

    with av.open(str(video)) as container:
        if container.duration is not None:
            return float(container.duration) / av.time_base
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base:
            return float(stream.duration * stream.time_base)
    raise ValueError(f"could not read a duration from {video}")


def detect_scenedetect(video: Path, *, threshold: float = DEFAULT_THRESHOLD,
                       min_seconds: float = MIN_SEGMENT_SECONDS) -> List[Segment]:
    """Content-aware shot boundaries."""
    from scenedetect import ContentDetector, detect

    scenes = detect(str(video), ContentDetector(threshold=threshold))
    if not scenes:
        # No detected cut is not an error — it is a single long take, or a
        # threshold set too high. One segment spanning the runtime keeps the
        # pipeline honest instead of writing an empty file.
        log.warning("%s: no cuts found at threshold %.1f — emitting one segment",
                    video.name, threshold)
        return [_mk(0, 0.0, video_duration(video), "scenedetect")]

    # `.seconds` on 0.7+; `.get_seconds()` on 0.6, which is what the
    # pyproject floor allows. Prefer the property, fall back to the method.
    def _secs(tc):
        return float(tc.seconds) if hasattr(tc, "seconds") else tc.get_seconds()

    spans = [(_secs(s), _secs(e)) for s, e in scenes]
    spans = _merge_short(spans, min_seconds)
    return [_mk(i, s, e, "scenedetect") for i, (s, e) in enumerate(spans)]


def detect_uniform(video: Path, *, window: float = DEFAULT_WINDOW,
                   min_seconds: float = MIN_SEGMENT_SECONDS) -> List[Segment]:
    """Fixed-length windows over the whole runtime."""
    duration = video_duration(video)
    spans: List[tuple] = []
    start = 0.0
    while start < duration:
        spans.append((start, min(start + window, duration)))
        start += window
    spans = _merge_short(spans, min_seconds)
    return [_mk(i, s, e, "uniform") for i, (s, e) in enumerate(spans)]


def detect_segments(video: Path, strategy: str, **kwargs) -> List[Segment]:
    """Dispatch to a strategy. Segments come back contiguous, ordered, gapless."""
    if strategy == "scenedetect":
        return detect_scenedetect(
            video, threshold=kwargs.get("threshold", DEFAULT_THRESHOLD),
            min_seconds=kwargs.get("min_seconds", MIN_SEGMENT_SECONDS))
    if strategy == "uniform":
        return detect_uniform(
            video, window=kwargs.get("window", DEFAULT_WINDOW),
            min_seconds=kwargs.get("min_seconds", MIN_SEGMENT_SECONDS))
    raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")


def films_to_run(args) -> List[str]:
    """The films this invocation should process, in a stable order."""
    if args.film:
        return list(args.film)
    if not paths.VIDEO_DIR.is_dir():
        raise SystemExit(
            f"No video directory at {paths.VIDEO_DIR}. The repo ships no media: "
            "put films there as <film-slug>.mp4, or set $LFVQA_VIDEO_DIR.")
    return sorted({p.stem for p in paths.VIDEO_DIR.iterdir()
                   if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}})


def main() -> None:
    p = argparse.ArgumentParser(
        description="Cut each film into segments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--film", nargs="+", help="Film slug(s). Default: every film with video.")
    p.add_argument("--all", action="store_true", help="Explicitly run every film with video.")
    p.add_argument("--strategy", choices=STRATEGIES, action="append", default=None,
                   help="Repeatable. Default: run BOTH, so the two are comparable.")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="scenedetect: content threshold; lower splits more eagerly.")
    p.add_argument("--window", type=float, default=DEFAULT_WINDOW,
                   help="uniform: window length in seconds.")
    p.add_argument("--min-seconds", type=float, default=MIN_SEGMENT_SECONDS,
                   help="Segments shorter than this merge into a neighbour.")
    p.add_argument("--force", action="store_true", help="Re-detect films already done.")
    args = p.parse_args()
    setup_logging("segments.detect")

    strategies = args.strategy or list(STRATEGIES)
    films = films_to_run(args)
    if not films:
        raise SystemExit(f"No films to process (looked in {paths.VIDEO_DIR}).")

    failures = 0
    for film in films:
        video = paths.video_file(film)
        if video is None:
            log.warning("%s: no video in %s — skipping", film, paths.VIDEO_DIR)
            failures += 1
            continue
        for strategy in strategies:
            out = paths.segments_file(film, strategy)
            if out.exists() and not args.force:
                log.info("%s/%s: already done -> %s (use --force)", film, strategy, out)
                continue
            try:
                segments = detect_segments(
                    video, strategy, threshold=args.threshold,
                    window=args.window, min_seconds=args.min_seconds)
            except Exception as exc:      # one bad film must not stop the corpus
                log.error("%s/%s: detection failed: %s", film, strategy, exc)
                failures += 1
                continue
            n = write_jsonl(out, segments)
            runtime = segments[-1].t_end if segments else 0.0
            log.info("%s/%s: %d segment(s), mean %.1fs over %.0fs -> %s",
                     film, strategy, n, runtime / max(n, 1), runtime, out)

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
