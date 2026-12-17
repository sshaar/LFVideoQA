"""The identity stage — one command, the whole spine.

    lfvqa identity --film challengers-2024 --strategy uniform
    lfvqa identity --film challengers-2024 --report      # who was found, and how surely
    lfvqa identity --all                                 # every film with video

    detect  ->  track  ->  cluster  ->  name  ->  project
    (video)     (shot)     (film)       (bank)    (segments)

This replaced five stages that each answered "who is on screen" differently and
disagreed with each other: ``identify`` (a VLM shown the whole shot), ``identifyf``
(a VLM shown a cropped face), ``exemplars`` + ``identify --round 2`` (the same VLM
shown stills harvested from an earlier run), and ``cluster`` (face embeddings over
pre-extracted stills). Four of the five asked a captioning model to do face
recognition and measured 0.46-0.52 precision doing it; the fifth did not, and was
the only one the agent environment actually consumed.

So the ladder is gone and its one working rung is what the whole repo now uses,
rebuilt on a stronger recogniser, reading video instead of stills, and pooling
tracks instead of loose faces. The old tiers' output files are left on disk —
several graded baseline arms were run against them and their numbers must stay
traceable — but nothing generates more of them.

Only ``detect`` is expensive: a film is one linear decode plus a detection per
sampled frame, roughly three quarters of an hour on eight CPUs, cached per
segment so it is paid once. Everything after it is seconds of numpy over the
cached embeddings, which is what makes the thresholds cheap to re-tune: change
``cluster.JOIN`` and re-run, and only the arithmetic repeats.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional, Sequence

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

from ..baselines.schemas import Segment, read_jsonl
from ..baselines.segments.detect import STRATEGIES
from . import bank as bank_mod
from . import cluster as cluster_mod
from . import detect as detect_mod
from . import engine, name as name_mod, project
from .track import Track, build as build_tracks, summarise as summarise_tracks

log = get_logger(__name__)


def summary_file(film: str, strategy: str, mode: str):
    """What one run found, in a form a report or a test can read back."""
    return paths.IDENTITY_DIR / film / f"identity.{strategy}.{mode}.faces.json"


def run_film(film: str, strategy: str = "uniform", mode: str = "video", *,
             fps: float = detect_mod.FPS,
             concurrency: Optional[int] = None,
             smooth: bool = True,
             detect: bool = True,
             overwrite: bool = False,
             report: bool = False) -> Dict:
    """The whole spine for one film. Returns the run summary."""
    segments = sorted(read_jsonl(paths.segments_file(film, strategy), Segment),
                      key=lambda s: s.t_start)
    if not segments:
        raise FileNotFoundError(
            f"{film}: no segments at {paths.segments_file(film, strategy)} — run "
            f"`lfvqa segments.detect --film {film} --strategy {strategy}` first")

    if detect:
        detect_mod.run_film(film, strategy, fps=fps, concurrency=concurrency,
                            overwrite=overwrite, segments=segments)

    # -- load what detect cached ------------------------------------------- #
    detections = []
    frames_per_segment: Dict[str, int] = {}
    missing = 0
    for seg in segments:
        dets, _source, decoded = detect_mod.load(
            detect_mod.faces_file(film, strategy, seg.segment_id))
        if decoded < 0:
            missing += 1
            continue
        frames_per_segment[seg.segment_id] = decoded
        detections.extend(dets)
    if missing:
        raise FileNotFoundError(
            f"{film}/{strategy}: {missing} of {len(segments)} segment(s) have no "
            f"cached detections. Run `lfvqa identity --film {film}` without "
            "`--no-detect`, or `lfvqa.identity.detect` directly.")
    detections.sort(key=lambda d: (d.t, -d.bbox[3]))
    log.info("%s/%s: %d detection(s) over %d segment(s)",
             film, strategy, len(detections), len(segments))

    # -- the cheap part ----------------------------------------------------- #
    tracks: List[Track] = build_tracks(detections)
    clusters = cluster_mod.build(tracks)
    reference = bank_mod.build(film)
    clusters, naming = name_mod.run(film, clusters, reference)

    rows = project.appearances(clusters, segments, frames_per_segment)
    filled = project.smooth(rows, segments) if smooth else 0
    if filled:
        log.info("%s: smoothing filled %d single-segment hole(s)", film, filled)
    scores = {c.cluster_id: c.score for c in clusters}
    table = project.identified(rows, segments, scores=scores,
                               model=f"faces-{engine.PACK}", strategy=strategy,
                               mode=mode, smoothed=bool(filled))
    project.write(film, strategy, mode, rows, table)

    named_segments = sum(1 for r in table if r.names)
    summary = {
        "film": film, "strategy": strategy, "mode": mode,
        "engine": engine.PACK, "fps": fps,
        "segments": len(segments),
        "detections": len(detections),
        "tracks": summarise_tracks(tracks),
        "appearances": len(rows),
        "smoothed": filled,
        "segments_with_a_name": named_segments,
        "segment_coverage": round(named_segments / max(1, len(table)), 4),
        **naming,
    }
    path = summary_file(film, strategy, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log.info("%s: %d/%d segment(s) carry a name (%d%%)", film, named_segments,
             len(table), round(100 * named_segments / max(1, len(table))))
    if report:
        for line in cluster_mod.report(clusters):
            log.info("  %s", line)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    setup_logging("identity")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--film", help="Film slug. Omit with --all.")
    p.add_argument("--all", action="store_true",
                   help="Every film that has both segments and a source video.")
    p.add_argument("--strategy", default="uniform", choices=STRATEGIES)
    p.add_argument("--mode", default="video", choices=("video", "keyframes"),
                   help="Names the artifact only; the spine always reads video "
                        "when there is one.")
    p.add_argument("--fps", type=float, default=detect_mod.FPS,
                   help=f"Frames sampled per second of film (default {detect_mod.FPS}). "
                        "The dominant cost of the whole stage.")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Detector workers (default: this job's CPU allocation).")
    p.add_argument("--no-smooth", action="store_true",
                   help="Do not fill single-segment holes in a person's run.")
    p.add_argument("--no-detect", action="store_true",
                   help="Reuse cached detections and only redo the cheap stages. "
                        "This is the flag for re-tuning thresholds.")
    p.add_argument("--overwrite", action="store_true",
                   help="Redetect segments that are already cached.")
    p.add_argument("--report", action="store_true",
                   help="Print each cluster's size, cohesion and match margin.")
    args = p.parse_args(argv)

    if not args.film and not args.all:
        p.error("one of --film or --all is required")

    films: List[str] = []
    if args.all:
        for f in sorted(paths.SEGMENTS_DIR.iterdir()):
            if (f / f"segments.{args.strategy}.jsonl").exists():
                films.append(f.name)
    else:
        films = [args.film]

    failed = []
    for film in films:
        try:
            run_film(film, args.strategy, args.mode, fps=args.fps,
                     concurrency=args.concurrency, smooth=not args.no_smooth,
                     detect=not args.no_detect, overwrite=args.overwrite,
                     report=args.report)
        except Exception as exc:
            # One film's missing media must not abandon the other nine; the
            # failures are re-raised as a list at the end so none is lost in the
            # log of a long run.
            log.error("%s: %s", film, exc)
            failed.append((film, str(exc)))
    if failed:
        log.error("%d film(s) failed: %s", len(failed),
                  ", ".join(f for f, _ in failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
