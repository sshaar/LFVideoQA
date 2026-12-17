"""Draw every recognised face's name onto its segment's clip.

    lfvqa annotate --film challengers-2024
    lfvqa annotate --all --strategy uniform
    lfvqa annotate --film challengers-2024 --report     # what was drawn, and how surely

    segments + video  ->  detect -> track -> identify -> draw -> encode
                          (per segment, contiguous frames, one name per track)

Writes ``data/annotated/<film>/<strategy>/clips/<segment>.mp4`` plus a
manifest and a track table beside them. ``lfvqa caption --identity drawn`` reads the
manifest; nothing else does.

Two passes over each segment, and the split is the whole design. Pass 1 decodes a
second of context either side of the segment, detects and tracks across the
padded span, and resolves each track's name **once** from every embedding it
collected. Pass 2 re-decodes only the segment itself and draws the names pass 1
already fixed. Identity therefore cannot flicker within a clip: it was decided
before a single frame was drawn.

The context padding matters for the same reason. A track alive at the arbitrary
ten-second boundary would otherwise restart mid-shot with no history, and a track
one frame old has one embedding to be named from — which is the per-frame
recognition this method exists to replace.

Why two decodes rather than one
-------------------------------
Holding the segment's frames between the passes costs a gigabyte and a half per
segment at 1080p, and the stage runs a film at a time. Re-decoding ten seconds is
milliseconds against the detection it sits beside, and it bounds peak memory at
one frame.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging

from ..schemas import Segment, read_jsonl, write_jsonl
from ..segments.detect import STRATEGIES
from . import render, track as track_mod, video as video_mod
from .schemas import AnnotatedClip, TrackRow

log = get_logger(__name__)

#: Seconds decoded either side of a segment so a track does not restart at the
#: boundary. One second is three to five faces' worth of evidence at any real
#: frame rate — enough to name a track that only enters halfway through.
CONTEXT_SEC = 1.0

#: Detection frames per second. **Not** every decoded frame: a two-hour film at
#: 24 fps is 173,000 detections, six GPU-hours, and the extra frames buy nothing
#: a tracker cannot interpolate — a face does not move far in a sixth of a
#: second. Every decoded frame is still ENCODED, so the clip is the film at its
#: own rate; only the detector is subsampled, and the boxes between detections
#: are the tracker's own interpolation. Set 0 to detect on every frame.
DETECT_FPS = 6.0

#: Container settings for the annotated clip. h264/yuv420p because that is what
#: every VLM's video path decodes without complaint, and faststart because a
#: server reading the file over HTTP should not need the whole thing to begin.
VIDEO_CODEC = "h264"
PIXEL_FORMAT = "yuv420p"

#: x264 preset and quality, and the single biggest lever in this stage.
#:
#: Profiled on american-fiction (1920x816, 240 frames per clip) once the GPU had
#: made detection free: encoding was **5.4s of the 9.1s** spent on a segment, on
#: libx264's defaults, which are tuned for archival video nobody re-encodes.
#: These clips are watched once by a captioner that downscales them to 1696x704
#: and throws them away, so paying for a dense encode buys nothing.
#:
#:     preset      crf   time    size
#:     medium      23    9.66s   9.24 MB   (the default this replaces)
#:     veryfast    26    2.76s   3.67 MB   <- chosen
#:     ultrafast   28    1.24s  11.55 MB
#:
#: ``veryfast``/26 is the rare choice that wins on both axes: 3.5x faster AND 60%
#: smaller than the default. Size is not incidental — every clip is base64'd into
#: a caption request, so the encode governs the payload too, and ``ultrafast``
#: buys its speed by spending bitrate.
#:
#: 26 rather than something higher because the label has to survive it: the text
#: is thin white glyphs on a flat fill, which is exactly what a quantiser eats
#: first. Checked at 26 by rendering a clip, scaling it to what the model
#: receives, and reading the label back.
#: **Changing either of these changes the pixels the captioner reads**, so bump
#: ``render.VERSION`` with them — it is what carries the clip into the caption
#: cache key, and without a bump the captions written from the old encode replay.
VIDEO_PRESET = "veryfast"
VIDEO_CRF = "26"

#: Width the frame is scaled to before shot detection. ContentDetector compares
#: whole-frame HSV statistics, so it needs the composition, not the pixels — and
#: at full resolution it cost 1.7s a segment against 0.8s here for the same cuts.
SCENE_DETECT_WIDTH = 320

#: A clip shorter than its segment by more than this is a decode that ran out of
#: film, not a rounding difference. Checked on resume so a truncated clip from a
#: killed job is redrawn rather than captioned.
DURATION_TOLERANCE = 0.5


def _scene_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """A frame cheap enough to run shot detection on every one of them.

    Shot detection has to see EVERY frame — a cut is a single-frame event and
    sampling steps over it — but it compares whole-frame colour statistics, so
    it does not need the resolution the detector does.
    """
    import cv2

    h, w = frame_bgr.shape[:2]
    if w <= SCENE_DETECT_WIDTH:
        return frame_bgr
    return cv2.resize(frame_bgr, (SCENE_DETECT_WIDTH,
                                  max(1, round(h * SCENE_DETECT_WIDTH / w))),
                      interpolation=cv2.INTER_AREA)


def _detections(frame_bgr: np.ndarray, t: float, *, min_det_score: float,
                min_fraction: float) -> List[Dict]:
    """Every usable face in one frame, in the tracker's shape."""
    from lfvqa.identity import engine

    out: List[Dict] = []
    for face in engine.detect(frame_bgr, t=t, min_det_score=min_det_score,
                              min_fraction=min_fraction):
        x, y, w, h = face.bbox
        out.append({"bbox_xyxy": [x, y, x + w, y + h],
                    "det_score": face.det_score,
                    "embedding": face.embedding})
    return out


def _pass_one(container, stream, info: video_mod.VideoInfo, segment: Segment,
              bank, *, context_sec: float, detect_fps: float,
              min_det_score: float, min_fraction: float, threshold: float,
              margin: float, pool=None
              ) -> Tuple[Dict[int, List[Dict]], List[TrackRow], int]:
    """Detect, track and name across the padded span.

    Returns ``(boxes keyed by frame pts, one row per track, shot cuts inside the
    segment)``. Keying by **pts** rather than by a decode counter is what lets
    pass 2 re-decode independently: pts is a property of the container and is
    identical across both decodes, where a counter depends on where the seek
    landed.
    """
    from scenedetect.common import FrameTimecode
    from scenedetect.detectors import ContentDetector

    start, end = segment.t_start, segment.t_end
    padded_start = max(0.0, start - context_sec)
    padded_end = min(info.duration_sec, end + context_sec)

    rate = info.average_rate or 24.0
    # The tracker's gap tolerances are in seconds and it counts in *detection*
    # frames, so they convert at the detection rate, not the container's.
    det_rate = rate if detect_fps <= 0 else min(detect_fps, rate)
    tracker = track_mod.Tracker(
        max_gap_frames=max(1, round(track_mod.MAX_GAP_SEC * det_rate)),
        max_interpolation_frames=max(1, round(track_mod.MAX_INTERPOLATION_SEC * det_rate)))
    scenes = ContentDetector(threshold=track_mod.SCENE_THRESHOLD, min_scene_len=1)

    container.seek(int(padded_start / stream.time_base), stream=stream,
                   backward=True, any_frame=False)

    # Decode first, detect afterwards. Detection is 97% of this stage's cost
    # (measured on challengers seg_00300: 42.5s of 45s) and one frame at a time
    # leaves seven of eight cores idle, so the frames it needs are gathered here
    # and fanned out below. Only the SAMPLED frames are kept — holding the whole
    # padded span is 1.7GB at 1080p, and the tracker never looks at the rest.
    pts_by_index: Dict[int, int] = {}
    sampled: List[np.ndarray] = []
    sampled_t: List[float] = []
    cut_before: set = set()
    cuts_inside = 0
    counter = 0
    detect_counter = 0
    next_detect_t = padded_start
    step = 0.0 if detect_fps <= 0 else 1.0 / detect_fps
    pending_cut = False

    for frame in container.decode(stream):
        t = float(frame.pts * stream.time_base)
        if t < padded_start:
            continue
        if t >= padded_end:
            break

        frame_bgr = frame.to_ndarray(format="bgr24")
        frame_bgr, _ = video_mod.orient(frame_bgr, info.rotation_degrees)

        # Shot detection reads EVERY frame — a cut is a single-frame event, and
        # sampling would step over it and let a track walk across the join onto
        # whoever is standing in the same place in the next shot. It is cheap
        # (1s per padded span against detection's 42s), so nothing is saved by
        # subsampling it. A cut between two sampled frames is remembered and
        # applied before the next tracker step.
        if scenes.process_frame(FrameTimecode(counter, rate),
                                _scene_frame(frame_bgr)):
            pending_cut = True
            if start <= t < end:
                cuts_inside += 1

        if t + 1e-9 >= next_detect_t:
            next_detect_t = t + step
            pts_by_index[detect_counter] = int(frame.pts)
            sampled.append(frame_bgr)
            sampled_t.append(t)
            if pending_cut:
                cut_before.add(detect_counter)
                pending_cut = False
            detect_counter += 1

        counter += 1

    def detect_one(item):
        t, frame_bgr = item
        return _detections(frame_bgr, t, min_det_score=min_det_score,
                           min_fraction=min_fraction)

    work = list(zip(sampled_t, sampled))
    # `pool.map`, on a pool that lives for the WHOLE FILM — not a fresh pool per
    # segment. `identity.engine` caches its two onnxruntime sessions in a
    # threading.local, so every new thread rebuilds them, serialised behind the
    # engine's construction lock. A pool created per segment therefore paid
    # sixteen CUDA session builds per ten seconds of film: measured at 84s per
    # clip ON AN A100, slower than the same code on eight CPU cores, which is
    # exactly the shape of bug that reads as "the GPU did not help".
    per_frame = list(pool.map(detect_one, work)) if pool else [detect_one(w) for w in work]
    sampled.clear()

    # Replay in order. The tracker is stateful and order-dependent; only the
    # detection that feeds it was parallel.
    for i, (t, dets) in enumerate(zip(sampled_t, per_frame)):
        if i in cut_before:
            tracker.terminate_all()
        tracker.step(i, t, dets)

    # End of window is a confirmed disappearance, not a gap to carry forward.
    tracker.terminate_all()

    inside = [tr for tr in tracker.tracks
              if any(start <= o.t < end for o in tr.observations)]
    inside.sort(key=lambda tr: min(o.t for o in tr.observations if start <= o.t < end))

    # Name every track first, then decide which are worth drawing. A named track
    # is always drawn; an unnamed one has to have been seen often enough to be a
    # person rather than a head in a crowd — see MIN_UNKNOWN_OBSERVATIONS.
    named_tracks: List[Tuple[object, Dict[str, object], List]] = []
    for tr in inside:
        identity = track_mod.identify(tr.embeddings, bank, threshold=threshold,
                                      margin=margin)
        seen = [o for o in tr.observations if start <= o.t < end]
        if identity["name"] is None and len(seen) < track_mod.MIN_UNKNOWN_OBSERVATIONS:
            continue
        named_tracks.append((tr, identity, seen))

    # Seeded with an EMPTY list for every sampled frame, not just the ones that
    # found somebody. Pass 2 carries the last lookup forward across the frames
    # between detections, so a detection frame that found nobody has to be able
    # to say so — otherwise the carry-forward never clears and the last boxes
    # are drawn for the rest of the clip. Observed: a segment of american-fiction
    # where Monk leaves the shot and his name stays behind, boxed, on a shoe.
    boxes: Dict[int, List[Dict]] = {pts: [] for pts in pts_by_index.values()}
    rows: List[TrackRow] = []
    unknown_ordinal = 0
    for i, (tr, identity, seen) in enumerate(named_tracks, start=1):
        if identity["name"] is None:
            unknown_ordinal += 1
            name = track_mod.display_name(identity, unknown_ordinal)
        else:
            name = str(identity["name"])
        colour = (render.UNKNOWN_COLOUR if identity["name"] is None
                  else render.colour_for(name))
        track_id = f"{segment.segment_id}_track_{i:04d}"

        for obs in seen:
            pts = pts_by_index.get(obs.frame_index)
            if pts is None:
                continue
            x1, y1, x2, y2 = obs.bbox_xyxy
            boxes.setdefault(pts, []).append(
                {"name": name, "bbox_xyxy": obs.bbox_xyxy, "colour_bgr": colour,
                 "named": identity["name"] is not None,
                 "area": max(0, x2 - x1) * max(0, y2 - y1)})

        rows.append(TrackRow(
            segment_id=segment.segment_id, track_id=track_id, name=name,
            status=str(identity["status"]), score=float(identity["score"]),
            runner_up=identity["runner_up"],
            runner_up_score=float(identity["runner_up_score"]),
            margin=float(identity["margin"]),
            observations=int(identity["observations"]),
            t_first=min(o.t for o in seen), t_last=max(o.t for o in seen),
            frames=len(seen)))

    # Cap each frame, named first then largest. Done here rather than in the
    # renderer so the manifest's `names` and the drawn labels cannot disagree.
    for pts, drawn in boxes.items():
        if len(drawn) > track_mod.MAX_BOXES_PER_FRAME:
            drawn.sort(key=lambda b: (not b["named"], -b["area"]))
            boxes[pts] = drawn[:track_mod.MAX_BOXES_PER_FRAME]

    return boxes, rows, cuts_inside


def boxes_for_frame(pts: int, boxes: Dict[int, List[Dict]],
                    carried: List[Dict]) -> List[Dict]:
    """What to draw on one frame, given the last thing drawn.

    A frame the detector never looked at keeps the previous boxes — at 6 fps
    detection against a 24 fps container, three frames in four have no entry of
    their own, and clearing them would strobe the annotation. A frame the
    detector DID look at replaces them, **including with nothing**: that is the
    case that makes this a function worth naming. Pass 1 seeds an empty list for
    every sampled frame precisely so a detection that found nobody can say so;
    without it the carry-forward never ends and the last boxes ride on over
    whatever the film cuts to next.
    """
    return boxes[pts] if pts in boxes else carried


def _pass_two(container, stream, info: video_mod.VideoInfo, segment: Segment,
              boxes: Dict[int, List[Dict]], dest: Path) -> Tuple[int, float]:
    """Re-decode the segment, draw the fixed names, encode. Returns (frames, seconds).

    Boxes are looked up per frame and carried forward between detections: the
    detector runs at DETECT_FPS and the container at its own rate, so most frames
    have no entry of their own and would otherwise flicker the annotation off.
    The carry-forward is bounded by pass 1 seeding an entry for every sampled
    frame, so a detection that found nobody clears the previous boxes rather than
    letting them ride on.
    """
    import av

    start, end = segment.t_start, segment.t_end
    container.seek(int(start / stream.time_base), stream=stream, backward=True,
                   any_frame=False)

    dest.parent.mkdir(parents=True, exist_ok=True)
    rate = Fraction(info.average_rate or 24.0).limit_denominator(1001)
    out = av.open(str(dest), mode="w")
    stream_out = out.add_stream(VIDEO_CODEC, rate=rate)
    stream_out.pix_fmt = PIXEL_FORMAT
    stream_out.codec_context.time_base = stream.time_base
    stream_out.options = {"movflags": "faststart",
                          "preset": VIDEO_PRESET, "crf": VIDEO_CRF}

    first_t = last_t = None
    written = 0
    last_pts = -1
    sized = False
    current: List[Dict] = []

    try:
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base)
            if t < start:
                continue
            if t >= end:
                break

            frame_bgr = frame.to_ndarray(format="bgr24")
            frame_bgr, _ = video_mod.orient(frame_bgr, info.rotation_degrees)
            if first_t is None:
                first_t = t
            last_t = t

            if not sized:
                h, w = frame_bgr.shape[:2]
                stream_out.width, stream_out.height = w, h
                sized = True

            current = boxes_for_frame(int(frame.pts), boxes, current)
            annotated = render.draw(frame_bgr, current) if current else frame_bgr

            out_frame = av.VideoFrame.from_ndarray(annotated, format="bgr24")
            pts = int(round((t - start) / stream.time_base))
            if pts <= last_pts:
                pts = last_pts + 1
            out_frame.pts = pts
            out_frame.time_base = stream.time_base
            last_pts = pts
            for packet in stream_out.encode(out_frame):
                out.mux(packet)
            written += 1

        for packet in stream_out.encode():
            out.mux(packet)
    finally:
        out.close()

    duration = (last_t - first_t) if first_t is not None else 0.0
    return written, duration


def annotate_segment(container, stream, info: video_mod.VideoInfo,
                     segment: Segment, bank, *, film: str, context_sec: float,
                     detect_fps: float, min_det_score: float,
                     min_fraction: float, threshold: float, margin: float,
                     pool=None
                     ) -> Tuple[AnnotatedClip, List[TrackRow]]:
    """One segment, end to end."""
    dest = paths.annotated_clip(film, segment.strategy, segment.segment_id)
    try:
        boxes, rows, cuts = _pass_one(
            container, stream, info, segment, bank, context_sec=context_sec,
            detect_fps=detect_fps, min_det_score=min_det_score,
            min_fraction=min_fraction, threshold=threshold, margin=margin,
            pool=pool)
        frames, duration = _pass_two(container, stream, info, segment, boxes, dest)
    except Exception as exc:                       # noqa: BLE001 — recorded, not raised
        # One unreadable segment must not lose the film. The row says failed, the
        # captioner skips it, and `--report` counts it; raising here would throw
        # away every segment already encoded in this run.
        if dest.exists():
            dest.unlink()
        log.warning("%s/%s: %s", film, segment.segment_id, exc)
        return (AnnotatedClip(segment_id=segment.segment_id, index=segment.index,
                              t_start=segment.t_start, t_end=segment.t_end,
                              strategy=segment.strategy, status="failed",
                              error=f"{type(exc).__name__}: {exc}"), [])

    names: List[str] = []
    for row in rows:
        if not row.name.startswith(render.UNKNOWN_LABEL) and row.name not in names:
            names.append(row.name)
    unknown = sum(1 for r in rows if r.name.startswith(render.UNKNOWN_LABEL))

    return (AnnotatedClip(
        segment_id=segment.segment_id, index=segment.index,
        t_start=segment.t_start, t_end=segment.t_end, strategy=segment.strategy,
        clip=f"clips/{dest.name}", names=names, unknown_tracks=unknown,
        shot_cuts=cuts, frames=frames, duration=duration,
        status="completed" if frames else "failed",
        error=None if frames else "no frames decoded in the segment"), rows)


def load_manifest(film: str, strategy: str) -> Dict[str, AnnotatedClip]:
    """What is already drawn, keyed by segment id."""
    return {r.segment_id: r for r in
            read_jsonl(paths.annotated_manifest(film, strategy), AnnotatedClip)}


def names_by_segment(film: str, strategy: str) -> Dict[str, List[str]]:
    """``segment_id -> the names drawn on its clip``, for the captioner.

    A segment present with an empty list is a segment with nobody nameable in
    it; a segment *absent* was never annotated. The captioner must tell those
    apart — the first is a fact about the film, the second is a missing run —
    so this returns only completed rows and the caller checks membership.
    """
    return {r.segment_id: list(r.names)
            for r in load_manifest(film, strategy).values()
            if r.status == "completed"}


def run_film(film: str, strategy: str, *, context_sec: float = CONTEXT_SEC,
             detect_fps: float = DETECT_FPS, limit: int = 0,
             only: Optional[Sequence[str]] = None, concurrency: int = 0,
             force: bool = False) -> Dict[str, object]:
    """Annotate one (film, strategy). Resumable: an intact clip is never redrawn."""
    import av

    from lfvqa.identity import bank as bank_mod, engine

    src = paths.segments_file(film, strategy)
    # The film's WHOLE segment list, kept even when the run is narrowed below.
    # `_flush` rewrites the manifest from it, so a `--limit 3` re-run on a film
    # that is already fully annotated must not be able to truncate the manifest
    # to three rows — which is exactly what ordering the rewrite by the narrowed
    # list would do, silently, leaving the clips on disk and unreferenced.
    all_segments = list(read_jsonl(src, Segment))
    segments = all_segments
    if not segments:
        log.error("%s/%s: no segments at %s — run `lfvqa segments.detect --film %s "
                  "--strategy %s` first", film, strategy, src, film, strategy)
        return {"film": film, "segments": 0}
    if only:
        wanted = set(only)
        segments = [s for s in segments if s.segment_id in wanted]
        missing = wanted - {s.segment_id for s in segments}
        if missing:
            raise SystemExit(f"{film}/{strategy}: no such segment(s): "
                             f"{', '.join(sorted(missing))}")
    if limit:
        segments = segments[:limit]

    video = paths.video_file(film)
    if video is None:
        log.error("%s: no source video in %s — this stage reads the film itself, "
                  "not the extracted clips", film, paths.VIDEO_DIR)
        return {"film": film, "segments": 0}

    reference = bank_mod.load(film) or bank_mod.build(film)
    if not reference:
        # Without a bank every track is Unknown N and the arm is the anonymous
        # floor with boxes on it — which would enter the table looking like a
        # measured result rather than a missing prerequisite.
        raise SystemExit(
            f"{film}: no reference bank, and one could not be built. `drawn` "
            f"cannot name anyone without it — check data/characters/"
            f"{film}_characters.json and TMDB_API_KEY.")
    log.info("%s: bank has %d character(s), %d template(s)", film,
             len(reference.characters), len(reference.templates))

    done = {} if force else load_manifest(film, strategy)
    manifest: Dict[str, AnnotatedClip] = dict(done)
    tracks: Dict[str, List[TrackRow]] = {}
    for row in read_jsonl(paths.annotated_tracks(film, strategy), TrackRow):
        tracks.setdefault(row.segment_id, []).append(row)

    pending = []
    for segment in segments:
        prior = done.get(segment.segment_id)
        clip = paths.annotated_clip(film, strategy, segment.segment_id)
        intact = (prior is not None and prior.status == "completed"
                  and clip.exists()
                  and prior.duration >= segment.duration - DURATION_TOLERANCE)
        if not intact:
            pending.append(segment)
    if not pending:
        log.info("%s/%s: all %d segment(s) already annotated", film, strategy,
                 len(segments))
        return _summarise(film, strategy, all_segments, manifest)

    # From sched_getaffinity, not cpu_count: under Slurm the machine has 256
    # cores and this job was given eight, and sizing the pool from the former is
    # how a node ends up with a load average many times its allocation.
    workers = concurrency or engine.default_concurrency()
    log.info("%s/%s: %d/%d segment(s) to draw (detect at %s fps, %d worker(s))",
             film, strategy, len(pending), len(segments),
             detect_fps or "every frame", workers)
    engine.warmup()

    container = av.open(str(video))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    info = video_mod.probe(container, stream)
    log.info("%s: %s, %.1fs, %dx%d @ %.2f fps%s", film, video.name,
             info.duration_sec, info.width, info.height, info.average_rate,
             f", rotated {info.rotation_degrees}deg" if info.rotation_degrees else "")

    started = time.time()
    # ONE pool for the whole film. It is not a tuning choice: the engine caches
    # its sessions per thread, so the pool's lifetime is the sessions' lifetime,
    # and a pool per segment rebuilds every one of them. `pool.map` also returns
    # results in input order, which the tracker replay below depends on.
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        if pool is not None:
            # Build each worker's sessions once, up front. Without this the
            # first segment absorbs all of it and the rate log reads as though
            # the stage were slow rather than starting.
            probe = np.zeros((engine.DET_SIZE[1], engine.DET_SIZE[0], 3), dtype=np.uint8)
            list(pool.map(lambda _: engine.detect(probe), range(workers)))
            log.info("%s: %d detector session(s) ready in %.0fs", film, workers,
                     time.time() - started)
            started = time.time()

        for i, segment in enumerate(pending, start=1):
            row, rows = annotate_segment(
                container, stream, info, segment, reference, film=film,
                context_sec=context_sec, detect_fps=detect_fps,
                min_det_score=engine.MIN_DET_SCORE,
                min_fraction=engine.MIN_FACE_FRACTION,
                threshold=engine.SAME_PERSON, margin=engine.MATCH_MARGIN,
                pool=pool)
            manifest[segment.segment_id] = row
            tracks[segment.segment_id] = rows

            # Written every segment, not at the end: this runs for hours and a
            # killed job must resume from what it drew, not from nothing.
            _flush(film, strategy, all_segments, manifest, tracks)
            if i % 25 == 0 or i == len(pending):
                rate = i / max(1e-9, time.time() - started)
                log.info("%s/%s: %d/%d segment(s), %.2f seg/s, ~%.0f min left",
                         film, strategy, i, len(pending), rate,
                         (len(pending) - i) / max(1e-9, rate) / 60)
    finally:
        container.close()
        if pool is not None:
            pool.shutdown(wait=False)

    return _summarise(film, strategy, all_segments, manifest)


def _flush(film: str, strategy: str, segments: Sequence[Segment],
           manifest: Dict[str, AnnotatedClip],
           tracks: Dict[str, List[TrackRow]]) -> None:
    """Both files, in segment order, atomically."""
    order = [s.segment_id for s in segments]
    write_jsonl(paths.annotated_manifest(film, strategy),
                [manifest[s] for s in order if s in manifest])
    write_jsonl(paths.annotated_tracks(film, strategy),
                [r for s in order for r in tracks.get(s, [])])


def _summarise(film: str, strategy: str, segments: Sequence[Segment],
               manifest: Dict[str, AnnotatedClip]) -> Dict[str, object]:
    rows = [manifest[s.segment_id] for s in segments if s.segment_id in manifest]
    done = [r for r in rows if r.status == "completed"]
    named = [r for r in done if r.names]
    people = sorted({n for r in done for n in r.names})
    summary = {
        "film": film, "strategy": strategy, "segments": len(segments),
        "annotated": len(done), "failed": len(rows) - len(done),
        "segments_with_a_name": len(named),
        "segment_coverage": round(len(named) / max(1, len(done)), 4),
        "unknown_tracks": sum(r.unknown_tracks for r in done),
        "shot_cuts": sum(r.shot_cuts for r in done),
        "characters": len(people), "names": people,
    }
    out = paths.annotated_dir(film, strategy) / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def report(film: str, strategy: str) -> None:
    """What was drawn on this film, and how surely."""
    manifest = load_manifest(film, strategy)
    rows = [r for r in read_jsonl(paths.annotated_tracks(film, strategy), TrackRow)]
    if not manifest:
        print(f"{film}/{strategy}: nothing annotated")
        return

    done = [r for r in manifest.values() if r.status == "completed"]
    named = [r for r in done if r.names]
    by_status: Dict[str, int] = {}
    for row in rows:
        by_status[row.status] = by_status.get(row.status, 0) + 1

    print(f"\n{film} / {strategy}")
    print(f"  clips        {len(done)}/{len(manifest)} encoded"
          f"{'' if len(done) == len(manifest) else '  ** FAILURES **'}")
    print(f"  named        {len(named)}/{len(done)} segments carry a name "
          f"({round(100 * len(named) / max(1, len(done)))}%)")
    print(f"  tracks       {len(rows)}  " +
          "  ".join(f"{k}={v}" for k, v in sorted(by_status.items())))

    per_name: Dict[str, int] = {}
    for row in rows:
        if not row.name.startswith(render.UNKNOWN_LABEL):
            per_name[row.name] = per_name.get(row.name, 0) + 1
    if per_name:
        print("  characters   " + ", ".join(
            f"{n} ({c})" for n, c in sorted(per_name.items(), key=lambda kv: -kv[1])))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="lfvqa annotate",
        description="Draw each recognised character's name onto their segment's clip.")
    p.add_argument("--film", nargs="+", help="Film slug(s). Default: --all.")
    p.add_argument("--all", action="store_true",
                   help="Every film that has both segments and a source video.")
    p.add_argument("--strategy", default="uniform", choices=list(STRATEGIES),
                   help="Which segmentation to annotate. Default: uniform.")
    p.add_argument("--detect-fps", type=float, default=DETECT_FPS,
                   help=f"Detection rate; 0 detects on every decoded frame. "
                        f"Default: {DETECT_FPS}. Every frame is still encoded.")
    p.add_argument("--context", type=float, default=CONTEXT_SEC,
                   help=f"Seconds decoded either side of a segment. Default: {CONTEXT_SEC}.")
    p.add_argument("--limit", type=int, default=0, help="First N segments only, for a smoke test.")
    p.add_argument("--segments", nargs="+", metavar="SEG_ID",
                   help="Only these segment ids (e.g. seg_00100). For inspecting a "
                        "specific moment; the manifest keeps every other row.")
    p.add_argument("--concurrency", type=int, default=0,
                   help="Detector threads. Default: this job's CPU allocation.")
    p.add_argument("--force", action="store_true", help="Redraw clips that already exist.")
    p.add_argument("--report", action="store_true", help="Print what was drawn; draw nothing.")
    args = p.parse_args(argv)

    setup_logging("annotate")

    films = args.film or []
    if args.all or not films:
        films = [f for f in paths.films_with("segments") if paths.video_file(f)]
    if not films:
        print("no films with both segments and a video", file=sys.stderr)
        return 2

    if args.report:
        for film in films:
            report(film, args.strategy)
        return 0

    failed = 0
    for film in films:
        summary = run_film(film, args.strategy, context_sec=args.context,
                           detect_fps=args.detect_fps, limit=args.limit,
                           only=args.segments, concurrency=args.concurrency,
                           force=args.force)
        if not summary.get("annotated"):
            failed += 1
            continue
        log.info("%s: %d/%d clip(s), %d%% carry a name, %d character(s): %s",
                 film, summary["annotated"], summary["segments"],
                 round(100 * float(summary["segment_coverage"])),
                 summary["characters"], ", ".join(summary["names"][:8]))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
