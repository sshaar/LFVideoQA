"""Stage 1 of the spine — every face in the film, with when and where it was.

This reads **video**. That is the single most consequential difference from the
face pipeline it replaces, which read pre-extracted JPEG stills and therefore
produced an all-anonymous identity table on every film where the still
extraction had never been run — six of ten, silently, because a run over zero
frames finds zero faces and writes a complete-looking file (``TOOL_ISSUES.md``
#1 and #12). Clips exist for all ten films and the source video for all ten, so
reading from either removes the failure rather than documenting it.

The source video, not the extracted clips
----------------------------------------

The per-segment clips already on scratch would be the obvious input, and they are
the wrong one. They were cut for the *captioner*: 2 fps, scaled to a 768px long
edge, because that is what a VLM needs to describe a shot. A face that fills 18%
of a 416px-tall frame is 75 pixels of face, and ArcFace's input is 112 — so every
embedding taken from a clip is an upscale of something smaller than the model
wants, on the one measurement this entire package rests on.

The source video for the same segment is 1280x692, which makes the same face 125
pixels, and decoding it linearly runs at ~1000 fps — a two-hour film in about
three minutes. There is no trade here; the better input is also fast. Clips and
stills remain as fallbacks so a film with no source video still produces a table.

Note the asymmetry this exploits: detection happens at 640x640 whatever the input
resolution, because RetinaFace letterboxes into a fixed square. Only the
*recognition* crop is taken from the original pixels. Full-resolution decoding
therefore costs nothing at detection time and buys everything at embedding time.

Sampling rate
-------------

``FPS`` frames per second of film, not every frame. Running a 190ms detector over
every frame of a film is a CPU-day and buys very little: the tracker only has to
group faces of one person within one shot, and a person does not leave the shot
between two frames a third of a second apart. Where the sampling *is* too coarse —
a fast cut, a whip pan — the tracker fragments the person into two tracks, and
film-level clustering puts them back together. A fragmented track costs nothing;
a missed face costs a name.

Shot boundaries
---------------

Detected here rather than in a separate ``scenedetect`` pass, from the frames
already decoded, by comparing consecutive HSV histograms. A separate pass would
decode the film a second time to learn something this one can measure for free.
Shot indices are made **unique per segment** — the segment's index times a
constant, plus the local shot number. That is a deliberate choice against the
alternative of a film-wide counter. A track is therefore cut at every segment
boundary as well as at every real cut, which costs a little (a person on screen
across a boundary becomes two tracks instead of one, both of which cluster back
onto the same character) and buys two things worth more: each segment's cache
file is self-contained, so a resumed run cannot renumber shots that an earlier
run already wrote; and no two shots anywhere in the film can share an index, so
association can never link across a cut it did not see.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from lfvqa import paths
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging

from ..baselines.schemas import Segment, read_jsonl
from ..baselines.segments.detect import STRATEGIES
from ..baselines.segments.media import clip_path, still_path
from . import engine

log = get_logger(__name__)

#: Frames sampled per second of film. See the module docstring: this is a
#: cost/fragmentation trade-off, not a quality floor.
FPS = 3.0

#: Histogram correlation below which two consecutive sampled frames are a cut.
#: Deliberately strict — a false cut only splits a track (harmless, clustering
#: rejoins it) while a missed cut can carry a label onto the wrong face.
CUT_CORRELATION = 0.6

#: Detection format version, in the cache path. Bumped when the meaning of a
#: stored detection changes, so a stale cache is never silently reused.
VERSION = "v1"

#: Shot indices are ``segment.index * SHOT_STRIDE + local``, which makes them
#: unique across the film without a shared counter. A segment cut into more than
#: this many shots would collide with the next segment's — impossible at ten
#: seconds a segment, and asserted rather than assumed.
SHOT_STRIDE = 1000


@dataclass
class Detection:
    """One face found at one instant, ready to be written or tracked."""
    t: float                                      # seconds into the FILM
    frame: int                                    # index within this segment's sampling
    bbox: Tuple[int, int, int, int]
    det_score: float
    embedding: np.ndarray
    frame_w: int
    frame_h: int
    shot: int = 0                                 # film-unique shot index

    @property
    def area_fraction(self) -> float:
        return (self.bbox[2] * self.bbox[3]) / max(1, self.frame_w * self.frame_h)

    @property
    def height_fraction(self) -> float:
        return self.bbox[3] / max(1, self.frame_h)


def faces_file(film: str, strategy: str, segment_id: str) -> Path:
    """Where one segment's detections are cached."""
    return paths.faces_dir(film, strategy) / VERSION / f"{segment_id}.npz"


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #

def _sample_video(path: Path, fps: float, until: float
                  ) -> Iterator[Tuple[float, np.ndarray]]:
    """(time, BGR frame) from one linear pass over the whole film.

    Linear, never seeking. Seeking to each of a film's ~700 segments costs more
    than decoding straight through at 1000 fps, and a seek lands on the preceding
    keyframe — so the per-segment path has to decode and discard anyway.

    Only the frames that clear the sampling step are converted to arrays.
    ``to_ndarray`` is a colour conversion and a copy of a 2.6MB frame, which at
    24 fps over two hours is most of the wall clock if it is not skipped.
    """
    import av

    step = 1.0 / fps
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = stream.time_base
        want = 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * tb)
            if t + 1e-6 < want:
                continue
            if t > until:
                return
            yield t, frame.to_ndarray(format="bgr24")
            want = t + step


def _sample_clip(path: Path, t0: float, fps: float
                 ) -> Iterator[Tuple[float, np.ndarray]]:
    """(absolute time, BGR frame) out of one segment clip — the fallback input.

    The clip's own timestamps start at zero, so ``t0`` — the segment's start in
    the film — is added back. Getting this wrong would put every face at the
    wrong point in the film while looking entirely healthy.
    """
    import av

    step = 1.0 / fps
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        want = 0.0
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else want
            if t + 1e-6 < want:
                continue
            yield t0 + t, frame.to_ndarray(format="bgr24")
            want = t + step


def _sample_stills(film: str, strategy: str, segment: Segment
                   ) -> Iterator[Tuple[float, np.ndarray]]:
    import cv2

    times = segment.keyframes or [segment.t_start]
    for i, t in enumerate(times):
        p = still_path(film, strategy, segment.segment_id, i)
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is not None:
            yield float(t), img


def segment_frames(film: str, strategy: str, segment: Segment, fps: float
                   ) -> Tuple[List[Tuple[float, np.ndarray]], str]:
    """One segment's frames from whatever input exists. The fallback path.

    Used only when the film has no source video. ``run_film`` prefers a single
    linear pass over the film, which this cannot express.
    """
    clip = clip_path(film, strategy, segment.segment_id)
    if clip.exists():
        try:
            return list(_sample_clip(clip, segment.t_start, fps)), "clip"
        except Exception as exc:                  # a truncated clip is not fatal
            log.warning("%s/%s: clip unreadable (%s)", film, segment.segment_id, exc)
    return list(_sample_stills(film, strategy, segment)), "stills"


# --------------------------------------------------------------------------- #
# Shot boundaries
# --------------------------------------------------------------------------- #

#: Bins per channel in the frame signature used for cut detection. Small on
#: purpose: this is compared, never inspected, and a film's worth of them is held
#: in memory at once.
HIST_BINS = 16


def histogram(frame: np.ndarray) -> np.ndarray:
    """A small hue/saturation signature of one frame."""
    import cv2

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [HIST_BINS, HIST_BINS], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def shot_indices(hists: Sequence[np.ndarray],
                 correlation: float = CUT_CORRELATION,
                 offset: int = 0) -> List[int]:
    """A shot index per sampled frame; increments at every detected cut.

    ``offset`` makes the numbering film-unique — see ``SHOT_STRIDE``.
    """
    import cv2

    out: List[int] = []
    shot, prev = 0, None
    for h in hists:
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < correlation:
            shot += 1
        out.append(shot)
        prev = h
    if shot >= SHOT_STRIDE:
        raise ValueError(
            f"a single segment was cut into {shot + 1} shots, which overruns the "
            f"{SHOT_STRIDE}-wide index stride and would collide with the next "
            "segment's. Either the segments are far longer than ten seconds or "
            "cut detection is firing on noise.")
    return [offset + v for v in out]


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #

def _analyse(item: Tuple[float, np.ndarray]):
    """Detect faces and take the frame signature. Runs on a worker thread."""
    t, img = item
    return t, engine.detect(img, t=t), histogram(img)


def detect_segment(film: str, strategy: str, segment: Segment, *,
                   fps: float = FPS) -> Tuple[List[Detection], str, int]:
    """Every face in one segment, decoded on its own. The fallback path."""
    frames, source = segment_frames(film, strategy, segment, fps)
    if not frames:
        return [], source, 0
    shots = shot_indices([histogram(img) for _t, img in frames],
                         offset=segment.index * SHOT_STRIDE)
    out: List[Detection] = []
    for i, (t, img) in enumerate(frames):
        for face in engine.detect(img, t=t):
            out.append(Detection(t=t, frame=i, bbox=face.bbox,
                                 det_score=face.det_score, embedding=face.embedding,
                                 frame_w=face.frame_w, frame_h=face.frame_h,
                                 shot=shots[i]))
    return out, source, len(frames)


def save(path: Path, dets: Sequence[Detection], *, source: str, frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    embs = (np.stack([d.embedding for d in dets]) if dets
            else np.zeros((0, 512), dtype=np.float32))
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp,
             embeddings=embs.astype(np.float32),
             t=np.array([d.t for d in dets], dtype=np.float32),
             frame=np.array([d.frame for d in dets], dtype=np.int32),
             shot=np.array([d.shot for d in dets], dtype=np.int32),
             bbox=np.array([d.bbox for d in dets], dtype=np.int32).reshape(-1, 4),
             det_score=np.array([d.det_score for d in dets], dtype=np.float32),
             frame_size=np.array([[d.frame_w, d.frame_h] for d in dets],
                                 dtype=np.int32).reshape(-1, 2),
             # Recorded even when there are no faces, because "no faces here" and
             # "nothing was ever decoded here" are different states and only the
             # second is a bug. Without this the empty-table failure is invisible.
             decoded=np.array(frames, dtype=np.int32),
             source=np.array(source))
    tmp.replace(path)


def load(path: Path) -> Tuple[List[Detection], str, int]:
    """(detections, source, frames decoded), or ([], "", -1) if never written."""
    if not path.exists():
        return [], "", -1
    try:
        z = np.load(path, allow_pickle=False)
        embs, t, frame = z["embeddings"], z["t"], z["frame"]
        shot, bbox, det = z["shot"], z["bbox"], z["det_score"]
        size = z["frame_size"]
        return ([Detection(t=float(t[i]), frame=int(frame[i]),
                           bbox=tuple(int(v) for v in bbox[i]),
                           det_score=float(det[i]), embedding=embs[i],
                           frame_w=int(size[i][0]), frame_h=int(size[i][1]),
                           shot=int(shot[i]))
                 for i in range(len(t))],
                str(z["source"]), int(z["decoded"]))
    except (OSError, KeyError, ValueError) as exc:
        log.warning("unreadable detections at %s (%s) — will redetect", path, exc)
        return [], "", -1


def _segment_of(segs: Sequence[Segment], starts: Sequence[float], t: float
                ) -> Optional[Segment]:
    """Which segment a timestamp falls in, or None between them.

    Segments are sorted and non-overlapping, so this is a bisect. ``None`` is a
    real answer for a shot-detected strategy, where segments can leave gaps.
    """
    import bisect

    i = bisect.bisect_right(starts, t) - 1
    if i < 0:
        return None
    seg = segs[i]
    return seg if t < seg.t_end else None


def run_film(film: str, strategy: str, *, fps: float = FPS,
             concurrency: Optional[int] = None, overwrite: bool = False,
             segments: Optional[Sequence[Segment]] = None) -> Dict[str, object]:
    """Detect and cache every face in one film.

    One linear pass over the source video feeds a pool of detector threads;
    results are bucketed back into segments by timestamp and cached one file per
    segment, so a re-run costs nothing and an interrupted run resumes. Films with
    no source video fall back to decoding each segment's clip or stills.
    """
    from concurrent.futures import ThreadPoolExecutor

    concurrency = concurrency or engine.default_concurrency()
    segs = sorted(segments if segments is not None
                  else read_jsonl(paths.segments_file(film, strategy), Segment),
                  key=lambda s: s.t_start)
    if not segs:
        raise FileNotFoundError(
            f"{film}: no segments at {paths.segments_file(film, strategy)} — run "
            f"`lfvqa segments.detect --film {film} --strategy {strategy}` first")

    video = paths.video_file(film)
    if video is None:
        log.warning("%s: no source video in %s — falling back to per-segment clips "
                    "and stills, whose faces are much smaller than the recogniser "
                    "wants. Results are not comparable with a film read from video.",
                    film, paths.VIDEO_DIR)
        return _run_film_per_segment(film, strategy, segs, fps=fps,
                                     concurrency=concurrency, overwrite=overwrite)

    todo = [s for s in segs
            if overwrite or load(faces_file(film, strategy, s.segment_id))[2] < 0]
    if not todo:
        log.info("%s/%s: every segment is already detected", film, strategy)
        return _summarise(film, strategy, segs)

    wanted = {s.segment_id for s in todo}
    starts = [s.t_start for s in segs]
    until = max(s.t_end for s in todo)
    per_seg: Dict[str, List[Tuple[float, List, np.ndarray]]] = {
        s.segment_id: [] for s in todo}

    def sampled():
        """Only the frames some pending segment actually needs."""
        for t, img in _sample_video(video, fps, until):
            seg = _segment_of(segs, starts, t)
            if seg is not None and seg.segment_id in wanted:
                yield t, img

    # Before the pool, not inside it: see engine.warmup.
    engine.warmup()
    log.info("%s/%s: decoding %s at %.1f fps for %d segment(s)",
             film, strategy, video.name, fps, len(todo))
    # A bounded window, not `executor.map` over the generator: a 1280x692 frame is
    # 2.6MB and a film's worth is 50GB, so the producer must never run ahead of
    # the detectors by more than a few seconds of film.
    window = max(4, concurrency * 4)
    pending_segments = [s for s in todo]          # in time order, flushed from the front
    done = written = 0

    def flush(upto_t: float, force: bool = False) -> None:
        """Write every segment the stream has now moved past, and free it.

        Written as the decode passes them rather than all at the end. A film is
        45 minutes of work and an interrupted run that had written nothing would
        have to start over; this way it resumes at the segment it reached, and
        the frames of finished segments stop occupying memory.
        """
        nonlocal written
        while pending_segments:
            seg = pending_segments[0]
            if not force and seg.t_end > upto_t:
                return
            pending_segments.pop(0)
            rows = sorted(per_seg.pop(seg.segment_id, []), key=lambda r: r[0])
            shots = shot_indices([r[2] for r in rows],
                                 offset=seg.index * SHOT_STRIDE)
            dets: List[Detection] = []
            for i, (t, faces, _h) in enumerate(rows):
                for face in faces:
                    dets.append(Detection(t=t, frame=i, bbox=face.bbox,
                                          det_score=face.det_score,
                                          embedding=face.embedding,
                                          frame_w=face.frame_w,
                                          frame_h=face.frame_h, shot=shots[i]))
            save(faces_file(film, strategy, seg.segment_id), dets,
                 source="video", frames=len(rows))
            written += 1
            if written % 50 == 0:
                log.info("%s/%s: %d/%d segment(s) written, %d frame(s) analysed",
                         film, strategy, written, len(todo), done)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures: List = []
        for item in sampled():
            futures.append(pool.submit(_analyse, item))
            while len(futures) > window:
                t, faces, hist = futures.pop(0).result()
                seg = _segment_of(segs, starts, t)
                if seg is not None and seg.segment_id in per_seg:
                    per_seg[seg.segment_id].append((t, faces, hist))
                done += 1
                flush(t)
        for fut in futures:
            t, faces, hist = fut.result()
            seg = _segment_of(segs, starts, t)
            if seg is not None and seg.segment_id in per_seg:
                per_seg[seg.segment_id].append((t, faces, hist))
            done += 1
    flush(0.0, force=True)
    log.info("%s/%s: wrote %d segment(s) from %d analysed frame(s)",
             film, strategy, written, done)
    return _summarise(film, strategy, segs)


def _run_film_per_segment(film: str, strategy: str, segs: Sequence[Segment], *,
                          fps: float, concurrency: int, overwrite: bool
                          ) -> Dict[str, object]:
    """The fallback: decode each segment separately, in parallel."""
    engine.warmup()

    def one(segment: Segment) -> None:
        path = faces_file(film, strategy, segment.segment_id)
        if not overwrite and load(path)[2] >= 0:
            return
        dets, source, decoded = detect_segment(film, strategy, segment, fps=fps)
        save(path, dets, source=source, frames=decoded)

    parallel_map(one, list(segs), concurrency=concurrency,
                 desc=f"{film}: detecting faces")
    return _summarise(film, strategy, segs)


def _summarise(film: str, strategy: str, segs: Sequence[Segment]) -> Dict[str, object]:
    """Read back what is on disk and say whether it is usable."""
    faces = frames = empty = 0
    sources: Dict[str, int] = {}
    for s in segs:
        dets, source, decoded = load(faces_file(film, strategy, s.segment_id))
        faces += len(dets)
        frames += max(0, decoded)
        sources[source or "missing"] = sources.get(source or "missing", 0) + 1
        if decoded <= 0:
            empty += 1

    log.info("%s/%s: %d face(s) over %d decoded frame(s) in %d segment(s); "
             "sources %s", film, strategy, faces, frames, len(segs),
             ", ".join(f"{k}={v}" for k, v in sorted(sources.items())))
    if empty:
        log.warning("%s/%s: %d segment(s) decoded ZERO frames — no video, no clip "
                    "and no stills. Those spans can never be named.",
                    film, strategy, empty)
    if not faces:
        # The exact failure this module exists to end: six of ten films once had
        # an all-anonymous identity table because the stage found nothing and
        # wrote a complete-looking file anyway. A film-wide zero is never real.
        raise RuntimeError(
            f"{film}/{strategy}: detected no faces in the entire film over "
            f"{frames} decoded frame(s). Either the media is missing (check "
            f"{paths.VIDEO_DIR} and {paths.media_dir(film, strategy)}) or the "
            f"engine is misconfigured — this is not a property of a film.")
    return {"segments": len(segs), "faces": faces, "frames": frames,
            "sources": sources, "empty_segments": empty}


def main(argv: Optional[Sequence[str]] = None) -> int:
    setup_logging("identity.detect")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--film", required=True)
    p.add_argument("--strategy", default="uniform", choices=STRATEGIES)
    p.add_argument("--fps", type=float, default=FPS,
                   help=f"Frames sampled per second of film (default {FPS}).")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Detector workers (default: this job's CPU allocation).")
    p.add_argument("--overwrite", action="store_true",
                   help="Redetect segments that are already cached.")
    args = p.parse_args(argv)
    run_film(args.film, args.strategy, fps=args.fps,
             concurrency=args.concurrency, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
