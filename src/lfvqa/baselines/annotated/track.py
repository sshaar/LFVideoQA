"""Following a face across contiguous frames, and naming the track once.

The unit of identity here is the **track**, not the frame. That choice is what
makes the annotation usable: a name resolved per frame flickers — the same person
is "Tashi" at 0.4s, unnamed at 0.5s and "Anna" at 0.6s — and a captioner shown
flicker reports three people. Resolving once per finalised track, from every
embedding the track collected, means a name either sits on a body for the whole
time it is visible or never appears at all.

Three things end a track: a shot boundary, a long enough gap, and the end of the
window. The first is the important one. Across a cut the pixels at the same
coordinates are a different person often enough that IoU association is worse
than useless, so a cut terminates every live track rather than letting one walk
onto a new face.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .video import iou

#: IoU below which a detection is a different face than the track's last box. A
#: face moves a fraction of its own width between adjacent frames; 0.3 tolerates
#: a fast pan without joining two people standing shoulder to shoulder.
IOU_MATCH = 0.3

#: Seconds a track may go undetected and still be the same track. Beyond it the
#: person has left, and carrying the name forward would put it on whoever walks
#: into frame next.
MAX_GAP_SEC = 0.5

#: Seconds of gap that may be *interpolated* — drawn as a box the detector did
#: not find. The same length as MAX_GAP_SEC because both answer the same
#: question: for how long is a missing detection still a blink rather than an
#: exit. A longer interpolation invents geometry.
MAX_INTERPOLATION_SEC = 0.5

#: Embeddings a track needs before its name is called ``confirmed`` rather than
#: ``provisional``. Both are drawn: a person who appears for four frames still
#: needs a name, and withholding it is how a two-second reaction shot — the exact
#: material a belief question turns on — becomes anonymous.
MIN_OBSERVATIONS = 3

#: scenedetect's content threshold. Its own default; raising it misses the soft
#: cuts a modern grade is full of, lowering it cuts on a camera flash.
SCENE_THRESHOLD = 27.0

#: Detections an UNNAMED track needs before it is drawn at all.
#:
#: Measured on challengers seg_00300, a stadium crowd shot: the tracker found 37
#: tracks, two of them the leads and **thirty-five** of them background faces
#: seen in a single frame each. Drawing all of them buries the shot under
#: thirty-five orange 'Unknown N' strips — the captioner would be looking at an
#: annotation with a film somewhere behind it, and the tier would score below the
#: plain clip while appearing to have more information.
#:
#: Three is the same evidence bar the naming path uses, and it is the right one:
#: a face the detector sees once in a ten-second window is a head in a crowd, not
#: a person the questions are about. Named tracks are exempt — clearing the
#: threshold and the margin is already stronger evidence than persistence.
MIN_UNKNOWN_OBSERVATIONS = 3

#: Boxes drawn on any one frame, named first and then largest first. A frame with
#: eight labels on it is unreadable, and the faces past the sixth in a crowd shot
#: are extras: the ones worth naming are the ones the shot is composed around,
#: which are the big ones.
MAX_BOXES_PER_FRAME = 6


@dataclass
class Observation:
    """One box, at one frame, belonging to one track."""
    frame_index: int
    t: float                                     # seconds into the FILM
    bbox_xyxy: List[int]
    source: str                                  # detected | tracked | interpolated
    det_score: Optional[float]


@dataclass
class Track:
    num: int
    observations: List[Observation] = field(default_factory=list)
    embeddings: List[np.ndarray] = field(default_factory=list)
    active: bool = True
    misses: int = 0
    last_bbox: Optional[List[int]] = None
    pending_gap: List[Tuple[int, float]] = field(default_factory=list)


class Tracker:
    """Greedy IoU association over every decoded frame of one window."""

    def __init__(self, *, iou_match: float = IOU_MATCH,
                 max_gap_frames: int = 1, max_interpolation_frames: int = 1):
        self.iou_match = iou_match
        self.max_gap_frames = max_gap_frames
        self.max_interpolation_frames = max_interpolation_frames
        self.tracks: List[Track] = []
        self.active: List[Track] = []
        self._next = 0

    def terminate_all(self) -> None:
        """A cut, or the end of the window. Pending gaps die unfilled.

        Interpolating across a cut would draw a box over the first frames of the
        next shot, carrying a name onto whoever is standing there.
        """
        for t in self.active:
            t.active = False
            t.pending_gap = []
        self.active = []

    def _backfill(self, track: Track, bbox: Sequence[int]) -> None:
        """Fill a closed gap by interpolating between the boxes either side."""
        gap = track.pending_gap
        if not gap:
            return
        if len(gap) > self.max_interpolation_frames:
            track.pending_gap = []
            return
        prev = np.array(track.last_bbox, dtype=float)
        nxt = np.array(bbox, dtype=float)
        # One missing frame is the detector blinking and the box is still real
        # enough to call "tracked"; more than one is a straight line drawn
        # through motion that was not straight, and is labelled as such.
        source = "tracked" if len(gap) == 1 else "interpolated"
        for i, (fidx, t) in enumerate(gap):
            frac = (i + 1) / (len(gap) + 1)
            box = (prev + frac * (nxt - prev)).round().astype(int).tolist()
            track.observations.append(Observation(fidx, t, box, source, None))
        track.pending_gap = []

    def step(self, frame_index: int, t: float, detections: Sequence[Dict]) -> None:
        """One frame. ``detections``: ``{"bbox_xyxy", "det_score", "embedding"}``."""
        pairs: List[Tuple[float, int, int]] = []
        for ti, track in enumerate(self.active):
            if track.last_bbox is None:
                continue
            for di, det in enumerate(detections):
                overlap = iou(track.last_bbox, det["bbox_xyxy"])
                if overlap >= self.iou_match:
                    pairs.append((overlap, ti, di))
        pairs.sort(key=lambda p: -p[0])

        taken_tracks: set = set()
        taken_dets: set = set()
        assignment: Dict[int, int] = {}
        for _, ti, di in pairs:
            if ti in taken_tracks or di in taken_dets:
                continue
            taken_tracks.add(ti)
            taken_dets.add(di)
            assignment[ti] = di

        still_active: List[Track] = []
        for ti, track in enumerate(self.active):
            if ti in assignment:
                det = detections[assignment[ti]]
                self._backfill(track, det["bbox_xyxy"])
                track.observations.append(Observation(
                    frame_index, t, list(det["bbox_xyxy"]), "detected",
                    det["det_score"]))
                if det.get("embedding") is not None:
                    track.embeddings.append(det["embedding"])
                track.last_bbox = list(det["bbox_xyxy"])
                track.misses = 0
                still_active.append(track)
            else:
                track.misses += 1
                track.pending_gap.append((frame_index, t))
                if track.misses > self.max_gap_frames:
                    track.active = False
                    track.pending_gap = []
                else:
                    still_active.append(track)
        self.active = still_active

        for di, det in enumerate(detections):
            if di in taken_dets:
                continue
            self._next += 1
            track = Track(num=self._next)
            track.observations.append(Observation(
                frame_index, t, list(det["bbox_xyxy"]), "detected", det["det_score"]))
            if det.get("embedding") is not None:
                track.embeddings.append(det["embedding"])
            track.last_bbox = list(det["bbox_xyxy"])
            self.tracks.append(track)
            self.active.append(track)


def identify(embeddings: Sequence[np.ndarray], bank, *,
             threshold: float, margin: float,
             min_observations: int = MIN_OBSERVATIONS) -> Dict[str, object]:
    """Name one track from all of its embeddings at once.

    The mean over a track's frames, not the best of them. A max would name a
    track from its single most flattering frame, which is exactly the frame most
    likely to be a coincidence — the earlier per-frame recognisers scored
    0.46-0.52 precision doing that. A mean makes a name the track's consensus and
    demotes the lucky frame to one vote.

    Returns the full evidence, not just a name: ``rejected at 0.39 with a 0.02
    margin`` is a confusion between two cast members and a data problem worth
    fixing, while ``rejected at 0.05`` means this person is not in the bank at
    all, and a bare ``None`` cannot tell them apart.
    """
    empty = {"status": "unknown", "name": None, "score": -1.0,
             "runner_up": None, "runner_up_score": -1.0, "margin": 0.0,
             "observations": 0}
    if not embeddings or bank is None or not bank:
        return empty

    per_character: Dict[str, List[float]] = {}
    for emb in embeddings:
        for character, score in bank.score(emb).items():
            per_character.setdefault(character, []).append(score)
    if not per_character:
        return empty

    ranked = sorted(((c, float(np.mean(s))) for c, s in per_character.items()),
                    key=lambda kv: -kv[1])
    best, best_score = ranked[0]
    runner, runner_score = ranked[1] if len(ranked) > 1 else (None, -1.0)
    gap = best_score - runner_score

    if best_score < threshold:
        status = "unknown"
    elif gap < margin:
        # Two cast members within a hair of each other. A confident coin flip is
        # worse than an honest blank: this dataset asks who believed what, and a
        # wrong attribution corrupts an answer a missing one merely weakens.
        status = "ambiguous"
    elif len(embeddings) < min_observations:
        status = "provisional"
    else:
        status = "confirmed"

    return {"status": status,
            "name": best if status in ("confirmed", "provisional") else None,
            "score": best_score, "runner_up": runner,
            "runner_up_score": runner_score, "margin": gap,
            "observations": len(embeddings)}


def display_name(identity: Dict[str, object], ordinal: int) -> str:
    """What is actually drawn on the frame.

    An unnamed track gets ``Unknown 3``, numbered within its segment, rather than
    a bare box. The number matters: it is what lets a caption say "the man
    labelled Unknown 3 hands her the envelope" instead of describing two
    unnamed people it cannot tell apart, and the captioner is told in its prompt
    that these are placeholders rather than names.
    """
    from .render import UNKNOWN_LABEL

    name = identity.get("name")
    return str(name) if name else f"{UNKNOWN_LABEL} {ordinal}"
