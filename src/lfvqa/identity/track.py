"""Stage 2 of the spine — group a shot's faces into one track per person.

A track is every detection of one person in one continuous shot. It is the unit
this package clusters, and introducing it is the substantive change over the
face-clustering pipeline that came before, which clustered loose faces.

Why a track is a better cluster member than a face
--------------------------------------------------

A single detection is one pose under one light, and its embedding carries all of
that noise. Forty detections of the same person across two seconds, pooled, do
not: the mean direction on the hypersphere averages the pose away and leaves the
identity. So the same clustering algorithm, given tracks instead of faces, is
working with inputs that are both far cleaner and an order of magnitude fewer.

It also removes a failure the loose-face version had to defend against. Greedy
clustering depends on the order faces arrive, so one person entering the film in
three different lights could seed three clusters, and a centroid merge pass
existed to sew them back together. Tracks make most of that unnecessary, because
the within-shot grouping is decided by *geometry* — where the face is — which no
amount of lighting change affects.

And it is what makes a name stable. Identity is resolved once per track, so a
character cannot flicker on and off between consecutive frames of one shot, which
is what per-frame recognition does and what makes its output unusable as evidence.

Association
-----------

Greedy, by IoU, within a shot, in time order — the same method the tracking
pipeline this unifies with used. Two additions:

* **Never across a cut.** ``detect`` assigns every frame a film-wide shot index,
  and a track ends when the index changes. Without this a tracker happily
  associates two boxes that happen to overlap on either side of a cut, which
  hands one person's identity to whoever the next shot frames in the same place.
* **The embedding is a gate, not just a tiebreak.** Two faces in one frame can
  have overlapping boxes — a two-shot with an over-the-shoulder foreground — and
  IoU alone will swap them. A candidate association whose embedding similarity is
  below ``MIN_LINK_SIMILARITY`` is refused however well the boxes overlap. A
  refused association costs a track split, which clustering repairs; an accepted
  wrong one merges two people into one identity, which nothing repairs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lfvqa.common.logging import get_logger

from . import engine
from .detect import Detection

log = get_logger(__name__)

#: Box overlap at or above which two detections may be the same person.
IOU_THRESHOLD = 0.3

#: Embedding similarity below which an association is refused whatever the boxes
#: do. Well under ``engine.SAME_PERSON``: this is asking "could these be the same
#: person, one frame apart, in the same shot", which is a much weaker claim than
#: "these are the same person", and a strict value here fragments honest tracks.
MIN_LINK_SIMILARITY = 0.25

#: How long a track may go unmatched before it is closed. At 3 fps this is two
#: missed frames — a blink of a detector failure, or a head turned fully away.
MAX_GAP_S = 0.8

#: Detections a track needs before its pooled embedding is trusted. One or two
#: detections pool to something barely better than a single face, and letting
#: those into the clustering is what fills it with junk.
MIN_OBSERVATIONS = 3


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / float(aw * ah + bw * bh - inter)


@dataclass
class Track:
    """One person, one shot, several frames."""
    track_id: int
    shot: int
    detections: List[Detection] = field(default_factory=list)
    _embedding: Optional[np.ndarray] = None

    def add(self, d: Detection) -> None:
        self.detections.append(d)
        self._embedding = None

    @property
    def embedding(self) -> np.ndarray:
        """The pooled embedding — what this track contributes to clustering.

        Weighted by face height, because a big face is a better look at a person
        than a small one and an unweighted mean lets a run of distant frames
        drown out the close-up that actually identifies them.
        """
        if self._embedding is None:
            w = np.array([max(d.height_fraction, 1e-3) for d in self.detections],
                         dtype=np.float32)[:, None]
            embs = np.stack([d.embedding for d in self.detections])
            self._embedding = engine.l2((embs * w).sum(axis=0) / w.sum())
        return self._embedding

    @property
    def t_start(self) -> float:
        return self.detections[0].t

    @property
    def t_end(self) -> float:
        return self.detections[-1].t

    @property
    def last(self) -> Detection:
        return self.detections[-1]

    def __len__(self) -> int:
        return len(self.detections)

    @property
    def height_fraction(self) -> float:
        """Mean on-screen size, for ranking who a moment is about."""
        return float(np.mean([d.height_fraction for d in self.detections]))

    @property
    def cohesion(self) -> float:
        """Mean similarity of the members to the track's own pooled embedding.

        A real track of one person is tight. A low value means association put
        two people in one track, which is the one error clustering cannot undo —
        so it is measured and reported rather than assumed away.
        """
        if len(self.detections) < 2:
            return 1.0
        e = self.embedding
        return float(np.mean([engine.similarity(d.embedding, e)
                              for d in self.detections]))

    def bbox_at(self, t: float) -> Optional[Tuple[int, int, int, int]]:
        """The box nearest a timestamp, for query-time answers about a moment."""
        if not self.detections:
            return None
        return min(self.detections, key=lambda d: abs(d.t - t)).bbox

    def spans(self, t_start: float, t_end: float) -> bool:
        return self.t_end >= t_start and self.t_start <= t_end


def build(detections: Iterable[Detection], *,
          iou_threshold: float = IOU_THRESHOLD,
          min_similarity: float = MIN_LINK_SIMILARITY,
          max_gap: float = MAX_GAP_S,
          min_observations: int = MIN_OBSERVATIONS) -> List[Track]:
    """Every track in a film, in time order. Short ones are dropped.

    ``detections`` must be sorted by time; frames are processed as a group so
    that two faces in one frame cannot be assigned to the same track.
    """
    by_frame: Dict[Tuple[float, int], List[Detection]] = {}
    for d in detections:
        by_frame.setdefault((d.t, d.shot), []).append(d)

    tracks: List[Track] = []
    active: List[Track] = []
    next_id = 0

    for (t, shot) in sorted(by_frame):
        frame = by_frame[(t, shot)]
        # A cut ends every track: association across it is how one person's
        # identity gets handed to whoever the next shot frames in the same place.
        active = [tr for tr in active
                  if tr.shot == shot and (t - tr.t_end) <= max_gap]

        # Score every (track, detection) pair, then take them best-first. Greedy
        # over the sorted pairs rather than per-detection, so a strong match is
        # never lost to a weaker one that happened to be considered first.
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(active):
            for di, d in enumerate(frame):
                overlap = iou(tr.last.bbox, d.bbox)
                if overlap < iou_threshold:
                    continue
                sim = engine.similarity(tr.embedding, d.embedding)
                if sim < min_similarity:
                    continue
                pairs.append((overlap + sim, ti, di))
        pairs.sort(reverse=True)

        used_t, used_d = set(), set()
        for _score, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            active[ti].add(frame[di])
            used_t.add(ti)
            used_d.add(di)

        for di, d in enumerate(frame):
            if di in used_d:
                continue
            tr = Track(track_id=next_id, shot=shot)
            next_id += 1
            tr.add(d)
            active.append(tr)
            tracks.append(tr)

    kept = [tr for tr in tracks if len(tr) >= min_observations]
    log.info("%d detection(s) -> %d track(s), %d with at least %d observation(s)",
             sum(len(v) for v in by_frame.values()), len(tracks), len(kept),
             min_observations)
    return kept


def summarise(tracks: Sequence[Track]) -> Dict[str, float]:
    """Shape of a film's tracks, for the run report."""
    if not tracks:
        return {"tracks": 0}
    lens = [len(t) for t in tracks]
    return {
        "tracks": len(tracks),
        "observations": int(sum(lens)),
        "median_length": float(np.median(lens)),
        "median_seconds": float(np.median([t.t_end - t.t_start for t in tracks])),
        "median_cohesion": float(np.median([t.cohesion for t in tracks])),
    }
