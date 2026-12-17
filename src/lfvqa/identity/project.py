"""Stage 5 of the spine — turn people back into per-segment rows on disk.

Clustering answers "who is in this film". Every consumer asks "who is in this
ten-second window", so the last stage projects the first onto the second, by
walking each cluster's tracks and asking which segments their detections fall in.

Two files come out of one projection, because two different questions are asked
of it and answering both from one shape made the earlier version worse at both:

``identity.<strategy>.<mode>.faces.jsonl``
    The name list per segment. Byte-compatible with what the captioner and the
    agent index already read, plus optional fields they may ignore.
``appearances.<strategy>.<mode>.jsonl``
    One row per person per segment, with geometry. This is the artifact the
    old pipeline had no equivalent of, and its absence is why ``identify_speaker``
    could only refuse a window with several faces in it: with nothing but a list
    of names there is no evidence with which to rank them.

Smoothing
---------

A name found at 04:10 and 04:30 but not 04:20 is almost certainly present
throughout — people do not leave and re-enter between adjacent ten-second
windows. Filling that hole is cheap and correct, and it is available here for
the same reason it was available to the stage this replaces: the whole film's
identifications exist at once.

What is *not* carried over is the other half of that stage's smoothing, which
dropped isolated one-off hits as probable false positives. It was a defence
against per-segment recognition being noisy, and per-segment recognition is gone:
a name here comes from a cluster of at least three tracks and twelve detections
across the film, so a single segment holding one of them is not a misfire — it is
a character who appears once, and deleting it would be deleting a fact.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lfvqa import paths
from lfvqa.common.logging import get_logger

from ..baselines.schemas import Segment, write_jsonl
from .cluster import Cluster
from .detect import Detection
from .schema import Appearance, Identified

log = get_logger(__name__)

#: The tier name this spine writes under. One word, because there is now one
#: face recogniser rather than a ladder of five that disagreed with each other.
TIER = "faces"

#: Segments a name may be missing from and still be filled in. One ten-second
#: hole is a detector blink; two in a row is a person who left the room.
SMOOTH_GAP = 1


def appearances_file(film: str, strategy: str, mode: str):
    """Where the per-person, per-segment geometry lands."""
    return paths.IDENTITY_DIR / film / f"appearances.{strategy}.{mode}.jsonl"


def _by_segment(segments: Sequence[Segment]
                ) -> Tuple[List[Segment], List[float]]:
    segs = sorted(segments, key=lambda s: s.t_start)
    return segs, [s.t_start for s in segs]


def _segment_at(segs: Sequence[Segment], starts: Sequence[float],
                t: float) -> Optional[Segment]:
    import bisect

    i = bisect.bisect_right(starts, t) - 1
    if i < 0:
        return None
    seg = segs[i]
    return seg if t < seg.t_end else None


def appearances(clusters: Sequence[Cluster], segments: Sequence[Segment],
                frames_per_segment: Dict[str, int]) -> List[Appearance]:
    """One row per (segment, person), from the clusters' own detections."""
    segs, starts = _by_segment(segments)
    # (segment_id, cluster_id) -> the detections of that person in that segment
    bucket: Dict[Tuple[str, int], List[Detection]] = {}
    label: Dict[int, Tuple[str, bool]] = {}
    for c in clusters:
        # A cluster below the recurrence floors is one glimpse of a face, not a
        # person the film is about, and emitting it as `anon_312` tells an agent
        # that someone recurring is present when a detector fired once. Only a
        # cluster that earned a name, or that could have earned one, is reported.
        if not (c.name or c.nameable):
            continue
        label[c.cluster_id] = (c.label, c.name is not None)
        for tr in c.tracks:
            for d in tr.detections:
                seg = _segment_at(segs, starts, d.t)
                if seg is not None:
                    bucket.setdefault((seg.segment_id, c.cluster_id), []).append(d)

    by_id = {s.segment_id: s for s in segs}
    out: List[Appearance] = []
    for (segment_id, cluster_id), dets in bucket.items():
        seg = by_id[segment_id]
        name, named = label[cluster_id]
        heights = [d.height_fraction for d in dets]
        # Distinct frames, not detections: one person can only be in a frame once,
        # and counting detections would let a tracking error inflate visibility
        # past 1.0.
        frames = len({d.t for d in dets})
        out.append(Appearance(
            segment_id=segment_id, t_start=seg.t_start, t_end=seg.t_end,
            label=name, named=named, cluster_id=cluster_id,
            frames=frames, frames_total=max(frames, frames_per_segment.get(segment_id, 0)),
            max_height=round(float(max(heights)), 4),
            mean_height=round(float(np.mean(heights)), 4),
            t_first=round(min(d.t for d in dets), 3),
            t_last=round(max(d.t for d in dets), 3)))
    out.sort(key=lambda a: (a.t_start, -a.max_height))
    return out


def smooth(rows: List[Appearance], segments: Sequence[Segment],
           gap: int = SMOOTH_GAP) -> int:
    """Fill single-segment holes in a person's run. Returns how many were filled.

    The filled row is marked by ``frames=0``: it says "this person was present"
    without claiming a detection that never happened, so anything reading
    visibility sees the difference between measured and inferred presence.
    """
    segs, _ = _by_segment(segments)
    order = {s.segment_id: i for i, s in enumerate(segs)}
    by_person: Dict[int, List[Appearance]] = {}
    for r in rows:
        by_person.setdefault(r.cluster_id, []).append(r)

    filled = 0
    for cluster_id, mine in by_person.items():
        have = {order[r.segment_id] for r in mine if r.segment_id in order}
        template = max(mine, key=lambda r: r.frames)
        for i in sorted(have):
            for step in range(1, gap + 1):
                j = i + step + 1
                if j not in have:
                    continue
                for missing in range(i + 1, j):
                    if missing in have:
                        continue
                    seg = segs[missing]
                    rows.append(Appearance(
                        segment_id=seg.segment_id, t_start=seg.t_start,
                        t_end=seg.t_end, label=template.label,
                        named=template.named, cluster_id=cluster_id,
                        frames=0, frames_total=0,
                        max_height=0.0, mean_height=0.0,
                        t_first=seg.t_start, t_last=seg.t_end))
                    have.add(missing)
                    filled += 1
    rows.sort(key=lambda a: (a.t_start, -a.max_height))
    return filled


def identified(rows: Sequence[Appearance], segments: Sequence[Segment], *,
               scores: Dict[int, float], model: str, strategy: str, mode: str,
               smoothed: bool) -> List[Identified]:
    """The per-segment name table, from the appearance rows.

    Every segment gets a row, including the ones with nobody in them. A missing
    row and an empty row are different claims — "never looked" against "looked
    and found no one" — and only the second is a fact about the film.
    """
    by_segment: Dict[str, List[Appearance]] = {}
    for r in rows:
        by_segment.setdefault(r.segment_id, []).append(r)

    out: List[Identified] = []
    for seg in sorted(segments, key=lambda s: s.t_start):
        mine = sorted(by_segment.get(seg.segment_id, []),
                      key=lambda a: (-a.visibility, -a.max_height))
        named = [a for a in mine if a.named]
        out.append(Identified(
            segment_id=seg.segment_id, t_start=seg.t_start, t_end=seg.t_end,
            names=[a.label for a in named],
            anon=[a.label for a in mine if not a.named],
            scores=[round(scores.get(a.cluster_id, 0.0), 3) for a in named],
            visibility=[round(a.visibility, 3) for a in named],
            model=model, strategy=strategy, mode=mode, smoothed=smoothed))
    return out


def write(film: str, strategy: str, mode: str, rows: Sequence[Appearance],
          table: Sequence[Identified]) -> Tuple[int, int]:
    """Both artifacts. Returns (identity rows, appearance rows) written."""
    id_path = paths.identity_file(film, strategy, mode, TIER)
    id_path.parent.mkdir(parents=True, exist_ok=True)
    n_id = write_jsonl(id_path, table)
    n_app = write_jsonl(appearances_file(film, strategy, mode), rows)
    log.info("%s: wrote %d identity row(s) to %s and %d appearance row(s)",
             film, n_id, id_path.name, n_app)
    return n_id, n_app


def load(film: str, strategy: str, mode: str) -> Dict[str, List[str]]:
    """segment_id -> names, for the captioner. Empty when the stage never ran.

    Only named characters, in most-visible-first order. Anonymous clusters are
    deliberately withheld here: "anon_7 is on screen" is a useful tool answer to
    an agent that can ask follow-up questions, and useless in a caption prompt,
    where it would either be ignored or written into the prose as a name.
    """
    from ..baselines.schemas import read_jsonl

    path = paths.identity_file(film, strategy, mode, TIER)
    return {r.segment_id: list(r.names) for r in read_jsonl(path, Identified)}


def load_appearances(film: str, strategy: str, mode: str) -> List[Appearance]:
    """Every (segment, person) row, or [] when the stage never ran."""
    from ..baselines.schemas import read_jsonl

    return list(read_jsonl(appearances_file(film, strategy, mode), Appearance))
