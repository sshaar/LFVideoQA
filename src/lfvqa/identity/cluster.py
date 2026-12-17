"""Stage 3 of the spine — pool tracks across the whole film into people.

This is where the film's one real advantage over a photograph gets used: the
same faces recur for two hours. One track of a man in a dim room is a coin flip
against a publicity headshot. Ninety tracks of him, pooled, are not — and the
decision is then made once per person rather than once per segment, so a
character is either found or not, instead of flickering on and off across the
film the way per-segment recognition does.

The algorithm is deliberately the same one the earlier face-clustering stage
used — greedy assignment to the nearest centroid, then a merge pass over the
centroids — because it was not the algorithm that was the problem. What changed
is the input: **tracks, not loose faces**. A track's pooled embedding has already
averaged away pose and lighting within a shot, so the greedy pass is working with
inputs an order of magnitude fewer and far cleaner, and its known weakness —
that the result depends on the order things arrive — is much reduced.

Two guards, both of which caught a real failure in the version this replaces:

* **A cohesion floor on merge hosts.** An incoherent centroid sits near the
  middle of the embedding space and is therefore close to *everything*. Letting
  one host a merge absorbs real people into a bin of junk. A cluster that is
  large but not tight is barred from hosting.
* **A size floor on naming.** A cluster of two tracks is not evidence about a
  film. It is left unnamed rather than given the benefit of the doubt.

Anonymous clusters stay anonymous. A recurring face this film's cast bank cannot
name is still a fact worth having — it is what ``character_presence`` reports as
an ``anon`` id, and it is what makes "two people are in this shot, one of them is
Tashi" expressible — but it is never given an invented name, because "Character
3" is not something a question about who believed what can use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from lfvqa.common.logging import get_logger

from . import engine
from .track import Track

log = get_logger(__name__)

#: Similarity at which a track joins an existing cluster. Lower than
#: ``engine.SAME_PERSON`` on purpose: this asks "is this the same person as a
#: pooled average of many views of them", which a single track clears more
#: easily than it clears a publicity headshot.
JOIN = 0.42

#: Similarity at which two cluster centroids are merged. Higher than ``JOIN``,
#: because a centroid is a much less noisy thing than a track and a wrong merge
#: is unrecoverable — it welds two characters into one identity for the whole film.
MERGE = 0.50

#: A cluster below this is barred from hosting a merge. See the module docstring.
MIN_HOST_COHESION = 0.45

#: Tracks a cluster needs before it may be named. Two tracks of a face is a
#: passer-by; this is asking for a recurring presence.
MIN_TRACKS = 3

#: Total detections a cluster needs before it may be named — a second floor, on a
#: different axis, because three long tracks and three two-frame tracks are very
#: different evidence.
MIN_OBSERVATIONS = 12


@dataclass
class Cluster:
    """One recurring face across the film — a person, named or not."""
    cluster_id: int
    tracks: List[Track] = field(default_factory=list)
    centroid: Optional[np.ndarray] = None
    name: Optional[str] = None            # bound by ``name.py``, or left None
    score: float = 0.0                    # its match against the bank
    runner_up: float = 0.0
    #: The bar ``score`` was judged against. Recorded because the naming passes do
    #: not share one: the second pass scores against in-film templates, which are
    #: far closer to the thing being matched, so it raises the bar. Without this
    #: the report shows a rejected cluster's score with no way to see why it was
    #: rejected.
    threshold: float = 0.0

    def add(self, track: Track) -> None:
        """Add a track and re-pool, weighting by how much each track saw.

        Weighted by observation count: a 90-frame track is ninety looks at this
        person and a 3-frame track is three, and an unweighted centroid lets a
        crowd of glimpses outvote the close-ups.
        """
        self.tracks.append(track)
        w = np.array([len(t) for t in self.tracks], dtype=np.float32)[:, None]
        self.centroid = engine.l2(
            (np.stack([t.embedding for t in self.tracks]) * w).sum(axis=0) / w.sum())

    @property
    def observations(self) -> int:
        return sum(len(t) for t in self.tracks)

    @property
    def cohesion(self) -> float:
        """Mean similarity of member tracks to the cluster's own centroid."""
        if len(self.tracks) < 2:
            return 1.0
        return float(np.mean([engine.similarity(t.embedding, self.centroid)
                              for t in self.tracks]))

    @property
    def height_fraction(self) -> float:
        """How big this person tends to be on screen — leads are shot closer."""
        return float(np.mean([t.height_fraction for t in self.tracks]))

    @property
    def nameable(self) -> bool:
        return len(self.tracks) >= MIN_TRACKS and self.observations >= MIN_OBSERVATIONS

    @property
    def label(self) -> str:
        """What this person is called downstream: their name, or an anon id.

        The anon id is stable for one build of one film, which is what lets an
        agent ask "is the person at 04:10 the same as the one at 51:20" and get
        an answer, without being told a name nobody established.
        """
        return self.name or f"anon_{self.cluster_id}"

    def best_tracks(self, limit: int) -> List[Track]:
        """The clearest looks at this person: biggest on screen, longest."""
        return sorted(self.tracks,
                      key=lambda t: (-t.height_fraction * len(t)))[:limit]


def build(tracks: Sequence[Track], *, join: float = JOIN, merge: float = MERGE,
          min_host_cohesion: float = MIN_HOST_COHESION) -> List[Cluster]:
    """Every recurring person in the film, largest first.

    Tracks are considered longest-first so that clusters are seeded by the
    clearest evidence available rather than by whatever the film opened with.
    """
    clusters: List[Cluster] = []
    next_id = 0
    for tr in sorted(tracks, key=lambda t: -len(t)):
        best, best_s = None, -1.0
        for c in clusters:
            s = engine.similarity(tr.embedding, c.centroid)
            if s > best_s:
                best, best_s = c, s
        if best is not None and best_s >= join:
            best.add(tr)
        else:
            c = Cluster(cluster_id=next_id)
            next_id += 1
            c.add(tr)
            clusters.append(c)
    log.info("%d track(s) -> %d raw cluster(s)", len(tracks), len(clusters))

    # Merge pass. Greedy assignment depends on arrival order, so one person first
    # seen in three very different lights can still seed three clusters; centroids
    # are far less noisy than any single track, and comparing those rejoins them.
    clusters.sort(key=lambda c: -c.observations)
    merged: List[Cluster] = []
    for c in clusters:
        host = None
        for m in merged:
            if len(m.tracks) >= MIN_TRACKS and m.cohesion < min_host_cohesion:
                continue                          # an incoherent centroid is near everything
            if engine.similarity(c.centroid, m.centroid) >= merge:
                host = m
                break
        if host is None:
            merged.append(c)
            continue
        for tr in c.tracks:
            host.add(tr)

    merged.sort(key=lambda c: -c.observations)
    for i, c in enumerate(merged):
        c.cluster_id = i                          # renumber so anon ids read by size
    log.info("merged to %d cluster(s); %d clear the naming floors "
             "(>=%d tracks and >=%d observations)",
             len(merged), sum(1 for c in merged if c.nameable),
             MIN_TRACKS, MIN_OBSERVATIONS)
    return merged


def assign(clusters: Sequence[Cluster]) -> Dict[int, Cluster]:
    """track_id -> the cluster it ended up in."""
    return {t.track_id: c for c in clusters for t in c.tracks}


def report(clusters: Sequence[Cluster], limit: int = 20) -> List[str]:
    """Human-readable lines for ``--report``: who was found, and how surely."""
    lines = [f"{'cluster':>9}  {'tracks':>6} {'obs':>6} {'coh':>5} {'size':>5}  "
             f"{'score':>6} {'margin':>6} {'vs':>5}  name"]
    for c in clusters[:limit]:
        lines.append(
            f"{c.label:>9}  {len(c.tracks):6d} {c.observations:6d} "
            f"{c.cohesion:5.2f} {c.height_fraction:5.2f}  "
            f"{c.score:+6.3f} {c.score - c.runner_up:+6.3f} {c.threshold:5.2f}  "
            f"{c.name or '(unnamed)'}")
    if len(clusters) > limit:
        lines.append(f"  … and {len(clusters) - limit} smaller cluster(s)")
    return lines
