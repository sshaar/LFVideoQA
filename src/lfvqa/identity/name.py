"""Stage 4 of the spine — bind a cast name to each cluster that earns one.

One decision per person for the whole film, which is the point of everything
upstream. A cluster is compared against the reference bank, and if its best match
clears both the threshold and the margin over the runner-up, it takes that name.

Three passes, and the second is where a whole former pipeline stage now lives.

**Pass 1 — headshots.** Every nameable cluster against the bank as built: the
TMDB publicity photograph, plus gallery images where a key was available. This is
the only reference that exists before anything has been recognised.

**Pass 2 — the film's own faces.** The measured finding of the earlier round-2
exemplar work was that a still of the character *in this film* — in costume, in
this grade, at this age — is a far better reference than any press photograph.
That used to be a separate stage with its own harvesting rules, its own
provenance filters, its own manifest format and its own well-documented failure
(it once picked the film's trigger-warning title card as its reference photograph
of the lead, because the identifier had put her name on it). Here it is four
lines: a cluster that pass 1 named contributes its own best tracks to the bank as
``in-film`` templates, and the clusters pass 1 could not name are scored again.
None of the old filters are needed, because the thing being harvested is not a
frame that some model claimed contains a character — it is a cluster centroid,
which is what "this character's face in this film" actually means. A title card
cannot be a cluster of a recurring face.

Pass 2 can only recover *fragments of people already found*: a character with no
named cluster contributes no in-film templates. That is a real limit and it is
the honest one — it makes pass 2 a second, better-evidenced merge rather than a
new source of names.

**Pass 3 — one name, one person.** Two clusters that both bind to the same
character are the same person, split by the clustering. They are merged, largest
first. Dropping the smaller one instead — which is what a naive "names must be
unique" rule does — throws away every observation in it.

What is deliberately *not* done: an unnamed cluster is never given a guess. It
keeps its anonymous id. A recurring unnamed face is a useful fact; a wrongly named
one corrupts the answer to the only question this dataset asks.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from lfvqa.common.logging import get_logger

from . import engine
from .bank import Bank
from .cluster import Cluster

log = get_logger(__name__)

#: Tracks each named cluster contributes to the bank as in-film templates. The
#: clearest looks at that person, not a random sample — see ``Cluster.best_tracks``.
IN_FILM_TRACKS = 4

#: Pass 2 scores against in-film templates, which are much closer to the thing
#: being matched than a headshot is, so the bar is raised: at the headshot
#: threshold, everything in the film would match everything.
IN_FILM_THRESHOLD = 0.50


def _bind_one(cluster: Cluster, bank: Bank, *, threshold: float,
              margin: float) -> bool:
    name, top, runner = bank.best(cluster.centroid, threshold=threshold,
                                  margin=margin)
    cluster.score, cluster.runner_up, cluster.threshold = top, runner, threshold
    if name is None:
        return False
    cluster.name = name
    return True


def bind(clusters: Sequence[Cluster], bank: Bank, *,
         threshold: float = engine.SAME_PERSON,
         margin: float = engine.MATCH_MARGIN) -> int:
    """Pass 1. Name every nameable cluster it can. Returns how many were named."""
    if not bank:
        log.warning("no reference bank — every cluster stays anonymous. "
                    "`character_presence` will report anon ids and nothing else.")
        return 0
    named = 0
    for c in clusters:
        if not c.nameable:
            continue
        named += _bind_one(c, bank, threshold=threshold, margin=margin)
    return named


def promote(clusters: Sequence[Cluster], bank: Bank, *,
            tracks: int = IN_FILM_TRACKS) -> int:
    """Add each named cluster's own best tracks to the bank. Returns how many."""
    added = 0
    for c in clusters:
        if not c.name:
            continue
        added += bank.add_in_film(
            c.name, [t.embedding for t in c.best_tracks(tracks)],
            source=f"cluster {c.cluster_id}")
    return added


def rebind(clusters: Sequence[Cluster], bank: Bank, *,
           threshold: float = IN_FILM_THRESHOLD,
           margin: float = engine.MATCH_MARGIN) -> List[Tuple[Cluster, str]]:
    """Pass 2. Re-score the clusters pass 1 could not name, against the film.

    Returns the (cluster, name) pairs it recovered, so the caller can report what
    the in-film references bought — which is the ablation the old two-round
    identify pipeline existed to measure, now available from a single run.
    """
    recovered: List[Tuple[Cluster, str]] = []
    for c in clusters:
        if c.name or not c.nameable:
            continue
        if _bind_one(c, bank, threshold=threshold, margin=margin):
            recovered.append((c, c.name))
    return recovered


def unify(clusters: List[Cluster]) -> List[Cluster]:
    """Pass 3. Merge clusters that bound to the same character. Largest first."""
    by_name: Dict[str, Cluster] = {}
    out: List[Cluster] = []
    for c in sorted(clusters, key=lambda c: -c.observations):
        if not c.name:
            out.append(c)
            continue
        host = by_name.get(c.name)
        if host is None:
            by_name[c.name] = c
            out.append(c)
            continue
        log.info("%s: merging cluster %s (%d obs, %+.3f) into %s (%d obs, %+.3f) — "
                 "one name is one person", c.name, c.label, c.observations, c.score,
                 host.label, host.observations, host.score)
        for tr in c.tracks:
            host.add(tr)
    out.sort(key=lambda c: -c.observations)
    for i, c in enumerate(out):
        c.cluster_id = i
    return out


def run(film: str, clusters: List[Cluster], bank: Bank) -> Tuple[List[Cluster], Dict]:
    """All three passes. Returns the clusters and a summary of what happened."""
    nameable = [c for c in clusters if c.nameable]
    first = bind(clusters, bank)

    promoted = promote(clusters, bank)
    recovered = rebind(clusters, bank) if promoted else []
    if promoted:
        log.info("%s: %d in-film template(s) from %d named cluster(s) recovered "
                 "%d more: %s", film, promoted, first, len(recovered),
                 ", ".join(n for _c, n in recovered) or "nothing")

    clusters = unify(clusters)
    named = [c for c in clusters if c.name]
    coverage = (sum(c.observations for c in named)
                / max(1, sum(c.observations for c in clusters)))

    log.info("%s: %d cluster(s), %d nameable, %d named (%s); %.0f%% of all face "
             "observations belong to a named person",
             film, len(clusters), len(nameable), len(named),
             ", ".join(c.name for c in named[:8])
             + ("…" if len(named) > 8 else ""), 100 * coverage)
    if nameable and not named:
        log.warning("%s: %d cluster(s) were big enough to name and NONE matched the "
                    "cast bank. Either the bank is empty (no `lfvqa characters.fetch`) "
                    "or its headshots do not embed — identity is dead for this film.",
                    film, len(nameable))
    return clusters, {
        "clusters": len(clusters),
        "nameable": len(nameable),
        "named": len(named),
        "named_by_headshot": first,
        "named_by_in_film": len(recovered),
        "in_film_templates": promoted,
        "observation_coverage": round(coverage, 4),
        "names": [c.name for c in named],
    }
