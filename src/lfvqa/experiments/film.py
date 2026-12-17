"""One film's precomputed sources: the read-only view the fast tier serves.

The corpus is fixed and nothing about a film changes between rollouts, so
re-deriving perception from pixels on every call buys nothing and costs
(`plans/VIDEO_TOOLS_DESIGN.md` §1 measured ~4 GPU-days of 27B video prefill per
training run). This module reads the film once into an index; the ``fast``
granularity's tools become lookups into it.

Nothing here is computed. Every field is an artifact another stage already wrote:

    captions   data/captions/<film>/captions.<strategy>.<mode>.<model>[.<tier>].jsonl
    identity   data/identity/<film>/identity.<strategy>.<mode>.<tier>.jsonl
    cues       data/index/<film>/cues.json               (the subtitle index)
    roster     data/characters/<film>_characters.json      (the TMDB character bank)

Three of those four are the film: the captions are its frames on a uniform 10s
grid, and the cues are its subtitle track. **The roster is not.** It is external
metadata, and it is load-bearing — `resolve_name` matches the agent's query
against it, and the `faces` identity table was built by matching face clusters to
TMDB *headshots*. A benchmark about who knew what cannot be answered in names
without some name source; but it is a third input and is named here rather than
folded into "the film".

The remaining leak channel cannot be closed by this module: the captions were
written by a 27B that may have seen these films in pretraining. They are generated
at `identity="none"`, whose measured leak rate is 1-2%, which bounds it — not zero.

The split between *captions* and *identity* is deliberate. The baselines fold
names into the caption text by captioning with an identity tier, and the measured
result is that doing so makes the arm **worse** (vlm+srt none 21.6% vs identify
15.9%, p=0.002): a captioner told who is on screen spends its description on the
name and hallucinates the rest. Here the captions stay descriptive
(`identity="none"`) and names come from the face table through
`character_presence`, where a wrong name is a tool error the agent can see rather
than a sentence it must believe.

**What is not read, on purpose.** `scenes.json` and the `speaker` / `speaker_idx`
fields of `cues.json` both come from the screenplay via the alignment. They are
the **gold** granularity's sources (`lfvqa.experiments.tools.host`), and a fast
realization reading them would quietly hand the agent the asset this tier is
defined as withholding.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from lfvqa import paths
from lfvqa.baselines import models as bmodels
from lfvqa.identity.schema import Appearance, Identified
from lfvqa.baselines.schemas import Caption, read_jsonl
from lfvqa.common.logging import get_logger

log = get_logger("lfvqa.experiments.film")

class MissingArtifact(RuntimeError):
    """A film cannot be served because a stage that feeds it never ran."""


@dataclass(frozen=True)
class IndexSpec:
    """Which precomputed artifacts a film is read from.

    Every axis that changes what the agent perceives is here rather than in the
    backend, because two specs are two experiments: an arm captioned by a 4B and
    one captioned by a 27B are different environments, and a run that cannot say
    which it used is not a result. The spec's :meth:`tag` goes into the tool cache
    key, so switching any axis can never replay another arm's observations.
    """

    caption_model: str = bmodels.DEFAULT_CAPTIONER
    #: Identity tier the CAPTIONS were written with. "none" keeps them descriptive
    #: — see the module docstring for why that is the default and not a shortcut.
    caption_identity: str = "none"
    #: Where character names come from. "cluster" is face clustering over the film,
    #: which needs no VLM and is consistent by construction: the same person gets
    #: the same name everywhere, which a per-query VLM identification cannot promise.
    identity_tier: str = "faces"
    strategy: str = "uniform"
    mode: str = "video"
    def tag(self) -> str:
        parts = [self.strategy, self.mode, bmodels.artifact_slug(self.caption_model)]
        if self.caption_identity != "none":
            parts.append(f"cap-{self.caption_identity}")
        parts.append(f"id-{self.identity_tier}")
        return ".".join(parts)


@dataclass
class FilmPerception:
    """Everything the tools can see about one film, already on disk."""

    film_id: str
    spec: IndexSpec
    captions: Tuple[Caption, ...]
    identity: Tuple[Identified, ...]
    cues: Tuple[dict, ...]
    roster: Tuple[str, ...]
    runtime: float
    version: str
    #: One row per person per segment, with how big their face got. Written by the
    #: face spine beside the name table; empty for a film built by an older tier,
    #: which every reader here has to tolerate rather than assume away.
    appearances: Tuple[Appearance, ...] = ()

    #: caption/identity/cue start times, kept parallel to their lists so a window
    #: query is a bisect rather than a scan. A rollout makes ~16 of these and a
    #: sweep makes ~8k rollouts; a linear scan of 2k cues each time is the kind of
    #: cost that only shows up as "the sweep is slow" three hours in.
    _cap_starts: List[float] = field(default_factory=list, repr=False)
    _cue_starts: List[float] = field(default_factory=list, repr=False)
    _id_starts: List[float] = field(default_factory=list, repr=False)
    _app_starts: List[float] = field(default_factory=list, repr=False)
    _bound: Optional[List[str]] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._cap_starts = [c.t_start for c in self.captions]
        self._cue_starts = [float(c["t"]) for c in self.cues]
        self._id_starts = [i.t_start for i in self.identity]
        self._app_starts = [a.t_start for a in self.appearances]

    # -- windows ------------------------------------------------------------- #

    @staticmethod
    def _window(items: Sequence, starts: List[float], t_start: float, t_end: float,
                end_of) -> list:
        """Items *overlapping* [t_start, t_end], in time order.

        Overlap, not containment: a caption spanning 09.8-19.8s describes the
        moment a query for [10, 15] is asking about, and dropping it would blank
        out one window in ten. The bisect starts a little early because an item may
        begin before the window and end inside it; `_LOOKBACK` items is enough for
        any fixed-width segmentation and is re-derived, not assumed, for cues.
        """
        lo = max(0, bisect.bisect_left(starts, t_start) - _LOOKBACK)
        out = []
        for item in items[lo:]:
            if item_start(item) >= t_end:
                break
            if end_of(item) > t_start:
                out.append(item)
        return out

    def captions_in(self, t_start: float, t_end: float) -> List[Caption]:
        return self._window(self.captions, self._cap_starts, t_start, t_end,
                            lambda c: c.t_end)

    def cues_in(self, t_start: float, t_end: float) -> List[dict]:
        return self._window(self.cues, self._cue_starts, t_start, t_end,
                            lambda c: float(c.get("t_end", c["t"])))

    def identity_in(self, t_start: float, t_end: float) -> List[Identified]:
        return self._window(self.identity, self._id_starts, t_start, t_end,
                            lambda i: i.t_end)

    def appearances_in(self, t_start: float, t_end: float) -> List[Appearance]:
        return self._window(self.appearances, self._app_starts, t_start, t_end,
                            lambda a: a.t_end)

    def span(self) -> Tuple[float, float]:
        """The whole film, as the widest window any tool may default to."""
        if self.runtime > 0:
            return 0.0, self.runtime
        if self.captions:
            return self.captions[0].t_start, self.captions[-1].t_end
        return 0.0, 0.0

    # -- names --------------------------------------------------------------- #

    def bound_names(self) -> List[str]:
        """Names the identity table actually put on screen, most screen time first.

        This — not the roster — is the name universe the agent may interact with.
        The roster is the TMDB cast list in *billing order*: resolving against it
        answered "is X in this film's cast?" out of external metadata, for
        characters the film never shows, and quoting its top entries in an error
        message handed the agent the principal cast without it having observed a
        single frame. A system that has only watched the film can enumerate
        exactly the people it has seen and named; this is that list.
        """
        if self._bound is None:
            counts: Dict[str, int] = {}
            for row in self.identity:
                for name in set(row.names):
                    counts[name] = counts.get(name, 0) + 1
            self._bound = [n for n, _ in
                           sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
        return self._bound

    def resolve_name(self, query: str) -> Optional[str]:
        """A name the agent typed -> the bound name it means, or None.

        Matching is against the *closed* set of names seen on screen
        (:meth:`bound_names`), never against the raw TMDB roster and never
        against prose — which is the
        distinction commit 015d6b7 was written about. Scanning captions for cast
        names case-insensitively made "Art Donaldson" match the noun *art* in 620
        windows; matching a query against a roster has no such surface, so a
        case-insensitive compare is safe here and lets the agent write "tashi".

        Containment runs **both ways**, because the roster and the film disagree
        about how much of a name to use in either direction. The first sweep
        refused "Slater King" (billed as ``Slater``) and "Monk" (billed as
        ``Thelonious 'Monk' Ellison``) — two leads, rejected as unknown cast, on a
        benchmark whose every question is about a named character.

        A partial query still resolves only when it is **unambiguous**. "Art"
        overlaps "Art Donaldson" and "Art's Physiotherapist", so it does not
        resolve: returning either would attribute a lead's screen time to a
        walk-on. When several entries match, the one whose token set matches
        *exactly* wins — otherwise "Slater" would be ambiguous against
        "Slater's Guard" and the lead would stay unreachable.
        """
        tokens = _name_tokens(query)
        if not tokens:
            return None
        by_tokens = [(r, _name_tokens(r)) for r in self.bound_names()]

        exact = [r for r, t in by_tokens if t == tokens]
        if exact:
            return exact[0]
        hits = [r for r, t in by_tokens if t and (tokens <= t or t <= tokens)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            log.debug("%s: %r matches %d roster entries (%s) — refusing to guess",
                      self.film_id, query, len(hits), ", ".join(hits[:4]))
        return None

    def names_in(self, t_start: float, t_end: float) -> Dict[str, float]:
        """Who is on screen in a window -> the fraction of its segments they are in.

        The fraction is a real measurement over the identity table's segments, not
        a flat 1.0. It is what lets the agent tell "in the room throughout" from
        "in one shot of twelve", which several of the Q4/Q6 questions turn on.
        """
        rows = self.identity_in(t_start, t_end)
        if not rows:
            return {}
        counts: Dict[str, int] = {}
        for row in rows:
            for name in set(row.names):
                counts[name] = counts.get(name, 0) + 1
        return {n: c / len(rows) for n, c in
                sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))}

    def faces_at(self, t_start: float, t_end: float, *, named_only: bool = True
                 ) -> List[Tuple[str, float, float]]:
        """(label, fraction of frames visible, largest face height) in a window.

        The third number is the one the name table could never carry, and it is
        the one that matters for "who is speaking": a film frames the person
        talking larger than the people listening, so face height at the instant
        is real evidence where "appears in this many segments" is not.

        Falls back to the name table when a film has no appearance rows, with a
        height of 0.0 for every candidate — which reads, correctly, as "no size
        evidence available" rather than as "everyone is the same size".
        """
        rows = self.appearances_in(t_start, t_end)
        if not rows:
            return [(n, f, 0.0) for n, f in self.names_in(t_start, t_end).items()]

        seen: Dict[str, List[float]] = {}
        height: Dict[str, float] = {}
        segments = {r.segment_id for r in rows}
        for r in rows:
            if named_only and not r.named:
                continue
            seen.setdefault(r.label, []).append(r.visibility)
            height[r.label] = max(height.get(r.label, 0.0), r.max_height)
        out = [(label, sum(vis) / max(1, len(segments)), height[label])
               for label, vis in seen.items()]
        # Sorted by size, not by how long they are on screen: the largest face is
        # the better prior for who is talking. Visibility breaks ties, so a
        # passer-by shot briefly in close-up does not outrank the person in the
        # whole scene.
        out.sort(key=lambda r: (-r[2], -r[1], r[0]))
        return out

    def ranges_for(self, name: str, t_start: float, t_end: float
                   ) -> List[Tuple[float, float]]:
        """When a character is on screen inside a window, as merged spans.

        Adjacent segments are merged so a character present for two minutes reads
        as one range rather than twelve, which both matches what the agent asked
        and keeps the observation under the size cap.
        """
        out: List[Tuple[float, float]] = []
        for row in self.identity_in(t_start, t_end):
            if name not in row.names:
                continue
            lo, hi = max(row.t_start, t_start), min(row.t_end, t_end)
            if out and lo - out[-1][1] <= _MERGE_GAP_S:
                out[-1] = (out[-1][0], hi)
            else:
                out.append((lo, hi))
        return out


#: Items to step back before the bisect, to catch one that started before the
#: window and ends inside it. Segments are fixed-width so 1 would do; cues can
#: nest, so a small constant is cheap insurance against a missed line.
_LOOKBACK = 4

#: Presence ranges this close together are one range. A segmentation gap of a few
#: frames is not the character leaving the room.
_MERGE_GAP_S = 0.25

#: Roster noise that is never part of the name a viewer would use: the parenthetical
#: disambiguators a cast list carries ("Helen (Patrick's Date)") and the nickname
#: quoting ("Thelonious 'Monk' Ellison"). Stripped before matching so a query can
#: reach the person rather than the billing.
_NAME_NOISE = re.compile(r"\([^)]*\)|[\"'`’]|\bjr\.?\b|\bsr\.?\b|[^\w\s]", re.I)


def _name_tokens(name: str) -> frozenset:
    """A name as a comparable token set, with billing punctuation removed."""
    return frozenset(_NAME_NOISE.sub(" ", str(name or "")).lower().split())


def item_start(item) -> float:
    return item["t"] if isinstance(item, dict) else item.t_start


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def load_roster(film_id: str) -> Tuple[str, ...]:
    """Cast names from the character bank, in billing order.

    Public because the regular ``character_presence`` tier hands it to the VLM
    as the closed answer set; the fast tier's name universe stays the identity
    table's ``bound_names`` (what was actually seen on screen)."""
    bank = paths.character_bank(film_id)
    if not bank.exists():
        return ()
    try:
        data = json.loads(bank.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("%s: unreadable character bank at %s", film_id, bank)
        return ()
    entries = data if isinstance(data, list) else data.get("characters", [])
    out: List[str] = []
    for e in entries:
        name = (e.get("character") or e.get("name") or "") if isinstance(e, dict) else str(e)
        name = str(name).strip()
        if name and name not in out:
            out.append(name)
    return tuple(out)


def _load_cues(film_id: str, index_root: Optional[Path]
               ) -> Tuple[Tuple[dict, ...], float, str]:
    """Subtitle cues, runtime and index version from the alignment index.

    Only the cue text and its timing are kept. `speaker`/`speaker_idx` and
    `scenes.json` are never read — both are the screenplay talking, and they are
    gold-tier sources, not fast-tier ones.
    """
    root = Path(index_root) if index_root else paths.INDEX_DIR
    d = root / film_id
    try:
        raw = json.loads((d / "cues.json").read_text(encoding="utf-8"))
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MissingArtifact(
            f"{film_id}: no subtitle index at {d} ({exc}). Build it with "
            f"`lfvqa align.build --film {film_id}`.") from exc

    cues = []
    for c in raw:
        text = (c.get("text") or "").strip()
        if not text:
            continue
        cues.append({
            "t": float(c.get("t", 0.0)),
            "t_end": float(c.get("t_end", c.get("t", 0.0))),
            "text": text,
            "norm": (c.get("norm") or text).lower(),
        })
    cues.sort(key=lambda c: c["t"])
    return tuple(cues), float(manifest.get("runtime_s", 0.0)), \
        str(manifest.get("index_version", ""))


def _version(film_id: str, spec: IndexSpec, cue_index_version: str,
             counts: Dict[str, int]) -> str:
    """A digest that changes whenever anything the tools can see changes.

    This is the tool cache key's `index_version` (CRITIQUE D7). Digesting the
    record counts rather than file mtimes keeps it stable across a copy of the data
    tree and unstable across a re-caption, which is the behaviour a cache key
    wants: a rebuild must miss, a move must not.
    """
    sha = hashlib.sha1()
    sha.update(film_id.encode())
    sha.update(spec.tag().encode())
    sha.update(cue_index_version.encode())
    for k in sorted(counts):
        sha.update(f"{k}={counts[k]}".encode())
    return f"index-{sha.hexdigest()[:12]}"


def load_film(film_id: str, spec: Optional[IndexSpec] = None,
              index_root: Optional[Path] = None) -> FilmPerception:
    """Read one film's precomputed perception. Raises if a stage never ran."""
    spec = spec or IndexSpec()

    cap_path = paths.captions_file(film_id, spec.strategy, spec.mode,
                                   bmodels.artifact_slug(spec.caption_model),
                                   spec.caption_identity)
    captions = tuple(sorted(read_jsonl(cap_path, Caption), key=lambda c: c.t_start))
    if not captions:
        raise MissingArtifact(
            f"{film_id}: no captions at {cap_path}. Run `lfvqa caption --film {film_id} "
            f"--model {spec.caption_model}` first.")

    id_path = paths.identity_file(film_id, spec.strategy, spec.mode,
                                  spec.identity_tier)
    identity = tuple(sorted(read_jsonl(id_path, Identified), key=lambda i: i.t_start))
    app_path = (paths.IDENTITY_DIR / film_id /
                f"appearances.{spec.strategy}.{spec.mode}.jsonl")
    appearances = tuple(sorted(read_jsonl(app_path, Appearance),
                               key=lambda a: a.t_start))
    roster = load_roster(film_id)

    # Two ways this film ends up with no names, and both are silent otherwise: the
    # identity pass never ran, or it ran and bound nothing (poker-face has 403
    # identity rows and 0 names, because it has no character bank to take reference
    # headshots from). Either way `character_presence` is
    # dead for that film, and since one film is ~20% of this corpus that has to be
    # loud — otherwise it reads as a policy that chose not to use identity tools.
    named = sum(1 for row in identity if row.names)
    if not identity:
        log.warning("%s: no identity table at %s — character_presence will name "
                    "nobody for this film", film_id, id_path)
    elif not named:
        log.warning("%s: identity table has %d rows and NAMES NOBODY%s. "
                    "character_presence is dead for this film.",
                    film_id, len(identity),
                    " (no character bank at "
                    f"{paths.character_bank(film_id).name}, so face clusters had no "
                    "reference to bind to)" if not roster else "")
    if not roster:
        log.warning("%s: no character bank — a name query cannot be resolved to a "
                    "cast member. Run `lfvqa characters.fetch --film %s`.",
                    film_id, film_id)

    cues, runtime, cue_index_version = _load_cues(film_id, index_root)
    if not runtime:
        runtime = captions[-1].t_end

    perception = FilmPerception(
        film_id=film_id, spec=spec, captions=captions, identity=identity, cues=cues,
        roster=roster, runtime=runtime, appearances=appearances,
        version=_version(film_id, spec, cue_index_version,
                         {"captions": len(captions), "identity": len(identity),
                          "cues": len(cues), "named": named,
                          "appearances": len(appearances)}))
    log.info("%s: %d captions, %d identity rows (%d named), %d cues, %d cast, "
             "%.0fs runtime (version=%s)", film_id, len(captions), len(identity),
             named, len(cues), len(roster), runtime, perception.version)
    return perception


@lru_cache(maxsize=16)
def _load_cached(film_id: str, spec: IndexSpec, index_root: str) -> FilmPerception:
    return load_film(film_id, spec, Path(index_root) if index_root else None)


def load_film_cached(film_id: str, spec: Optional[IndexSpec] = None,
                     index_root: Optional[Path] = None) -> FilmPerception:
    """:func:`load_film`, memoized per (film, spec) for the life of the process."""
    return _load_cached(film_id, spec or IndexSpec(), str(index_root or ""))


def films_available(spec: Optional[IndexSpec] = None) -> List[str]:
    """Films this environment can actually serve, sorted.

    A film needs captions AND a subtitle index; video is only needed for a live
    `vqa`. Checked by looking rather than by trusting a list, because the corpus
    grows one acquisition at a time and a hard-coded list is how a new film gets
    silently skipped.
    """
    spec = spec or IndexSpec()
    out = []
    for film in sorted(paths.films_with("captions")):
        cap = paths.captions_file(film, spec.strategy, spec.mode,
                                  bmodels.artifact_slug(spec.caption_model),
                                  spec.caption_identity)
        if cap.exists() and (paths.INDEX_DIR / film / "cues.json").exists():
            out.append(film)
    return out
