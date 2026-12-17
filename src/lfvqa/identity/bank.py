"""The reference faces a name can be bound to, and how a match is declared.

A face embedding is anonymous. Turning it into "Tashi Donaldson" needs a
photograph of Tashi Donaldson that someone has already labelled, and the only
such source that exists before anything has been recognised is TMDB: the cast
list, the actor, and the actor's publicity headshot.

Three things this bank does that the single-headshot version it replaces did not.

**Several templates per character, scored by max.** A publicity still is one
lighting, one age, one expression, and the film is two hours of none of those.
Scoring against the *best* of several templates is strictly more forgiving than
scoring against one, and costs nothing but a dot product per extra template. The
templates come from up to three places, in increasing order of usefulness:

``headshot``
    The one image in ``data/characters/<film>_characters.json``. Always available.
``gallery``
    More profile photographs of the same actor from TMDB's per-person image
    gallery. Needs ``TMDB_API_KEY``; the bank is built without them when it is
    absent, and says so rather than pretending the bank is as strong.
``in-film``
    Faces of this character taken **from this film**, added by ``name`` once
    clustering has found them. A frame of the character in costume, in this
    film's grade, is a far better template than any press photograph — that was
    the measured finding of the earlier round-2 exemplar work, and folding it in
    here is what makes it a property of the bank rather than a separate pipeline
    stage with its own file format.

**A margin, not just a threshold.** ``best`` refuses to name a face whose top two
matches are within ``MATCH_MARGIN`` of each other. A cast contains people who
look alike, and a confident coin flip between two of them is worse than an
honest "unnamed" — this dataset asks who believed what, and a wrong attribution
corrupts the answer where a missing one merely weakens it.

**It is a file.** Embedding a cast costs a model load and a few dozen inferences,
and every stage in the spine needs the same bank, so it is built once and cached
on scratch.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lfvqa import paths
from lfvqa.common.logging import get_logger

from . import engine

log = get_logger(__name__)

#: Cast members kept, in TMDB billing order.
#:
#: Was 20, on the reasoning that the questions are about the leads and past that
#: the list is walk-ons whose headshots mostly add chances to be wrong. The first
#: half of that is false and the second half did not happen.
#:
#: Measured against the corpus's own question holders: 30 of 34 films bill more
#: than 20, and **269 live questions — 9.4% — ask about a character billed below
#: it**, who therefore has no reference photograph and can never be named by any
#: tier. american-fiction's Carl is billed 28th and carries five questions;
#: Ailene Hoover is 33rd with three; saturday-night's Billy Crystal is 23rd with
#: six. Coverage of question holders by cap: 20 -> 90.3%, 40 -> 97.0%,
#: 60 -> 99.2%, 80 -> 99.9%.
#:
#: The confusion this cap was defending against did not materialise. Rebuilding
#: american-fiction at 60 took the bank from 16 characters / 44 templates to 35 /
#: 85, and produced **zero** new-versus-existing template pairs within 0.08 of
#: the naming threshold. The mechanism also cuts the safe way: ``best`` demands a
#: MATCH_MARGIN over the runner-up, so extra candidates make it refuse more
#: often, not guess more often.
#:
#: This is NOT the same number as ``captions.identity.MAX_ROSTER``, which stays
#: at 20 and should: that one is a list of names read to a model in a prompt,
#: where length really does invite reaching for a name. This one is a set of
#: photographs matched against by cosine, where an extra candidate can only be
#: chosen by beating everyone else.
MAX_CAST = 60

#: Gallery photographs fetched per actor, on top of the billed headshot. The
#: tracking pipeline this unifies with used five and that is a reasonable ceiling:
#: TMDB's gallery is ordered by vote, and the tail is red-carpet crowd shots.
GALLERY_IMAGES = 5

#: In-film templates kept per character. Enough to cover a costume change, few
#: enough that the bank stays a *reference* rather than becoming a copy of the
#: cluster it came from — which would make the naming decision circular.
MAX_IN_FILM = 5

#: Bank format version. Bumped when the meaning of a stored embedding changes, so
#: a stale cache is rebuilt instead of silently mixing engines. v1 was cv2/SFace
#: and is not readable here at all.
#: The cap is IN the version, because it changes which characters the bank can
#: name and the file is cached per film. Without it, raising MAX_CAST would leave
#: every already-built bank at the old cap, and a corpus would be half one
#: reference set and half the other with nothing recording the split.
VERSION = f"v3-buffalo_l-cast{MAX_CAST}"


@dataclass
class Template:
    """One labelled photograph of one character, as an embedding."""
    character: str
    embedding: np.ndarray
    kind: str                                     # headshot | gallery | in-film
    source: str = ""                              # URL or path, for auditing


@dataclass
class Bank:
    """Every reference template for one film's cast."""
    film: str
    templates: List[Template] = field(default_factory=list)
    actors: Dict[str, str] = field(default_factory=dict)   # character -> actor

    # -- reading ------------------------------------------------------------- #

    @property
    def characters(self) -> List[str]:
        seen: List[str] = []
        for t in self.templates:
            if t.character not in seen:
                seen.append(t.character)
        return seen

    def __bool__(self) -> bool:
        return bool(self.templates)

    def score(self, embedding: np.ndarray) -> Dict[str, float]:
        """character -> its best-matching template's cosine. Every character."""
        out: Dict[str, float] = {}
        for t in self.templates:
            s = engine.similarity(embedding, t.embedding)
            if s > out.get(t.character, -1.0):
                out[t.character] = s
        return out

    def best(self, embedding: np.ndarray, *,
             threshold: float = engine.SAME_PERSON,
             margin: float = engine.MATCH_MARGIN
             ) -> Tuple[Optional[str], float, float]:
        """(name or None, best score, runner-up score) for one embedding.

        The score is returned whether or not it cleared, because "rejected at
        0.39" and "rejected at 0.02" are different facts and only one of them is
        worth a second look. The runner-up is returned for the same reason: a
        rejection caused by the margin is a *confusion* between two cast members,
        which is a fixable data problem, while a rejection at the threshold means
        this person is simply not in the bank.
        """
        scores = self.score(embedding)
        if not scores:
            return None, 0.0, 0.0
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        (name, top), runner = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
        if top < threshold or (top - runner) < margin:
            return None, top, runner
        return name, top, runner

    def templates_for(self, character: str) -> List[Template]:
        return [t for t in self.templates if t.character == character]

    def counts(self) -> Dict[str, Dict[str, int]]:
        """character -> {kind: how many templates}, for ``--report``."""
        out: Dict[str, Dict[str, int]] = {}
        for t in self.templates:
            out.setdefault(t.character, {}).setdefault(t.kind, 0)
            out[t.character][t.kind] += 1
        return out

    # -- writing ------------------------------------------------------------- #

    def add_in_film(self, character: str, embeddings: Sequence[np.ndarray],
                    source: str = "") -> int:
        """Add templates harvested from the film itself. Returns how many stuck."""
        have = sum(1 for t in self.templates
                   if t.character == character and t.kind == "in-film")
        added = 0
        for emb in embeddings:
            if have + added >= MAX_IN_FILM:
                break
            self.templates.append(Template(character, engine.l2(np.asarray(emb)),
                                           "in-film", source))
            added += 1
        return added

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or bank_file(self.film)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = [{"character": t.character, "kind": t.kind, "source": t.source}
                for t in self.templates]
        embs = (np.stack([t.embedding for t in self.templates])
                if self.templates else np.zeros((0, 512), dtype=np.float32))
        # numpy appends `.npz` to any savez target that does not end in it, so a
        # `.tmp` suffix would be written to a *different* file than the one
        # replaced. The temp name therefore keeps the extension.
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, embeddings=embs.astype(np.float32),
                 meta=np.array(json.dumps(meta)),
                 actors=np.array(json.dumps(self.actors)),
                 version=np.array(VERSION))
        tmp.replace(path)
        return path


def bank_file(film: str) -> Path:
    """Where one film's embedded reference bank is cached."""
    return paths.FACES_DIR / film / "bank.npz"


def load(film: str) -> Optional[Bank]:
    """The cached bank, or None when it was never built or was built by v1."""
    path = bank_file(film)
    if not path.exists():
        return None
    try:
        z = np.load(path, allow_pickle=False)
        if str(z["version"]) != VERSION:
            log.info("%s: reference bank on disk is %s, this engine wants %s — "
                     "rebuilding", film, z["version"], VERSION)
            return None
        meta = json.loads(str(z["meta"]))
        actors = json.loads(str(z["actors"]))
        embs = z["embeddings"]
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        log.warning("%s: unreadable reference bank at %s (%s) — rebuilding",
                    film, path, exc)
        return None
    return Bank(film=film, actors=actors,
                templates=[Template(m["character"], embs[i], m["kind"], m.get("source", ""))
                           for i, m in enumerate(meta)])


# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #

def cast(film: str) -> List[dict]:
    """The film's billed cast, as ``characters.fetch`` wrote it.

    Ordered as TMDB orders it — billing order — so truncating at ``MAX_CAST``
    drops walk-ons rather than the protagonist.
    """
    src = paths.character_bank(film)
    try:
        rows = json.loads(src.read_text(encoding="utf-8")).get("characters") or []
    except (OSError, json.JSONDecodeError, AttributeError):
        return []
    out = []
    for r in rows:
        name = (r.get("character") or "").strip()
        if not name or "uncredited" in name.lower():
            continue
        out.append(r)
    return out[:MAX_CAST]


def at_width(url: str) -> str:
    """The same TMDB image at w500 instead of w185.

    Public, along with ``download``, ``gallery_urls`` and ``tmdb_key``, because
    ``lfvqa rosters`` fetches the very same pictures for the whole corpus and a
    second implementation of "which TMDB image, at what size" is how two stages
    end up disagreeing about what a film's reference set is.

    The bank stores w185 because that is what the caption prompts needed. A
    detector wants pixels: at w185 a headshot's face is barely above ArcFace's
    112px input and any crop margin is interpolation.
    """
    return url.replace("/t/p/w185/", "/t/p/w500/")


def download(url: str, dest: Path) -> Optional[Path]:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)
    except (urllib.error.URLError, OSError) as exc:
        log.warning("could not fetch %s (%s)", url, exc)
        return None
    return dest


def tmdb_key() -> Optional[str]:
    key = os.environ.get("TMDB_API_KEY")
    if key:
        return key
    env = paths.REPO_ROOT / ".env"
    try:
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("TMDB_API_KEY="):
                return line.split("=", 1)[1].strip() or None
    except OSError:
        pass
    return None


def gallery_urls(person_id: int, key: str, limit: int) -> List[str]:
    """Extra profile photographs of one actor, best-voted first."""
    url = (f"https://api.themoviedb.org/3/person/{person_id}/images?api_key={key}")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.load(r)
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        log.warning("TMDB gallery for person %s failed (%s)", person_id, exc)
        return []
    profiles = sorted(data.get("profiles") or [],
                      key=lambda p: -(p.get("vote_average") or 0))
    return [f"https://image.tmdb.org/t/p/w500{p['file_path']}"
            for p in profiles[:limit] if p.get("file_path")]


def build(film: str, *, gallery: bool = True, force: bool = False) -> Bank:
    """Embed the film's cast. Cached; ``force`` rebuilds.

    Returns an empty bank rather than raising when the film has no character
    bank at all (poker-face), because every caller has to handle that case
    anyway and a stage that dies there would take the whole corpus with it.
    """
    if not force:
        cached = load(film)
        if cached is not None:
            log.info("%s: reference bank cached — %d template(s) over %d character(s)",
                     film, len(cached.templates), len(cached.characters))
            return cached

    rows = cast(film)
    if not rows:
        log.warning("%s: no character bank at %s — nothing can be named on this "
                    "film. Run `lfvqa characters.fetch` first.",
                    film, paths.character_bank(film).name)
        return Bank(film=film)

    key = tmdb_key() if gallery else None
    if gallery and not key:
        log.warning("%s: TMDB_API_KEY is not set, so the bank gets one headshot per "
                    "character instead of up to %d. This weakens matching but does "
                    "not break it; in-film templates are added later regardless.",
                    film, 1 + GALLERY_IMAGES)

    d = paths.headshots_dir(film)
    bank = Bank(film=film)
    no_face: List[str] = []
    for r in rows:
        character, actor = r["character"].strip(), (r.get("actor") or "").strip()
        bank.actors[character] = actor
        safe = character.replace("/", "_")
        urls: List[Tuple[str, str]] = []
        if r.get("image"):
            urls.append((at_width(r["image"]), "headshot"))
        if key and r.get("tmdb_person_id"):
            have = {u for u, _ in urls}
            urls += [(u, "gallery") for u in
                     gallery_urls(int(r["tmdb_person_id"]), key, GALLERY_IMAGES + 1)
                     if u not in have][:GALLERY_IMAGES]

        got = 0
        for i, (url, kind) in enumerate(urls):
            dest = d / f"{safe}{'' if kind == 'headshot' else f'.{i}'}.jpg"
            path = download(url, dest)
            if path is None:
                continue
            emb = engine.embed_reference(path)
            if emb is None:
                continue
            bank.templates.append(Template(character, emb, kind, url))
            got += 1
        if not got:
            no_face.append(character)

    if no_face:
        # Not a warning per character: on a big cast this is normal (a headshot
        # that is a full-body press shot, a missing profile_path). It matters in
        # aggregate, because those characters can never be named.
        log.info("%s: %d cast member(s) contributed no usable reference face: %s",
                 film, len(no_face), ", ".join(no_face[:6])
                 + ("…" if len(no_face) > 6 else ""))
    log.info("%s: reference bank built — %d template(s) over %d character(s) "
             "(%s)", film, len(bank.templates), len(bank.characters),
             ", ".join(f"{k}={sum(1 for t in bank.templates if t.kind == k)}"
                       for k in ("headshot", "gallery", "in-film")
                       if any(t.kind == k for t in bank.templates)))
    bank.save()
    return bank
