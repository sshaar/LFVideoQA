"""Load titles (slug, title, year, imdb_id, season/episode) from the scripts catalog.

Source of truth: ``scripts_catalog_enriched.json`` in the Data repo.

Two catalog defects shape this module, both of which silently produce wrong
subtitle downloads if ignored (see ``verify.py``):

1. **``clean_title`` drops the separator before a subtitle**, so it is unusable as
   a query. For episodes it welds the series and episode titles together —
   ``"SeveranceCold Harbor"``, ``"Baby ReindeerEpisode 4"``, ``"The Last of
   UsLong, Long Time"`` — which match Pearl *Harbor*, *Baby* Puss and "Love You
   *Long Time*". It does the same to any *film* with a colon:
   ``"Spider-ManAcross the Spider-Verse"`` (note the welded ``ManAcross``), which
   matches the fan film *Spider-Man Lotus*. This module therefore never queries
   with ``clean_title``: it prefers ``imdb_title`` and otherwise derives the title
   from the slug, which is well-formed in exactly the cases where the catalog is not.
2. **Only ~637 of 2248 entries carry an ``imdb_id``**, so most lookups cannot be
   precise and must be *verified* after the fact instead.

The **slug** is well-formed where the catalog is not, so it is the parsing source
for episodes: ``severance-210-cold-harbor-2025`` -> series ``severance``, season 2,
episode 10, year 2025. The catalog's ``title`` field independently marks
``· Series`` vs ``· Film``, which is what decides whether a slug's ``-NNN-`` is an
episode code or just a number in a film's name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from lfvqa import paths

#: The catalog lives in the sibling *Data* repo, not this one. Override with
#: ``LFVQA_CATALOG_DIR`` — NOT ``LFVQA_DATA_ROOT``, which names this repo's own
#: ``data/`` output tree.
CATALOG_ROOT = paths.CATALOG_DIR

_URL_YEAR_RE = re.compile(r"-(\d{4})(?:/?$)")
_SLUG_YEAR_RE = re.compile(r"-(\d{4})$")
#: ``-210-`` between the series slug and the episode slug: season 2, episode 10.
_SLUG_EPISODE_RE = re.compile(r"^(?P<series>.+?)-(?P<season>\d)(?P<episode>\d{2})-(?P<rest>.+)$")


def catalog_path(root: Path = CATALOG_ROOT) -> Path:
    """The catalog exists in two layouts; accept either."""
    for candidate in (root / "scripts_catalog_enriched.json",
                      root / "downloaded_scripts" / "scripts_catalog_enriched.json"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"scripts_catalog_enriched.json not found under {root}; set $LFVQA_CATALOG_DIR "
        "to the Data repo's data/ directory")


def _year_from(text: Optional[str], pattern: re.Pattern) -> Optional[int]:
    if not text:
        return None
    match = pattern.search(text)
    if not match:
        return None
    year = int(match.group(1))
    return year if 1900 <= year <= 2100 else None


#: Catalog slugs that misspell the title. The slug itself must keep the typo —
#: the data/scripts, data/beliefs and index directories are all keyed on
#: it — but a *search query* built from it finds nothing ("nobody wants thiss"
#: returns no OpenSubtitles results while the correctly-spelled series has
#: plenty), so the derived title is corrected here and only here.
_TITLE_FIXES = {"nobody wants thiss": "nobody wants this"}


def _slug_to_title(slug: str) -> str:
    title = slug.replace("-", " ").strip()
    return _TITLE_FIXES.get(title, title)


@dataclass(frozen=True)
class Movie:
    slug: str
    title: str                       # for an episode this is the SERIES title
    year: int
    imdb_id: Optional[str] = None
    season: Optional[int] = None
    episode: Optional[int] = None
    episode_title: Optional[str] = None

    @property
    def is_episode(self) -> bool:
        return self.season is not None and self.episode is not None

    def describe(self) -> str:
        if self.is_episode:
            return f"{self.title} S{self.season:02d}E{self.episode:02d} ({self.year})"
        return f"{self.title} ({self.year})"


def parse_slug(slug: str, is_series: bool) -> tuple[str, Optional[int], Optional[int], Optional[str]]:
    """slug -> (title, season, episode, episode_title).

    ``is_series`` comes from the catalog rather than being guessed: a bare
    ``-NNN-`` in a film's slug is just a number, and only the catalog knows which
    is which.
    """
    body = _SLUG_YEAR_RE.sub("", slug)
    if is_series:
        match = _SLUG_EPISODE_RE.match(body)
        if match:
            return (_slug_to_title(match.group("series")),
                    int(match.group("season")), int(match.group("episode")),
                    _slug_to_title(match.group("rest")))
    return _slug_to_title(body), None, None, None


def iter_movies(path: Optional[Path] = None) -> Iterator[Movie]:
    entries = json.loads(Path(path or catalog_path()).read_text(encoding="utf-8"))
    for entry in entries:
        slug = entry.get("slug")
        if not slug:
            continue
        imdb = entry.get("imdb_data") or {}
        # The catalog's own marker; imdb_kind is absent for the ~72% with no imdb_data.
        raw_title = entry.get("title") or ""
        is_series = ("· Series" in raw_title) or (imdb.get("imdb_kind") in
                                                 ("tv series", "tv miniseries", "episode"))
        title, season, episode, episode_title = parse_slug(slug, is_series)

        # imdb_title is clean when present; otherwise the slug beats clean_title,
        # which welds subtitles on ("Spider-ManAcross the Spider-Verse"). The slug
        # loses punctuation ("dead mans hand") but never fuses two words into a
        # token no search can match.
        if not is_series and imdb.get("imdb_title"):
            title = imdb["imdb_title"]

        year = None
        if imdb.get("imdb_year"):
            try:
                year = int(imdb["imdb_year"])
            except (TypeError, ValueError):
                year = None
        year = year or _year_from(slug, _SLUG_YEAR_RE) or _year_from(entry.get("url"), _URL_YEAR_RE)
        if not title or year is None:
            continue

        imdb_id_raw = imdb.get("imdb_id")
        yield Movie(slug=slug, title=str(title).strip(), year=year,
                    imdb_id=str(imdb_id_raw).lstrip("tt") if imdb_id_raw else None,
                    season=season, episode=episode, episode_title=episode_title)


def load_movies(path: Optional[Path] = None) -> list[Movie]:
    return list(iter_movies(path))
