"""Does an OpenSubtitles search result actually correspond to the title we asked for?

This is the check whose absence produced the wrong-film downloads in
``data/subtitles/``: the downloader searched, took the first non-hearing-impaired
result, and saved it **without ever confirming it was the right title**. Combined
with a catalog whose ``clean_title`` welds subtitles together (see ``movies.py``),
that saved a Tom & Jerry cartoon as ``baby-reindeer-104`` and a Pearl Harbor
documentary as ``severance-210``.

Every result carries ``attributes.feature_details``; verifying against it turns a
silent wrong answer into an honest ``no_match``. Pure functions, no network — the
logic is unit-tested without API access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .movies import Movie

_WORD = re.compile(r"[a-z0-9]+")

#: Ignored when comparing titles: release-name noise and articles that the two
#: sides disagree about ("The Holdovers" vs "Holdovers").
_NOISE = {"the", "a", "an", "of", "and"}


def _tokens(text: Optional[str]) -> set[str]:
    """Title words, apostrophes folded away.

    The fold matters: a slug drops apostrophes ("the-handmaids-tale") while the real
    title keeps them ("The Handmaid's Tale"), and tokenizing the latter naively
    yields "handmaid"+"s", which never matches "handmaids". Without this, verifying
    the-handmaids-tale-410 *rejected the correct file* at 50% overlap.
    """
    if not text:
        return set()
    text = text.lower().replace("'", "").replace("’", "")
    return {w for w in _WORD.findall(text) if w not in _NOISE}


def title_overlap(expected: str, actual: Optional[str]) -> float:
    """Fraction of the expected title's words present in ``actual`` (0-1)."""
    want = _tokens(expected)
    if not want:
        return 0.0
    return len(want & _tokens(actual)) / len(want)


@dataclass
class Verdict:
    ok: bool
    reason: str


def verify_result(movie: Movie, result: Dict[str, Any],
                  min_title_overlap: float = 0.6,
                  year_tolerance: int = 1) -> Verdict:
    """Confirm a single /subtitles result really is ``movie``.

    Precedence: an imdb_id match settles it outright. Otherwise the feature's own
    metadata must agree — for an episode that means season *and* episode number, so
    ``nobody-wants-this-101-pilot`` can no longer be satisfied by S01E04.
    """
    attrs = result.get("attributes") or {}
    feature = attrs.get("feature_details") or {}

    if movie.imdb_id:
        got = feature.get("imdb_id")
        if got and str(got).lstrip("tt") == str(movie.imdb_id).lstrip("tt"):
            return Verdict(True, "imdb_id match")
        if got:
            return Verdict(False, f"imdb_id mismatch: want {movie.imdb_id}, got {got}")

    feature_type = (feature.get("feature_type") or "").lower()

    if movie.is_episode:
        if feature_type and feature_type != "episode":
            return Verdict(False, f"want an episode, got feature_type={feature_type!r}")
        season, episode = feature.get("season_number"), feature.get("episode_number")
        if season is None or episode is None:
            return Verdict(False, "result carries no season/episode numbers")
        if int(season) != movie.season or int(episode) != movie.episode:
            return Verdict(False, f"want S{movie.season:02d}E{movie.episode:02d}, "
                                  f"got S{int(season):02d}E{int(episode):02d}")
        # parent_title is the series; title is the episode name.
        series = feature.get("parent_title") or feature.get("title")
        overlap = title_overlap(movie.title, series)
        if overlap < min_title_overlap:
            return Verdict(False, f"series title mismatch: want {movie.title!r}, "
                                  f"got {series!r} (overlap {overlap:.2f})")
        return Verdict(True, f"S{movie.season:02d}E{movie.episode:02d} + series match")

    if feature_type == "episode":
        return Verdict(False, "want a film, got an episode")
    name = feature.get("movie_name") or feature.get("title")
    overlap = title_overlap(movie.title, name)
    if overlap < min_title_overlap:
        return Verdict(False, f"title mismatch: want {movie.title!r}, got {name!r} "
                              f"(overlap {overlap:.2f})")
    year = feature.get("year")
    if year:
        try:
            if abs(int(year) - movie.year) > year_tolerance:
                return Verdict(False, f"year mismatch: want {movie.year}, got {year}")
        except (TypeError, ValueError):
            pass
    return Verdict(True, f"title match (overlap {overlap:.2f})")


def pick_best(movie: Movie, results: list[Dict[str, Any]]
              ) -> tuple[Optional[Dict[str, Any]], str]:
    """First *verified* result, preferring non-hearing-impaired. Never guesses.

    Returns (result, reason). A None result means nothing verified — which is the
    correct outcome for a bad query, and the whole point of this module: refusing
    beats saving the wrong film, because a wrong subtitle is silently wrong
    forever while a missing one is merely missing.
    """
    rejected = []
    for prefer_clean in (True, False):
        for result in results:
            attrs = result.get("attributes") or {}
            if prefer_clean and attrs.get("hearing_impaired"):
                continue
            verdict = verify_result(movie, result)
            if verdict.ok:
                return result, verdict.reason
            if prefer_clean:
                rejected.append(verdict.reason)
    if not results:
        return None, "no results"
    return None, f"no result verified ({len(results)} checked; first: {rejected[0] if rejected else 'n/a'})"
