"""Create character banks for all movies/shows in the catalog using TMDB data.

    python -m lfvqa.dataset.characters.fetch

Writes one ``<film>_characters.json`` per catalog entry to
``lfvqa.paths.CHARACTERS_DIR``. Needs ``TMDB_API_KEY`` in the environment or .env.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from lfvqa import paths
from lfvqa.dataset.subtitles.movies import Movie, load_movies

load_dotenv(paths.REPO_ROOT / ".env")

BASE_URL = "https://api.themoviedb.org/3"
OUTPUT_DIR = paths.CHARACTERS_DIR
DELAY = 0.1  # TMDB has a 40 req/s limit


def _api_key() -> str:
    """Read the key at call time, not import time.

    Importing this module must not require credentials: the corpus tooling
    imports it just to reach the film list.
    """
    try:
        return os.environ["TMDB_API_KEY"]
    except KeyError:
        raise SystemExit(
            "TMDB_API_KEY is not set. Put it in the repo-root .env "
            "(see .env.example) or export it before running.") from None


def _get(path: str, params: dict | None = None) -> dict:
    resp = requests.get(
        f"{BASE_URL}{path}",
        params={"api_key": _api_key(), **(params or {})},
        timeout=10,
    )
    time.sleep(DELAY)
    resp.raise_for_status()
    return resp.json()


def _find_by_imdb(imdb_id: str) -> tuple[str, int] | tuple[None, None]:
    """Return (media_type, tmdb_id) or (None, None).

    For TV episodes we return the parent show's ID so we get full series cast.
    the imdb_id returned is without the tt prefix which matches the catalog.
    """
    data = _get(f"/find/tt{imdb_id}", {"external_source": "imdb_id"})
    if data.get("movie_results"):
        return "movie", data["movie_results"][0]["id"]
    if data.get("tv_results"):
        return "tv", data["tv_results"][0]["id"]
    if data.get("tv_episode_results"):
        return "tv", data["tv_episode_results"][0]["show_id"]
    return None, None


def _find_by_title(movie: Movie) -> tuple[str, int] | tuple[None, None]:
    """Search TMDB by title and year when the catalog has no IMDb id.

    Some catalog rows carry no ``imdb_id`` — every TV episode entered by hand, in
    practice — and without one this stage reported ``no_imdb`` and moved on. That
    is a silent quality drop rather than a missing file: a film with no cast bank
    still *runs* the identify tiers, but ``identity.roster`` falls back to
    UPPERCASE screenplay speaker names and ``reference_faces`` returns nothing, so
    recognition becomes a memory test with no reference image and no actor name.
    The arm is then materially weaker than the same arm on every other film, and
    nothing in its output says so.

    TV first for an episode, since the series carries the recurring cast; the
    episode's own credits would give only who appears in that one hour.
    """
    kind = "tv" if movie.is_episode else "movie"
    data = _get(f"/search/{kind}", {"query": movie.title,
                                    "include_adult": "false"})
    results = data.get("results") or []
    if not results:
        return None, None
    # Prefer an exact year match: a search for a common title otherwise returns a
    # different production with the same name, and a wrong cast bank is worse than
    # none — it hands the identifier a roster of people who are not in this film.
    date_key = "first_air_date" if kind == "tv" else "release_date"
    for r in results:
        if str(r.get(date_key) or "")[:4] == str(movie.year):
            return kind, r["id"]
    return kind, results[0]["id"]


def _person(c: dict) -> dict:
    return {
        "character": c["character"],
        "actor": c["name"],
        "tmdb_person_id": c["id"],
        "image": f"https://image.tmdb.org/t/p/w185{c['profile_path']}" if c.get("profile_path") else None,
    }


def _get_cast(media_type: str, tmdb_id: int,
              season: int | None = None, episode: int | None = None) -> list[dict]:
    """The people on screen, billed first.

    For an **episode**, TMDB splits credits in two and the split matters. The
    series-level ``/tv/{id}/credits`` returns only the show's regulars, and on an
    anthology that is almost nobody: Poker Face returned exactly one person
    (Natasha Lyonne), so its character bank named one character, every face
    cluster in the episode had nothing to bind to, and identity was dead for that
    film. The episode's own guests — who are most of the cast of that hour — live
    in ``guest_stars`` on ``/tv/{id}/season/{s}/episode/{e}/credits``.

    Both are taken and combined, regulars first: a returning lead outranks a
    one-episode guest, which is the order the questions care about, and it is the
    order billing would have given anyway.
    """
    if media_type == "movie":
        return [_person(c) for c in _get(f"/movie/{tmdb_id}/credits").get("cast", [])]

    if season is not None and episode is not None:
        data = _get(f"/tv/{tmdb_id}/season/{season}/episode/{episode}/credits")
        rows = list(data.get("cast") or []) + list(data.get("guest_stars") or [])
        if rows:
            seen, out = set(), []
            for c in rows:
                if c["id"] in seen:          # a regular can also be listed a guest
                    continue
                seen.add(c["id"])
                out.append(_person(c))
            return out
        # An episode with no credits filed is a real TMDB state; fall through to
        # the series rather than returning nothing.

    return [_person(c) for c in _get(f"/tv/{tmdb_id}/credits").get("cast", [])]


def fetch_one(movie: Movie, output_dir: Path) -> str:
    out_path = output_dir / f"{movie.slug}_characters.json"
    if out_path.exists():
        print(f"[skip    ] {movie.slug}")
        return "skipped"

    found_by = "imdb"
    try:
        if movie.imdb_id:
            media_type, tmdb_id = _find_by_imdb(movie.imdb_id)
        else:
            media_type, tmdb_id = None, None
        if tmdb_id is None:
            media_type, tmdb_id = _find_by_title(movie)
            found_by = "title"
    except requests.HTTPError as e:
        print(f"[error   ] {movie.slug}  {e}")
        return "error"

    if tmdb_id is None:
        print(f"[no_match] {movie.slug}  ({movie.describe()})")
        return "no_match"

    try:
        cast = _get_cast(media_type, tmdb_id, movie.season, movie.episode)
    except requests.HTTPError as e:
        print(f"[error   ] {movie.slug}  {e}")
        return "error"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "slug": movie.slug,
                "title": movie.title,
                "year": movie.year,
                "imdb_id": movie.imdb_id,
                "tmdb_id": tmdb_id,
                "media_type": media_type,
                # How the show was located. A title match is a guess — the year
                # filter makes it a good one, not a certain one — so anything
                # reading this bank can tell a verified identification from an
                # inferred one instead of trusting both equally.
                "matched_by": found_by,
                "characters": cast,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[ok      ] {movie.slug}  ({len(cast)} cast members, by {found_by})")
    return "ok"


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Fetch cast data from TMDB for all movies in the catalog.")
    p.add_argument("--slug", action="append", default=None, help="Only fetch this slug (repeatable).")
    p.add_argument("--limit", type=int, default=None, help="Stop after N movies.")
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    movies = load_movies()

    if args.slug:
        wanted = set(args.slug)
        movies = [m for m in movies if m.slug in wanted]
    if args.limit:
        movies = movies[: args.limit]

    print(f"loaded {len(movies)} movies")
    counts: dict[str, int] = {}

    for movie in movies:
        outcome = fetch_one(movie, output_dir)
        counts[outcome] = counts.get(outcome, 0) + 1

    print("\ndone.  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
