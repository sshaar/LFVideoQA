"""Download English subtitles from OpenSubtitles for the scripts catalog.

    lfvqa subtitles.download --dry-run --limit 20        # search only, no quota spent
    lfvqa subtitles.download --slug sinners-2025
    lfvqa subtitles.download --refetch-unverified        # re-fetch what verify.py flagged

Needs ``OPENSUBTITLES_API_KEY`` / ``_USERNAME`` / ``_PASSWORD`` in the environment
or a local ``.env``.

**Every result is verified against the requested title before it is saved**
(``match.verify_result``). The earlier version searched, took the first
non-hearing-impaired hit and wrote it to disk unchecked; combined with a catalog
that welds subtitles into ``clean_title`` (see ``movies.py``) that silently saved a
Tom & Jerry cartoon as ``baby-reindeer-104`` and a Pearl Harbor documentary as
``severance-210``. 172 of 550 downloads took that unverified path and ~79% of the
checkable ones are wrong. A refusal is recoverable; a wrong file is not, because
nothing downstream can tell it apart from a real one.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv
from .match import pick_best
from .movies import Movie, load_movies

from lfvqa import paths

load_dotenv()
BASE_URL = "https://api.opensubtitles.com/api/v1"
OUTPUT_DIR = paths.SUBTITLES_DIR
USER_AGENT = "character-centric-summarization/1.0"

#: manifest schema version — bumped when the fields below change so verify.py can
#: tell a verified download from a legacy unverified one.
MANIFEST_VERSION = 2


def _api_key() -> str:
    key = os.environ.get("OPENSUBTITLES_API_KEY")
    if not key:
        raise SystemExit("OPENSUBTITLES_API_KEY is not set (put it in .env)")
    return key.strip()


def login() -> str:
    resp = requests.post(
        f"{BASE_URL}/login",
        headers={"Api-Key": _api_key(), "Content-Type": "application/json",
                 "User-Agent": USER_AGENT},
        json={"username": os.environ["OPENSUBTITLES_USERNAME"].strip(),
              "password": os.environ["OPENSUBTITLES_PASSWORD"].strip()},
        timeout=10)
    resp.raise_for_status()
    return resp.json()["token"]


def headers(token: str) -> dict:
    return {"Api-Key": _api_key(), "Authorization": f"Bearer {token}",
            "Content-Type": "application/json", "User-Agent": USER_AGENT}


def search(token: str, movie: Movie, use_year: bool = True) -> list:
    """Query /subtitles as precisely as the catalog allows.

    Precision ladder: imdb_id > (series query + season + episode) > title+year.
    The bottom rung is a guess, which is exactly why every result is verified
    afterwards rather than trusted.

    ``use_year=False`` drops the year filter for a second attempt. OpenSubtitles'
    year often disagrees with the catalog's — it files *Spider-Man: Across the
    Spider-Verse* under 2022 where the catalog says 2023 — and as a hard filter that
    hides the correct film behind 50 unrelated ones. Verification still checks the
    year (±1), so relaxing the *search* costs nothing.
    """
    params: Dict[str, Any] = {"languages": "en", "order_by": "download_count"}
    if movie.imdb_id:
        params["imdb_id"] = movie.imdb_id
    elif movie.is_episode:
        # Never send the welded clean_title. The series name + explicit season and
        # episode numbers are what make an episode lookup unambiguous.
        params["query"] = movie.title
        params["season_number"] = movie.season
        params["episode_number"] = movie.episode
    else:
        params["query"] = movie.title
        if use_year:
            params["year"] = movie.year
    try:
        resp = requests.get(f"{BASE_URL}/subtitles", headers=headers(token),
                            params=params, timeout=10)
        resp.raise_for_status()
        return resp.json().get("data", [])
    finally:
        time.sleep(1)


def get_download_link(token: str, file_id: int) -> tuple[str, int]:
    def make_request():
        resp = requests.post(f"{BASE_URL}/download", headers=headers(token),
                             json={"file_id": file_id}, timeout=10)
        time.sleep(1)
        return resp

    resp = make_request()
    if resp.status_code == 429:
        time.sleep(int(resp.headers.get("Retry-After", 60)))
        resp = make_request()
    resp.raise_for_status()
    data = resp.json()
    return data["link"], data["remaining"]


def download_one(token: str, movie: Movie, output_dir: Path, dry_run: bool = False,
                 force: bool = False) -> tuple[str, int]:
    slug_dir = output_dir / movie.slug
    srt_path = slug_dir / f"{movie.slug}.en.srt"

    if srt_path.exists() and not force:
        print(f"[skip    ] {movie.slug}")
        return "skipped", -1

    results = search(token, movie)
    best, reason = pick_best(movie, results)

    if best is None and not movie.imdb_id and not movie.is_episode:
        # The year filter can hide the right film (their year vs the catalog's);
        # retry without it before giving up. Verification is unchanged, so this
        # widens the net without loosening the standard.
        results = search(token, movie, use_year=False)
        best, reason = pick_best(movie, results)
        if best is not None:
            reason += " (year filter relaxed)"

    if best is None:
        # Refusing is the point: no file beats the wrong file.
        print(f"[no_match] {movie.slug}  ({movie.describe()}) — {reason}")
        return "no_match", -1

    attrs = best["attributes"]
    feature = attrs.get("feature_details") or {}
    file_id = attrs["files"][0]["file_id"]

    if dry_run:
        print(f"[dry_run ] {movie.slug} -> file_id={file_id} release={attrs.get('release')!r} "
              f"[{reason}]")
        return "dry_run", -1

    link, remaining = get_download_link(token, file_id)
    srt_bytes = requests.get(link, timeout=30).content

    slug_dir.mkdir(parents=True, exist_ok=True)
    srt_path.write_bytes(srt_bytes)
    (slug_dir / "manifest.json").write_text(json.dumps({
        "manifest_version": MANIFEST_VERSION,
        "file_id": file_id,
        "download_count": attrs.get("download_count"),
        "release": attrs.get("release"),
        "hearing_impaired": attrs.get("hearing_impaired"),
        # Provenance: what we asked for, what we got, and why we accepted it — so a
        # bad file can be diagnosed later without re-querying the API.
        "requested": {"slug": movie.slug, "title": movie.title, "year": movie.year,
                      "imdb_id": movie.imdb_id, "season": movie.season,
                      "episode": movie.episode},
        "matched": {"imdb_id": feature.get("imdb_id"),
                    "parent_imdb_id": feature.get("parent_imdb_id"),
                    "title": feature.get("title"),
                    "parent_title": feature.get("parent_title"),
                    "movie_name": feature.get("movie_name"),
                    "year": feature.get("year"),
                    "feature_type": feature.get("feature_type"),
                    "season_number": feature.get("season_number"),
                    "episode_number": feature.get("episode_number")},
        "verified": True,
        "verify_reason": reason,
    }, indent=2))

    print(f"[ok      ] {movie.slug}  [{reason}]  (remaining={remaining})")
    return "downloaded", remaining


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--slug", action="append", default=None, help="only this slug (repeatable)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--dry-run", action="store_true",
                   help="search + verify only, do not download (preserves quota)")
    p.add_argument("--imdb-only", action="store_true",
                   help="only entries that already have an imdb_id (most precise)")
    p.add_argument("--episodes-only", action="store_true", help="only TV episodes")
    p.add_argument("--force", action="store_true", help="re-download even if the .srt exists")
    p.add_argument("--refetch-unverified", action="store_true",
                   help="re-download the slugs verify.py flagged 'broken' (implies --force)")
    p.add_argument("--include-suspect", action="store_true",
                   help="with --refetch-unverified, also re-fetch 'suspect' slugs. Off by "
                        "default: most suspects are correct files that score low for "
                        "legitimate reasons (translations, rewritten cuts), so re-fetching "
                        "them spends download quota to replace files we already have.")
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    movies = load_movies()

    if args.refetch_unverified:
        report = output_dir / "verification_report.json"
        if not report.exists():
            raise SystemExit(f"{report} not found — run: lfvqa subtitles.verify")
        wanted = {"broken", "suspect"} if args.include_suspect else {"broken"}
        flagged = {r["slug"] for r in json.loads(report.read_text())["films"]
                   if r["verdict"] in wanted}
        movies = [m for m in movies if m.slug in flagged]
        args.force = True
        print(f"re-fetching {len(movies)} slug(s) verify.py flagged "
              f"{'/'.join(sorted(wanted))}")

    if args.slug:
        wanted = set(args.slug)
        movies = [m for m in movies if m.slug in wanted]
    if args.imdb_only:
        movies = [m for m in movies if m.imdb_id]
    if args.episodes_only:
        movies = [m for m in movies if m.is_episode]
    movies = sorted(movies, key=lambda m: m.year, reverse=True)
    if args.limit:
        movies = movies[: args.limit]

    print(f"loaded {len(movies)} titles")
    token = login()
    counts: Dict[str, int] = {}

    for movie in movies:
        outcome, remaining = download_one(token, movie, output_dir,
                                          dry_run=args.dry_run, force=args.force)
        counts[outcome] = counts.get(outcome, 0) + 1
        if outcome == "downloaded" and remaining == 0:
            print("quota exhausted — run again tomorrow")
            break

    summary = "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"done.  {summary}")
    if counts.get("no_match"):
        print(f"\n{counts['no_match']} title(s) had no verifiable match. That is a refusal, "
              f"not a failure — the old code would have saved a wrong file for these.")


if __name__ == "__main__":
    main()
