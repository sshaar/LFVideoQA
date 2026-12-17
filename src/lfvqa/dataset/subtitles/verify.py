"""Audit downloaded subtitles: is each .srt actually the film it claims to be?

    lfvqa subtitles.verify                       # audit all, write data/subtitles/verification_report.json
    lfvqa subtitles.verify --slug sinners-2025
    lfvqa subtitles.verify --broken-only

Offline — no API key, no network. Then:

    lfvqa subtitles.download --refetch-unverified

Why this exists: ``download.py`` used to save the first search hit without checking
it was the right title, and the catalog it searched with welds subtitles into
``clean_title`` (see ``movies.py``). The result is wrong films sitting in
``output/`` under correct-looking names — a Tom & Jerry cartoon as
``baby-reindeer-104``, a Pearl Harbor documentary as ``severance-210``. Nothing
downstream can tell those from real subtitles, so they must be found here.

Evidence, strongest first:

1. **script_4gram** — fraction of the screenplay's distinctive 4-word phrases that
   appear in the .srt. Decisive but only available for the 116 films that also have
   a parsed screenplay. A wrong film shares almost none; a real one shares many even
   when the shooting script drifts from the final cut.
2. **release_match** — does the release string name the expected title? Catches the
   egregious cases ("012 - Baby Puss") for films with no script, but many release
   strings carry no title at all ("1080p.AMZN.WEB-DL...") and are inconclusive.
3. **provenance** — how the file was fetched. A v2 manifest was verified at download
   time. A legacy manifest means the unverified path; within that, a catalog
   ``imdb_id`` still made the *search* precise, while a title-only search is a guess
   — and every known-bad file came from a title-only search.

Deliberately conservative: **low overlap alone never earns "broken"**, because three
different things score low. Translated films (the subtitles and the script are
independent English translations) sit at 5-9%. Near-dialogue-free films have no
signal at all. And a heavily rewritten film scores low while being perfectly correct
— ``ricky-stanicky-2024`` shares 1.8% of its script's 4-grams yet the SRT and the
script are plainly the same scene ("I'm a dog, but not just a dog" vs "Not just a
dog. A dog with a boner"). Only low overlap *plus* a title-only search earns
"broken"; a precise imdb_id lookup caps the verdict at "suspect".
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from .match import title_overlap
from .movies import Movie, load_movies

from lfvqa import paths

HERE = Path(__file__).resolve()
CODE_REPO = HERE.parents[2]
OUTPUT_DIR = paths.SUBTITLES_DIR
SCRIPTS_DIR = paths.SCRIPTS_DIR

_TAG = re.compile(r"<[^>]+>")
_TIMECODE = re.compile(r"[\d:,]+\s*-->\s*[\d:,]+")
_WORD = re.compile(r"[a-z0-9]+")

#: Scene release names are ``Title.Year.Quality.Source.Codec-GROUP`` or
#: ``Series.SxxExx.Source...``. Everything before the first year / resolution /
#: episode marker is the title the file actually claims to be.
_RELEASE_STOP = re.compile(r"^(19\d\d|20\d\d|\d{3,4}p|s\d{1,2}e\d{1,3}|web|webrip|bluray|"
                           r"brrip|hdtv|hdcam|dvdrip|remux|repack|internal|proper|extended)$")
_RELEASE_SE = re.compile(r"s(\d{1,2})[\s._-]?e(\d{1,3})", re.I)

NGRAM = 4

# Calibrated against the known-bad set (wrong-film downloads score ~0.00-0.02) and
# the known-good set. Between the two thresholds is genuinely ambiguous and is
# reported as "suspect" for a human to judge rather than silently binned.
BROKEN_BELOW = 0.03
OK_ABOVE = 0.10
RELEASE_MATCH_MIN = 0.6


def _words(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def _ngrams(words: List[str], n: int = NGRAM) -> Set[str]:
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def release_title(release: str, expected: str = "") -> str:
    """The title a release string claims, or "" when it names none.

    ``Christmas.Full.of.Grace.2022.1080p...`` -> "christmas full of grace";
    ``720p.AMZN.WEB-DL.DDP5.1-FLUX`` -> "" (pure encoding noise, tells us nothing).
    The distinction matters: a release naming a *different* title is evidence of a
    wrong download, while one naming no title at all is merely uninformative.

    ``expected`` guards against titles that legitimately contain a delimiter-shaped
    token: ``Argentina.1985.2022.SPANISH.WEBRip`` is the film *Argentina, 1985* from
    2022, and stopping at the first year would read it as "argentina" and condemn a
    perfectly good file.
    """
    keep = {w for w in _WORD.findall(expected.lower())}
    words: List[str] = []
    for token in _WORD.findall(release.lower()):
        if _RELEASE_STOP.match(token) and token not in keep:
            break
        words.append(token)
    return " ".join(words)


def release_episode(release: str) -> Optional[tuple[int, int]]:
    """(season, episode) if the release names one — catches right-series/wrong-episode."""
    match = _RELEASE_SE.search(release or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def srt_words(path: Path) -> List[str]:
    """Spoken words only — no cue indices, no timecodes, no markup.

    The bare cue index must go line-by-line, not by regex over the whole file: it is
    just an integer on its own line, and leaving it in injects a stray token between
    every cue, breaking every n-gram that spans a cue boundary and understating the
    overlap of files that are perfectly fine.
    """
    words: List[str] = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if not line or line.isdigit() or _TIMECODE.search(line):
            continue
        words.extend(_words(_TAG.sub(" ", line)))
    return words


def script_dialogue_words(film_id: str) -> Optional[List[str]]:
    base = SCRIPTS_DIR / film_id
    if not base.is_dir():
        return None
    for model_dir in sorted(base.iterdir()):
        path = model_dir / "screenplay_resolved.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        out: List[str] = []
        for scene in data.get("scenes", []):
            for event in scene.get("events", []):
                if event.get("type") == "dialogue" and event.get("text"):
                    out.extend(_words(event["text"]))
        return out or None
    return None


@dataclass
class Result:
    slug: str
    verdict: str                       # ok | suspect | broken | unverifiable
    reason: str
    script_4gram: Optional[float] = None
    release_match: Optional[float] = None
    provenance: str = "legacy"         # verified | legacy | no-manifest
    release: str = ""
    expected: str = ""

    def row(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def verify_film(movie: Movie, output_dir: Path = OUTPUT_DIR) -> Optional[Result]:
    srt = output_dir / movie.slug / f"{movie.slug}.en.srt"
    if not srt.exists():
        return None

    manifest_path = output_dir / movie.slug / "manifest.json"
    manifest = {}
    provenance = "no-manifest"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
            provenance = "verified" if manifest.get("verified") else "legacy"
        except Exception:
            provenance = "no-manifest"

    release = manifest.get("release") or ""
    rel_match = title_overlap(movie.title, release) if release else None

    sub_words = srt_words(srt)
    script_words = script_dialogue_words(movie.slug)
    overlap: Optional[float] = None
    if script_words and len(script_words) >= NGRAM * 5 and len(sub_words) >= NGRAM * 5:
        script_ngrams = _ngrams(script_words)
        if script_ngrams:
            overlap = len(script_ngrams & _ngrams(sub_words)) / len(script_ngrams)

    result = Result(slug=movie.slug, verdict="unverifiable", reason="",
                    script_4gram=None if overlap is None else round(overlap, 4),
                    release_match=None if rel_match is None else round(rel_match, 3),
                    provenance=provenance, release=release[:60],
                    expected=movie.describe())

    if provenance == "verified":
        if overlap is not None and overlap < BROKEN_BELOW:
            # The subtitle was confirmed against imdb_id/parent_title/SxxExx at
            # download time, so it is the *script* that disagrees — a different
            # episode or a very different draft. Reported separately because the fix
            # is on the other side of the pipeline; re-downloading would change
            # nothing. baby-reindeer-104 is the live example.
            result.verdict = "script-mismatch"
            result.reason = (f"subtitle verified against the API, but shares only "
                             f"{overlap:.1%} of this film's script 4-grams — suspect the "
                             f"screenplay, not the subtitle")
            return result
        result.verdict, result.reason = "ok", "verified at download time"
        return result

    # A legacy file fetched by imdb_id still had a precise *search*; only a
    # title-only search could have landed on a different title entirely.
    precise = movie.imdb_id is not None
    result.provenance = "legacy imdb_id" if precise else "legacy title-search"

    # The release string can be decisive on its own, and reaches the ~283 films with
    # no screenplay to compare against.
    claimed = release_title(release, movie.title)
    got_se = release_episode(release)
    if movie.is_episode and got_se and not precise:
        if got_se != (movie.season, movie.episode):
            result.verdict = "broken"
            result.reason = (f"release names S{got_se[0]:02d}E{got_se[1]:02d}, "
                             f"wanted S{movie.season:02d}E{movie.episode:02d}")
            return result
    if claimed and not precise:
        overlap_rel = title_overlap(movie.title, claimed)
        if overlap_rel < RELEASE_MATCH_MIN and (overlap is None or overlap < OK_ABOVE):
            result.verdict = "broken"
            result.reason = (f"release names {claimed!r}, not {movie.title!r} "
                             f"(overlap {overlap_rel:.0%})")
            return result

    if overlap is not None:
        if overlap >= OK_ABOVE:
            result.verdict = "ok"
            result.reason = f"shares {overlap:.1%} of the script's 4-grams"
        elif overlap < BROKEN_BELOW and not precise:
            result.verdict = "broken"
            result.reason = (f"title-only search and shares just {overlap:.1%} of the "
                             f"script's 4-grams — almost certainly a different title")
        elif precise:
            result.verdict = "suspect"
            result.reason = (f"shares {overlap:.1%} of the script's 4-grams, but the search "
                             f"was by imdb_id — likely a rewritten cut or a translation, "
                             f"not the wrong film")
        else:
            result.verdict = "suspect"
            result.reason = (f"shares {overlap:.1%} of the script's 4-grams — low, but a "
                             f"translated or near-dialogue-free film scores low legitimately")
        return result

    # No script to check against: fall back to the release string.
    if rel_match is not None and rel_match >= RELEASE_MATCH_MIN:
        result.verdict = "ok"
        result.reason = f"release names the expected title ({rel_match:.0%} of its words)"
    elif rel_match is not None and rel_match == 0.0 and release:
        result.verdict = "suspect"
        result.reason = f"release {release[:40]!r} shares no word with {movie.title!r}"
    else:
        result.verdict = "unverifiable"
        result.reason = "no screenplay to compare against and the release names no title"
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--slug", action="append", default=None)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--broken-only", action="store_true")
    p.add_argument("--report", type=Path, default=None,
                   help="default: <output-dir>/verification_report.json")
    args = p.parse_args()

    movies = load_movies()
    if args.slug:
        wanted = set(args.slug)
        movies = [m for m in movies if m.slug in wanted]

    results: List[Result] = []
    for movie in movies:
        res = verify_film(movie, args.output_dir)
        if res:
            results.append(res)

    order = {"broken": 0, "script-mismatch": 1, "suspect": 2, "unverifiable": 3, "ok": 4}
    results.sort(key=lambda r: (order[r.verdict], r.script_4gram if r.script_4gram is not None else 9))

    shown = [r for r in results if r.verdict == "broken"] if args.broken_only else results
    for r in shown:
        if r.verdict == "ok" and not args.slug and not args.broken_only:
            continue
        gram = "  n/a" if r.script_4gram is None else f"{r.script_4gram:5.1%}"
        print(f"[{r.verdict:12s}] {r.slug[:44]:46s} 4gram={gram}  {r.reason}")

    counts: Dict[str, int] = {}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f"  (of {len(results)})")

    report = args.report or (args.output_dir / "verification_report.json")
    report.write_text(json.dumps({
        "thresholds": {"broken_below": BROKEN_BELOW, "ok_above": OK_ABOVE, "ngram": NGRAM},
        "counts": counts,
        "films": [r.row() for r in results],
    }, indent=2))
    print(f"wrote {report}")
    if counts.get("broken") or counts.get("suspect"):
        print("re-fetch them with: lfvqa subtitles.download --refetch-unverified")


if __name__ == "__main__":
    main()
