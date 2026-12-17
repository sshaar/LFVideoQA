"""Stage 3b — fetch the cast photographs every name is ultimately bound to.

    lfvqa rosters                       # every film with questions in the corpus
    lfvqa rosters --film anora-2024
    lfvqa rosters --all                 # every film with a character bank
    lfvqa rosters --report              # what is on disk, per film

Writes ``data/rosters/<film>/<character>.jpg`` plus ``roster.json`` beside them.

``lfvqa characters.fetch`` writes the cast *list* — who is in the film, played by
whom, and a URL. This stage fetches what those URLs point at, because a URL is a
promise about a remote service and the pictures are the one input in this project
that cannot be regenerated from anything in the repo.

Why it exists as its own stage
------------------------------
``identity.bank`` already downloaded these, as a side effect of embedding them,
into node-local scratch. Two problems with that, and only the second is obvious.

The visible one: scratch is not backed up and this project has already lost a
cache to a node move.

The one that matters: TMDB's gallery for an actor **changes over time**. It is
ordered by vote, and votes move. A corpus rebuilt a year from now would embed a
different set of photographs, match faces slightly differently, and produce
numbers that no longer correspond to the ones on the results page — with nothing
anywhere recording that the reference set had changed. Keeping the pictures, and
a manifest saying which URL each came from, is what makes a face-matching result
reproducible rather than merely repeatable.

It is also cheap. 760 images over 26 films is 34MB, median 16KB each.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional, Sequence

from lfvqa import paths
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.identity import bank as bank_mod

log = get_logger(__name__)

#: Pictures per character: the billed headshot plus this many from the actor's
#: TMDB gallery. Matches ``identity.bank.GALLERY_IMAGES`` deliberately — this
#: stage exists to put on disk exactly what the bank will ask for, and fetching
#: fewer would leave the bank reaching for the network anyway.
GALLERY = bank_mod.GALLERY_IMAGES

#: Cast members fetched, in TMDB billing order. Same bound as the bank's, for
#: the same reason: past twenty the list is walk-ons whose photographs mostly add
#: chances to be wrong.
MAX_CAST = bank_mod.MAX_CAST


def films_with_questions() -> List[str]:
    """Every film the QA corpus asks a question about, sorted.

    The default target, because a reference photograph for a film nobody asks
    about is a download with no consumer.
    """
    src = paths.CLAIMS_DIR / "claims.jsonl"
    if not src.exists():
        return []
    films = set()
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                films.add(json.loads(line)["film_id"])
            except (ValueError, KeyError):
                continue
    return sorted(films)


def safe_name(character: str) -> str:
    """A filename for a character. ``/`` is the only character that can break one."""
    return character.replace("/", "_")


def fetch_film(film: str, *, gallery: int = GALLERY,
               key: Optional[str] = None) -> Dict[str, object]:
    """Download one film's roster. Returns a manifest dict (also written to disk).

    Idempotent: ``bank.download`` skips a file already on disk, so re-running
    costs one TMDB gallery call per character and nothing else. Re-running is the
    normal response to a partial fetch.
    """
    rows = bank_mod.cast(film)
    dest = paths.headshots_dir(film)
    if not rows:
        log.warning("%s: no character bank at %s — run `lfvqa characters.fetch` "
                    "first; there is nothing to fetch pictures from",
                    film, paths.character_bank(film).name)
        return {"film": film, "characters": [], "images": 0,
                "error": "no character bank"}

    entries: List[Dict[str, object]] = []
    n_images = 0
    for row in rows[:MAX_CAST]:
        character = (row.get("character") or "").strip()
        if not character:
            continue
        actor = (row.get("actor") or "").strip()
        safe = safe_name(character)

        urls: List[tuple] = []
        if row.get("image"):
            urls.append((bank_mod.at_width(row["image"]), "headshot"))
        if key and gallery and row.get("tmdb_person_id"):
            have = {u for u, _ in urls}
            urls += [(u, "gallery") for u in
                     bank_mod.gallery_urls(int(row["tmdb_person_id"]), key, gallery + 1)
                     if u not in have][:gallery]

        files: List[Dict[str, str]] = []
        for i, (url, kind) in enumerate(urls):
            # Same naming the bank uses, so a bank built before this stage
            # existed finds its own files rather than re-downloading them.
            name = f"{safe}.jpg" if kind == "headshot" else f"{safe}.{i}.jpg"
            path = bank_mod.download(url, dest / name)
            if path is None:
                continue
            files.append({"file": name, "kind": kind, "url": url,
                          "bytes": path.stat().st_size})
            n_images += 1

        entries.append({"character": character, "actor": actor,
                        "tmdb_person_id": row.get("tmdb_person_id"),
                        "images": files})

    manifest = {
        "film": film,
        "source": "TMDB",
        "max_cast": MAX_CAST,
        "gallery_per_character": gallery if key else 0,
        "characters": entries,
        "images": n_images,
        "without_a_picture": [e["character"] for e in entries if not e["images"]],
    }
    out = paths.roster_manifest(film)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    return manifest


def report(films: Sequence[str]) -> None:
    """What is on disk, per film."""
    print(f"\n{'film':<44} {'cast':>5} {'images':>7} {'MB':>6}  no picture")
    total_i = total_b = 0
    for film in films:
        man = paths.roster_manifest(film)
        if not man.exists():
            print(f"{film:<44} {'-':>5} {'-':>7} {'-':>6}  not fetched")
            continue
        m = json.loads(man.read_text(encoding="utf-8"))
        by = sum(i["bytes"] for c in m["characters"] for i in c["images"])
        total_i += m["images"]
        total_b += by
        missing = m["without_a_picture"]
        note = "" if not missing else f"{len(missing)}: " + ", ".join(missing[:3])
        print(f"{film:<44} {len(m['characters']):>5} {m['images']:>7} "
              f"{by/1e6:>6.1f}  {note}")
    print(f"\n{'total':<44} {'':>5} {total_i:>7} {total_b/1e6:>6.1f}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="lfvqa rosters",
        description="Download the cast photographs the character banks point at.")
    p.add_argument("--film", nargs="+", help="Film slug(s).")
    p.add_argument("--all", action="store_true",
                   help="Every film with a character bank, not just those with questions.")
    p.add_argument("--gallery", type=int, default=GALLERY,
                   help=f"Extra photographs per character. Default: {GALLERY}. "
                        "0 fetches the billed headshot only (no TMDB key needed).")
    p.add_argument("--report", action="store_true", help="Print what is on disk; fetch nothing.")
    args = p.parse_args(argv)
    setup_logging("rosters")

    if args.film:
        films = list(args.film)
    elif args.all:
        films = sorted(f.name.replace("_characters.json", "")
                       for f in paths.CHARACTERS_DIR.glob("*_characters.json"))
    else:
        films = films_with_questions()
        if not films:
            print("no QA corpus at data/qa/claims/ — pass --film or --all",
                  file=sys.stderr)
            return 2

    if args.report:
        report(films)
        return 0

    key = bank_mod.tmdb_key() if args.gallery else None
    if args.gallery and not key:
        # Not fatal: the billed headshot is the one picture every character has,
        # and a bank built on it works. Loud, because a roster fetched without a
        # key is a sixth the size and nothing downstream can tell why.
        log.warning("TMDB_API_KEY is not set, so each character gets its billed "
                    "headshot only instead of up to %d pictures. Set it and "
                    "re-run to fill the galleries in.", 1 + args.gallery)

    log.info("fetching rosters for %d film(s) -> %s", len(films), paths.ROSTERS_DIR)
    total = failed = 0
    for i, film in enumerate(films, start=1):
        m = fetch_film(film, gallery=args.gallery, key=key)
        if m.get("error"):
            failed += 1
            continue
        total += m["images"]
        gaps = m["without_a_picture"]
        log.info("[%d/%d] %s: %d picture(s) over %d character(s)%s", i, len(films),
                 film, m["images"], len(m["characters"]),
                 f"; no picture for {len(gaps)}" if gaps else "")
    log.info("done: %d picture(s), %d film(s)%s", total, len(films) - failed,
             f", {failed} with no character bank" if failed else "")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
