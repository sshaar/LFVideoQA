"""Build a film's Tier-0 index (REFACTOR_PLAN Phase 2).

    python -m lfvqa.dataset.align.build_index --film sinners-2025
    python -m lfvqa.dataset.align.build_index --all --limit 20

Writes ``$LFVQA_INDEX_DIR/<film_id>/`` (default ``data/index/<film_id>/``):

    manifest.json   counts, alignment quality, index_version, source digests
    cues.json       timed subtitle cues + back-propagated speaker_idx
    scenes.json     scene spans (anchored or interpolated) + summary + presence
    speakers.json   speaker_idx table + as-of-t name bindings

``index_version`` digests the source files *and* BUILDER_VERSION, and reaches the
tool cache key via the service registry (REFACTOR_PLAN D7), so rebuilding an index
or changing this builder invalidates stale observations automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa.common.logging import get_logger
from lfvqa.paths import DEFAULT_ASSET_MODEL, INDEX_DIR
from lfvqa.dataset.align import align as align_mod
from lfvqa.dataset.align import sources
from lfvqa.dataset.align.srt import normalize, parse_srt

log = get_logger("lfvqa.dataset.align")

# Bump when the build logic changes in a way that alters observations. Feeds
# index_version, so a bump invalidates every cached Tier-0 observation.
BUILDER_VERSION = "tier0-1"

UNKNOWN_SPEAKER = -1

# Leading articles are stripped before a roster name is treated as a spoken form
# ("The Chows" -> "Chows").
_ARTICLES = {"the", "a", "an"}

# A roster entry containing one of these (or a digit) is a *descriptive role label*
# the script invented ("FIGURE WITH RED EYES", "GAMBLER 2"), not a name anyone says.
# Such labels are matched only as a whole phrase and never split into words —
# splitting them is what once made "FIGURE WITH RED EYES" match the word "with" in
# "born with the gift of making music so true" and report the character as named
# aloud 37s into the film.
_FUNCTION_WORDS = {"with", "of", "and", "in", "on", "at", "for", "to", "from",
                   "by", "who", "that", "her", "his", "their", "no", "not"}


def _digest(paths: List[Path]) -> str:
    """Content digest of the source assets — the basis of index_version."""
    sha = hashlib.sha1(BUILDER_VERSION.encode())
    for path in sorted(paths):
        sha.update(path.name.encode())
        sha.update(hashlib.sha1(path.read_bytes()).digest())
    return sha.hexdigest()[:12]


def _canonicalize(name: str, alias_map: Dict[str, str]) -> str:
    if not name:
        return ""
    return alias_map.get(name.strip().upper(), name.strip())


def _naming_table(cues, characters: List[str], alias_map: Dict[str, str],
                  roster: Dict[str, List[str]]) -> Dict[str, Optional[float]]:
    """Earliest time each character is *named aloud* (Decision 3, as-of-t binding).

    ``identify_speaker`` must not reveal a name the film has not yet spoken —
    that is the difference between a grounded identity tool and an oracle, and it
    matters for ToM questions where "who knew what when" is the answer. A
    character never named aloud maps to ``None`` and stays anonymous forever.

    Known limitation: descriptive collective labels whose words are ordinary nouns
    ("TWO SPIRITS", "A Past Ancestor") still bind early off unrelated narration
    ("conjuring spirits from the past and the future"). Frequency or stopword
    filters cannot fix this in general because real names collide with common words
    — sinners-2025's lead is called *Smoke*. These labels are non-speaking, so
    ``identify_speaker`` is never meaningfully asked about them; named leads bind
    correctly. Revisit if error analysis shows identity failures.
    """
    surface: Dict[str, List[str]] = {}
    for canonical in characters:
        forms = {canonical}
        forms.update(roster.get(canonical, []))
        forms.update(alias for alias, target in alias_map.items() if target == canonical)
        spoken: set[str] = set()
        for form in forms:
            words = [w for w in normalize(form).split() if w]
            while words and words[0] in _ARTICLES:
                words = words[1:]
            if not words:
                continue
            spoken.add(" ".join(words))
            # Split into single words only for real names — "DELTA SLIM" -> "SLIM" is
            # how films address people, but a role label must stay a whole phrase.
            if any(w in _FUNCTION_WORDS or any(ch.isdigit() for ch in w) for w in words):
                continue
            spoken.update(w for w in words if len(w) > 2 and w not in _FUNCTION_WORDS)
        cleaned = sorted((f for f in spoken if f), key=len, reverse=True)
        if cleaned:
            surface[canonical] = cleaned

    patterns = {name: re.compile(r"\b(?:%s)\b" % "|".join(re.escape(f) for f in forms))
                for name, forms in surface.items() if forms}
    first: Dict[str, Optional[float]] = {name: None for name in surface}
    for cue in cues:
        if not cue.norm:
            continue
        for name, pattern in patterns.items():
            if first[name] is None and pattern.search(cue.norm):
                first[name] = round(cue.t, 3)
    return first


def build_film(film_id: str, model: str = DEFAULT_ASSET_MODEL,
               out_root: Path = INDEX_DIR) -> dict:
    """Build and write one film's index. Returns the manifest."""
    srt = sources.srt_path(film_id)
    cues = parse_srt(srt)
    if not cues:
        raise ValueError(f"{film_id}: subtitle file parsed to zero cues")
    scenes = sources.load_scenes(film_id, model)
    if not scenes:
        raise ValueError(f"{film_id}: screenplay parsed to zero scenes")
    alias_map = sources.load_alias_map(film_id, model)
    roster = sources.load_roster_aliases(film_id, model)
    runtime = max(c.t_end for c in cues)

    lines: List[align_mod.DialogueLine] = []
    for scene in scenes:
        for event in scene.dialogue:
            norm = normalize(event["text"])
            if norm:
                lines.append(align_mod.DialogueLine(
                    scene_number=scene.scene_number,
                    character=_canonicalize(event["character"], alias_map),
                    text=event["text"], norm=norm))

    anchors = align_mod.align(cues, lines)
    spans = align_mod.scene_spans(anchors, [s.scene_number for s in scenes], runtime)
    cue_speaker = align_mod.speaker_for_cue(anchors, len(cues))

    # speaker_idx: film-global, stable, assigned in first-spoken order so it does not
    # churn between builds. Cues with no aligned speaker stay UNKNOWN_SPEAKER — Tier-0
    # has no diarization, and guessing would fabricate attribution.
    order: List[str] = []
    for idx in range(len(cues)):
        name = cue_speaker.get(idx)
        if name and name not in order:
            order.append(name)
    for scene in scenes:
        for name in (_canonicalize(c, alias_map) for c in scene.characters):
            if name and name not in order:
                order.append(name)
    speaker_idx = {name: i for i, name in enumerate(order)}

    cue_rows = []
    for idx, cue in enumerate(cues):
        name = cue_speaker.get(idx, "")
        cue_rows.append({"i": idx, "t": round(cue.t, 3), "t_end": round(cue.t_end, 3),
                         "text": cue.text, "norm": cue.norm, "speaker": name,
                         "speaker_idx": speaker_idx.get(name, UNKNOWN_SPEAKER)})

    scene_rows = []
    for scene in scenes:
        span = spans[scene.scene_number]
        present = sorted({_canonicalize(c, alias_map) for c in scene.characters if c})
        scene_rows.append({
            "scene_id": scene.scene_id, "scene_number": scene.scene_number,
            "t_start": span["t_start"], "t_end": span["t_end"], "anchored": span["anchored"],
            "heading": scene.heading, "location": scene.location,
            "time_of_day": scene.time_of_day, "summary": scene.summary,
            "characters": present,
            "speaker_idxs": sorted(speaker_idx[c] for c in present if c in speaker_idx),
            "direction": scene.direction,
        })

    named_at = _naming_table(cues, list(speaker_idx), alias_map, roster)
    anchored_scenes = sum(1 for row in scene_rows if row["anchored"])
    covered = sum(row["t_end"] - row["t_start"] for row in scene_rows if row["anchored"])
    source_files = [srt,
                    sources._asset(sources.SCRIPTS_DIR, film_id, "screenplay_resolved.json", model)]
    manifest = {
        "film_id": film_id,
        "index_version": _digest(source_files),
        "builder_version": BUILDER_VERSION,
        "asset_model": model,
        "runtime_s": round(runtime, 3),
        "counts": {"cues": len(cues), "scenes": len(scene_rows),
                   "speakers": len(speaker_idx), "dialogue_lines": len(lines)},
        "alignment": {
            "lines_anchored": len(anchors),
            "lines_total": len(lines),
            "lines_anchored_frac": round(len(anchors) / max(1, len(lines)), 4),
            "scenes_anchored": anchored_scenes,
            "scenes_total": len(scene_rows),
            "scenes_anchored_frac": round(anchored_scenes / max(1, len(scene_rows)), 4),
            "runtime_covered_frac": round(covered / max(1e-9, runtime), 4),
            "cues_with_speaker": sum(1 for r in cue_rows if r["speaker_idx"] != UNKNOWN_SPEAKER),
            "named_aloud": sum(1 for t in named_at.values() if t is not None),
        },
        "sources": {p.name: str(p) for p in source_files},
    }

    out = out_root / film_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "cues.json").write_text(json.dumps(cue_rows))
    (out / "scenes.json").write_text(json.dumps(scene_rows))
    (out / "speakers.json").write_text(json.dumps(
        {"speaker_idx": speaker_idx, "named_at": named_at}))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("built %s: %d cues, %d scenes (%d anchored), %d speakers, index_version=%s",
             film_id, len(cues), len(scene_rows), anchored_scenes, len(speaker_idx),
             manifest["index_version"])
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Tier-0 per-film index.")
    parser.add_argument("--film", help="film id, e.g. sinners-2025")
    parser.add_argument("--all", action="store_true", help="build every buildable film")
    parser.add_argument("--limit", type=int, help="with --all, stop after N films")
    parser.add_argument("--model", default=DEFAULT_ASSET_MODEL, help="asset model subdir")
    parser.add_argument("--out", type=Path, default=INDEX_DIR, help="index root")
    args = parser.parse_args(argv)

    if not args.film and not args.all:
        parser.error("pass --film <id> or --all")
    films = [args.film] if args.film else sources.available_films(args.model)
    if args.limit:
        films = films[: args.limit]

    failures = 0
    for film in films:
        try:
            manifest = build_film(film, args.model, args.out)
        except Exception as exc:  # keep going; report at the end
            failures += 1
            log.error("%s: %s", film, exc)
            continue
        stats = manifest["alignment"]
        print(f'{film:45s} cues={manifest["counts"]["cues"]:5d} '
              f'scenes={stats["scenes_anchored"]:3d}/{stats["scenes_total"]:3d} '
              f'lines={stats["lines_anchored_frac"]:.0%} '
              f'runtime={stats["runtime_covered_frac"]:.0%} '
              f'v={manifest["index_version"]}')
    if failures:
        print(f"\n{failures}/{len(films)} film(s) failed", file=sys.stderr)
    return 1 if failures and len(films) == 1 else 0


if __name__ == "__main__":
    raise SystemExit(main())
