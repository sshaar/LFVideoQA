"""Build and persist S0 context packs — the input S1 will draft questions from.

    python -m lfvqa.dataset.qa.pack --sample 2                  # eyeball a couple, write nothing
    python -m lfvqa.dataset.qa.pack --film bugonia-2025         # write that film's packs
    python -m lfvqa.dataset.qa.pack                             # write packs for every eligible film

Writes one JSONL per film to ``output/packs/<film_id>.jsonl`` (gitignored — packs are
regenerable and large). Films come from the gate report unless ``--film`` is given, so
a film that failed the integrity gate cannot silently supply packs.

Sampling is seeded and the basis order is deterministic, so the same arguments give
the same packs. That matters downstream: a gold answer cites a pack, and a pack that
quietly changed between runs would invalidate the citation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List, Optional

from lfvqa import paths
from lfvqa.dataset.qa.context import ContextPack, enumerate_basis, packs_for
from lfvqa.dataset.qa.records import load_film
from lfvqa.dataset.qa.timeline import IndexMissing, load_timeline

#: Q-types S0 can currently pack. N4 is absent on purpose — it needs
#: deceiver→deceived records the extractor does not produce.
Q_TYPES = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "N1", "N2", "N3")

GATE_REPORT = paths.GATE_REPORT
PACK_DIR = paths.PACKS_DIR
DEFAULT_SEED = 20260715


def eligible_films(report: Path = GATE_REPORT) -> List[str]:
    if not report.exists():
        raise SystemExit(f"{report} not found — run: python -m lfvqa.dataset.qa.gate")
    return json.loads(report.read_text())["eligible"]


def render(pack: ContextPack) -> str:
    """Human-readable pack, for eyeballing before a model ever sees one."""
    a = pack.anchor
    lines = [
        f"┌─ {pack.q_type}  {pack.film_id}  holder={pack.holder}",
        f"│  anchor: {a['scene_id']}  {a['t_start']:.1f}s–{a['t_end']:.1f}s"
        f"  ({'anchored' if a['anchored'] else 'INTERPOLATED'})",
        f"│  name_budget (said by now): {', '.join(pack.name_budget) or '(nobody yet)'}",
    ]
    if pack.named_later:
        lines.append("│  named later (usable, check not a reveal): " +
                     ", ".join(f'{d["name"]}@{d["named_at"]:.0f}s' for d in pack.named_later))
    if pack.forbidden_names:
        lines.append(f"│  FORBIDDEN (never named in the film): "
                     f"{', '.join(pack.forbidden_names)}")
    for note in pack.notes:
        lines.append(f"│  ! {note}")
    lines.append("│  basis:")
    for record in pack.basis[:4]:
        lines.append(f"│     {json.dumps(record)[:150]}")
    if len(pack.basis) > 4:
        lines.append(f"│     … {len(pack.basis) - 4} more")
    lines.append("│  scenes:")
    for scene in pack.scenes:
        events = "; ".join(f"{e['event_id']}[{','.join(e['witnesses'])}]"
                           for e in scene["canonical_events"][:3])
        lines.append(f"│     {scene['scene_id']} {scene['location'][:28]:30s} {scene['summary'][:60]}")
        if events:
            lines.append(f"│        events: {events[:100]}")
    lines.append(f"│  roster: {json.dumps(pack.roster)[:120]}")
    lines.append("└─")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--film", action="append", default=None,
                   help="only this film (repeatable); default = every gate-eligible film")
    p.add_argument("--q-type", action="append", default=None,
                   help=f"repeatable; default = {' '.join(Q_TYPES)}")
    p.add_argument("--sample", type=int, default=0,
                   help="print N packs human-readably and write nothing")
    p.add_argument("--limit-per-film", type=int, default=None,
                   help="cap packs per (film, q_type)")
    p.add_argument("--allow-interpolated", action="store_true",
                   help="also pack scenes whose time span was interpolated rather than "
                        "aligned. Off by default: an interpolated anchor localizes a "
                        "scene to a neighbourhood, not a moment, so the question cannot "
                        "honestly claim a timestamp. Packs get a note when on.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out", type=Path, default=PACK_DIR)
    args = p.parse_args(argv)

    films = args.film or eligible_films()
    q_types = args.q_type or list(Q_TYPES)
    for q in q_types:
        if q not in Q_TYPES:
            raise SystemExit(f"unknown or unsupported q_type {q!r}; supported: "
                             f"{' '.join(Q_TYPES)}  (N4 is deferred — see ../README.md)")

    rng = random.Random(args.seed)
    collected: List[ContextPack] = []
    per_film: dict = {}
    skipped: dict = {}

    for film_id in films:
        try:
            film = load_film(film_id)
            timeline = load_timeline(film_id)
        except IndexMissing as exc:
            skipped[film_id] = str(exc).split(";")[0]
            continue
        if film is None:
            skipped[film_id] = "no belief-extractor output"
            continue
        packs: List[ContextPack] = []
        for q in q_types:
            try:
                packs.extend(packs_for(film, timeline, q,
                                       anchored_only=not args.allow_interpolated,
                                       limit=args.limit_per_film))
            except ValueError as exc:      # deferred q_type
                raise SystemExit(str(exc))
        per_film[film_id] = packs
        collected.extend(packs)

    if skipped:
        print(f"skipped {len(skipped)} film(s):", file=sys.stderr)
        for film_id, why in list(skipped.items())[:5]:
            print(f"  {film_id}: {why}", file=sys.stderr)

    if not collected:
        print("no packs built — every candidate scene was unanchored or basis-free")
        return 1

    if args.sample:
        for pack in rng.sample(collected, min(args.sample, len(collected))):
            print(render(pack))
            print()
        print(f"({len(collected)} packs available across {len(per_film)} film(s); "
              f"nothing written — drop --sample to persist)")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    for film_id, packs in per_film.items():
        if not packs:
            continue
        path = args.out / f"{film_id}.jsonl"
        path.write_text("".join(json.dumps(p.to_json()) + "\n" for p in packs))

    by_q: dict = {}
    for pack in collected:
        by_q[pack.q_type] = by_q.get(pack.q_type, 0) + 1
    print(f"wrote {len(collected)} packs across {len([f for f, p in per_film.items() if p])} "
          f"film(s) -> {args.out}/")
    for q in q_types:
        if by_q.get(q):
            print(f"  {q:4s} {by_q[q]:6d}")
    interpolated = sum(1 for p in collected if not p.anchor["anchored"])
    if interpolated:
        print(f"  {interpolated} pack(s) have an INTERPOLATED anchor (--allow-interpolated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
