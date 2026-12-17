"""Canonical example ids for qagen records — and the retrofit that makes them unique.

    python -m lfvqa.dataset.qa.ids            # dry-run: report what would change
    python -m lfvqa.dataset.qa.ids --apply    # rewrite drafts/answers/rubrics in place

Why this exists (question-set audit, 2026-07-28): the id of a record was derived
on the fly — ``film_qtype_holder_scene_draftindex`` — in four modules, and that
tuple is not unique. ``draft_index`` numbers the drafts of one S1 call, so a
later run that re-drafts the same (film, q_type, holder, scene) slot starts at 0
again; when the model phrases the new question differently, the question dedup
lets it through and a second record lands on the same derived id. 23 slots
collided this way (20 in the five production films). Everything that keyed a
dict by the derived id — selftest, the s3b batch collector, gate G1 — silently
kept one member per pair, and ``selftest --apply`` stamped BOTH members of a
pair with the one judged member's verdicts.

Two-part fix:

- every record now carries an explicit ``example_id`` field, stamped at
  generation time (the ``to_record`` builders) and retrofitted onto the existing
  files by ``--apply`` here;
- :func:`example_id` is the one way to read an id — stored field first, legacy
  derivation as fallback. The derivation must never change: pilot A/B sidecars
  and response-cache keys were written under it.

The retrofit renumbers the second member of each colliding pair to the next free
index for its slot (first occurrence in file order keeps its number, so ids that
were unambiguous stay byte-identical). Rubrics copy their pair's final id via a
(slot, question) join rather than being renumbered independently — the files are
not line-aligned. Rubric records whose slot collided also lose their
``gold_entailed`` stamps and ``selftest`` block, and the matching sidecar rows
are dropped: those verdicts were computed for at most one member of the pair and
applied to both, so neither copy can be trusted. Re-judging them is a handful of
batch calls; unambiguous stamps are kept and their cache keys still match.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from lfvqa import paths

DRAFTS_PATH = paths.DRAFTS_DIR / "drafts.jsonl"
ANSWERS_PATH = paths.ANSWERS_DIR / "answers.jsonl"
#: Retired stages. The rubric corpus was archived on 2026-08-20; these two are
#: kept so an id backfill can still be replayed over it, and read nothing live.
RUBRICS_PATH = paths.V1_RUBRICS_DIR / "rubrics.jsonl"
SELFTEST_PATH = paths.V1_RUBRICS_DIR / "selftest.jsonl"

Slot = Tuple[str, str, str, str]


def derive(rec: dict) -> str:
    """Legacy on-the-fly derivation. Frozen: cache keys and sidecars depend on it."""
    return (f"{rec['film_id']}_{rec['q_type']}_{rec['holder']}_"
            f"{rec['anchor']['scene_id']}_{rec.get('draft_index', 0)}")


def example_id(rec: dict) -> str:
    """The record's id: the stored field when present, else the derivation."""
    return rec.get("example_id") or derive(rec)


def slot_of(rec: dict) -> Slot:
    return (rec["film_id"], rec["q_type"], rec["holder"], rec["anchor"]["scene_id"])


def assign_unique_indices(records: List[dict]) -> List[int]:
    """Renumber ``draft_index`` so (slot, draft_index) is unique across records.

    The first record to claim an index keeps it; later claimants of a taken
    index move to the smallest free index for their slot. Returns the positions
    that changed. Mutates the records in place.
    """
    claimed = set()
    dupes: List[int] = []
    for i, rec in enumerate(records):
        key = (slot_of(rec), rec.get("draft_index", 0))
        if key in claimed:
            dupes.append(i)
        else:
            claimed.add(key)
    for i in dupes:
        s = slot_of(records[i])
        n = 0
        while (s, n) in claimed:
            n += 1
        records[i]["draft_index"] = n
        claimed.add((s, n))
    return dupes


def stamp(rec: dict) -> dict:
    """Return the record with ``example_id`` as its first key."""
    rec.pop("example_id", None)
    return {"example_id": derive(rec), **rec}


def _load(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _write(path: Path, records: List[dict]) -> None:
    """Replace a stage file, or leave it exactly as it was.

    Same contract as ``selftest.apply_to_rubrics``: these files are the output of
    the whole generation pipeline, and this rewrite is the only thing that ever
    replaces them. A process-unique temp name keeps two concurrent runs from
    handing each other a half-written file (a shared ``.jsonl.tmp`` is how
    rubrics.jsonl went missing once), and the count check means a short write
    fails loudly instead of silently truncating the corpus.
    """
    if not records:
        raise SystemExit(f"refusing to overwrite {path} with 0 records")
    tmp = path.with_suffix(f".jsonl.{os.getpid()}.tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    written = sum(1 for line in tmp.read_text().splitlines() if line.strip())
    if written != len(records):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"refusing to replace {path}: wrote {written} of "
                         f"{len(records)} record(s)")
    tmp.replace(path)


def _scrub_rubric(rec: dict) -> None:
    rec.pop("selftest", None)
    for it in rec.get("items", []):
        it.pop("gold_entailed", None)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--apply", action="store_true",
                   help="rewrite the jsonl files (default: report only)")
    args = p.parse_args(argv)

    answers = _load(ANSWERS_PATH)
    rubrics = _load(RUBRICS_PATH)
    drafts = _load(DRAFTS_PATH) if DRAFTS_PATH.exists() else []

    # The ids that were ambiguous on disk, before any renumbering: every derived
    # id claimed by more than one answer. Sidecar rows and stamps under these
    # ids may describe either member.
    old_ids = Counter(derive(a) for a in answers)
    tainted = {eid for eid, n in old_ids.items() if n > 1}

    bumped_a = assign_unique_indices(answers)
    answers[:] = [stamp(a) for a in answers]

    # Rubrics take their pair's id. The join key is (slot, question): rubric
    # records copy the answer's question verbatim at compile time, and the
    # question dedup in S1/S2 guarantees uniqueness.
    by_key: Dict[Tuple[Slot, str], dict] = {}
    for a in answers:
        key = (slot_of(a), a["question"])
        if key in by_key:
            raise SystemExit(f"two answers share slot+question: {a['example_id']}")
        by_key[key] = a
    scrubbed = 0
    unmatched = []
    for i, r in enumerate(rubrics):
        a = by_key.get((slot_of(r), r["question"]))
        if a is None:
            unmatched.append(i)
            continue
        if derive(r) in tainted and ("selftest" in r
                                     or any("gold_entailed" in it for it in r.get("items", []))):
            _scrub_rubric(r)
            scrubbed += 1
        r["draft_index"] = a["draft_index"]
        rubrics[i] = stamp(r)
    if unmatched:
        raise SystemExit(f"{len(unmatched)} rubric(s) match no answer, "
                         f"first at line {unmatched[0] + 1} — refusing to write")

    # Drafts renumber independently: S2 rewrites questions, so colliding drafts
    # cannot be paired back to their answers and their lineage stays ambiguous.
    # Per-slot multiplicities match, so both files end up using the same index
    # sets and future stages cannot re-collide.
    bumped_d = assign_unique_indices(drafts)
    drafts[:] = [stamp(d) for d in drafts]

    sidecar = _load(SELFTEST_PATH) if SELFTEST_PATH.exists() else []
    kept_sidecar = [r for r in sidecar if r["example_id"] not in tainted]
    dropped = len(sidecar) - len(kept_sidecar)

    for name, records in (("answers", answers), ("rubrics", rubrics), ("drafts", drafts)):
        ids = [r["example_id"] for r in records]
        if len(ids) != len(set(ids)):
            raise SystemExit(f"{name}: ids still not unique — bug, refusing to write")
    if {a["example_id"] for a in answers} != {r["example_id"] for r in rubrics}:
        raise SystemExit("answers and rubrics id sets differ — bug, refusing to write")

    print(f"{len(answers)} answers, {len(rubrics)} rubrics, {len(drafts)} drafts")
    print(f"colliding derived ids: {len(tainted)} "
          f"({sum(old_ids[e] for e in tainted)} records)")
    print(f"renumbered: {len(bumped_a)} answer(s)+rubric pair(s), {len(bumped_d)} draft(s)")
    print(f"scrubbed cross-applied selftest stamps: {scrubbed} rubric(s); "
          f"sidecar rows dropped: {dropped}")
    if not args.apply:
        print("\ndry-run — pass --apply to write")
        return 0

    _write(ANSWERS_PATH, answers)
    _write(RUBRICS_PATH, rubrics)
    if drafts:
        _write(DRAFTS_PATH, drafts)
    if dropped:
        _write(SELFTEST_PATH, kept_sidecar)
    print("written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
