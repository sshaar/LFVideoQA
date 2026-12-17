"""S3 rubric self-test — grade each GOLD answer against its own rubric.

**RETIRED 2026-08-20**, with the rubric it calibrates — see ``qa.rubric``. The
calibration this stage produces was never applied to the published v1 scores,
which is part of why that corpus was archived. ``lfvqa qa.claims`` gates the gold
directly instead, so there is no separate calibration step to forget.

    python -m lfvqa.dataset.qa.selftest --all            # judge; writes the sidecar
    python -m lfvqa.dataset.qa.selftest --all --apply    # also stamp verdicts into rubrics.jsonl

Why this exists (E8 audit, 2026-07-20): the rubric skeleton compiles the full
typed record for a character-scene, so it can demand claims the question never
asks and the gold answer never makes ("told by the judge...", "told by Nour...").
Graded against such a rubric, every teacher — and the gold answer itself —
fails those items. 17 of 34 essential items in the E1 sample were unsatisfiable
this way. The self-test makes the gold answer the calibration standard:

- a POSITIVE item (essential/important/nuance) the gold answer does not assert
  is mis-scoped -> ``gold_entailed: false`` -> scoring must exclude it;
- a PITFALL the gold answer *does* assert is a broken pitfall (it would punish
  agreement with gold) -> ``gold_entailed: true`` -> scoring must exclude it.

The judge sees the same (question, answer, items) shape used to grade teachers,
so this is also a direct validity check on the grading prompt itself. Verdicts
are cached; re-runs are free. ``--apply`` rewrites ``rubrics.jsonl`` in place,
only ADDING per-item ``gold_entailed`` and a record-level ``selftest`` block —
nothing existing is removed, so fingerprints and provenance stay intact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel


from lfvqa.dataset.qa.answer import ANSWER_DIR, _ensure_client
from lfvqa.dataset.qa.ids import example_id as _eid
from lfvqa.dataset.qa.rubric import RUBRIC_DIR

DEFAULT_JUDGE = "gpt-5.6-sol"
SELFTEST_PATH = RUBRIC_DIR / "selftest.jsonl"
POSITIVE_KINDS = {"essential", "important", "nuance"}


class ItemVerdict(BaseModel):
    id: str
    met: bool


class RubricVerdicts(BaseModel):
    verdicts: List[ItemVerdict]


def _digest(ans: dict, rubric: dict) -> str:
    """Content digest of exactly what the judge sees; keys sidecar reuse."""
    listing = "\n".join(f"- [{it['id']}] {it['claim']}" for it in rubric["items"])
    return hashlib.sha256((ans["gold_answer"] + listing).encode()).hexdigest()[:16]


def selftest_one(ans: dict, rubric: dict, judge: str) -> dict:
    """Judge the gold answer against every rubric item. Cached per content."""
    from lfvqa.common.openai.llm import run_pass

    items = rubric["items"]
    listing = "\n".join(f"- [{it['id']}] {it['claim']}" for it in items)
    # Same instruction shape the teacher-grading judge gets, so a verdict here
    # is a statement about how the item will grade, not just about semantics.
    system = (
        "You grade an answer against a rubric. For EACH rubric item, decide "
        "whether the ANSWER actually asserts the item's claim (met=true) or does "
        "not (met=false). Judge only what the answer states — not whether the "
        "claim is true, not fluency, not length. Return a verdict for every item id.")
    user = (f"QUESTION:\n{ans['question']}\n\n"
            f"ANSWER:\n{ans['gold_answer']}\n\n"
            f"RUBRIC ITEMS:\n{listing}")
    digest = _digest(ans, rubric)
    key = f"[qagen-s3-selftest]:[{_eid(ans)}]:[{digest}]"
    got = run_pass(system, user, RubricVerdicts, cache_key=key, model=judge)
    met = {v.id: v.met for v in got.verdicts}

    bad_pos = [it["id"] for it in items
               if it["kind"] in POSITIVE_KINDS and not met.get(it["id"], False)]
    bad_pit = [it["id"] for it in items
               if it["kind"] == "pitfall" and met.get(it["id"], False)]
    return {"example_id": _eid(ans), "judge": judge, "digest": digest,
            "verdicts": met,
            "unsupported_positives": bad_pos, "gold_asserted_pitfalls": bad_pit,
            "clean": not bad_pos and not bad_pit}


def apply_to_rubrics(selftests: dict, rubric_path: Path) -> int:
    """Stamp ``gold_entailed`` into each item; purely additive rewrite."""
    records = [json.loads(l) for l in rubric_path.read_text().splitlines() if l.strip()]
    changed = 0
    for rec in records:
        st = selftests.get(_eid(rec))
        if st is None:
            continue
        for it in rec["items"]:
            if it["id"] in st["verdicts"]:
                it["gold_entailed"] = st["verdicts"][it["id"]]
        rec["selftest"] = {"judge": st["judge"], "digest": st["digest"],
                           "unsupported_positives": st["unsupported_positives"],
                           "gold_asserted_pitfalls": st["gold_asserted_pitfalls"]}
        # A rubric that exclusion strips to <=1 scoring positive is not a rubric —
        # positive_score becomes all-or-nothing on one claim. Flag for recompile
        # instead of letting it grade; recompute on every apply so the flag drops
        # once a recompile restores the item count.
        flags = [f for f in rec.get("flags", []) if f != "degenerate_after_selftest"]
        surviving = sum(1 for it in rec["items"]
                        if it["kind"] in POSITIVE_KINDS
                        and it.get("gold_entailed") is not False)
        if surviving <= 1:
            flags.append("degenerate_after_selftest")
        rec["flags"] = flags
        if not st["clean"]:
            changed += 1
    # rubrics.jsonl is expensive to rebuild — it is the output of the whole S3
    # pipeline — and this rewrite is the only thing that ever replaces it. Refuse
    # to swap in a file that lost records, and give the temp file a
    # process-unique name so two applies running at once cannot hand each other
    # a half-written one. (A concurrent pair on a shared temp path is how this
    # file went missing once.)
    if not records:
        raise SystemExit(f"refusing to overwrite {rubric_path} with 0 records")
    tmp = rubric_path.with_suffix(f".jsonl.{os.getpid()}.tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    written = sum(1 for line in tmp.read_text().splitlines() if line.strip())
    if written != len(records):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"refusing to replace {rubric_path}: wrote {written} of "
                         f"{len(records)} record(s)")
    tmp.replace(rubric_path)
    return changed


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--all", action="store_true")
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--judge", default=DEFAULT_JUDGE)
    p.add_argument("--apply", action="store_true",
                   help="stamp verdicts into rubrics.jsonl (additive)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    if not args.all and not args.film:
        p.error("pass --all or --film")

    _ensure_client()
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from lfvqa.common.cache import set_active_model
    set_active_model(args.judge)

    answers = {_eid(a): a for a in
               (json.loads(l) for l in (ANSWER_DIR / "answers.jsonl").read_text().splitlines() if l.strip())}
    rubrics = {_eid(r): r for r in
               (json.loads(l) for l in (RUBRIC_DIR / "rubrics.jsonl").read_text().splitlines() if l.strip())}
    todo = [e for e in rubrics if e in answers
            and (args.all or rubrics[e]["film_id"] in set(args.film or []))]

    done: dict = {}
    if SELFTEST_PATH.exists():
        for l in SELFTEST_PATH.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[(r["example_id"], r["digest"], r["judge"])] = r

    # A row already on disk for this exact content AND judge IS the verdict —
    # re-judging it would replace it with a nondeterministic replay whenever the
    # response cache has moved on, and --apply would then stamp verdicts the
    # sidecar never saw (that drift was real: 22 pilot rubrics, audit of
    # 2026-07-28). The judge belongs in the key: the sidecar holds rows from
    # more than one, and reusing another judge's verdicts would both mis-stamp
    # and make a two-judge agreement run impossible.
    results: dict = {}
    fresh = []
    for e in todo:
        row = done.get((e, _digest(answers[e], rubrics[e]), args.judge))
        if row is not None:
            results[e] = row
        else:
            fresh.append(e)
    print(f"self-testing {len(fresh)} rubric(s) with {args.judge} "
          f"({len(results)} reused from the sidecar)\n")
    with SELFTEST_PATH.open("a") as fh, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(selftest_one, answers[e], rubrics[e], args.judge): e
                for e in fresh}
        for f in as_completed(futs):
            r = f.result()
            results[r["example_id"]] = r
            fh.write(json.dumps(r) + "\n")
            fh.flush()

    dirty = [r for r in results.values() if not r["clean"]]
    n_pos = sum(len(r["unsupported_positives"]) for r in results.values())
    n_pit = sum(len(r["gold_asserted_pitfalls"]) for r in results.values())
    print(f"{len(dirty)}/{len(results)} rubric(s) mis-scoped: "
          f"{n_pos} positive item(s) the gold answer never asserts, "
          f"{n_pit} pitfall(s) it does assert.")
    for r in sorted(dirty, key=lambda r: -len(r["unsupported_positives"]))[:10]:
        print(f"  {r['example_id'][:52]:52s} -pos {r['unsupported_positives']} "
              f"+pit {r['gold_asserted_pitfalls']}")

    if args.apply:
        changed = apply_to_rubrics(results, RUBRIC_DIR / "rubrics.jsonl")
        print(f"\napplied: gold_entailed stamped on {len(results)} rubric(s); "
              f"{changed} carried mis-scoped items. Graders must exclude "
              f"positives with gold_entailed=false and pitfalls with "
              f"gold_entailed=true (ab_test does).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
