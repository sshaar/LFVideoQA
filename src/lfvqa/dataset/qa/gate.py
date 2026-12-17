"""Extraction-quality gate: which films may enter QA generation?

    python -m lfvqa.dataset.qa.gate                     # audit every candidate, write a report
    python -m lfvqa.dataset.qa.gate --film sinners-2025 --verbose
    python -m lfvqa.dataset.qa.gate --eligible-only     # just the pass list

Eligibility (QA_DATAGEN_DESIGN §6, Decision 11):

  * **integrity violations per claim below --max-violations** — §6-A. The
    threshold is deliberately a flag, not a law: the design says to set it "after
    seeing the distribution over the 88", which is what this tool prints.

This gate is deterministic. It cannot see hallucinated-but-well-formed records —
that is §6-B's job (a frozen judge) and §6-C's (human calibration). Passing here
means "structurally sound", never "true".
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import List, Optional

from lfvqa import paths
from lfvqa.dataset.qa.integrity import audit
from lfvqa.dataset.qa.records import candidate_films, load_film

#: Violations per *claim* (not per empty slot). Provisional: the design says to set
#: the threshold "after seeing the distribution over the 88", which this tool prints.
DEFAULT_MAX_VIOLATIONS = 0.15
REPORT = paths.GATE_REPORT


def eligibility(row: dict, max_violations: float) -> tuple[bool, str]:
    if row["violations_per_claim"] > max_violations:
        return False, (f'{row["violations_per_claim"]:.2f} violations/claim '
                       f'> {max_violations}')
    return True, "ok"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--film", action="append", default=None, help="only this film (repeatable)")
    p.add_argument("--model", default="qwen3.5-27b")
    p.add_argument("--max-violations", type=float, default=DEFAULT_MAX_VIOLATIONS,
                   help="max §6-A violations per claim before a film is ineligible")
    p.add_argument("--include-no-meta", action="store_true",
                   help="also audit films without pass2b. Off by default: Q4/Q5/Q6/N2 "
                        "read MetaBelief, and belief order is the difficulty axis the "
                        "dataset exists to test, so pass2a-only films pad the count "
                        "while skewing the mix away from second-order ToM")
    p.add_argument("--eligible-only", action="store_true", help="print only the pass list")
    p.add_argument("--verbose", action="store_true", help="print individual findings")
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args(argv)

    films = args.film or candidate_films(args.model, require_meta=not args.include_no_meta)
    rows = []
    for film_id in films:
        film = load_film(film_id, args.model)
        if film is None:
            continue
        row = audit(film)
        row["eligible"], row["reason"] = eligibility(row, args.max_violations)
        rows.append(row)

    if not rows:
        print("no candidate films found (need pass2a + subtitles)")
        return 1

    rows.sort(key=lambda r: -r["violations_per_claim"])
    eligible = [r for r in rows if r["eligible"]]

    if args.eligible_only:
        for row in sorted(eligible, key=lambda r: r["film_id"]):
            print(row["film_id"])
        return 0

    print(f'{"film":46s} {"claims":>7s} {"high":>6s} {"low":>6s} {"hi/clm":>7s}  2b  verdict')
    print("-" * 96)
    for row in rows:
        if args.verbose or not row["eligible"] or row["violations_per_claim"] > 0:
            print(f'{row["film_id"][:44]:46s} {row["claims"]:7d} {row["high"]:6d} {row["low"]:6d} '
                  f'{row["violations_per_claim"]:7.2f}  '
                  f'{"y" if row["has_pass2b"] else "-":2s} '
                  f'{"ELIGIBLE" if row["eligible"] else "excluded: " + row["reason"]}')

    rates = [r["violations_per_claim"] for r in rows]
    print(f"\n{len(eligible)}/{len(rows)} eligible   "
          f"violations/claim: median {statistics.median(rates):.2f}  "
          f"mean {statistics.mean(rates):.2f}  max {max(rates):.2f}")
    with_2b = len([r for r in rows if r["has_pass2b"]])
    print(f'{with_2b}/{len(rows)} have pass2b (meta-beliefs) — required by Q4/Q5/Q6/N2.')

    kinds: dict = {}
    for row in rows:
        for kind, n in row["by_kind"].items():
            kinds[kind] = kinds.get(kind, 0) + n
    if kinds:
        print("\nviolations by kind (whole corpus):")
        for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
            print(f"  {n:6d}  {kind}")

    if args.verbose:
        for row in rows:
            for f in row["findings"][:20]:
                print(f'  [{f["check"]}/{f["kind"]}] {row["film_id"]} {f["character"]} '
                      f'@{f["scene_id"]}: {f["detail"]}')

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "max_violations_per_claim": args.max_violations,
        "eligible": sorted(r["film_id"] for r in eligible),
        "films": rows,
    }, indent=2))
    print(f"\nwrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
