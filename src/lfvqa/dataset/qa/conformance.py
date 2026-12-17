"""Does a rubric item actually say what the record says? (S3 self-check)

    PYTHONPATH=src python -m lfvqa.dataset.qa.conformance          # audit rubrics.jsonl
    PYTHONPATH=src python -m lfvqa.dataset.qa.conformance --film X

Why this exists (Q7 audit, 2026-07-29): ``skeleton_for``'s Q7 branch emitted
"{holder} does not accept that claim." for every told entry while never reading
``believed_by_c`` — which is ``true`` on 88% of them. 107 items across every
film asserted the exact opposite of the record they name as provenance. Nothing
caught it, because every check in the pipeline was either an LLM judging prose
or a structural count; none compared a claim to the field it cites.

The fix is to make the semantics checkable rather than implied. A skeleton item
built from a typed field carries an ``asserts`` block::

    {"basis_index": 3, "field": "believed_by_c", "value": true}

and two checks fall out, one exact and one heuristic:

* :func:`record_violations` — re-reads the field from the basis and compares.
  Exact. Catches index drift (a scoping filter renumbering entries out from
  under a source string) and any future branch that writes claim text without
  consulting the field.
* :func:`polarity_violations` — the polished claim must be negated iff the
  assertion is false. Heuristic, because P5 rewrites freely ("does not know" ->
  "does not understand"), so it detects negation generically rather than
  matching the skeleton's wording. This is the one that catches P5 *flipping*
  a claim, which the exact check cannot see.

Both are advisory to callers: ``compile_rubric`` treats a record violation as a
compiler bug and refuses the rubric, while a polarity violation is recorded as
a flag for review — a false positive there must never block a build.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from lfvqa import paths

#: Polarity is decided by the MAIN predicate, not by any negation in the string.
#: "X knows the ring is not on her finger" is affirmative — the negation belongs
#: to the belief's content. So we find whichever marker comes first and let it
#: decide: an explicit negation, a negative-polarity verb, or a positive one.
#: The vocabulary is generic because P5 rewrites freely ("does not know" ->
#: "misunderstands" -> "fails to grasp"), so matching the skeleton's own wording
#: would miss exactly the rewrites this check exists to catch.
#: Bare ``not`` is included deliberately, and it is safe only because the FIRST
#: marker decides: P5 writes participial negations ("Identifies Ani as *not
#: knowing* what is happening") that no auxiliary pattern catches, while in
#: "knows the ring is *not* on her finger" the positive verb comes first and
#: wins. Order does the disambiguation that a keyword list cannot.
_NEGATION = (r"does not|doesn't|do not|don't|did not|didn't|is not|isn't|"
             r"are not|aren't|was not|wasn't|has not|hasn't|have not|haven't|"
             r"cannot|can't|never|no longer|not yet|not")
_NEG_VERBS = (r"misunderstand\w*|misread\w*|misled|mislead\w*|mistaken\w*|"
              r"unaware|oblivious|fails? to|failed to|refuses? to|refused to|"
              r"rejects?|rejected|disbelieves?|doubts?|wrongly \w+")
_POS_VERBS = (r"knows?|knew|understands?|understood|recognizes?|recognized|"
              r"realizes?|realized|accepts?|accepted|believes?|believed|"
              r"is aware|are aware|sees?|saw|treats?|takes?")
_MARKER = re.compile(
    rf"\b(?P<neg>{_NEGATION})\b|\b(?P<negv>{_NEG_VERBS})\b|\b(?P<pos>{_POS_VERBS})\b",
    re.I)
#: Rubric claims open with a reporting frame ("States that …"); it carries no
#: polarity of its own and its verb would otherwise win the first-marker race.
_FRAME = re.compile(r"^\s*(?:states?|notes?|claims?|identifies|says?|asserts?|"
                    r"mentions?|describes?|explains?)\s+(?:that\s+)?", re.I)


def is_negated(claim: str) -> bool:
    """Does the claim's main predicate read as negated?

    Heuristic by necessity — it reads P5's free prose. Tuned against every
    ``knows`` item on disk (2026-07-29): 291/291.
    """
    text = _FRAME.sub("", claim or "")
    m = _MARKER.search(text)
    return bool(m and not m.group("pos"))


def record_violations(rubric: dict, basis: List[dict]) -> List[Tuple[str, str]]:
    """(item_id, reason) for items whose assertion disagrees with the record."""
    out = []
    for it in rubric.get("items", []):
        a = it.get("asserts")
        if not a:
            continue
        i = a.get("basis_index")
        if not isinstance(i, int) or i >= len(basis) or i < 0:
            out.append((it["id"], f"basis_index {i} outside 0..{len(basis) - 1}"))
            continue
        actual = basis[i].get(a["field"], "<missing>")
        if actual != a["value"]:
            out.append((it["id"],
                        f"record {a['field']}={actual!r} but item asserts "
                        f"{a['value']!r}"))
    return out


def polarity_violations(rubric: dict) -> List[Tuple[str, str]]:
    """(item_id, reason) where the polished claim's polarity flipped.

    Only boolean assertions are checkable this way: the contract is that the
    claim reads as negated exactly when the asserted value is false.
    """
    out = []
    for it in rubric.get("items", []):
        a = it.get("asserts")
        if not a or not isinstance(a.get("value"), bool):
            continue
        negated = is_negated(it["claim"])
        if negated == a["value"]:      # negated-and-true, or affirmative-and-false
            out.append((it["id"],
                        f"claim reads {'negated' if negated else 'affirmative'} "
                        f"but asserts {a['field']}={a['value']!r}: {it['claim'][:90]}"))
    return out


def audit(rubrics: List[dict], basis_of) -> Dict[str, Any]:
    """Run both checks over many rubrics. ``basis_of(rubric) -> basis | None``."""
    rec, pol, no_basis = [], [], 0
    for r in rubrics:
        basis = basis_of(r)
        if basis is None:
            no_basis += 1
        else:
            rec += [(r["example_id"], i, why) for i, why in record_violations(r, basis)]
        pol += [(r["example_id"], i, why) for i, why in polarity_violations(r)]
    checked = sum(1 for r in rubrics
                  for it in r.get("items", []) if it.get("asserts"))
    return {"rubrics": len(rubrics), "items_with_assertions": checked,
            "record_violations": rec, "polarity_violations": pol,
            "rubrics_without_basis": no_basis}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--show", type=int, default=15, help="violations to print")
    args = p.parse_args(argv)

    from lfvqa.dataset.qa.rubric import basis_for

    path = paths.V1_RUBRICS_DIR / "rubrics.jsonl"
    rubrics = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if args.film:
        want = set(args.film)
        rubrics = [r for r in rubrics if r["film_id"] in want]

    cache: Dict[tuple, Any] = {}

    def basis_of(r):
        key = (r["film_id"], r["q_type"], r["holder"], r["anchor"]["scene_id"])
        if key not in cache:
            cache[key] = basis_for(*key)
        return cache[key]

    got = audit(rubrics, basis_of)
    print(f"{got['rubrics']} rubric(s); {got['items_with_assertions']} item(s) "
          f"carry a typed assertion")
    print(f"record violations:   {len(got['record_violations'])}")
    print(f"polarity violations: {len(got['polarity_violations'])}")
    if got["rubrics_without_basis"]:
        print(f"(basis unavailable for {got['rubrics_without_basis']} rubric(s) — "
              f"record check skipped there)")
    for label in ("record_violations", "polarity_violations"):
        rows = got[label]
        if not rows:
            continue
        print(f"\n{label}:")
        for eid, iid, why in rows[: args.show]:
            print(f"  {eid[:52]:52s} {iid}: {why}")
        if len(rows) > args.show:
            print(f"  … {len(rows) - args.show} more")
        by_film = Counter(eid.split("_Q")[0].split("_N")[0] for eid, _, _ in rows)
        print("  by film:", dict(by_film.most_common(8)))
    return 1 if got["record_violations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
