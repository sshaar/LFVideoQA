"""Mechanical checks on a drafted question's SHAPE (P1-v2).

    PYTHONPATH=src python -m lfvqa.dataset.qa.lints            # audit the shipped corpus
    PYTHONPATH=src python -m lfvqa.dataset.qa.lints --show 20

P1 has always forbidden most of what is checked here. A prompt rule is a request:
of the 519 shipped questions on the five video films, **86% break at least one of
these rules** and nothing caught it, because the only mechanical check that
existed was :func:`lfvqa.dataset.qa.draft.polar_lints` — one rule, the yes/no tail.

Why these nine, and what each was costing (measured 2026-08-17 over the shipped
519, `data/qa/answers/answers.jsonl`):

``answer_in_question``  18%
    Half the first gold claim's content words are already in the question. The
    extreme case is a Q4 whose gold claim is "Charlie tells Natalie directly that
    Cliff has apprehended Jerry" asked as "…how does Natalie learn that Jerry has
    been apprehended — does Charlie tell her directly, or does Natalie work it out
    from what she sees?". This is the only lint that reads the answer, and it is
    the one worth having: it catches leaks no vocabulary list can enumerate.

``two_part``  54%
    The ", and what supports that reading?" tail. It was P1's defence against
    yes/no answers, and it is a second question that any plausible on-screen detail
    satisfies. It also doubles the gold, which inflates the rubric, which is where
    the 0.47 gold ceiling comes from. The evidence requirement belongs to the
    answer contract, not to each question's text.

``long_preamble``  33%
    More than 12 words before the first question word. The median shipped question
    spends 10 words locating the scene before it asks anything, and 85% open with a
    scene locator. A test-taker's job includes *finding the moment*; a 30-word
    synopsis does that job for them.

``disjunctive``  23%
    An "A, or B?" alternative inside the interrogative. P1 explicitly recommended
    this shape ("told directly, or worked out from what she sees?") as the cure for
    yes/no tails. It is a coin flip with a prior: 57% of Q4 golds read "inferred
    from behaviour", so a model that always guesses that scores without watching
    anything.

``narrated_anchor``  7%
    The pre-question clause reports an outcome ("after the publishers accept Monk's
    demand…"). An anchor may name a place, an occasion or an object; the moment it
    reports what happened, it is supplying premises.

``truth_reveal``  7% overall, **69% of Q3**
    "…and what is actually true?" announces that the belief is false. On the
    false-belief type, noticing the gap IS the question.

``ambiguous_anchor``
    The pack's location is shared with other scenes the holder is in, and the
    anchor is too short to have distinguished them. 56% of the gate-passing pool
    has at least one such rival and 612 packs have six or more, so an anchor that
    names only the place leaves the question with several valid answers. The
    drafter cannot detect this itself — it sees a 3-scene window out of ~120 — so
    the count is computed at pack-build time and shipped to it.

``role_holder``  7%
    The belief is held by "the line judge" / "the assistant" / "a security guard" —
    a role label the film never individuates. See :mod:`lfvqa.dataset.qa.packgate`,
    which refuses these upstream; this lint is the backstop for a draft that
    reached the question stage anyway.

``polar_tail``
    A bare yes/no invitation in the final clause. The original check and for a long
    time the only one, which is how the other eight went unmeasured. It passes the
    disjunctive form on purpose, which is why ``disjunctive`` is separate.

Advisory by contract. :func:`lint` returns names; the caller decides. S1 rejects
and redrafts, the corpus audit reports, and nothing here ever edits a question —
a repaired question is a question nobody reviewed.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from lfvqa import paths

#: Words that open a question. Everything before the first one is the anchor.
_WH = re.compile(r"\b(what|who|whom|whose|which|when|where|why|how|trace|order|"
                 r"list|reconstruct|describe|summari[sz]e)\b", re.I)

#: The anchor may name a place, an occasion or an object. These verbs report an
#: OUTCOME, which is premise-supplying rather than locating. Deliberately a verb
#: list rather than a parser: the failure is stereotyped ("after X reveals/accepts/
#: wins…") and a POS tagger buys nothing a list of 30 verbs does not.
_OUTCOME = re.compile(
    r"\b(reveals?|revealed|accepts?|accepted|agrees?|agreed|wins?|won|loses?|lost|"
    r"tells?|told|announces?|announced|admits?|admitted|confesses?|confessed|"
    r"refuses?|refused|rejects?|rejected|discovers?|discovered|realis\w+|realiz\w+|"
    r"confronts?|confronted|demands?|demanded|threatens?|threatened|proves?|proved|"
    r"turns down|turned down|walks away|walked away|changes? (his|her|their) mind|"
    r"breaks? off|broke off|crashes?|crashed|apprehend\w+|shoots?|shot)\b", re.I)

#: Asking the film to adjudicate the belief, which reveals that it is in question.
_TRUTH = re.compile(
    r"\b(actually true|really (true|the case)|in fact|what('s| is) actually|"
    r"the truth|how wrong|is (that|this) accurate|bears? (that|it|them) out|"
    r"borne out|instead of what|what is really)\b", re.I)

#: Generic role labels, plus the collective pseudo-holders the belief extractor
#: emits ("EVERYBODY", "THE GROUP"). A collective is not a mind: a question about
#: what EVERYBODY believes has no single holder to be right or wrong about, and the
#: cohort types (Q1) already ask that question properly, per character.
#:
#: A film may name a character by role ("BARTENDER NICK"), so this fires on the
#: label alone, and the pack gate checks forbidden_names too.
_ROLE = re.compile(
    r"\b(JUDGE|JUDGES|WAITER|WAITRESS|DETECTIVE|GUARD|GUARDS|MANAGER|NURSE|COP|"
    r"COPS|OFFICER|OFFICERS|ANALYST|ANALYSTS|COWORKER|COWORKERS|EMPLOYEE|"
    r"EMPLOYEES|STAFF|ASSISTANT|CLERK|DRIVER|BARTENDER|DOCTOR|ANCHOR|"
    r"COMMENTATOR|GUEST|GUESTS|MEN|WOMAN|WOMEN|CROWD|SECURITY|HR|TEAM|"
    r"PUBLISHER|PUBLISHERS|GARDENER|GARDENERS|STYLIST|RECEPTIONIST|"
    r"UMPIRE|RELATIVE|RELATIVES|SIBLING|SIBLINGS|MOTHER|FATHER|"
    r"EVERYBODY|EVERYONE|EVERY ?ONE|OTHERS|PEOPLE|GROUP|PARTY|FANS?|"
    r"AUDIENCE|BYSTANDERS?|PASSENGERS?|PATRONS?|VILLAGERS?)\b", re.I)

#: Words carrying no topical content, for the answer-overlap measure.
_STOP = frozenset("""a an the of to and or in on at is are was were be been being that
this those these it its he she they them his her their as with for from by what who
whom whose which when where why how does do did not no than then there here about into
over under after before during while right just up out off down again more most some
any all both each few other own same so very can will should now has have had""".split())

#: Fraction of the first gold claim's content words that may already appear in the
#: question. 0.5 is where hand-reading flips from "names the topic" to "states the
#: claim": at 0.5+ the shipped examples are all recognisable leaks, and the
#: legitimate ToM questions ("what does C take D to believe about P") sit at ~0.3.
ANSWER_OVERLAP_MAX = 0.5

#: Words of anchor allowed before the first question word.
PREAMBLE_MAX_WORDS = 12

#: Budget when the pack's location is ambiguous and the anchor MUST carry a
#: distinguishing detail (a time, a person present, an object). 56% of the
#: gate-passing pool is in that state, so this is the common case, not the
#: exception — holding those questions to 12 words would force the drafter to
#: choose between the rule and answerability.
PREAMBLE_MAX_WORDS_DISAMBIGUATED = 18

#: Arc types name their span by its endpoints, which is the type's definition
#: rather than a leak ("trace X's discoveries from the first check-in to the
#: hives"). They are still held to every other rule.
ARC_TYPES = ("Q8", "N1", "N2", "N3")


#: Auxiliaries that open an English polar (yes/no) question.
_POLAR_AUX = ("is", "are", "was", "were", "does", "do", "did", "has", "have",
              "had", "can", "could", "will", "would", "should", "must")
_WH_WORDS = ("what", "who", "whom", "whose", "which", "when", "where", "why", "how")


def polar_tail(question: str) -> List[str]:
    """``["polar_tail"]`` if the FINAL clause invites a bare yes/no, else ``[]``.

    Moved here verbatim from ``draft.polar_lints`` (which now delegates), so the
    one check that already existed lives with the six that were missing. Note it
    passes the disjunctive form on purpose — "is she told, or does she see it?"
    cannot be answered yes/no — which is exactly why P1-v1 recommended that shape
    and why ``disjunctive`` had to be added as a separate rule rather than folded
    in here.
    """
    tail = (question or "").strip().rstrip("?").lower()
    for cut in ("?", ".", ";", ":"):
        tail = tail.rsplit(cut, 1)[-1]
    sentence = tail.strip()
    tail = sentence.rsplit(",", 1)[-1].rsplit("—", 1)[-1].strip()
    words = tail.split()
    while words and words[0] in ("and", "but", "so", "then", "also", "if"):
        words = words[1:]
    if not words:
        return []
    if words[0] in _WH_WORDS or " or " in f" {sentence} ":
        return []
    if words[0] in _POLAR_AUX:
        return ["polar_tail"]
    return []


def _content(text: str) -> set:
    return {w for w in re.findall(r"[a-z']+", (text or "").lower())
            if w not in _STOP and len(w) > 2}


def anchor_of(question: str) -> str:
    """The clause before the first question word — what the question spends
    locating the moment rather than asking about it."""
    m = _WH.search(question or "")
    return question[:m.start()] if m else (question or "")


def answer_overlap(question: str, first_claim: str) -> float:
    """Fraction of ``first_claim``'s content words already present in the question.

    Deliberately measured against the FIRST outline claim only. The drafter writes
    the essential claim first, and a question that contains its own later,
    supporting claims is not leaking the answer — it is providing context.
    """
    claim = _content(first_claim)
    if not claim:
        return 0.0
    return len(claim & _content(question)) / len(claim)


def lint(question: str, *, first_claim: Optional[str] = None,
         holder: Optional[str] = None, q_type: Optional[str] = None,
         forbidden_names: Sequence[str] = (),
         location_rivals: int = 0) -> List[str]:
    """Names of every rule this question breaks. Empty list means clean.

    ``first_claim`` is optional so a question can be linted before its answer
    exists (S1 drafts both at once, but a reviewer reading questions alone still
    gets eight of the nine checks).
    """
    q = (question or "").strip()
    out: List[str] = []

    anchor = anchor_of(q)
    budget = (PREAMBLE_MAX_WORDS_DISAMBIGUATED if location_rivals
              else PREAMBLE_MAX_WORDS)
    if len(anchor.split()) > budget and q_type not in ARC_TYPES:
        out.append("long_preamble")
    # An ambiguous location needs the anchor to do MORE work, not less: at the
    # bare minimum it cannot be the shortest kind of anchor. This is a floor, not
    # a proof of disambiguation — whether the extra words actually single the
    # moment out is a judgement no regex makes.
    if location_rivals and len(anchor.split()) <= 4 and q_type not in ARC_TYPES:
        out.append("ambiguous_anchor")
    if _OUTCOME.search(anchor):
        out.append("narrated_anchor")

    if first_claim and answer_overlap(q, first_claim) >= ANSWER_OVERLAP_MAX:
        out.append("answer_in_question")

    # Only the interrogative clause: "In the hallway, where Art or Patrick sat,
    # what does she believe?" has an ' or ' that is not an alternative being
    # offered to the answerer.
    core = q.split(",", 1)[1] if "," in q else q
    if " or " in core.lower():
        out.append("disjunctive")

    if re.search(r",\s*and (what|how|which|who|why|when|where)\b", q, re.I):
        out.append("two_part")
    if _TRUTH.search(q):
        out.append("truth_reveal")
    out.extend(polar_tail(q))

    if holder:
        forbidden = {f.strip().lower() for f in forbidden_names or ()}
        if _ROLE.search(holder) or holder.strip().lower() in forbidden:
            out.append("role_holder")
    return out


def audit(records: Iterable[dict]) -> Dict[str, object]:
    """Lint many draft/answer records. Each needs ``question``; ``answer_outline``,
    ``holder``, ``q_type`` and ``forbidden_names`` are used when present."""
    counts: Counter = Counter()
    per_type: Dict[str, Counter] = defaultdict(Counter)
    failed = 0
    total = 0
    examples: Dict[str, list] = defaultdict(list)
    for rec in records:
        total += 1
        outline = rec.get("answer_outline") or []
        first = outline[0].get("claim") if outline else None
        names = rec.get("lints_forbidden_names") or rec.get("forbidden_names") or ()
        hits = lint(rec.get("question", ""), first_claim=first,
                    holder=rec.get("holder"), q_type=rec.get("q_type"),
                    forbidden_names=names)
        qt = rec.get("q_type", "?")
        per_type[qt]["n"] += 1
        if hits:
            failed += 1
            per_type[qt]["failed"] += 1
        for h in hits:
            counts[h] += 1
            if len(examples[h]) < 3:
                examples[h].append(rec.get("question", "")[:150])
    return {"total": total, "failed": failed, "counts": counts,
            "per_type": per_type, "examples": examples}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--path", type=Path,
                   default=paths.ANSWERS_DIR / "answers.jsonl",
                   help="JSONL of draft or answer records")
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--show", type=int, default=2, help="example questions per lint")
    args = p.parse_args(argv)

    rows = [json.loads(l) for l in args.path.read_text().splitlines() if l.strip()]
    if args.film:
        want = set(args.film)
        rows = [r for r in rows if r.get("film_id") in want]
    got = audit(rows)
    n = got["total"] or 1
    print(f"{got['total']} question(s); {got['failed']} break at least one rule "
          f"({got['failed'] / n:.0%})\n")
    for name, count in got["counts"].most_common():
        print(f"  {name:<20} {count:>5} ({count / n:>4.0%})")
        for ex in got["examples"][name][: args.show]:
            print(f"      · {ex}")
    print(f"\n{'type':<6}{'n':>5}{'failed':>8}{'rate':>7}")
    for qt in sorted(got["per_type"]):
        c = got["per_type"][qt]
        print(f"{qt:<6}{c['n']:>5}{c['failed']:>8}{c['failed'] / (c['n'] or 1):>7.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
