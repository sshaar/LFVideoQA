"""S2 — gold answer from a draft's outline (QA_DATAGEN_DESIGN §4, prompt P2).

    python -m lfvqa.dataset.qa.answer --sample 20            # answer 20 drafts
    python -m lfvqa.dataset.qa.answer --all                  # answer every draft on disk

Reads ``output/drafts/drafts.jsonl`` (S1), writes ``output/answers/answers.jsonl``,
appending and flushing per record so a crash loses only calls in flight.

The gold answer is prose the *outline* already earned: S1 produced
claims-with-provenance, and P2's only job is to render them as an 80-160 word answer
a careful viewer could give. It must not add reasoning — the classic failure here is
fluent prose asserting more than the record supports, which is what S2's cycle gate
exists to catch (see ``cycle_gate``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel


from lfvqa import paths
from lfvqa.dataset.qa.draft import DRAFT_DIR, _ensure_client

DEFAULT_MODEL = "gpt-5.6-sol"  # must match batch.py _stage_default_model(s2): the batch collects and the replay reads the SAME cache namespace
DEFAULT_MAX_CALLS = 200
ANSWER_DIR = paths.ANSWERS_DIR


class GoldClaim(BaseModel):
    #: Final wording — may tighten the outline's phrasing, never its meaning.
    claim: str
    #: Provenance back to S1. P2 may not invent claims: every entry must point at
    #: a real outline index, and the deterministic check below enforces it.
    outline_index: int
    #: "core" (a complete answer to the question must assert it — graded on
    #: recall) or "context" (premise/setup a correct answer may omit — graded on
    #: contradiction only). Advisory: P4 is the role authority and may demote.
    role: str


class GoldAnswer(BaseModel):
    """P2-v2's return shape (CLAIMS_METRIC_PLAN). Strict mode ignores defaults,
    so every field is required.

    The ``claims`` list IS the grading target from here on — S3 verifies it, S3b
    holds the gold to it, S6 grades every candidate against it. v1 asked only for
    ``covered_claims`` indices, which made coverage *reportable* but left the
    outline as the claim set whether or not the prose asserted it; that is one of
    the two gaps behind the gold scoring 0.474 on its own rubric."""
    answer: str
    claims: List[GoldClaim]
    #: Outline indices deliberately not rendered — a dropped claim costs nothing,
    #: a claim the gold does not assert poisons every grade computed with it.
    dropped: List[int]
    dropped_why: str


P2_SYSTEM = """\
You write the gold answer for a film-QA dataset, and the CLAIM SET it will be \
graded by. Both come from the ANSWER_OUTLINE; you may not add content to either.

THE CONTRACT. Every claim you return must be plainly asserted by your prose, and \
every substantive assertion in your prose must be backed by a claim you return. \
The claim set IS the grading rubric: an answer is scored by which of these claims \
it asserts and which it contradicts. A claim your prose only implies will fail \
that test — assert it or drop it.

PROSE. 60-140 words, as a careful viewer would give it — natural register: \
normal capitalisation (Charlie Cale, never CHARLIE CALE), pronouns are fine once \
a person is established, no filler ("In other words..."). Hedge claims the \
outline hedges; never hedge a confident claim into vagueness. Name evidence \
moments approximately ("just after the argument on the stairs"), never scene \
ids, event ids, or timestamps in seconds. Use the question's naming rules: \
name_budget and named_later freely, forbidden_names never — describe those \
people instead.

CLAIMS. Rewrite each outline claim you keep as one self-contained, judgeable \
proposition, <=25 words: name the people (no pronouns), one assertion each, no \
annotation vocabulary, non-overlapping. Keep the outline's meaning exactly — do \
not strengthen, weaken, or merge. A grader reads each claim alone against a \
candidate answer and must be able to say asserted / contradicted / omitted.
- ATOMIC: one assertion means one. Never join assertions with "while", \
"because", "and then". Split a compound outline claim into several claims \
sharing its outline_index — a grader must never have to decide which half of a \
claim an answer satisfied.
- NO LOCATORS: the claim asserts content, not place or time. "On Arthur's phone \
call, Monk learns of the offer" penalises an answer that has Monk learning it \
but names the moment differently — write "Monk learns that a publisher offered \
$750,000". Where and when belong to the question and the prose.
- Names in claims are written normally (Charlie Cale), never in screenplay \
capitals (CHARLIE CALE).

ROLE — what the QUESTION requires, not what the outline contains. For each claim:
- "core": a complete, correct answer to THE QUESTION must assert it. Ask: could \
an answer omit this and still fully answer what was asked? If yes, it is not core.
- "context": premise, setup, or supporting fact — restating the question's own \
scenario, naming who spoke, background the question did not ask to be traced. A \
correct answer may omit it; only contradicting it is an error.
Answers are graded on recall over CORE claims alone. A padded core set punishes \
every correct answer for the padding; when unsure, "context". At least two claims \
should be core — fewer means the outline did not carry the question's content, \
which is worth saying in dropped_why rather than inflating a context claim.

DROPPING. If an outline claim cannot be honestly asserted in the prose — too \
weakly grounded, or it would not survive a viewer's scrutiny — drop it: list its \
index in dropped and say why in dropped_why. A dropped claim costs nothing; a \
claim the gold itself does not assert poisons every grade computed with it. Never \
pad the prose to cover a claim.

Return ONLY the JSON object."""

P2_FINGERPRINT = hashlib.sha1(P2_SYSTEM.encode()).hexdigest()[:8]


def build_user_prompt(draft: dict) -> str:
    outline = "\n".join(
        f"  [{i}] {c['claim']}   (provenance: {c['source_path']})"
        for i, c in enumerate(draft.get("answer_outline", []) or []))
    naming = {
        "name_budget": draft.get("name_budget", []),
        "named_later": [d["name"] for d in draft.get("named_later", []) or []],
        "forbidden_names": draft.get("forbidden_names", []),
    }
    return (f"QUESTION_TYPE: {draft['q_type']}\n"
            f"QUESTION: {draft['question']}\n\n"
            f"ANSWER_OUTLINE:\n{outline}\n\n"
            f"NAMING: {json.dumps(naming)}")


def answer_for(draft: dict, model: str = DEFAULT_MODEL,
               effort: str = "medium") -> GoldAnswer:
    _ensure_client()
    from lfvqa.common.cache import set_active_model
    from lfvqa.common.openai.llm import run_pass

    set_active_model(model)
    key = (f"[qagen-s2]:[{P2_FINGERPRINT}]:[{draft['film_id']}]:[{draft['q_type']}]:"
           f"[{draft['holder']}]:[{draft['anchor']['scene_id']}]:[{draft['draft_index']}]")
    return run_pass(P2_SYSTEM, build_user_prompt(draft), GoldAnswer,
                    cache_key=key, model=model, effort=effort)


#: Deterministic floor for the finalized claim set. Mirrors claims.MIN_CLAIMS:
#: below it the question would be retired at S3 anyway, so failing here is
#: cheaper than failing there.
CLAIMS_MIN = 2


def answer_checks(draft: dict, gold: GoldAnswer) -> List[str]:
    """Mechanical checks on P2-v2's contract. A prompt rule is a request; these
    are the parts a regex can hold it to. The prose→claims direction (no orphan
    assertions) needs entailment and belongs to S3b's judge, not here."""
    out: List[str] = []
    n_outline = len(draft.get("answer_outline", []) or [])
    real = [c for c in gold.claims if (c.claim or "").strip()]
    core = [c for c in real if c.role != "context"]
    if len(core) < CLAIMS_MIN:
        out.append("too_few_claims")   # counted over CORE: context is not content
    if any(not (0 <= c.outline_index < n_outline) for c in real):
        out.append("claim_without_provenance")     # P2 invented a claim
    # Two claims sharing an outline index is deliberately ALLOWED: the pilot
    # showed S2 splitting one compound outline claim into two atomic ones
    # ("the sirens were a medical emergency" + "the police were not pursuing"),
    # which is atomization, not invention — provenance still points at a real
    # outline claim, and atomic claims are what PJ can actually judge.
    kept_idx = [c.outline_index for c in real]
    accounted = set(kept_idx) | {i for i in gold.dropped if 0 <= i < n_outline}
    if accounted != set(range(n_outline)):
        out.append("unaccounted_outline_claim")    # neither kept nor dropped
    if gold.dropped and not gold.dropped_why.strip():
        out.append("drop_without_reason")
    # Style, learned from the pilot: compounds made the judge grade half-claims
    # (it strictly refused them — correctly), locators made a content match read
    # as a contradiction, and screenplay capitals leaked from the roster.
    import re as _re
    for c in real:
        text = c.claim
        if _re.search(r"\b(while|because|and then)\b", text, _re.I):
            if "compound_claim" not in out:
                out.append("compound_claim")
        if _re.match(r"^(On|In|At|After|Before|During|By)\b[^,]{2,45},", text):
            if "locator_in_claim" not in out:
                out.append("locator_in_claim")
        if _re.search(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})+\b", text):
            if "caps_name_in_claim" not in out:
                out.append("caps_name_in_claim")
    words = len(gold.answer.split())
    if not 40 <= words <= 180:                     # soft bounds around 60-140
        out.append("answer_length")
    return out


def to_record(draft: dict, gold: GoldAnswer, model: str,
              effort: str = "medium") -> dict:
    from lfvqa.dataset.qa.ids import example_id
    n_outline = len(draft.get("answer_outline", []) or [])
    claims = [{"claim": c.claim, "outline_index": c.outline_index,
               "role": ("context" if c.role == "context" else "core")}
              for c in gold.claims if (c.claim or "").strip()]
    return {
        "example_id": example_id(draft),
        "film_id": draft["film_id"], "q_type": draft["q_type"],
        "holder": draft["holder"], "anchor": draft["anchor"],
        "draft_index": draft.get("draft_index", 0),
        "question": draft["question"],
        "gold_answer": gold.answer,
        "answer_outline": draft.get("answer_outline", []),
        # THE claim set (CLAIMS_METRIC_PLAN): finalized wording with provenance.
        # S3 verifies these against the belief record; S3b holds the gold to them.
        "claims": claims,
        "dropped": sorted({i for i in gold.dropped if 0 <= i < n_outline}),
        "dropped_why": gold.dropped_why,
        "checks": answer_checks(draft, gold),
        "distractor": draft.get("distractor", ""),
        "name_budget": draft.get("name_budget", []),
        "named_later": draft.get("named_later", []),
        "forbidden_names": draft.get("forbidden_names", []),
        "word_count": len(gold.answer.split()),
        "model": model, "effort": effort, "p2_fingerprint": P2_FINGERPRINT,
        # Not yet run: needs the local Qwen pass2 extractor (see cycle_gate).
        "cycle_gate": None,
    }


def load_drafts(path: Path = DRAFT_DIR / "drafts.jsonl") -> List[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found — run: python -m lfvqa.dataset.qa.draft --sample N")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, default=None, help="answer only N drafts")
    p.add_argument("--all", action="store_true", help="answer every draft on disk")
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--q-type", action="append", default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS,
                   help="hard stop; refuses rather than overspending")
    p.add_argument("--out", type=Path, default=ANSWER_DIR)
    p.add_argument("--drafts", type=Path, default=DRAFT_DIR / "drafts.jsonl",
                   help="draft file to answer (a pilot set can live outside the "
                        "default drafts dir without mixing eras)")
    args = p.parse_args(argv)

    if not args.sample and not args.all:
        p.error("pass --sample N or --all")

    drafts = load_drafts(args.drafts)
    if args.film:
        drafts = [d for d in drafts if d["film_id"] in set(args.film)]
    if args.q_type:
        drafts = [d for d in drafts if d["q_type"] in set(args.q_type)]
    if args.sample:
        drafts = drafts[: args.sample]
    if len(drafts) > args.max_calls:
        raise SystemExit(f"{len(drafts)} drafts > --max-calls {args.max_calls}. "
                         f"Raise it deliberately.")
    if not drafts:
        print("no drafts matched")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "answers.jsonl"
    existing = path.read_text().splitlines() if path.exists() else []
    seen = {json.loads(line)["question"] for line in existing if line.strip()}
    todo = [d for d in drafts if d["question"] not in seen]
    print(f"answering {len(todo)} draft(s) ({len(drafts) - len(todo)} already done) "
          f"with {args.model}, {args.workers} workers; cached calls are free\n")

    written = 0
    with path.open("a") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(answer_for, d, args.model, args.effort): d
                   for d in todo}
        done = 0
        for future in as_completed(futures):
            done += 1
            draft = futures[future]
            try:
                gold = future.result()
            except Exception as exc:
                print(f"  !! {draft['film_id']}/{draft['q_type']}: "
                      f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)
                continue
            fh.write(json.dumps(to_record(draft, gold, args.model,
                                          args.effort)) + "\n")
            fh.flush()
            written += 1
            if done % 10 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)} answered, {written} written", flush=True)

    print(f"\nwrote {written} answer(s) -> {path}  ({len(existing) + written} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
