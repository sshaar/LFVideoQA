"""Answer factuality: an answer's own statements against the whole screenplay.

The claims metric (``lfvqa.dataset.qa.claims``) asks one thing of an answer: does
it state each rubric claim? Its judge never sees the film. An answer can
therefore assert "Brittany rejects Monk's defense" inside an invented account of
the scene and be credited in full — the title-only arms do exactly that, and
neither ``precision`` (asserted / attempted) nor ``contradiction`` notices,
because both are computed over rubric claims and nothing an answer invents is a
rubric claim.

This pass measures what that one cannot. The judge reads the film's WHOLE
screenplay — not the anchor scene: an answer may speak about any part of the
film, and "this never happens" can only be established against all of it — and
returns two things:

``statements``
    The answer's checkable statements about the film, each ``supported``,
    ``contradicted`` or ``absent`` (the screenplay has nothing of the kind).

``claims``
    For each CORE rubric claim: ``grounded`` (the answer states it and the
    account it gives for it is the screenplay's), ``ungrounded`` (it states it,
    but through an account the screenplay contradicts or does not contain), or
    ``not_stated``.

Scores (``score``):

    factuality      = supported / (supported + contradicted + absent)
    grounded recall = grounded core claims / core claims
    strict          = every core claim grounded AND no contradicted/absent
                      statement

The gold answer is the calibration: it was written from the screenplay, so it
must come out ~fully supported and ~fully grounded. If it does not, the judge is
unreliable at this context length and no arm's number means anything.

Batch only. ``judge_answer`` reaches ``run_pass`` and is for the batch collector
(``lfvqa qa.batch create --stage fgrade``); everything else here reads the call
cache and refuses on a miss, so no judge call is ever made synchronously.

    lfvqa qa.batch --batch-dir D create --stage fgrade --grade ANSWERS.jsonl
    lfvqa qa.batch --batch-dir D check | download | process
    python -m lfvqa.dataset.qa.factuality --report ANSWERS.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel

from lfvqa.dataset.qa import claims as C

DEFAULT_JUDGE = C.DEFAULT_JUDGE

#: Cap on extracted statements. A 220-word answer rarely holds more distinct
#: film facts than this; the cap bounds output cost, and the prompt asks for the
#: statements in the order the answer makes them so a cap cuts the tail, not a
#: judge-chosen subset.
MAX_STATEMENTS = 14


class _Statement(BaseModel):
    text: str
    label: str          # supported | contradicted | absent
    why: str


class _ClaimGround(BaseModel):
    id: str
    label: str          # grounded | ungrounded | not_stated


class FactOut(BaseModel):
    statements: List[_Statement]
    claims: List[_ClaimGround]


PF_SYSTEM = f"""\
You check an ANSWER to a question about a film against the film's SCREENPLAY, \
which is given in full and is the only evidence. Your own knowledge of the film, \
its plausibility and its genre are not evidence.

Part 1 — statements. List the ANSWER's distinct factual statements about the \
film: what happens, who says or does what, what a character knows, believes, \
learns or intends, and when or where. Take them in the order the answer makes \
them, at most {MAX_STATEMENTS}, merging repeats. Skip commentary on themes, \
tone or meaning, statements about the production (director, actors, release), \
and statements about the answer's own source or limits ("the transcript does \
not show"). An answer that declines the question has no statements. \
Label each one:
- "supported" — the screenplay shows it, or it follows directly from what the \
screenplay shows.
- "contradicted" — the screenplay shows otherwise: a different person, event, \
cause, order, place, or the opposite attitude or knowledge.
- "absent" — nothing in the screenplay corresponds to it. A statement that puts \
an invented event, line or character into the film is "absent", however \
plausible it sounds.
Give a "why" of at most 20 words naming the scene number(s) you relied on.

Part 2 — claims. For each numbered CLAIM (each is true of the film), one label:
- "grounded" — the answer states the claim's content, AND what the answer says \
to establish it (the event, speaker, cause or circumstance it attaches the \
claim to) is supported by the screenplay. A bare, correct statement of the \
claim with no further account is grounded.
- "ungrounded" — the answer states the claim's content, but attaches it to an \
account the screenplay contradicts or does not contain: the right conclusion \
reached through the wrong scene, the wrong event, or an invented one.
- "not_stated" — the answer does not state the claim's content, or contradicts it.
Return ONLY the JSON object: every statement, and one label per claim id."""

PF_FINGERPRINT = hashlib.sha1(PF_SYSTEM.encode()).hexdigest()[:8]


@lru_cache(maxsize=4)
def screenplay(film: str) -> str:
    """The whole screenplay, exactly as the ``script`` arm reads it."""
    from lfvqa.baselines.textqa import transcript
    return transcript.render_script(film)


def core_claims(rec: dict) -> List[dict]:
    return [c for c in C.kept_claims(rec) if c.get("role", "core") == "core"]


def _prompt(rec: dict, answer: str) -> str:
    """Screenplay FIRST: it is the film-sized prefix every question and every arm
    of that film shares, so it is what the prompt cache can reuse."""
    listing = "\n".join(f"[{c['id']}] {c['claim']}" for c in core_claims(rec))
    return (f"SCREENPLAY:\n{screenplay(rec['film_id'])}\n\n"
            f"QUESTION:\n{rec['question']}\n\nCLAIMS:\n{listing}\n\n"
            f"ANSWER:\n{answer}")


def fact_key(rec: dict, answer: str, judge: str = DEFAULT_JUDGE) -> str:
    """Cache key. No prompt text in it, so every input is digested: the
    screenplay (a re-parse must not replay), the core claim listing (a
    re-verified question changes it) and the answer."""
    listing = "\n".join(f"[{c['id']}] {c['claim']}" for c in core_claims(rec))
    sd = hashlib.sha1(screenplay(rec["film_id"]).encode()).hexdigest()[:8]
    cd = hashlib.sha1((rec["question"] + "\n" + listing).encode()).hexdigest()[:8]
    ad = hashlib.sha1((answer or "").encode()).hexdigest()[:16]
    return (f"[qagen-claims-factuality]:[{PF_FINGERPRINT}]:[{rec['example_id']}]:"
            f"[{judge}]:[{sd}]:[{cd}]:[{ad}]")


def judge_answer(rec: dict, answer: str, judge: str = DEFAULT_JUDGE,
                 effort: str = "medium") -> FactOut:
    """One judgement. Reaches ``run_pass`` — call it ONLY under the batch
    collector, which records a miss instead of paying for it."""
    return C._call(PF_SYSTEM, _prompt(rec, answer), FactOut,
                   fact_key(rec, answer, judge), judge, effort)


def cached(rec: dict, answer: str, judge: str = DEFAULT_JUDGE,
           effort: str = "medium") -> Optional[dict]:
    """The stored judgement, or None. Never calls the judge."""
    from lfvqa.common.cache import get_cached_response, set_active_model
    from lfvqa.common.openai.llm import DEFAULT_EFFORT, DEFAULT_VERBOSITY
    set_active_model(judge)
    key = fact_key(rec, answer, judge)
    if effort != DEFAULT_EFFORT:
        key = f"{key}:[eff={effort},verb={DEFAULT_VERBOSITY}]"
    return get_cached_response(key)


# --------------------------------------------------------------------------- #
# Packed mode: several answers to ONE question in one request.
#
# 97% of an unpacked request is the screenplay, re-sent for every answer. Packed,
# the screenplay is sent once per question and the answers ride behind it. The
# rules are PF_SYSTEM's, word for word; the only addition is the instruction to
# judge each answer on its own. Own key namespace and fingerprint: a packed
# verdict never replays as an unpacked one or the reverse.
# --------------------------------------------------------------------------- #

class _PackedAnswer(BaseModel):
    answer_id: str
    statements: List[_Statement]
    claims: List[_ClaimGround]


class FactPackOut(BaseModel):
    answers: List[_PackedAnswer]


PF_PACK_SYSTEM = PF_SYSTEM.replace(
    "Return ONLY the JSON object: every statement, and one label per claim id.",
    "You are given several ANSWERS to the same question, labelled A1, A2, ... "
    "They were written independently by different systems. Do Part 1 and Part 2 "
    "for EACH answer separately and completely, as if it were the only one: an "
    "answer is never evidence for or against another answer, and what one "
    "answer says must not change any label you give another.\n"
    "Return ONLY the JSON object: one entry per answer id, each with every "
    "statement of that answer and one label per claim id.")
assert PF_PACK_SYSTEM != PF_SYSTEM
PF_PACK_FINGERPRINT = hashlib.sha1(PF_PACK_SYSTEM.encode()).hexdigest()[:8]


def pack_order(rec: dict, answers: List[str]) -> List[str]:
    """Distinct answers in a fixed pseudo-random order per question, so an arm's
    position in the pack is not the same for every question (a position effect
    would otherwise read as an arm effect)."""
    uniq = sorted(set(a or "" for a in answers))
    return sorted(uniq, key=lambda a: hashlib.sha1(
        (rec["example_id"] + "|" + a).encode()).hexdigest())


def _pack_prompt(rec: dict, ordered: List[str]) -> str:
    listing = "\n".join(f"[{c['id']}] {c['claim']}" for c in core_claims(rec))
    body = "\n\n".join(f"ANSWER A{i + 1}:\n{a}" for i, a in enumerate(ordered))
    return (f"SCREENPLAY:\n{screenplay(rec['film_id'])}\n\n"
            f"QUESTION:\n{rec['question']}\n\nCLAIMS:\n{listing}\n\n{body}")


def pack_key(rec: dict, ordered: List[str], judge: str = DEFAULT_JUDGE) -> str:
    listing = "\n".join(f"[{c['id']}] {c['claim']}" for c in core_claims(rec))
    sd = hashlib.sha1(screenplay(rec["film_id"]).encode()).hexdigest()[:8]
    cd = hashlib.sha1((rec["question"] + "\n" + listing).encode()).hexdigest()[:8]
    ad = hashlib.sha1("\x1e".join(ordered).encode()).hexdigest()[:16]
    return (f"[qagen-claims-factuality-pack]:[{PF_PACK_FINGERPRINT}]:"
            f"[{rec['example_id']}]:[{judge}]:[{sd}]:[{cd}]:[n={len(ordered)}]:[{ad}]")


def packs(rec: dict, answers: List[str], size: int) -> List[List[str]]:
    ordered = pack_order(rec, answers)
    return [ordered[i:i + size] for i in range(0, len(ordered), size)]


def judge_pack(rec: dict, ordered: List[str], judge: str = DEFAULT_JUDGE,
               effort: str = "medium") -> FactPackOut:
    """One packed judgement. Batch collector only (see ``judge_answer``)."""
    return C._call(PF_PACK_SYSTEM, _pack_prompt(rec, ordered), FactPackOut,
                   pack_key(rec, ordered, judge), judge, effort)


def cached_packed(rec: dict, answers: List[str], size: int,
                  judge: str = DEFAULT_JUDGE, effort: str = "medium"
                  ) -> Dict[str, Optional[dict]]:
    """answer text -> its judgement from the packed run (None where the pack is
    not in the cache or the judge dropped that answer id). Never calls out."""
    from lfvqa.common.cache import get_cached_response, set_active_model
    from lfvqa.common.openai.llm import DEFAULT_EFFORT, DEFAULT_VERBOSITY
    set_active_model(judge)
    out: Dict[str, Optional[dict]] = {}
    for ordered in packs(rec, answers, size):
        key = pack_key(rec, ordered, judge)
        if effort != DEFAULT_EFFORT:
            key = f"{key}:[eff={effort},verb={DEFAULT_VERBOSITY}]"
        got = get_cached_response(key)
        by_id = {a.get("answer_id", "").strip().upper(): a
                 for a in (got or {}).get("answers", [])}
        for i, text in enumerate(ordered):
            out[text] = by_id.get(f"A{i + 1}")
    return out


def score(rec: dict, out: dict) -> dict:
    """Per-answer counts. Unknown labels fall to the unfavourable side: a
    statement label the judge mangled is not ``supported``, a claim it skipped
    is ``not_stated``."""
    st = [s.get("label") for s in out.get("statements", [])]
    sup = sum(1 for l in st if l == "supported")
    con = sum(1 for l in st if l == "contradicted")
    absent = len(st) - sup - con
    by_id = {c.get("id"): c.get("label") for c in out.get("claims", [])}
    core = core_claims(rec)
    grounded = sum(1 for c in core if by_id.get(c["id"]) == "grounded")
    ungrounded = sum(1 for c in core if by_id.get(c["id"]) == "ungrounded")
    return {"n_statements": len(st), "supported": sup, "contradicted": con,
            "absent": absent, "n_core": len(core), "grounded": grounded,
            "ungrounded": ungrounded,
            "strict": int(bool(core) and grounded == len(core)
                          and con == 0 and absent == 0)}


def pool(rows: List[dict]) -> dict:
    """Pooled scores over per-answer ``score`` rows."""
    tot = defaultdict(int)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, int):
                tot[k] += v
    n_st = tot["n_statements"] or 1
    stated = tot["grounded"] + tot["ungrounded"]
    return {"n": len(rows),
            "statements_per_answer": tot["n_statements"] / (len(rows) or 1),
            "factuality": tot["supported"] / n_st,
            "contradicted": tot["contradicted"] / n_st,
            "absent": tot["absent"] / n_st,
            "no_statements": sum(1 for r in rows if not r["n_statements"])
                             / (len(rows) or 1),
            "grounded_recall": tot["grounded"] / (tot["n_core"] or 1),
            "stated_recall": stated / (tot["n_core"] or 1),
            "grounded_of_stated": tot["grounded"] / (stated or 1),
            "strict": tot["strict"] / (len(rows) or 1)}


def report(answers_path: Path, judge: str = DEFAULT_JUDGE,
           effort: str = "medium") -> Dict[str, dict]:
    """Cache-only report over an answers file, grouped by its ``arm`` field."""
    by_key = {C._join_key(r["film_id"], r["question"]): r
              for r in C.load_claims() if not r["retired"]}
    per_arm: Dict[str, List[dict]] = defaultdict(list)
    missing = defaultdict(int)
    for line in answers_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec = by_key.get(C._join_key(row.get("film_id", ""), row.get("question", "")))
        if rec is None:
            continue
        arm = row.get("arm", answers_path.parent.name)
        out = cached(rec, row.get("answer", ""), judge, effort)
        if out is None:
            missing[arm] += 1
            continue
        s = score(rec, out)
        s.update(example_id=rec["example_id"], q_type=rec["q_type"],
                 film_id=rec["film_id"])
        per_arm[arm].append(s)
    result = {arm: pool(rows) for arm, rows in per_arm.items()}
    hdr = (f"{'arm':44} {'n':>4} {'stmts':>5} {'fact':>6} {'contr':>6} {'absent':>6} "
           f"{'stated':>6} {'ground':>6} {'g/st':>6} {'strict':>6}")
    print(hdr)
    for arm, p in result.items():
        print(f"{arm[:44]:44} {p['n']:4d} {p['statements_per_answer']:5.1f} "
              f"{p['factuality']:6.1%} {p['contradicted']:6.1%} {p['absent']:6.1%} "
              f"{p['stated_recall']:6.1%} {p['grounded_recall']:6.1%} "
              f"{p['grounded_of_stated']:6.1%} {p['strict']:6.1%}"
              + (f"   ({missing[arm]} not judged)" if missing[arm] else ""))
    for arm, n in missing.items():
        if arm not in result:
            print(f"{arm[:44]:44}    0   — {n} answer(s), none judged yet")
    return {"arms": result, "rows": per_arm}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report", type=Path, required=True, metavar="ANSWERS_JSONL")
    p.add_argument("--judge", default=DEFAULT_JUDGE)
    p.add_argument("--effort", default="medium")
    p.add_argument("--out", type=Path, default=None,
                   help="write per-answer rows and pooled scores as JSON")
    a = p.parse_args(argv)
    got = report(a.report, a.judge, a.effort)
    if a.out:
        a.out.write_text(json.dumps(got, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
