"""The claims metric — verify a question's claim set, then grade answers by it.

    python -m lfvqa.dataset.qa.claims --all                    # S3: build claims.jsonl
    python -m lfvqa.dataset.qa.claims --all --selftest         # + S3b: gold must pass
    python -m lfvqa.dataset.qa.claims --grade data/runs/.../answers.jsonl

Replaces the rubric as the benchmark metric.
The rubric compiled its items from the belief *record* while S2 rendered the
*outline*, and the two were never reconciled — so the gold answer scored 0.474
against its own rubric and every number divided by a ceiling nobody had checked.
This module is built around the invariant that design broke:

    **The gold answer scores ~1.0 on the metric, by construction.**

One claim set per question. Born in S1 (``answer_outline``), finalized in S2
(P2-v2's ``claims``), verified here against the belief record (P4), and graded —
for the GOLD (S3b) and for every candidate answer (S6) — by the same judge call
(PJ). A metric the gold cannot pass cannot ship, because the gold is graded by
the identical machinery as every baseline.

Scoring is two numbers, never summed — and not over one denominator::

    recall        = # asserted core claims     / # core claims
    contradiction = # contradicted kept claims / # kept claims

``core`` vs ``context`` is the over-claiming fix (2026-08-18): 19% of the shipped
answers carry >=6 outline claims — one N1 has 18, a full chronology — and a claim
set padded with setup marks a correct, responsive answer down for omitting what
the question never asked. P4 assigns the role; recall is earned on the asked-for
content alone, while contradicting ANY kept claim (setup included: the baselines
really did invert who says the girlfriend line) still costs.

No weights, no pitfalls, no ``net``. The rubric's pitfalls were true statements
about the scene penalised −3 for being said; the failure they aimed at (answering
with the world-fact instead of the belief) survives as *diagnostics* — the
premise-denial regex and the distractor-hit check — which are reported beside the
score and never subtracted from it.

Model split (maintainer decision, 2026-08-18): **PJ judges on gpt-5.6-luna** —
the 3-way per-claim verdict is a far simpler task than the rubric's item
entailment, and luna's rate class makes corpus re-grades cheap. **P4 verifies on
gpt-5.6-sol** — it runs once per question, and a wrong claim admitted there
corrupts every grade computed afterwards. Both go through ``run_pass``, so the
Batch API collector intercepts them like every other qagen stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel

from lfvqa import paths
from lfvqa.dataset.qa import textsim
from lfvqa.dataset.qa.draft import _ensure_client
from lfvqa.dataset.qa.holder_labels import label_for

#: PJ (the judge: S3b gold gate + S6 answer grading). Maintainer's call over the
#: E2 result against luna — see the module docstring and the plan's decision 3.
DEFAULT_JUDGE = "gpt-5.6-luna"
#: P4 (one-shot entailment of the claim set against the belief record).
DEFAULT_VERIFIER = "gpt-5.6-sol"

#: A question whose verified claim set shrinks below this is retired: a one-claim
#: question is a coin flip, and a zero-claim question is S1's `thin` verdict
#: arriving late. S1's outline contract (2-4 claims) makes 2 the natural floor.
MIN_CLAIMS = 2

CLAIMS_DIR = paths.CLAIMS_DIR

DEFAULT_MAX_CALLS = 800


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class _VerifyVerdict(BaseModel):
    index: int
    label: str          # entailed | not_entailed | contradicted
    #: core — a complete, correct answer to the question must assert it;
    #: context — premise or supporting fact a correct answer may omit.
    role: str
    why: str


class VerifyOut(BaseModel):
    """P4's return shape."""
    verdicts: List[_VerifyVerdict]


class _GradeVerdict(BaseModel):
    id: str
    label: str          # asserted | contradicted | omitted


class GradeOut(BaseModel):
    """PJ's return shape. Verdicts are per-id, not per-position, so a claim
    dropped later never shifts its neighbours' cached verdicts."""
    verdicts: List[_GradeVerdict]


class RepairOut(BaseModel):
    """S2b's return shape: the rewritten gold prose, nothing else."""
    gold_answer: str


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

P4_SYSTEM = """\
You verify the claims of a film-QA gold answer against that film's belief record \
and scene window — the same evidence the question was drafted from — and decide \
which of them the QUESTION actually requires.
For each numbered CLAIM, give two judgements.
label:
- "entailed" — the BELIEF_RECORD or SCENE_WINDOW supports it; a careful reader \
must conclude it.
- "not_entailed" — plausible, but the evidence shown does not establish it.
- "contradicted" — the evidence shown says otherwise.
Judge label ONLY against the evidence shown. Plausibility, film knowledge, and \
narrative sense are not evidence. Default to "not_entailed" when unsure: a wrong \
claim corrupts every answer graded against it, while a dropped claim costs one \
point of coverage.
role:
- "core" — a complete, correct answer to THE QUESTION must assert this claim. \
Ask: could an answer omit it and still fully answer what was asked? If yes, it \
is not core.
- "context" — premise, setup, or supporting fact. Restating the question's own \
scenario, naming who spoke, background chronology the question did not ask to be \
traced. A correct answer may omit it; only contradicting it is an error.
Answers are graded on recall over CORE claims alone, so a padded core set \
punishes every correct answer for the padding. When unsure, "context".
Return ONLY the JSON object, one verdict per index."""

PJ_SYSTEM = """\
You grade an ANSWER against the CLAIMS of a film-QA question.
For each numbered claim, exactly one label:
- "asserted" — the answer states the claim's content, in any wording. Hedged but \
committed ("she seems not to buy it") still asserts.
- "contradicted" — the answer states something incompatible with the claim: the \
opposite polarity, the wrong holder, the wrong source, the inverted direction. \
Merely discussing the topic is not this.
- "omitted" — neither: the answer does not address the claim's content, or \
addresses it too vaguely to commit either way. An answer that declines the \
question omits every claim.
Judge each claim independently, only against the ANSWER's text. The answer's \
extra content is not graded here and must not influence any verdict.
Return ONLY the JSON object, one verdict per claim id."""

S2B_SYSTEM = """\
You rewrite a film-QA gold answer after verification pruned its claim set. The \
CLAIMS listed are the answer's complete verified content — everything the new \
prose may say.
Write a GOLD_ANSWER that:
- asserts every listed claim, each recognisably, in any natural wording and order;
- asserts NOTHING beyond the listed claims — no new facts, names, motives, \
places, or qualifiers; content that was pruned must not survive in the prose;
- reads as one plain answer to the QUESTION: no claim numbers, no lists, no \
meta-commentary, character names in normal case;
- stays within 120 words.
Return ONLY the JSON object."""

P4_FINGERPRINT = hashlib.sha1(P4_SYSTEM.encode()).hexdigest()[:8]
PJ_FINGERPRINT = hashlib.sha1(PJ_SYSTEM.encode()).hexdigest()[:8]
S2B_FINGERPRINT = hashlib.sha1(S2B_SYSTEM.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- #
# The claim set of a record
# --------------------------------------------------------------------------- #

def claims_of(rec: dict) -> List[dict]:
    """``[{id, claim, outline_index}]`` for an answers.jsonl record, either era.

    P2-v2 records carry ``claims`` (the finalized wording, S2's contract). The
    shipped 519 predate the contract and carry only ``answer_outline`` — their
    outline claims ARE the claim set, unpolished, which is exactly how both
    hand-grading passes treated them. Ids are stable (``c1``..) so cached PJ
    verdicts survive a later claim being dropped.
    """
    finalized = rec.get("claims")
    if finalized:
        raw = [(c.get("claim", ""), c.get("outline_index", i))
               for i, c in enumerate(finalized)]
    else:
        raw = [(c.get("claim", ""), i)
               for i, c in enumerate(rec.get("answer_outline", []) or [])]
    return [{"id": f"c{i + 1}", "claim": text, "outline_index": idx}
            for i, (text, idx) in enumerate(raw) if text.strip()]


def _call(system: str, user: str, schema, key: str, model: str,
          effort: str = "medium"):
    _ensure_client()
    from lfvqa.common.cache import set_active_model
    from lfvqa.common.openai import llm
    set_active_model(model)
    return llm.run_pass(system, user, schema, cache_key=key, model=model,
                        effort=effort)


# --------------------------------------------------------------------------- #
# S3 — verify (P4)
# --------------------------------------------------------------------------- #

#: Ceiling on the rendered evidence, in characters. The largest basis on disk is
#: ~95k compact (a Q8 arc), so this is a backstop, not a working limit. The first
#: pilot used the rubric's 6000-char cap with indent=1 and showed P4 about 5% of
#: every arc record — only the earliest claims survived, 7 of 13 questions were
#: wrongly retired, and the verdicts blamed the claims ("the record does not
#: mention Campbell") when the record had been cut off before Campbell appeared.
EVIDENCE_CHAR_CAP = 120_000


def _render_evidence(basis: List[dict], scenes: Optional[List[dict]]) -> str:
    """BELIEF_RECORD + SCENE_WINDOW, compact, truncated only at whole-record
    boundaries and never silently — a marker line says what was dropped."""
    parts = ["BELIEF_RECORD:"]
    used = 20
    dropped = 0
    for record in basis:
        line = json.dumps(record)
        if used + len(line) > EVIDENCE_CHAR_CAP:
            dropped += 1
            continue
        parts.append(line)
        used += len(line)
    if dropped:
        parts.append(f"[... {dropped} record(s) omitted for length ...]")
    if scenes:
        parts.append("\nSCENE_WINDOW (pass-1 scenes around the anchor — the "
                     "drafter saw these too):")
        for scene in scenes:
            line = json.dumps(scene)
            if used + len(line) > EVIDENCE_CHAR_CAP:
                parts.append("[... scene window truncated for length ...]")
                break
            parts.append(line)
            used += len(line)
    return "\n".join(parts)


def evidence_for(ans: dict) -> Optional[dict]:
    """The evidence P4 judges against: the basis PLUS the anchor scene window.

    The window matters because S1 drafted from both — "the fixed poker table" and
    "chugging water, spilling jam" are scene-window facts, not belief records —
    and the first pilot showed P4 the basis alone, so it correctly refused claims
    it was never shown the evidence for. Q4, hand-graded 2/2 on both arms, was
    retired exactly this way. Verify must see what the drafter saw.
    """
    from lfvqa.dataset.qa.context import _scene_slice
    from lfvqa.dataset.qa.records import load_film
    from lfvqa.dataset.qa.rubric import basis_for

    basis = basis_for(ans["film_id"], ans["q_type"], ans.get("holder"),
                      (ans.get("anchor") or {}).get("scene_id"))
    if basis is None:
        return None
    film = load_film(ans["film_id"])
    scenes = (_scene_slice(film, (ans.get("anchor") or {}).get("scene_id"))
              if film is not None else [])
    return {"basis": basis, "scenes": scenes}


def verify_question(ans: dict, basis: List[dict], model: str = DEFAULT_VERIFIER,
                    effort: str = "medium",
                    scenes: Optional[List[dict]] = None) -> dict:
    """One claims.jsonl record: the claim set with per-claim verdicts.

    ``entailed`` keeps a claim; anything else drops it — recorded with the
    verdict, never silently. The user prompt's digest rides in the cache key
    because both the claim wording and the basis can change under a stable
    example_id (a redraft, a belief-corpus fix), and replaying the old verdicts
    against new claims is the silent-wrong-cache failure this repo has already
    paid for twice.
    """
    claims = claims_of(ans)
    listing = "\n".join(f"[{i}] {c['claim']}" for i, c in enumerate(claims))
    evidence = _render_evidence(basis, scenes)
    digest = hashlib.sha1((listing + evidence).encode()).hexdigest()[:8]
    key = (f"[qagen-claims-verify]:[{P4_FINGERPRINT}]:[{ans['example_id']}]:"
           f"[{digest}]")
    got = _call(P4_SYSTEM,
                f"QUESTION: {ans['question']}\n\nCLAIMS:\n{listing}\n\n"
                f"{evidence}",
                VerifyOut, key, model, effort)
    by_index = {v.index: v for v in got.verdicts}
    for i, claim in enumerate(claims):
        verdict = by_index.get(i)
        claim["verdict"] = verdict.label if verdict else "not_entailed"
        # P4 is the role authority for BOTH eras: the shipped 519 carry no roles,
        # and on new records S2's proposal is advisory — one authority, or the
        # two drift the way S2's prose and S3's rubric once did.
        claim["role"] = (verdict.role if verdict and verdict.role == "context"
                         else "core")
        claim["why"] = verdict.why if verdict else "no verdict returned"
    kept = [c for c in claims if c["verdict"] == "entailed"]
    core = [c for c in kept if c["role"] == "core"]
    return {
        "example_id": ans["example_id"], "film_id": ans["film_id"],
        "q_type": ans["q_type"], "holder": ans.get("holder"),
        # Additive: `holder` stays the join key (example_id and basis_for both
        # depend on it); this is the string anything human-facing should show.
        "holder_label": label_for(ans["film_id"], ans.get("holder")),
        "anchor": ans.get("anchor"), "question": ans["question"],
        "gold_answer": ans.get("gold_answer", ""),
        "claims": claims, "n_claims": len(claims), "n_kept": len(kept),
        "n_core": len(core),
        # Zero core is different from thin core: with nothing in the recall
        # denominator the question grades nobody, so it retires outright.
        "retired": len(kept) < MIN_CLAIMS or not core,
        "retired_why": ("kept_below_min" if len(kept) < MIN_CLAIMS
                        else "no_core" if not core else None),
        # The prose was written before P4's verdicts, so when a claim is dropped
        # the shipped gold still asserts it (the pilot's N2: four rejected claims,
        # all still in the prose). Grading is unaffected — dropped claims are not
        # graded — but the human-facing gold overclaims, so it is flagged for the
        # post-run repair pass rather than silently shipped.
        "prose_stale": len(kept) < len(claims),
        # Not auto-retired: a single rich core claim ("what does X take Y to
        # believe" with one specific proposition) is not a coin flip the way a
        # single binary one is, and hard-retiring on an unmeasured rule would
        # silently gut the corpus. Measure on the migration, then decide.
        "thin_core": len(core) < MIN_CLAIMS,
        "distractor": ans.get("distractor", ""),
        "verifier": model, "p4_fingerprint": P4_FINGERPRINT,
    }


def kept_claims(claims_rec: dict) -> List[dict]:
    return [c for c in claims_rec["claims"] if c.get("verdict") == "entailed"]


# --------------------------------------------------------------------------- #
# S2b — repair stale gold prose (the kept claims are the contract)
# --------------------------------------------------------------------------- #

def repair_prose(claims_rec: dict, model: str = DEFAULT_VERIFIER,
                 effort: str = "medium") -> str:
    """New gold prose asserting exactly the kept claims.

    Only ever called on a ``prose_stale`` record: P4 dropped claims the original
    prose still asserts, and grading ignores the prose while a human reading the
    dataset does not. The claim listing's digest rides in the key so a
    re-verified set (different kept claims) never replays the old prose.
    """
    kept = kept_claims(claims_rec)
    listing = "\n".join(f"[{c['id']}|{c.get('role', 'core')}] {c['claim']}"
                        for c in kept)
    cdigest = hashlib.sha1(listing.encode()).hexdigest()[:8]
    key = (f"[qagen-claims-repair]:[{S2B_FINGERPRINT}]:"
           f"[{claims_rec['example_id']}]:[{cdigest}]")
    got = _call(S2B_SYSTEM,
                f"QUESTION: {claims_rec['question']}\n\nCLAIMS:\n{listing}",
                RepairOut, key, model, effort)
    return " ".join(got.gold_answer.split())


# --------------------------------------------------------------------------- #
# S3b / S6 — grade (PJ)
# --------------------------------------------------------------------------- #

def grade_answer(claims_rec: dict, answer_text: str, judge: str = DEFAULT_JUDGE,
                 effort: str = "medium") -> Dict[str, str]:
    """claim id -> asserted|contradicted|omitted, for the KEPT claims only.

    Cache key carries the judge and the answer's digest, not the question text:
    the July question_id collision taught that the join key must be something
    that cannot collide, and example_id + answer digest cannot — the same answer
    to the same question is the same grading job whoever produced it.
    """
    kept = kept_claims(claims_rec)
    if not kept:
        return {}
    listing = "\n".join(f"[{c['id']}] {c['claim']}" for c in kept)
    # BOTH sides of the judging job are in the key. The answer digest keeps two
    # answers to one question apart; the claim digest keeps two claim sets under
    # one example_id apart — a re-verified question changes its kept claims, and
    # replaying verdicts judged against the old listing is the silent-wrong-cache
    # failure this repo keeps re-learning.
    digest = hashlib.sha1((answer_text or "").encode()).hexdigest()[:16]
    cdigest = hashlib.sha1(listing.encode()).hexdigest()[:8]
    key = (f"[qagen-claims-grade]:[{PJ_FINGERPRINT}]:[{judge}]:"
           f"[{claims_rec['example_id']}]:[{cdigest}]:[{digest}]")
    got = _call(PJ_SYSTEM,
                f"CLAIMS:\n{listing}\n\nANSWER:\n{answer_text}",
                GradeOut, key, judge, effort)
    valid = {c["id"] for c in kept}
    verdicts = {v.id: v.label for v in got.verdicts if v.id in valid}
    # A claim the judge skipped is OMITTED, not missing: the metric's denominator
    # is the claim set, and a hole in it would quietly inflate recall.
    for c in kept:
        verdicts.setdefault(c["id"], "omitted")
    return verdicts


def score_prf(verdicts: Dict[str, str], core: Optional[set] = None
              ) -> Tuple[float, float, float]:
    """(precision, recall, f1) over CORE claims — the F1 companion to ``score``.

    ``score`` returns recall and contradiction, and those two are NOT a
    precision/recall pair: recall pools over core claims, contradiction over all
    kept claims, and ``1 - contradiction`` is "fraction not inverted", which sits
    near 1 for almost every arm. A harmonic mean of those two would be recall in
    a hat.

    The verdicts do carry a real precision, though, because every claim comes
    back with one of three labels rather than a hit/miss:

        attempted = asserted + contradicted     the claims the answer took a
                                                position on
        precision = asserted / attempted        of those, how many it got right
        recall    = asserted / |core|           of what was required, how much
                                                it stated

    An omission costs recall alone; a contradiction costs both, since it spends
    an attempt and fails it. Both terms are over one population, so the harmonic
    mean is well defined.

    **What this precision is not.** The judge only ever sees the claim set, so
    this is precision *within* it. An answer can invent a paragraph that touches
    no claim and nothing here will charge it. It is not general answer
    precision, and it must not be reported as though it were. Contradictions
    against CONTEXT claims are also outside this number by construction — they
    stay in ``score``'s contradiction, whose whole point is that inverting the
    setup is an error even though omitting it is not.

    An answer that attempts nothing has no precision to report; it scores 0.0
    rather than 1.0, so an empty answer cannot look perfectly precise.
    """
    if not verdicts:
        return 0.0, 0.0, 0.0
    core = set(verdicts) if core is None else (core & set(verdicts))
    if not core:
        return 0.0, 0.0, 0.0
    asserted = sum(1 for cid in core if verdicts[cid] == "asserted")
    contradicted = sum(1 for cid in core if verdicts[cid] == "contradicted")
    attempted = asserted + contradicted
    precision = asserted / attempted if attempted else 0.0
    recall = asserted / len(core)
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return precision, recall, f1


def core_ids(claims_rec: dict) -> set:
    return {c["id"] for c in kept_claims(claims_rec)
            if c.get("role", "core") == "core"}


def score(verdicts: Dict[str, str], core: Optional[set] = None
          ) -> Tuple[float, float]:
    """(recall, contradiction). Never summed, and NOT over one denominator:

    * recall is over CORE claims only — the content the question requires. 19%
      of the shipped answers carry >=6 outline claims (one N1 has 18, a full
      chronology), and counting those against recall marks a correct, responsive
      answer down for padding it was never asked to repeat.
    * contradiction is over ALL kept claims, context included — omitting the
      setup is fine, but stating its opposite is an error (the baselines really
      did invert who says the girlfriend line, and that must stay scored).

    ``core=None`` treats every claim as core — the pre-role behaviour, kept for
    verdicts graded without a claims record in hand.
    """
    if not verdicts:
        return 0.0, 0.0
    core = set(verdicts) if core is None else (core & set(verdicts))
    asserted = sum(1 for cid in core if verdicts[cid] == "asserted")
    contradicted = sum(1 for v in verdicts.values() if v == "contradicted")
    recall = asserted / len(core) if core else 0.0
    return recall, contradicted / len(verdicts)


def selftest_gold(claims_rec: dict, judge: str = DEFAULT_JUDGE,
                  effort: str = "medium") -> dict:
    """S3b: PJ on the GOLD. Any claim not asserted is a BUILD ERROR — S2 signed a
    contract it broke — flagged for redraft, never filtered at scoring time.
    (The rubric's selftest filtered at scoring time; its output was then never
    applied, and nobody noticed for three weeks.)"""
    verdicts = grade_answer(claims_rec, claims_rec.get("gold_answer", ""),
                            judge, effort)
    core = core_ids(claims_rec)
    gaps = sorted(cid for cid in core if verdicts.get(cid) != "asserted")
    recall, contradiction = score(verdicts, core)
    return {"gold_verdicts": verdicts, "gold_recall": round(recall, 3),
            "gold_gaps": gaps, "build_error": bool(gaps), "judge": judge,
            "pj_fingerprint": PJ_FINGERPRINT}


# --------------------------------------------------------------------------- #
# Textual similarity — the free half of the evaluation
# --------------------------------------------------------------------------- #

def similarity_of(claims_rec: dict, answer_text: str) -> Dict[str, float]:
    """Reference-overlap numbers for one answer, against the SAME question.

    The judge says whether a claim was asserted; this says how much of the gold
    wording and of the claim wording the answer reproduces. Both are recorded per
    answer, because they fail in opposite directions and only disagree usefully
    when they sit side by side: an answer can carry every content word of the
    gold and assert its negation (high overlap, recall 0), and it can state every
    core claim in its own vocabulary (low overlap, recall 1). Reporting either
    one alone has already misled this project once — the arm that "found the right
    scene, quoted the right subtitles" and inverted the proposition.

    ``qa.textsim`` computes it, so this is the same code, tokeniser and claim
    denominator ``lfvqa qa.lexical`` prints for free before the judge is paid.
    """
    core = core_ids(claims_rec)
    texts = [c["claim"] for c in claims_rec["claims"] if c["id"] in core]
    return textsim.similarity(answer_text, claims_rec.get("gold_answer") or "",
                              texts)


# --------------------------------------------------------------------------- #
# Joining an arm's answers file to the claim sets
# --------------------------------------------------------------------------- #

def _join_key(film_id: str, question: str) -> str:
    """The question TEXT is the only unique identifier in this dataset —
    ``q_type`` is a type, not an id (the lesson of the 70%-collision bug)."""
    return f"{film_id}|{' '.join(question.split()).lower()}"


def load_claims(path: Path = CLAIMS_DIR / "claims.jsonl") -> List[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found — run: python -m lfvqa.dataset.qa.claims --all")
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def grade_file(answers_path: Path, judge: str = DEFAULT_JUDGE,
               effort: str = "medium", workers: int = 8,
               claims_path: Optional[Path] = None) -> Path:
    """S6 over one arm: grade every answer in an answers.jsonl against the claim
    sets, writing ``claim_grades.jsonl`` beside it. Retired questions are skipped
    and counted — a retired question grades nobody."""
    rows_src = load_claims(claims_path) if claims_path else load_claims()
    by_key = {_join_key(c["film_id"], c["question"]): c
              for c in rows_src if not c["retired"]}
    rows = [json.loads(l) for l in answers_path.read_text().splitlines()
            if l.strip()]
    jobs = []
    unmatched = 0
    for row in rows:
        rec = by_key.get(_join_key(row.get("film_id", ""),
                                   row.get("question", "")))
        if rec is None:
            unmatched += 1
            continue
        jobs.append((rec, row))

    out = answers_path.parent / "claim_grades.jsonl"
    written = 0
    with out.open("w") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(grade_answer, rec, row.get("answer", ""),
                               judge, effort): (rec, row)
                   for rec, row in jobs}
        for future in as_completed(futures):
            rec, row = futures[future]
            try:
                verdicts = future.result()
            except Exception as exc:
                print(f"  !! {rec['example_id']}: {type(exc).__name__}: "
                      f"{str(exc)[:120]}", flush=True)
                continue
            core = core_ids(rec)
            recall, contradiction = score(verdicts, core)
            # Precision/F1 need the CORE-restricted contradicted count, which
            # cannot be recovered from the row afterwards: `contradiction` is
            # pooled over all kept claims. Compute it here, while the claim
            # record is in hand, or the F1 is unrecoverable without re-joining.
            precision, _r, f1 = score_prf(verdicts, core)
            core_asserted = sum(1 for c in core if verdicts.get(c) == "asserted")
            core_contradicted = sum(1 for c in core
                                    if verdicts.get(c) == "contradicted")
            fh.write(json.dumps({
                "example_id": rec["example_id"], "film_id": rec["film_id"],
                "q_type": rec["q_type"], "question": rec["question"],
                "n_claims": len(verdicts), "n_core": len(core),
                "verdicts": verdicts,
                "recall": round(recall, 3),
                "contradiction": round(contradiction, 3),
                "precision": round(precision, 3),
                "f1": round(f1, 3),
                "core_asserted": core_asserted,
                "core_contradicted": core_contradicted,
                # Free, computed from the same (answer, gold, core claims) triple
                # the judge just graded — never a second join, which is how two
                # numbers about one answer stop being about one answer.
                "similarity": similarity_of(rec, row.get("answer", "")),
                "judge": judge, "pj_fingerprint": PJ_FINGERPRINT,
            }) + "\n")
            fh.flush()
            written += 1
    print(f"graded {written}/{len(jobs)} answer(s) -> {out}"
          + (f"  ({unmatched} had no claim set)" if unmatched else ""))
    return out


#: Resamples for the cluster bootstrap. 2000 is enough for a 95% interval to be
#: stable to ~0.1pp; the whole thing is arithmetic over an in-memory list.
_BOOT = 2000
_BOOT_SEED = 20260827


def _pooled(rows: List[dict]) -> Tuple[float, float]:
    """(recall, contradiction) pooled exactly as ``report`` prints them."""
    n_core = sum(r.get("n_core", r["n_claims"]) for r in rows)
    total = sum(r["n_claims"] for r in rows)
    asserted = sum(round(r["recall"] * r.get("n_core", r["n_claims"]))
                   for r in rows)
    contra = sum(round(r["contradiction"] * r["n_claims"]) for r in rows)
    return asserted / (n_core or 1), contra / (total or 1)


def _cluster_ci(rows: List[dict], key: str = "film_id",
                seed: int = _BOOT_SEED) -> Dict[str, Tuple[float, float]]:
    """95% CIs for the pooled numbers, resampling whole FILMS with replacement.

    A per-claim interval would be a lie here. The corpus is clustered twice
    over: 39% of live questions share a (holder, scene) cell with another
    question, and all 9,250 core claims sit in ~1,521 (film, scene) groups —
    mean 6.1 claims per group, the largest holding 155. Treating claims as
    independent draws therefore understates the spread badly, and two arms a
    point apart can look separated when they are not.

    Films are the conservative cluster: they contain the (holder, scene)
    duplication and the scene concentration, so resampling them carries both.
    The unit is the film, not the claim, which is why a 34-film corpus gives a
    visibly wider interval than n=9,250 would suggest. That width is the honest
    one — report it beside any arm-vs-arm comparison.
    """
    groups: Dict[str, List[dict]] = {}
    for r in rows:
        groups.setdefault(r.get(key, ""), []).append(r)
    names = sorted(groups)
    if len(names) < 2:
        return {}
    rng = random.Random(seed)
    recalls: List[float] = []
    contras: List[float] = []
    for _ in range(_BOOT):
        draw: List[dict] = []
        for _ in names:
            draw.extend(groups[names[rng.randrange(len(names))]])
        rec, con = _pooled(draw)
        recalls.append(rec)
        contras.append(con)
    recalls.sort()
    contras.sort()
    lo, hi = int(0.025 * _BOOT), int(0.975 * _BOOT) - 1
    return {"recall": (recalls[lo], recalls[hi]),
            "contradiction": (contras[lo], contras[hi]),
            "n_clusters": (len(names), len(names))}


def compare_arms(a_path: Path, b_path: Path, seed: int = _BOOT_SEED) -> None:
    """Paired film-level bootstrap of (arm A - arm B) pooled core recall.

    This is the comparison to report, not two independent intervals side by
    side. The per-arm CIs from ``_cluster_ci`` are dominated by *between-film*
    variance — some films are simply harder — and that variance is common to
    both arms, so it cancels in a paired difference. Two arms whose separate
    intervals overlap heavily can still differ reliably, and reading
    "overlapping CIs" as "no difference" is the error this exists to prevent.

    Pairs on ``example_id``, resamples films with replacement, and recomputes
    BOTH arms on the same resampled films every draw — that pairing is the
    whole point.
    """
    def load(p: Path) -> Dict[str, dict]:
        return {r["example_id"]: r
                for r in (json.loads(l) for l in p.read_text().splitlines()
                          if l.strip())}

    ra, rb = load(a_path), load(b_path)
    common = sorted(set(ra) & set(rb))
    if not common:
        print("no questions in common — nothing to compare")
        return
    by_film: Dict[str, List[str]] = {}
    for eid in common:
        by_film.setdefault(ra[eid]["film_id"], []).append(eid)
    films = sorted(by_film)

    def pool(eids: List[str], tbl: Dict[str, dict]) -> float:
        n_core = sum(tbl[e].get("n_core", tbl[e]["n_claims"]) for e in eids)
        asserted = sum(round(tbl[e]["recall"]
                             * tbl[e].get("n_core", tbl[e]["n_claims"]))
                       for e in eids)
        return asserted / (n_core or 1)

    rng = random.Random(seed)
    diffs: List[float] = []
    for _ in range(_BOOT):
        draw: List[str] = []
        for _ in films:
            draw.extend(by_film[films[rng.randrange(len(films))]])
        diffs.append(pool(draw, ra) - pool(draw, rb))
    diffs.sort()
    lo, hi = diffs[int(0.025 * _BOOT)], diffs[int(0.975 * _BOOT) - 1]
    obs = pool(common, ra) - pool(common, rb)
    print(f"\npaired on {len(common)} question(s) across {len(films)} film(s)")
    print(f"  A {a_path.parent.name}   {pool(common, ra):6.1%}")
    print(f"  B {b_path.parent.name}   {pool(common, rb):6.1%}")
    print(f"  A - B  {obs:+.1%}   95% CI [{lo:+.1%}, {hi:+.1%}]   "
          + ("separable" if (lo > 0 or hi < 0) else "NOT separable (crosses 0)"))


def _print_f1(rows: List[dict], n_core: int) -> None:
    """Micro-pooled precision/recall/F1 over core claims, when the rows carry it.

    Pooled over CLAIMS, the same way recall is — not a mean of per-answer F1s,
    which would weight a 1-claim question like an 18-claim one. Silent on older
    grade files written before these fields existed.
    """
    if not any("core_asserted" in r for r in rows):
        return
    a = sum(r.get("core_asserted", 0) for r in rows)
    c = sum(r.get("core_contradicted", 0) for r in rows)
    attempted = a + c
    p = a / attempted if attempted else 0.0
    rec = a / (n_core or 1)
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    print(f"  precision     {p:6.1%}   (core claims the answer took a position on)")
    print(f"  F1            {f1:6.1%}   (harmonic mean of the two above)")


def report(grades_path: Path, claims_path: Optional[Path] = None) -> None:
    """Means over one arm's claim_grades.jsonl, by q_type and pooled.

    Two blocks, always both: the judge's recall/contradiction, then the free
    textual-similarity numbers over the same answers. The similarity block is a
    description of the answers' wording, not a second opinion on their
    correctness — see ``similarity_of``.
    """
    rows = [json.loads(l) for l in grades_path.read_text().splitlines()
            if l.strip()]
    if not rows:
        print("no grades")
        return
    # recall pools over CORE claims, contradiction over ALL kept claims — the
    # same two denominators score() uses. The first pilot pooled recall over
    # n_claims, silently deflating it by the context share.
    n_core = sum(r.get("n_core", r["n_claims"]) for r in rows)
    total = sum(r["n_claims"] for r in rows)
    asserted = sum(round(r["recall"] * r.get("n_core", r["n_claims"]))
                   for r in rows)
    contra = sum(round(r["contradiction"] * r["n_claims"]) for r in rows)
    print(f"\n{len(rows)} question(s), {n_core} core / {total} kept claim(s)")
    ci = _cluster_ci(rows)
    if ci:
        n_films = ci["n_clusters"][0]
        r_lo, r_hi = ci["recall"]
        c_lo, c_hi = ci["contradiction"]
        print(f"  recall        {asserted / (n_core or 1):6.1%}   (core claims)"
              f"   95% CI [{r_lo:.1%}, {r_hi:.1%}]")
        print(f"  contradiction {contra / (total or 1):6.1%}   (all kept claims)"
              f"   95% CI [{c_lo:.1%}, {c_hi:.1%}]")
        print(f"  intervals bootstrap over {n_films} FILMS, not over claims — "
              f"the corpus is clustered (see _cluster_ci).")
        _print_f1(rows, n_core)
    else:
        print(f"  recall        {asserted / (n_core or 1):6.1%}   (core claims)")
        print(f"  contradiction {contra / (total or 1):6.1%}   (all kept claims)")
    _print_f1(rows, n_core)
    by_type: Dict[str, List[dict]] = {}
    for r in rows:
        by_type.setdefault(r["q_type"], []).append(r)
    print(f"\n  {'type':<5}{'n':>4}{'core':>6}{'recall':>9}{'contra':>9}")
    for q_type in sorted(by_type):
        sub = by_type[q_type]
        nc = sum(r.get("n_core", r["n_claims"]) for r in sub)
        n = sum(r["n_claims"] for r in sub)
        a = sum(round(r["recall"] * r.get("n_core", r["n_claims"])) for r in sub)
        c = sum(round(r["contradiction"] * r["n_claims"]) for r in sub)
        print(f"  {q_type:<5}{len(sub):>4}{nc:>6}{a / (nc or 1):>9.1%}{c / (n or 1):>9.1%}")
    report_similarity(grades_path, rows, claims_path)


def _backfill_similarity(grades_path: Path, rows: List[dict],
                         claims_path: Optional[Path]
                         ) -> Tuple[List[dict], List[dict]]:
    """(similarity blocks, claim records) for grades written before this existed.

    Recomputed from the arm's own ``answers.jsonl`` beside the grades, joined to
    the claim sets by ``_join_key`` — the same join ``grade_file`` used. Free, so
    an already-paid-for grade file never has to be graded again to gain the
    columns; it returns ([], []) rather than a partial mean if the answers are
    gone, because a mean over the subset that happened to survive is a number
    about the survivors and reads as a number about the arm.
    """
    answers_path = grades_path.parent / "answers.jsonl"
    if not answers_path.exists():
        return [], []
    try:
        by_key = {_join_key(c["film_id"], c["question"]): c
                  for c in (load_claims(claims_path) if claims_path
                            else load_claims())}
    except SystemExit:
        return [], []
    answers = {}
    for line in answers_path.read_text().splitlines():
        if not line.strip():
            continue
        a = json.loads(line)
        answers[_join_key(a.get("film_id", ""), a.get("question", ""))] = \
            a.get("answer", "")
    sims, recs = [], []
    for r in rows:
        key = _join_key(r["film_id"], r["question"])
        rec = by_key.get(key)
        if rec is None or key not in answers:
            return [], []           # an incomplete join is not a smaller sample
        sims.append(similarity_of(rec, answers[key]))
        recs.append(rec)
    return sims, recs


def _gold_ceiling(grades_path: Path, rows: List[dict],
                  claims_path: Optional[Path], recs: List[dict]
                  ) -> Optional[Dict[str, float]]:
    """The same measures on the GOLD answer, over the questions this arm answered.

    Without it the claim columns are unreadable: prose states several claims at
    once, so the gold does NOT cover its own claim set perfectly, and an arm at
    0.27 could be a third of what is attainable or nine tenths of it. (The prose
    columns of this row are 1.0 by construction and say nothing — the gold is
    being compared with itself.)
    """
    if not recs:
        try:
            by_key = {_join_key(c["film_id"], c["question"]): c
                      for c in (load_claims(claims_path) if claims_path
                                else load_claims())}
        except SystemExit:
            return None
        recs = [by_key[k] for r in rows
                if (k := _join_key(r["film_id"], r["question"])) in by_key]
        if len(recs) != len(rows):
            return None
    return textsim.pool([similarity_of(rec, rec.get("gold_answer") or "")
                         for rec in recs])


def report_similarity(grades_path: Path, rows: List[dict],
                      claims_path: Optional[Path] = None) -> None:
    """The free half of the report: how much of the gold text the answers reproduce."""
    sims = [r.get("similarity") for r in rows]
    recs: List[dict] = []
    note = "recorded with the grades"
    if not all(isinstance(s, dict) for s in sims):
        sims, recs = _backfill_similarity(grades_path, rows, claims_path)
        note = "recomputed now from answers.jsonl"
        if not sims:
            print("\n  textual similarity: not recorded on these grades, and the "
                  "answers they\n  were graded from are not beside them. Re-run "
                  "`--grade`, or `lfvqa qa.lexical`.")
            return
    pooled = textsim.pool(sims)
    gold = _gold_ceiling(grades_path, rows, claims_path, recs)

    label_w = 16
    header = f"\n  {'similarity':<{label_w}}{'words':>7}" + "".join(
        f"{label:>7}" for _, label, _ in textsim.COLUMNS)
    print(header)
    print("  " + "-" * (len(header) - 3))
    for name, row in (("answers", pooled), ("GOLD (ceiling)", gold)):
        if not row:
            continue
        line = f"  {name:<{label_w}}{row.get('words', 0):>7.0f}"
        for key, _, fmt in textsim.COLUMNS:
            line += fmt.format(float(row.get(key) or 0.0))
        print(line)
    print(f"  ({note}; free — no judge call)")
    print("  R1/R2/RL ROUGE-1/2/L F1 and tokF1/chrF are against the gold PROSE "
          "(GOLD's are 1.0\n  by construction); clmR1/clmRL/cov are against the "
          "same CORE CLAIMS the judge\n  graded. Vocabulary overlap is not "
          "correctness: recall above is the metric.")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def load_answers(path: Path) -> List[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found — run: python -m lfvqa.dataset.qa.answer --all")
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--all", action="store_true", help="verify every answer on disk")
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--selftest", action="store_true",
                   help="S3b: PJ-grade each GOLD against its verified claims; a "
                        "claim the gold does not assert is a build error")
    p.add_argument("--grade", type=Path, default=None, metavar="ANSWERS_JSONL",
                   help="S6: grade one arm's answers against the claim sets "
                        "(skips the verify pass; claims.jsonl must exist)")
    p.add_argument("--answers", type=Path,
                   default=paths.ANSWERS_DIR / "answers.jsonl",
                   help="the gold answers file the claim sets are built from")
    p.add_argument("--claims", type=Path, default=None,
                   help="claims file for --grade (default: the corpus claims.jsonl)")
    p.add_argument("--compare", type=Path, default=None, metavar="OTHER_GRADES",
                   help="paired film-level bootstrap of this arm's "
                        "claim_grades.jsonl against another's; free, no calls")
    p.add_argument("--repair-prose", action="store_true",
                   help="S2b: rewrite prose_stale golds from their kept claims "
                        "(the gate then re-certifies the new prose)")
    p.add_argument("--verifier", default=DEFAULT_VERIFIER)
    p.add_argument("--judge", default=DEFAULT_JUDGE)
    p.add_argument("--effort", default="medium")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS,
                   help="hard stop; refuses rather than overspending")
    p.add_argument("--out", type=Path, default=CLAIMS_DIR)
    args = p.parse_args(argv)

    # Free and call-less: comparing two already-graded arms never re-grades.
    if args.compare and args.grade:
        a = (args.grade if args.grade.name == "claim_grades.jsonl"
             else args.grade.parent / "claim_grades.jsonl")
        compare_arms(a, args.compare)
        return 0

    if args.grade:
        out = grade_file(args.grade, judge=args.judge, effort=args.effort,
                         workers=args.workers, claims_path=args.claims)
        report(out, claims_path=args.claims)
        return 0

    if not args.all and not args.sample:
        p.error("pass --all, --sample N, or --grade PATH")

    answers = load_answers(args.answers)
    if args.film:
        answers = [a for a in answers if a["film_id"] in set(args.film)]
    if args.sample:
        answers = answers[: args.sample]
    calls = len(answers) * (1 + bool(args.selftest) + bool(args.repair_prose))
    if calls > args.max_calls:
        raise SystemExit(f"{len(answers)} question(s) ≈ {calls} call(s) > "
                         f"--max-calls {args.max_calls}. Raise it deliberately.")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "claims.jsonl"
    # Rebuilt whole, not appended: a claims file is a snapshot of (answers ×
    # verifier × prompts), and mixing two snapshots is how rubrics.jsonl ended
    # up ungradeable. Cached calls make a rebuild nearly free.
    cache: Dict[tuple, Optional[dict]] = {}
    written = retired = errors = 0
    with path.open("w") as fh:
        for i, ans in enumerate(answers, 1):
            bkey = (ans["film_id"], ans["q_type"], ans.get("holder"),
                    (ans.get("anchor") or {}).get("scene_id"))
            if bkey not in cache:
                cache[bkey] = evidence_for(ans)
            evidence = cache[bkey]
            if evidence is None:
                print(f"  !! basis gone for {ans['example_id']} — skipped")
                errors += 1
                continue
            try:
                rec = verify_question(ans, evidence["basis"], args.verifier,
                                      args.effort, scenes=evidence["scenes"])
                if (args.repair_prose and not rec["retired"]
                        and rec["prose_stale"]):
                    rec["gold_answer_s2"] = rec["gold_answer"]
                    rec["gold_answer"] = repair_prose(rec, args.verifier,
                                                      args.effort)
                    rec["prose_repaired"] = True
                    rec["s2b_fingerprint"] = S2B_FINGERPRINT
                if args.selftest and not rec["retired"]:
                    rec.update(selftest_gold(rec, args.judge, args.effort))
                    # A gold that cannot pass its own gate is not shippable:
                    # recall 1.0 by construction is the metric's invariant.
                    if rec.get("build_error"):
                        rec["retired"] = True
                        rec["retired_why"] = "gold_gate"
            except Exception as exc:
                print(f"  !! {ans['example_id']}: {type(exc).__name__}: "
                      f"{str(exc)[:120]}", flush=True)
                errors += 1
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            written += 1
            retired += rec["retired"]
            if i % 25 == 0 or i == len(answers):
                print(f"  {i}/{len(answers)} verified, {written} written, "
                      f"{retired} retired", flush=True)

    rows_now = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    stale = sum(1 for r in rows_now if r.get("prose_stale") and not r["retired"])
    thin = sum(1 for r in rows_now if r.get("thin_core") and not r["retired"])
    print(f"\nwrote {written} claim set(s) -> {path}  "
          f"({retired} retired, {errors} error(s), "
          f"{stale} prose_stale, {thin} thin_core)")
    if args.selftest:
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        bad = [r for r in rows if r.get("build_error")]
        ok = [r for r in rows if "gold_recall" in r and not r.get("build_error")]
        print(f"gold gate: {len(ok)} pass, {len(bad)} BUILD ERROR(s)")
        for r in bad[:10]:
            print(f"  {r['example_id'][:60]}  gaps={r['gold_gaps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
