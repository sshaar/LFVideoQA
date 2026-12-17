"""Grade a zero-shot arm — first for free, then against the rubrics.

    lfvqa zeroshot.score --arm <arm-id> --diagnostics-only     # no judge, no spend
    lfvqa zeroshot.score --all-arms --judge Qwen/Qwen3.5-27B
    lfvqa zeroshot.score --gold-ceiling --judge ...            # read this first

Two passes, in this order on purpose.

**The diagnostics need no model at all**, and on this benchmark they have caught
more than the rubric has. The measured lesson from the baseline is that its answers
are *fluent, not correct*: ~190 confident words against an 88-word gold, which reads
as quality until it is diffed against the gold claims. Three checks that cost
nothing separate the two, and a fourth exists only for the agent:

* **premise denial** — the gold always affirms the question's premise, so "the
  description does not show…" is an automatic zero however well written it is;
* **protagonist misgendering** — Charlie Cale is a woman and 21% of the corpus is
  her film; 60-77% of *attempted* baseline answers called her "he";
* **answer length** against the gold's, since padding buys rubric recall;
* **zero-tool answers** — an answer produced without a single tool call was written
  from the model's priors about a film it may have memorised, not from evidence.
  This is the leak the environment exists to prevent, and only the agent can trip it.

**Then the rubric**, through ``lfvqa.dataset.qa.grading.grade_one`` and the baseline
scorer's own join and summary — reused verbatim, not reimplemented, because
reimplementing the metric is how two "comparable" numbers quietly stop being
comparable. Means are over the *scorable* subset (39% of rubrics have no
gold-entailed positive item and can only score <= 0), and ``--gold-ceiling`` reports
what the gold answer itself scores, which is the real ceiling any arm is measured
against.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from lfvqa import paths
from lfvqa.baselines.schemas import read_jsonl
from lfvqa.baselines.textqa.score import (
    print_table, rubric_index, rubric_key, scoped_items, summarise,
)
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.dataset.qa import textsim
from lfvqa.dataset.qa.grading import grade_one
from lfvqa.experiments.zeroshot import RUN_NAME, AgentAnswer, arm_dir

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# free diagnostics
# --------------------------------------------------------------------------- #

#: Phrases that decline the question rather than answer it. The gold answer always
#: affirms the premise, so a hit here is a zero no matter how the sentence reads —
#: which is why this is worth measuring separately from the rubric: an arm at 90%
#: denial and an arm that is simply wrong score the same and need opposite fixes.
_DENIAL = re.compile(
    r"\b(?:"
    r"(?:do(?:es)?|did|can|could|will|would)\s*n[o']t\s+(?:show|indicate|specify|say|"
    r"mention|provide|contain|reveal|describe|depict|tell|establish|clarify)"
    r"|no\s+(?:information|evidence|indication|mention|dialogue|description|details?)"
    r"|not\s+(?:shown|stated|specified|mentioned|depicted|described|possible to (?:tell|say|determine))"
    r"|unable to (?:determine|tell|say|answer)"
    r"|insufficient (?:information|evidence|detail)"
    r"|(?:the )?(?:clip|description|caption|transcript|footage|available|provided)[^.]{0,40}"
    r"(?:does not|doesn't|do not|don't)\s+"
    r"|cannot be (?:determined|established|answered|inferred)"
    r"|there is no (?:way to|information|evidence|indication)"
    r")\b", re.I)

#: Films whose protagonist's pronoun is a free correctness probe. Charlie Cale is
#: 107 of the corpus's 699 questions; getting her pronoun wrong is not a stylistic
#: slip, it is evidence the answer is about someone the model invented.
PRONOUN_PROBES = {
    "poker-face-101-dead-mans-hand-2023": ("Charlie", ("she", "her", "hers"), ("he", "him", "his")),
}


#: Sentences to read when asking whether an answer *leads* with a refusal. One:
#: the agent's characteristic shape is a real claim followed immediately by a
#: caveat, so a two-sentence window swallows the caveat and calls it a refusal —
#: which is the very conflation this measure exists to undo.
_LEAD_SENTENCES = 1


def denies_premise(answer: str) -> bool:
    """Does the answer decline anywhere in it? The baseline's measure, unchanged."""
    return bool(_DENIAL.search(answer or ""))


def leads_with_denial(answer: str) -> bool:
    """Does it decline *up front*, rather than qualifying a real answer?

    The two are different failures and the agent makes the second one far more
    often than the baseline did. A baseline answer that said "the description does
    not show…" said nothing else; an agent answer routinely names the moment it
    found, then adds "however I cannot establish who was present". Counting that as
    a refusal would report a partial answer as a non-answer.

    Both are reported. ``denies_premise`` stays the comparable number — it is what
    the baseline was measured with, and changing it would end the comparison — and
    this is the one that says which kind of decline it was.
    """
    text = " ".join((answer or "").split())
    lead = " ".join(re.split(r"(?<=[.!?])\s+", text)[:_LEAD_SENTENCES])
    return bool(_DENIAL.search(lead))


def misgenders(film_id: str, answer: str) -> Optional[bool]:
    """True/False if this film has a pronoun probe and the answer names them."""
    probe = PRONOUN_PROBES.get(film_id)
    if not probe:
        return None
    name, right, wrong = probe
    # Only sentences that mention the character count. An answer about someone
    # else's "he" is not a misgendering, and counting it would turn this into a
    # measure of how many men a film has.
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer or "") if name in s]
    if not sentences:
        return None
    text = " ".join(sentences).lower()
    hits_wrong = sum(len(re.findall(rf"\b{w}\b", text)) for w in wrong)
    hits_right = sum(len(re.findall(rf"\b{w}\b", text)) for w in right)
    if not (hits_wrong or hits_right):
        return None
    return hits_wrong > hits_right


def _has_claim_set(rec: dict) -> bool:
    """Is this a VERIFIED claims.jsonl record, rather than an answers.jsonl one?

    Both files carry a ``claims`` list and only the verified one has per-claim
    ids and verdicts — which is what ``core_ids`` filters on. Reading the
    unverified list would fill the claim columns from a different set than the
    judge grades, and the two tables would disagree for a reason invisible in
    either of them.
    """
    claims = rec.get("claims") or []
    return bool(claims) and all(isinstance(c, dict) and c.get("id")
                                and c.get("verdict") for c in claims)


def gold_index(src: Optional[Path] = None
               ) -> Dict[str, Tuple[str, List[str]]]:
    """key -> (gold answer, core claim texts) for every question in ``src``.

    ``src`` overrides the file. It has to, because this is the one lookup here
    that reads the DATASET rather than the arm, and an arm answering the v2 set
    has no gold in the v1 corpus: every key misses, the join comes back empty,
    and the report prints "0.0 words vs 0.0 gold" — a dead lookup that reads
    exactly like a real measurement of nothing. Any JSONL with film_id/question/
    gold_answer works; a claims.jsonl additionally carries the claim sets, and
    only then can the claim-side similarity columns be computed.

    Core claims come from ``claims.core_ids`` — the metric's own denominator —
    imported lazily so an arm scored against a plain answers file never pays for
    the claims module. If that import fails the source degrades to prose-only
    rather than to a locally-invented denominator, which would put a number in
    the claim columns that no other table in this repo agrees with.
    """
    src = Path(src) if src else paths.CLAIMS_DIR / "dataset.jsonl"
    out: Dict[str, Tuple[str, List[str]]] = {}
    if not src.exists():
        log.warning("no gold answers at %s — the length and similarity "
                    "diagnostics will be blank", src)
        return out
    core_ids = None
    with open(src, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not (rec.get("film_id") and rec.get("question")):
                continue
            if rec.get("retired"):          # a retired question grades nobody
                continue
            claims: List[str] = []
            if _has_claim_set(rec):
                if core_ids is None:
                    try:
                        from lfvqa.dataset.qa.claims import core_ids
                    except Exception as exc:        # pragma: no cover
                        log.warning("no claim denominator (%s) — claim-side "
                                    "similarity will be blank", exc)
                        core_ids = False
                if core_ids:
                    ids = core_ids(rec)
                    claims = [c["claim"] for c in rec["claims"] if c["id"] in ids]
            out[rubric_key(rec["film_id"], rec["question"])] = (
                str(rec.get("gold_answer") or ""), claims)
    return out


def gold_lengths(src: Optional[Path] = None) -> Dict[str, int]:
    """Gold answer word counts, keyed like the rubric join."""
    return {k: len(gold.split()) for k, (gold, _) in gold_index(src).items()}


def diagnostics(answers: Sequence[AgentAnswer],
                gold_src: Optional[Path] = None) -> Dict[str, object]:
    """Everything measurable about an arm without a judge."""
    n = max(1, len(answers))
    index = gold_index(gold_src)
    golds = {k: len(g.split()) for k, (g, _) in index.items()}
    attempted = [a for a in answers if a.answer.strip() and not denies_premise(a.answer)]

    pronoun = [misgenders(a.film_id, a.answer) for a in attempted]
    pronoun = [p for p in pronoun if p is not None]

    paired = [(len(a.answer.split()), golds.get(rubric_key(a.film_id, a.question)))
              for a in attempted]
    paired = [(p, g) for p, g in paired if g]

    return {
        "n": len(answers),
        "empty": sum(1 for a in answers if not a.answer.strip()),
        "denial_rate": round(sum(1 for a in answers if denies_premise(a.answer)) / n, 4),
        "denial_lead": round(sum(1 for a in answers if leads_with_denial(a.answer)) / n, 4),
        "on_task": len(attempted),
        "zero_tool_answers": sum(1 for a in answers if a.answer.strip() and a.n_tool_calls == 0),
        "mean_tool_calls": round(sum(a.n_tool_calls for a in answers) / n, 2),
        "mean_errors": round(sum(a.n_errors for a in answers) / n, 2),
        "stop_reason": dict(Counter(a.stop_reason for a in answers)),
        "tool_use": dict(Counter(t for a in answers for t in a.tools_used).most_common()),
        "granularities": dict(Counter(g for a in answers for g in a.granularities)),
        "misgender_rate": (round(sum(pronoun) / len(pronoun), 4) if pronoun else None),
        "misgender_n": len(pronoun),
        # None, not 0.0, when no answer joined a gold: a zero here is
        # indistinguishable from a genuinely empty arm, and it took a v2 run
        # reporting "0.0 words vs 0.0 gold" to notice the join had simply missed.
        "mean_words": (round(statistics.mean(p for p, _ in paired), 1) if paired else None),
        "mean_gold_words": (round(statistics.mean(g for _, g in paired), 1) if paired else None),
        "gold_joined": len(paired),
        # The composite the baseline is reported at: on task AND not misgendering.
        # It is a FLOOR on correctness, never an estimate of it — an answer can
        # clear both bars and still be entirely wrong.
        "composite_floor": round(
            (len(attempted) / n) * (1 - (sum(pronoun) / len(pronoun) if pronoun else 0.0)), 4),
        # Reference overlap against the same golds, over EVERY answer that joined
        # one — hedges and denials included, exactly as the claims metric grades
        # them. Scoring only `attempted` would report the arm's best answers and
        # label the row with the arm's name.
        **similarity_block(answers, index),
    }


def similarity_block(answers: Sequence[AgentAnswer],
                     index: Dict[str, Tuple[str, List[str]]]) -> Dict[str, object]:
    """ROUGE and friends for the arm, plus the gold's own score as the ceiling.

    The same ``qa.textsim`` call ``lfvqa qa.claims --grade`` records per graded
    answer, so an agent arm and a baseline arm are described by identical
    measures. It is a description of wording, never of correctness: an answer can
    reproduce every content word of the gold and assert its negation.
    """
    joined = [(a, index[k]) for a in answers
              if (k := rubric_key(a.film_id, a.question)) in index]
    if not joined:
        return {"similarity": None, "similarity_gold": None}
    return {
        "similarity": textsim.pool(
            [textsim.similarity(a.answer, gold, claims) for a, (gold, claims) in joined]),
        # Over the SAME questions this arm answered, not the whole corpus.
        "similarity_gold": textsim.pool(
            [textsim.similarity(gold, gold, claims) for _, (gold, claims) in joined]),
    }


#: How to tell whether a tool call came back with anything. A call that succeeds
#: and returns nothing is not an error — the router records no error and the
#: budget is spent all the same — so it is invisible in every error count, and a
#: tool that silently yields nothing looks exactly like a policy that chose not to
#: use it.
_YIELD = {
    "browse_timeline": lambda o: bool(o.get("segments")),
    "find_clips": lambda o: bool(o.get("results")),
    "subtitle_search": lambda o: bool(o.get("hits")),
    "transcribe": lambda o: bool((o.get("text") or "").strip() or o.get("dialogue")),
    "character_presence": lambda o: bool(o.get("ranges") or o.get("faces")),
    "vqa": lambda o: bool((o.get("text") or "").strip()),
}


def tool_yield(rollouts_path: Path) -> Dict[str, Dict[str, float]]:
    """Per tool: how often a *successful* call actually returned something.

    Separate from the error rate on purpose. An empty `character_presence` is a
    well-formed answer meaning "nobody found", and on a benchmark about who said
    what that is the number that decides whether the tool is worth having — but it
    appears in no error count anywhere.
    """
    stats: Dict[str, Dict[str, float]] = {}
    if not rollouts_path.exists():
        return stats
    with open(rollouts_path, encoding="utf-8") as f:
        for line in f:
            try:
                roll = json.loads(line)
            except json.JSONDecodeError:
                continue
            for step in roll.get("trail", []):
                tool = step.get("tool")
                check = _YIELD.get(tool)
                if check is None:
                    continue
                row = stats.setdefault(tool, {"calls": 0, "errors": 0, "empty": 0})
                row["calls"] += 1
                if step.get("error"):
                    row["errors"] += 1
                elif not check(step.get("observation") or {}):
                    row["empty"] += 1
    for row in stats.values():
        ok = row["calls"] - row["errors"] - row["empty"]
        row["yield"] = round(ok / max(1, row["calls"]), 3)
    return stats


def print_tool_yield(stats: Dict[str, Dict[str, float]]) -> None:
    if not stats:
        return
    print(f"\n  {'tool':<20} {'calls':>6} {'err':>5} {'empty':>6} {'yield':>7}")
    for tool, row in sorted(stats.items(), key=lambda kv: kv[1]["yield"]):
        print(f"  {tool:<20} {row['calls']:>6.0f} {row['errors']:>5.0f} "
              f"{row['empty']:>6.0f} {row['yield']:>7.1%}")


def print_diagnostics(arm: str, d: Dict[str, object]) -> None:
    print(f"\n{'=' * 72}\n{arm}\n{'=' * 72}")
    print(f"{d['n']} answer(s), {d['empty']} empty, "
          f"{d['mean_tool_calls']} tool calls and {d['mean_errors']} errors per question")
    print(f"stop reason:  " + "  ".join(f"{k}={v}" for k, v in d["stop_reason"].items()))
    print(f"tools used:   " + "  ".join(f"{k}={v}" for k, v in d["tool_use"].items()))
    print(f"granularity:  " + "  ".join(f"{k}={v}" for k, v in d["granularities"].items()))
    print(f"\nDIAGNOSTICS (no judge, no spend)")
    print(f"  premise denial      {d['denial_rate']:.1%}   "
          f"(anywhere in the answer — the baseline's measure)")
    print(f"    ...leading with it{d['denial_lead']:>7.1%}   "
          f"(declines up front, rather than qualifying a real answer)")
    if d["misgender_rate"] is not None:
        print(f"  misgendered lead    {d['misgender_rate']:.1%}   "
              f"(of {d['misgender_n']} answers that used a pronoun for her)")
    if d["mean_words"] is None:
        print(f"  answer length       no gold joined — pass --gold with the question "
              f"set's own answers (e.g. data/qa/claims/claims.jsonl)")
    else:
        print(f"  answer length       {d['mean_words']} words vs {d['mean_gold_words']} gold"
              f"   (on {d['gold_joined']} joined)")
    if d["zero_tool_answers"]:
        print(f"  NO-TOOL ANSWERS     {d['zero_tool_answers']}   "
              f"<-- answered from priors, not from the film")
    print(f"  composite floor     {d['composite_floor']:.1%}   "
          f"(on task AND not misgendering — an upper bound on being right)")
    print_similarity(d)


def print_similarity(d: Dict[str, object]) -> None:
    """The overlap columns, with the GOLD's own row under them.

    The ceiling is printed every time, not as an option: prose states several
    claims at once, so the gold does not cover its own claim set perfectly, and a
    row at 0.27 is unreadable without knowing whether the attainable number is
    0.3 or 0.9. (The gold's prose columns are 1.0 by construction — it is being
    compared with itself — and say nothing.)
    """
    arm, gold = d.get("similarity"), d.get("similarity_gold")
    if not arm:
        print("  similarity          no gold joined — pass --gold with the "
              "question set's own\n                      answers "
              "(data/qa/claims/claims.jsonl carries the claim sets too)")
        return
    label_w = 20
    header = ("\n  " + " " * label_w + "".join(f"{lab:>7}" for _, lab, _ in textsim.COLUMNS))
    print(header)
    for name, row in (("similarity", arm), ("GOLD (ceiling)", gold)):
        if not row:
            continue
        print(f"  {name:<{label_w}}" + "".join(
            fmt.format(float(row.get(key) or 0.0)) for key, _, fmt in textsim.COLUMNS))
    if not arm.get("core_claims"):
        print("  (clm*/cov are blank: the --gold source carries no claim sets — "
              "point it at claims.jsonl)")
    print("  R1/R2/RL/tokF1/chrF vs the gold PROSE, clm*/cov vs its CORE CLAIMS. "
          "Overlap is\n  not correctness — `lfvqa qa.claims --grade` is the metric.")


# --------------------------------------------------------------------------- #
# rubric grading
# --------------------------------------------------------------------------- #

def score_arm(answers_path: Path, judge: str, *, concurrency: int = 8) -> Optional[dict]:
    """Grade one arm against the dataset rubrics. Same metric as the baseline's."""
    answers = list(read_jsonl(answers_path, AgentAnswer))
    if not answers:
        log.warning("no answers in %s", answers_path)
        return None
    rubrics = rubric_index()
    misses: List[str] = []

    def one(rec: AgentAnswer) -> Optional[dict]:
        key = rubric_key(rec.film_id, rec.question)
        rubric = rubrics.get(key)
        if not rubric:
            misses.append(rec.question[:70])
            return None
        # grade_one reads a trace-shaped record. The cache key is the example id,
        # so it must be built the same way the baseline builds it or the two arms
        # would collide in the response cache and replay each other's verdicts.
        example_id = (f"agent|{rec.film_id}|{rec.q_type}|{rec.arm}|"
                      f"{hashlib.sha1(key.encode()).hexdigest()[:8]}")
        graded = grade_one({"example_id": example_id, "question": rec.question,
                            "teacher_answer": rec.answer}, rubric, judge, against="answer")
        pos, pit = scoped_items(rubric)
        return {"film_id": rec.film_id, "q_type": rec.q_type,
                "source": "agent", "identity": rec.arm,
                "strategy": "env", "mode": "tools",
                "caption_model": "-", "answer_model": rec.policy_model,
                "context_strategy": f"{rec.n_tool_calls} tool calls",
                "positive_score": graded["positive_score"],
                "pitfalls_hit": graded["pitfalls_hit"], "net": graded["net"],
                "scorable": bool(pos), "n_positive": len(pos), "n_pitfall": len(pit),
                "positive_weight": sum(it["weight"] for it in pos),
                "n_tool_calls": rec.n_tool_calls, "stop_reason": rec.stop_reason}

    graded = parallel_map(one, answers, concurrency=concurrency,
                          desc=f"grade {answers_path.parent.name}")
    rows = [g for g in graded if g]
    if misses:
        # A silent miss is the failure this join has had before: an unmatched
        # answer simply vanishes from the mean, so a broken key reads as a smaller
        # n rather than as an error.
        log.warning("%s: %d/%d answer(s) matched no rubric, e.g. %r",
                    answers_path.parent.name, len(misses), len(answers), misses[0])
    if not rows:
        return None

    dest = answers_path.with_name("grades.jsonl")
    paths.ensure(dest)
    with open(dest, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summarise(answers_path.parent.name, rows,
                     ungraded=len(answers) - len(rows), grades=dest)


def discover_arms() -> List[Path]:
    root = paths.run_dir(RUN_NAME)
    if not root.is_dir():
        return []
    return [d / "answers.jsonl" for d in sorted(root.iterdir())
            if d.is_dir() and (d / "answers.jsonl").exists()]


def configure_judge(base_url: Optional[str], model: str, answers: Sequence[AgentAnswer]) -> None:
    """Point the grader at the judge, and refuse a judge that is the policy.

    RL against a judge the policy can influence is not learning, it is a feedback
    loop that reports success throughout. The same argument applies to a zero-shot
    number: a policy graded by a copy of itself measures self-agreement. The check
    is here rather than in the caller because forgetting it looks fine in a log.
    """
    policies = {a.policy_model for a in answers if a.policy_model}
    if model in policies:
        raise SystemExit(
            f"the judge ({model}) is the policy that produced these answers. "
            f"Grade with a different model — see slurm/serve/judge-vllm.sbatch.")
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
        log.info("judging with %s at %s", model, base_url)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Grade a zero-shot arm: free diagnostics, then the rubrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--arm", help="Arm id (directory under data/runs/agent-zeroshot).")
    p.add_argument("--answers", type=Path, default=None, help="Override the answers path.")
    p.add_argument("--all-arms", action="store_true", help="Every arm with answers.")
    p.add_argument("--judge", default="Qwen/Qwen3.5-27B",
                   help="Judge model. Keep it identical to the baseline's judge, or "
                        "the two scores are not comparable.")
    p.add_argument("--judge-base-url", default=os.environ.get("LFVQA_JUDGE_BASE_URL") or None,
                   help="Endpoint serving the judge. A local vLLM URL routes through "
                        "the chat-completions path with thinking off (12x faster).")
    p.add_argument("--diagnostics-only", action="store_true",
                   help="Print the free diagnostics and stop. No model calls.")
    p.add_argument("--gold", type=Path, default=None, metavar="JSONL",
                   help="Gold answers for the length diagnostic. Default: the "
                        "claims dataset (data/qa/claims/dataset.jsonl), the file "
                        "`lfvqa zeroshot` answers by default; an arm answering "
                        "another file needs it named here, or every key misses "
                        "and the length reads as blank.")
    p.add_argument("--gold-ceiling", action="store_true",
                   help="Grade each rubric against its own gold answer, per film. "
                        "The ceiling every arm is measured against — read it first.")
    p.add_argument("--film", nargs="+", help="Restrict --gold-ceiling to these films.")
    p.add_argument("--concurrency", type=int, default=8, help="Judge calls in flight.")
    args = p.parse_args()
    setup_logging("zeroshot.score")

    if args.gold_ceiling:
        from lfvqa.baselines.textqa.score import gold_ceiling

        configure_judge(args.judge_base_url, args.judge, [])
        gold_ceiling(args.judge, args.film, args.concurrency)
        return

    if args.all_arms:
        targets = discover_arms()
    elif args.answers:
        targets = [args.answers]
    elif args.arm:
        targets = [paths.run_dir(RUN_NAME) / args.arm / "answers.jsonl"]
    else:
        targets = discover_arms()[:1]
    targets = [t for t in targets if t.exists()]
    if not targets:
        raise SystemExit(f"No arm with answers under {paths.run_dir(RUN_NAME)}. "
                         f"Run `lfvqa zeroshot` first.")

    all_answers: List[AgentAnswer] = []
    for target in targets:
        answers = list(read_jsonl(target, AgentAnswer))
        all_answers += answers
        print_diagnostics(target.parent.name, diagnostics(answers, args.gold))
        print_tool_yield(tool_yield(target.with_name("rollouts.jsonl")))

    if args.diagnostics_only:
        print("\nNo judge was called. Drop --diagnostics-only to grade the rubrics.")
        return

    configure_judge(args.judge_base_url, args.judge, all_answers)
    summaries = [s for s in (score_arm(t, args.judge, concurrency=args.concurrency)
                             for t in targets) if s]
    if not summaries:
        raise SystemExit("Nothing scored — no answer matched a rubric.")
    print_table(summaries, args.judge)
    print("\nper-question grades beside each arm's answers.jsonl")
    sys.exit(0)


if __name__ == "__main__":
    main()
