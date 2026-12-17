"""Stage B6 — grade the baseline's answers against the dataset rubrics.

    lfvqa textqa.score --all-arms --judge Qwen/Qwen3.5-27B
    lfvqa textqa.score --source srt --answer-model qwen3.6-27b
    lfvqa textqa.score --gold-ceiling            # what the GOLD answer scores

Reads ``data/runs/baseline-textqa/<arm>/answers.jsonl`` and the rubrics the
dataset stage wrote, and reports the same weighted rubric score the agent is
measured by, so the two numbers are directly comparable. It reuses
``lfvqa.dataset.qa.grading.grade_one`` verbatim rather than reimplementing the
metric — reimplementing it is how two "comparable" numbers quietly stop being
comparable.

What the columns mean, and why there are four of them
-----------------------------------------------------
``net`` alone is not a readable number for this benchmark. ``net`` is
``positives_hit/positive_weight - pitfalls_hit/positive_weight``, so:

* A question whose rubric has **no scoped positive item** can only score 0 or
  negative — there is nothing to earn. 39% of the corpus is in that state (270 of
  699), either because the self-test found no positive item the gold answer itself
  asserts, or because the rubric was never calibrated at all. Those questions
  cannot distinguish a good arm from a bad one; averaging them in drags every mean
  toward zero and makes a real improvement invisible.
* ``net`` mixes two failures that call for opposite fixes: asserting too little
  (low ``pos``) and asserting the wrong thing (high ``pit``).

So the table reports ``pos`` (what fraction of earnable rubric weight the answer
asserted), ``pit`` (pitfall weight tripped, same denominator), ``net``, and
``n/scorable`` — and the means are over the **scorable** subset. The unscorable
count is printed rather than hidden, because it is a fact about the dataset that
bounds every number beside it.

Run ``--gold-ceiling`` before reading any arm: it grades each rubric against its
own gold answer. That is the ceiling this metric can award, and on an uncalibrated
film it comes out near 0.4 rather than near 0.9 — which tells you the rubrics need
``lfvqa qa.selftest --apply``, not that the baseline is weak.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from lfvqa import paths
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.dataset.qa.grading import POSITIVE_KINDS, grade_one

from .. import models
from ..arms import SOURCES, Arm
from ..schemas import BaselineAnswer, read_jsonl
from .run import RUN_NAME, out_path

log = get_logger(__name__)


def rubric_key(film_id: str, question: str) -> str:
    """The identity of a question, for joining an answer to its rubric.

    **The question text is the only unique identifier.** `q_type` is a *type*
    (Q1-Q8, N1-N3), not an id: this film's 107 questions collapse into 11
    `(q_type, draft_index)` buckets, and even
    `(q_type, holder, anchor, draft_index)` still collides (101/107 here,
    676/699 corpus-wide). Keying on those silently grades an answer against a
    different question's rubric, which scores 0 without ever raising -- it looks
    like a weak model rather than a broken join.

    Normalised for whitespace and case only, so a rubric and an answer that
    round-tripped through different writers still meet. ``prompts.question_id``
    normalises identically, on purpose: the answer cache and this join have to
    agree on what "the same question" is.
    """
    return f"{film_id}|{' '.join(question.split()).lower()}"


def rubric_index() -> Dict[str, dict]:
    """Rubrics keyed by (film, question) -- see `rubric_key`."""
    src = paths.V1_RUBRICS_DIR / "rubrics.jsonl"
    if not src.exists():
        raise SystemExit(
            f"missing {src} — the rubric corpus is archived, not generated. "
            f"The live metric is `lfvqa qa.claims --grade`.")
    out: Dict[str, dict] = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[rubric_key(str(r.get("film_id")), str(r.get("question") or ""))] = r
    return out


def scoped_items(rubric: dict) -> Tuple[List[dict], List[dict]]:
    """(positives, pitfalls) that actually count, after self-test calibration.

    The same filter ``grade_one`` applies internally, exposed here so the scorer
    can tell "the answer earned nothing" from "there was nothing to earn". A
    positive item the GOLD answer does not itself assert is mis-scoped, and a
    pitfall the gold answer DOES assert is mis-scoped the other way; both are
    excluded from scoring but still shown to the judge, so cached verdicts stay
    valid.
    """
    items = rubric.get("items") or []
    pos = [it for it in items
           if it.get("kind") in POSITIVE_KINDS and it.get("gold_entailed") is not False]
    pit = [it for it in items
           if it.get("kind") == "pitfall" and it.get("gold_entailed") is not True]
    return pos, pit


def is_scorable(rubric: dict) -> bool:
    """Can any answer earn a positive score on this question?

    False when every positive item was excluded by the self-test, or when the
    rubric was never calibrated and has no positives to begin with. Such a
    question is a pure downside bet — 0 at best, negative if a pitfall trips — so
    including it in a mean measures the dataset, not the arm.
    """
    pos, _pit = scoped_items(rubric)
    return bool(pos)


def discover_arms() -> List[Path]:
    """Every *current-scheme* arm directory that has answers, in a stable order.

    A directory whose name does not begin with a known transcript source was
    written before the source axis existed — which means it was also written before
    ``prompts.question_id`` was fixed, when 70% of answers were the cached reply to a
    different question in the same bucket. Those files look exactly like results.
    They rank in the same table, they have `grades.jsonl` beside them, and nothing
    in them says the answers do not match their questions.

    So they are skipped by name rather than trusted, and the skip is announced. To
    score one deliberately, pass ``--answers <path>``.
    """
    root = paths.run_dir(RUN_NAME)
    if not root.is_dir():
        return []
    current, legacy = [], []
    for d in sorted(root.iterdir()):
        if not (d.is_dir() and (d / "answers.jsonl").exists()):
            continue
        if any(d.name == s or d.name.startswith(s + ".") for s in SOURCES):
            current.append(d / "answers.jsonl")
        else:
            legacy.append(d.name)
    if legacy:
        log.warning("skipping %d arm(s) written before the question_id fix, whose "
                    "answers do not match their questions: %s%s. Retire them with "
                    "`lfvqa baselines retire-legacy-arms`, or score one deliberately "
                    "with --answers.", len(legacy), ", ".join(legacy[:4]),
                    "…" if len(legacy) > 4 else "")
    return current


def score_arm(answers_path: Path, judge: str, *, concurrency: int = 8,
              out: Optional[Path] = None) -> Optional[dict]:
    """Grade one arm. Returns a summary, or None when nothing could be graded."""
    answers = list(read_jsonl(answers_path, BaselineAnswer))
    if not answers:
        log.warning("no answers in %s", answers_path)
        return None
    rubrics = rubric_index()

    misses: List[str] = []

    def one(rec: BaselineAnswer) -> Optional[dict]:
        key = rubric_key(rec.film_id, rec.question)
        rubric = rubrics.get(key)
        if not rubric:
            misses.append(rec.question[:70])
            return None
        # grade_one reads a trace-shaped record; the baseline has no trail, so
        # only the answer-grading mode ("against=answer") applies here.
        example_id = (f"{rec.film_id}|{rec.q_type}|{rec.draft_index}|"
                      f"{hashlib.sha1(key.encode()).hexdigest()[:8]}")
        graded = grade_one({"example_id": example_id, "question": rec.question,
                            "teacher_answer": rec.answer},
                           rubric, judge, against="answer")
        pos, pit = scoped_items(rubric)
        return {"film_id": rec.film_id, "q_type": rec.q_type,
                "draft_index": rec.draft_index,
                "source": rec.source, "identity": rec.identity,
                "strategy": rec.strategy, "mode": rec.mode,
                "caption_model": rec.caption_model, "answer_model": rec.answer_model,
                "context_strategy": rec.context_strategy,
                "positive_score": graded["positive_score"],
                "pitfalls_hit": graded["pitfalls_hit"], "net": graded["net"],
                # Carried per row so a later re-read can recompute the scorable
                # mean without loading the rubrics again — and so a row that
                # scored 0 says WHY it could not have scored anything else.
                "scorable": bool(pos), "n_positive": len(pos), "n_pitfall": len(pit),
                "positive_weight": sum(it["weight"] for it in pos)}

    graded = parallel_map(one, answers, concurrency=concurrency,
                          desc=f"grade {answers_path.parent.name}")
    rows = [g for g in graded if g]
    if misses:
        # A silent miss is the failure mode this join already had once: an
        # unmatched answer simply vanishes from the mean, so a broken key reads
        # as a smaller n rather than as an error.
        log.warning("%s: %d/%d answer(s) matched no rubric, e.g. %r",
                    answers_path.parent.name, len(misses), len(answers), misses[0])
    if not rows:
        log.warning("%s: no answer matched a rubric (%d unmatched)",
                    answers_path.parent.name, len(answers))
        return None

    dest = out or answers_path.with_name("grades.jsonl")
    paths.ensure(dest)
    with open(dest, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return summarise(answers_path.parent.name, rows,
                     ungraded=len(answers) - len(rows), grades=dest)


def summarise(arm: str, rows: List[dict], *, ungraded: int = 0,
              grades: Optional[Path] = None) -> dict:
    """Means over the SCORABLE subset, plus the counts that bound them."""
    scorable = [r for r in rows if r.get("scorable")]
    body = scorable or rows          # a fully unscorable arm still reports its 0s
    return {"arm": arm, "graded": len(rows), "scorable": len(scorable),
            "ungraded": ungraded,
            "pos": statistics.mean(r["positive_score"] for r in body),
            "pit": statistics.mean(r["pitfalls_hit"] / max(1, r["positive_weight"])
                                   for r in body),
            "net": statistics.mean(r["net"] for r in body),
            "median": statistics.median(r["net"] for r in body),
            "context": rows[0]["context_strategy"], "grades": grades}


def print_table(summaries: List[dict], judge: str) -> None:
    print(f"\nbaseline: transcript -> text QA, judged by {judge}")
    print("means are over the SCORABLE subset (rubrics with >=1 gold-entailed "
          "positive item);\npos/pit/net share one denominator: the rubric's "
          "positive weight.\n")
    print(f"{'arm':<58} {'n':>4} {'score':>6} {'pos':>6} {'pit':>6} {'net':>7}  context")
    for s in sorted(summaries, key=lambda s: -s["pos"]):
        print(f"{s['arm']:<58} {s['scorable']:>4} "
              f"{s['scorable']}/{s['graded']:<4} "
              f"{s['pos']:>6.3f} {s['pit']:>6.3f} {s['net']:>7.3f}  {s['context']}")
    ungraded = sum(s["ungraded"] for s in summaries)
    if ungraded:
        print(f"\n{ungraded} answer(s) had no matching rubric and were not counted.")
    unscorable = sum(s["graded"] - s["scorable"] for s in summaries)
    if unscorable:
        print(f"{unscorable} answer(s) were on questions whose rubric has no "
              f"gold-entailed positive item, so they could not score above 0 and "
              f"are excluded from the means.\nRun `lfvqa qa.selftest --film <slug> "
              f"--apply` on any film that is entirely unscorable.")


def gold_ceiling(judge: str, films: Optional[List[str]] = None,
                 concurrency: int = 16) -> None:
    """What the GOLD answer scores. The ceiling any arm is being measured against.

    Worth running before reading any baseline number. An uncalibrated film comes
    out near 0.4 rather than near 0.9, and every arm on that film is then reported
    against a metric it cannot satisfy — which reads as a weak baseline instead of
    as an ungraded dataset.
    """
    src = paths.V1_RUBRICS_DIR / "rubrics.jsonl"
    rubrics = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    by_film: Dict[str, List[dict]] = defaultdict(list)
    for r in rubrics:
        if not films or r.get("film_id") in films:
            by_film[str(r.get("film_id"))].append(r)

    print(f"\ngold ceiling (the gold answer graded by its own rubric), judge {judge}")
    print(f"{'film':<44} {'n':>4} {'scorable':>9} {'pos':>7} {'net':>7}")
    for film in sorted(by_film):
        rows = by_film[film]

        def go(item) -> Optional[dict]:
            i, r = item
            pos, _pit = scoped_items(r)
            got = grade_one({"example_id": f"ceil|{film}|{i}", "question": r["question"],
                             "teacher_answer": r["gold_answer"]}, r, judge,
                            against="answer")
            return {"pos": got["positive_score"], "net": got["net"],
                    "scorable": bool(pos)}

        graded = [g for g in parallel_map(go, list(enumerate(rows)),
                                          concurrency=concurrency,
                                          desc=f"ceiling {film}") if g]
        body = [g for g in graded if g["scorable"]] or graded
        if not body:
            continue
        print(f"{film:<44} {len(graded):>4} {len(body):>9} "
              f"{statistics.mean(g['pos'] for g in body):>7.3f} "
              f"{statistics.mean(g['net'] for g in body):>7.3f}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Grade baseline answers against the dataset rubrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default="vlm")
    p.add_argument("--identity", default="none")
    p.add_argument("--strategy", default="uniform")
    p.add_argument("--mode", default="video")
    p.add_argument("--caption-model", default=models.DEFAULT_CAPTIONER)
    p.add_argument("--answer-model", default=models.DEFAULT_OPENAI_ANSWERER)
    p.add_argument("--all-arms", action="store_true",
                   help="Score every arm that has answers and rank them.")
    p.add_argument("--judge", default="gpt-5.4",
                   help="Judge model. Keep it identical to the agent's judge, or "
                        "the two scores are not comparable.")
    p.add_argument("--gold-ceiling", action="store_true",
                   help="Grade each rubric against its own gold answer and print "
                        "the ceiling per film, then exit. Read this first.")
    p.add_argument("--film", nargs="+", help="Restrict --gold-ceiling to these films.")
    p.add_argument("--answers", type=Path, default=None,
                   help="Override the answers JSONL path.")
    p.add_argument("--concurrency", type=int, default=8, help="Judge calls in flight.")
    args = p.parse_args()
    setup_logging("textqa.score")

    if args.gold_ceiling:
        gold_ceiling(args.judge, args.film, args.concurrency)
        return

    if args.all_arms:
        targets = discover_arms()
        if not targets:
            raise SystemExit(f"No arms with answers under {paths.run_dir(RUN_NAME)}.")
    elif args.answers:
        targets = [args.answers]
    else:
        targets = [out_path(Arm(source=args.source, strategy=args.strategy,
                                mode=args.mode, captioner=args.caption_model,
                                identity=args.identity, answerer=args.answer_model))]

    summaries = [s for s in (score_arm(t, args.judge, concurrency=args.concurrency)
                             for t in targets) if s]
    if not summaries:
        raise SystemExit("Nothing scored. Run `lfvqa textqa.run` first.")
    print_table(summaries, args.judge)
    print("\nper-question grades beside each arm's answers.jsonl")
    sys.exit(0)


if __name__ == "__main__":
    main()
