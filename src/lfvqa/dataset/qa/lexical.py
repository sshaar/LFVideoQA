"""The claims metric's free lexical proxy — run this before paying the judge.

    lfvqa qa.lexical --run-dir data/runs/baseline-v2-self     # every arm under it
    lfvqa qa.lexical --answers data/runs/.../answers.jsonl    # one arm
    lfvqa qa.lexical --run-dir data/runs/... --json           # machine-readable

Why this exists
---------------
``lfvqa qa.claims --grade`` is the metric, and it costs a judge call per answer. A
13-arm sweep is 13 x 326 of them. Most of what goes wrong with a sweep does not
need a judge to see: an arm that answered nothing, an arm whose answers are 300
words of hedging, an arm that silently replayed another arm's cache. This reports
those in seconds for nothing, so the judge is spent on arms worth judging.

**It ranks vocabulary, not correctness, and the difference is not academic.** A
measured example from the v2 agent arm: asked what John Bosco makes of Monk's
attitude, it found the right scene, named both characters, quoted the right
subtitles, and concluded he thought the title "would be a mistake" — when the gold
is that he took Monk's pride at face value. Every content word matched; the
proposition was inverted. Nothing here can see that. Use it to decide what to
judge, never to report a score.

The gold ceiling is not optional
--------------------------------
Every table prints the GOLD row, produced by this same code on the gold answer.
The paid metric already awards the gold well under 1.0, so an arm at 0.27 could be
a third of what is attainable or nine tenths of it, and only the gold row says
which. A proxy whose ceiling you cannot see is not readable.

What it measures
----------------
ROUGE-1/2/L, a stemmed content-token F1 and chrF against the gold PROSE; ROUGE-1
recall, a per-claim best-sentence ROUGE-L and thresholded coverage against the
CORE CLAIMS. All of it is :mod:`lfvqa.dataset.qa.textsim`, which is also what
``lfvqa qa.claims --grade`` now records beside every judge verdict — so these
columns and the ones printed under the paid metric are the same numbers, not two
implementations that agree until one is edited.

The denominator is the metric's own
-----------------------------------
Core claims come from :func:`lfvqa.dataset.qa.claims.core_ids` rather than from a
``role == "core"`` filter written here. They are not the same set: ``role`` alone
also picks up ``not_entailed`` claims the judge never grades (992 against the
metric's 953 on the v2 corpus), and every free number would then sit below the
paid one for a reason that has nothing to do with the answer.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from lfvqa import paths
from lfvqa.baselines.textqa.score import rubric_key
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.dataset.qa import claims as claims_mod
from lfvqa.dataset.qa import textsim
# Re-exported, not redefined: the measures live in ``qa.textsim`` so that this
# table and the judged report in ``qa.claims`` compute them with one piece of
# code. Imported by name here because callers and tests address them as
# ``lexical.rouge_n`` and have since before textsim existed.
from lfvqa.dataset.qa.textsim import (THRESHOLDS, chrf, claim_coverage,  # noqa: F401
                                    claim_rouge_l, content_tokens, rouge_l,
                                    rouge_n, token_f1)

log = get_logger(__name__)

#: Default claim set. The v2 corpus is the one with a claims metric at all.
DEFAULT_CLAIMS = paths.CLAIMS_DIR / "claims.jsonl"

#: Declining to answer. Deliberately a different (blunter) regex from
#: zeroshot_score._DENIAL: that one is the number the baseline was measured with
#: and must not drift, this one is a rough co-signal printed beside a lexical
#: score. Where both are available, believe that one.
_HEDGE = re.compile(
    r"\b(?:does not (?:show|depict|indicate|contain|specify)"
    r"|no (?:evidence|indication|information|mention)"
    r"|cannot (?:be )?(?:determined|determine|confirm|tell)"
    r"|not (?:possible|clear|specified|shown|stated)"
    r"|unclear|insufficient|unable to)\b", re.I)


def load_core_claims(src: Path) -> Dict[str, Tuple[List[str], str]]:
    """rubric_key -> (core claim texts, gold answer), live questions only.

    Retired questions are dropped exactly as ``grade_file`` drops them: with no
    core claim in the denominator they grade nobody, and counting them would
    quietly scale every arm down by the retirement rate.
    """
    out: Dict[str, Tuple[List[str], str]] = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("retired"):
                continue
            ids = claims_mod.core_ids(rec)          # the metric's own denominator
            core = [c["claim"] for c in rec["claims"] if c["id"] in ids]
            if core:
                out[rubric_key(rec["film_id"], rec["question"])] = (
                    core, rec.get("gold_answer") or "")
    return out


def measure(rows: Iterable[Tuple[str, str]],
            corpus: Dict[str, Tuple[List[str], str]]) -> Dict[str, object]:
    """Score (key, answer) pairs against the claim corpus.

    Per answer via ``textsim.similarity`` and pooled by ``textsim.pool`` — the
    identical call ``lfvqa qa.claims --grade`` makes per graded answer, so the free
    table and the judged report state the same numbers rather than two
    implementations of them.
    """
    per: List[Dict[str, float]] = []
    hedge: List[float] = []
    for key, answer in rows:
        if key not in corpus:
            continue
        core, gold = corpus[key]
        per.append(textsim.similarity(answer, gold, core))
        hedge.append(1.0 if _HEDGE.search(answer or "") else 0.0)
    if not per:
        return {"n": 0}
    out: Dict[str, object] = dict(textsim.pool(per))
    out["hedge_rate"] = round(statistics.mean(hedge), 4)
    return out


def score_answers(path: Path, corpus: Dict[str, Tuple[List[str], str]]) -> Dict[str, object]:
    def rows():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("film_id") and rec.get("question"):
                    yield rubric_key(rec["film_id"], rec["question"]), rec.get("answer") or ""
    return measure(rows(), corpus)


def gold_row(corpus: Dict[str, Tuple[List[str], str]]) -> Dict[str, object]:
    """The ceiling: the gold answer through the identical code.

    Its ROUGE against itself is 1.0 by construction and says nothing; the columns
    worth reading are the claim ones, which are the honest ceiling for the
    coverage measure — the gold does NOT cover its own claims perfectly, because
    a claim is a proposition and prose states several at once.
    """
    return measure(((k, gold) for k, (_, gold) in corpus.items()), corpus)


def find_arms(run_dirs: Sequence[Path], answers: Sequence[Path]) -> List[Tuple[str, Path]]:
    arms: List[Tuple[str, Path]] = []
    for d in run_dirs:
        if not d.exists():
            log.warning("no such run dir: %s", d)
            continue
        for sub in sorted(d.iterdir()):
            f = sub / "answers.jsonl"
            if f.exists():
                arms.append((sub.name, f))
    for f in answers:
        arms.append((f.parent.name, f))
    return arms


#: The similarity columns come from ``textsim.COLUMNS`` rather than a list
#: written here: a measure added there must appear in every table that claims to
#: report "the similarity metrics", and a second list is how one of them silently
#: stops reporting it.
_COLUMNS = ([("n", "n", "{:>5.0f}"), ("words", "words", "{:>7.0f}")]
            + list(textsim.COLUMNS)
            + [("hedge_rate", "hedge", "{:>7.3f}")])


def print_table(rows: List[Tuple[str, Dict[str, object]]],
                width: Optional[int] = None) -> None:
    # Sized from the data, never truncated to a constant. Arm ids differ only in
    # their tail (`...qwen3.5-4b.none.qwen3.5-4b` vs `...none.qwen3.6-27b`), so a
    # fixed width does not merely look cramped — it prints two different arms
    # under one label, which is the same class of mistake as two arms sharing a
    # directory.
    width = width or max(24, *(len(n) for n, _ in rows)) + 2
    header = f"{'arm':<{width}}" + "".join(
        f"{label:>7}" if fmt.startswith("{:>7") else f"{label:>5}"
        for _, label, fmt in _COLUMNS)
    print(header)
    print("-" * len(header))
    for name, r in rows:
        if not r.get("n"):
            print(f"{name:<{width}}  (nothing joined the claim corpus)")
            continue
        line = f"{name:<{width}}"
        for key, _, fmt in _COLUMNS:
            line += fmt.format(r.get(key, 0.0))
        print(line)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Free lexical proxy for the claims metric. No judge, no spend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run-dir", type=Path, nargs="*", default=[], metavar="DIR",
                   help="Score every <DIR>/<arm>/answers.jsonl.")
    p.add_argument("--answers", type=Path, nargs="*", default=[], metavar="JSONL",
                   help="Score these answer files directly.")
    p.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS,
                   help="Claim sets to score against.")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    args = p.parse_args(argv)
    setup_logging("qa.lexical")

    if not args.run_dir and not args.answers:
        p.error("pass --run-dir and/or --answers")
    if not args.claims.exists():
        raise SystemExit(f"no claims at {args.claims} — run `lfvqa qa.claims --all` first.")

    corpus = load_core_claims(args.claims)
    if not corpus:
        raise SystemExit(f"{args.claims} has no live question with a core claim.")

    arms = find_arms(args.run_dir, args.answers)
    if not arms:
        raise SystemExit("no answers.jsonl found under the given paths.")

    rows = [(name, score_answers(f, corpus)) for name, f in arms]
    rows.sort(key=lambda kv: -float(kv[1].get("coverage@0.5") or 0))
    rows.append(("GOLD (ceiling)", gold_row(corpus)))

    if args.json:
        print(json.dumps({"claims": str(args.claims),
                          "live_questions": len(corpus),
                          "arms": {n: r for n, r in rows}}, indent=2))
        return 0

    print_table(rows)
    # The corpus's own totals, not the first arm's. Those two diverge whenever an
    # arm answered a subset of the corpus — which is now the normal case, since
    # the arms were run on one build wave and the corpus has since grown. Printing
    # an arm's claim count beside the corpus's question count reads as one figure
    # about one thing and is a figure about two.
    total = sum(len(core) for core, _ in corpus.values())
    print(f"\n{len(corpus)} live question(s), {total} core claim(s) in {args.claims.name} "
          f"— the same denominator `lfvqa qa.claims --grade` uses. Each arm's `n` above is"
          f"\nhow many of those questions it actually answered; a row with a smaller `n` is"
          f"\nscored only over its own subset.")
    print("R1/R2/RL  ROUGE-1/2/L F1 against the gold PROSE")
    print("tokF1     F1 over stemmed CONTENT tokens (stopwords out, inflections folded)")
    print("chrF      character 6-gram F2 — survives morphology and name spellings")
    print("clmR1     ROUGE-1 recall against the concatenated CORE CLAIMS")
    print("clmRL     per core claim, the best answer SENTENCE by ROUGE-L, averaged")
    print("cov.5/.7  core claims whose content words are >=50%/70% covered by ONE answer sentence")
    print("hedge     answers containing a 'cannot determine / not shown' phrase")
    print("\nThis ranks vocabulary overlap, NOT correctness: an answer can match every")
    print("content word and still assert the opposite proposition. Use it to choose what")
    print("to judge — `lfvqa qa.claims --grade <answers.jsonl>` is the metric.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
