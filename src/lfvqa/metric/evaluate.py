"""Grade a predictions file against the LFVideoQA rubrics with the LLM judge.

    lfvqa evaluate --dataset questions/test.jsonl --predictions answers.jsonl
    lfvqa evaluate ... --judge gpt-5.6-luna --out grades.jsonl

``--dataset`` is the released ``questions/test.jsonl``: one JSON object per
line with ``example_id`` and ``claims`` (``[{id, claim, role}]``, role ``core``
or ``context``). ``--predictions`` has one ``{"example_id": ..., "answer": ...}``
per line (``question_id`` is accepted as the key too). A question with no prediction is scored as an empty answer, so a
partial run cannot look better than a complete one; pass ``--only-answered`` to
score the answered subset instead (and say so when you report it).

The judge prompt, model and cache key are the ones used for the paper
(:func:`lfvqa.dataset.qa.claims.grade_answer`). Needs ``OPENAI_API_KEY``.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from lfvqa.metric.scores import aggregate, score_question


def _qid(rec: dict) -> str:
    for key in ("question_id", "example_id", "id"):
        if rec.get(key) is not None:
            return str(rec[key])
    raise KeyError(f"record has no question_id: {sorted(rec)[:8]}")


def _read_jsonl(path: Path) -> List[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rubric(rec: dict) -> List[dict]:
    """The claims an answer is graded on. Records straight from the pipeline
    carry a verifier verdict per claim; only ``entailed`` ones are kept."""
    claims = rec.get("claims") or rec.get("rubric") or []
    return [c for c in claims if c.get("verdict", "entailed") == "entailed"]


def grade_one(rec: dict, answer: str, judge: str, effort: str) -> Dict[str, str]:
    from lfvqa.dataset.qa.claims import grade_answer
    claims = [{**c, "verdict": "entailed"} for c in rubric(rec)]
    return grade_answer({"example_id": _qid(rec), "claims": claims}, answer,
                        judge=judge, effort=effort)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lfvqa evaluate", description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--judge", default="gpt-5.6-luna")
    p.add_argument("--effort", default="medium")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only-answered", action="store_true")
    p.add_argument("--out", type=Path, default=None,
                   help="per-question verdicts and scores (default: beside --predictions)")
    args = p.parse_args(argv)

    questions = {_qid(r): r for r in _read_jsonl(args.dataset)}
    answers = {_qid(r): r.get("answer", "") or "" for r in _read_jsonl(args.predictions)}
    unknown = set(answers) - set(questions)
    if unknown:
        print(f"warning: {len(unknown)} prediction(s) match no question, ignored",
              file=sys.stderr)
    ids = [q for q in questions if q in answers] if args.only_answered else list(questions)

    def job(qid):
        rec = questions[qid]
        verdicts = grade_one(rec, answers.get(qid, ""), args.judge, args.effort)
        roles = {c["id"]: c.get("role", "core") for c in rubric(rec)}
        return qid, verdicts, score_question(verdicts, roles)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(job, ids))

    out = args.out or args.predictions.with_name(args.predictions.stem + ".grades.jsonl")
    with open(out, "w") as fh:
        for qid, verdicts, s in results:
            fh.write(json.dumps({"question_id": qid, "verdicts": verdicts,
                                 **s.as_dict()}) + "\n")
    summary = aggregate(s for _, _, s in results)
    print(json.dumps({"judge": args.judge, "missing_predictions":
                      sum(1 for q in questions if q not in answers), **summary}, indent=2))
    print(f"per-question grades -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
