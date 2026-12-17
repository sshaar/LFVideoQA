"""G1 zero-tool leak gate — is the question answerable without any tools?

    python -m lfvqa.dataset.qa.gate_g1 --all --base-url http://<node>:8855/v1

QA_DATAGEN_DESIGN §4 S6: a *policy-class* model (Qwen, never GPT — §3.1's
judge!=policy rule cuts both ways) answers each question with NO tools, no
transcript, no privileged appendix — just film title + question, 3 samples.
If its mean rubric score clears the threshold, the question is answerable from
priors, so a trace for it teaches tool-free answering: **drop the question,
before paying for S4 traces** (COST_MODEL: "gate before paying for traces").

Model choice: the spec's policy class is the 4B student, but a STRONGER
no-tools model is the conservative gate — whatever 27B cannot answer from
priors, 4B cannot either, and what 27B leaks the dataset should not contain.
Default is therefore the served 27B; pass the 4B to match the spec exactly.

Scoring uses the same judge + rubric machinery as everything else
(``lfvqa.dataset.qa.grading``), on the S3b-calibrated rubrics; the gate metric is
``positive_score`` (fraction of gold-entailed positive weight asserted) —
pitfalls measure trap-avoidance, not leakage, so they do not gate here.

Policy answers and judge verdicts are both cached; re-runs are free.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional


from lfvqa.dataset.qa.answer import ANSWER_DIR, _ensure_client
from lfvqa.dataset.qa.grading import grade_one
from lfvqa.dataset.qa.ids import example_id as _eid
from lfvqa.dataset.qa.rubric import RUBRIC_DIR

from lfvqa import paths

DEFAULT_MODEL = "Qwen/Qwen3.5-27B"
DEFAULT_JUDGE = "gpt-5.6-sol"
DEFAULT_SAMPLES = 3
DEFAULT_THRESHOLD = 0.5
GATE_PATH = paths.QA_DIR / "gates" / "g1.jsonl"

SYSTEM = ("You are answering a question about a film purely from your own "
          "knowledge of it. You have no transcript, no tools, and no notes — "
          "if you do not know, say what you can and do not invent specifics. "
          "Answer in 80-160 words.")


def _policy_answer(transport, ans: dict, i: int, model: str) -> str:
    """One no-tools sample. Cached — a cache MISS is a fresh stochastic sample."""
    from lfvqa.common.cache import get_cached_response, save_to_cache
    key = f"[qagen-g1]:[{model}]:[{_eid(ans)}]:[sample{i}]"
    hit = get_cached_response(key)
    if hit is not None:
        return hit["answer"]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"FILM: {ans['film_id']}\n"
                                        f"QUESTION: {ans['question']}"}]
    res = transport.chat(msgs)
    save_to_cache(key, {"answer": res.content})
    return res.content


def gate_one(transport, ans: dict, rubric: dict, model: str,
             judge: str, samples: int, threshold: float) -> dict:
    scores = []
    for i in range(samples):
        text = (_policy_answer(transport, ans, i, model) or "").strip()
        if not text:
            scores.append(0.0)
            continue
        g = grade_one({"example_id": f"{_eid(ans)}_g1s{i}",
                       "question": ans["question"], "teacher_answer": text},
                      rubric, judge)
        scores.append(g["positive_score"])
    mean = sum(scores) / len(scores)
    return {"example_id": _eid(ans), "model": model, "judge": judge,
            "scores": scores, "mean": round(mean, 3),
            "prior_answerable": mean >= threshold, "threshold": threshold}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--all", action="store_true")
    p.add_argument("--film", action="append", default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default="http://localhost:8855/v1")
    p.add_argument("--judge", default=DEFAULT_JUDGE)
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)
    if not args.all and not args.film:
        p.error("pass --all or --film")

    _ensure_client()                                    # judge side
    from lfvqa.experiments.agent.model import GenerationParams, MainModel
    from lfvqa.common.cache import set_active_model
    set_active_model(args.judge)   # judge namespace; policy keys carry the model

    transport = MainModel(model=args.model, base_url=args.base_url,
                          api_key="EMPTY",
                          params=GenerationParams.for_endpoint(args.base_url))
    if transport.params.max_tokens:
        transport.params.max_tokens = min(transport.params.max_tokens, 4096)

    answers = {_eid(a): a for a in
               (json.loads(l) for l in (ANSWER_DIR / "answers.jsonl").read_text().splitlines() if l.strip())}
    rubrics = {_eid(r): r for r in
               (json.loads(l) for l in (RUBRIC_DIR / "rubrics.jsonl").read_text().splitlines() if l.strip())}
    todo = [e for e in rubrics if e in answers
            and (args.all or rubrics[e]["film_id"] in set(args.film or []))]

    GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if GATE_PATH.exists():
        done = {(r["example_id"], r["model"]) for r in
                (json.loads(l) for l in GATE_PATH.read_text().splitlines() if l.strip())}
    todo = [e for e in todo if (e, args.model) not in done]
    print(f"G1-gating {len(todo)} question(s) x {args.samples} samples, "
          f"policy={args.model}, judge={args.judge} ({len(done)} already done)\n")

    flagged = 0
    with GATE_PATH.open("a") as fh, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(gate_one, transport, answers[e], rubrics[e],
                            args.model, args.judge, args.samples, args.threshold): e
                for e in todo}
        for f in as_completed(futs):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            flagged += r["prior_answerable"]
            if r["prior_answerable"]:
                print(f"  LEAK {r['example_id'][:60]:60s} mean={r['mean']}")
    print(f"\n{flagged}/{len(todo)} question(s) prior-answerable "
          f"(threshold {args.threshold}) -> drop before S4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
