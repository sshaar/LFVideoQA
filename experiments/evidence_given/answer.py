"""Answer the questions under one evidence-given setting with a locally served model.

    python experiments/evidence_given/answer.py --setting cited_scenes_text \
        --model qwen3.6-35b-a3b --base-url http://127.0.0.1:8801/v1 [--smoke]

Same system prompt, user-prompt layout, decoding and answer post-processing as
the Screenplay arm: the call goes through ``textqa.run._call_local`` (temperature
0.3, top_p 0.8, top_k 20, presence_penalty 1.0, thinking off, max_tokens 1024).
Every call is content-cached, so a requeued job replays what it answered.

Writes <runs>/<setting>/<model>/answers.jsonl (one row per question, in
dataset order) and failures.jsonl (questions that produced no answer, with the
error). Nothing is dropped silently: the summary line prints both counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence as E                                        # noqa: E402

from lfvqa.baselines import models                            # noqa: E402
from lfvqa.baselines.textqa import run as textqa_run          # noqa: E402
from lfvqa.common.concurrency import parallel_map             # noqa: E402
from lfvqa.common.logging import get_logger, setup_logging    # noqa: E402

log = get_logger(__name__)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--setting", choices=E.SETTINGS, required=True)
    p.add_argument("--model", required=True, help="registry key, e.g. qwen3.6-35b-a3b")
    p.add_argument("--base-url", required=True)
    p.add_argument("--smoke", action="store_true", help="the 55-question smoke subset")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--reverse", action="store_true",
                   help="work through the questions last-first (a helper job beside a "
                        "forward job on another server: each call checks the shared "
                        "cache first, so the two meet in the middle without repeats); "
                        "the output file is still written in dataset order")
    p.add_argument("--runs", type=Path, default=None,
                   help="default: runs/ (full) or runs-smoke/ (--smoke) beside this file")
    args = p.parse_args()
    setup_logging()

    from lfvqa.common.qwen.client import VLLMClient

    recs = E.load_records()
    if args.smoke:
        ids = set(E.smoke_ids(recs))
        recs = [r for r in recs if r["example_id"] in ids]
    slug = models.artifact_slug(args.model)
    runs = args.runs or (E.HERE / ("runs-smoke" if args.smoke else "runs"))
    out_dir = runs / args.setting / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    client = VLLMClient(model=models.resolve(args.model).hf_id, base_url=args.base_url)

    def one(rec: dict):
        try:
            system, user, st = E.build_prompt(rec, args.setting)
            leaks = E.leak_check(rec, system + "\n" + user)
            if leaks:
                raise RuntimeError(f"LEAK: {leaks}")
            key = E.cache_key(rec, args.setting, slug, system, user)
            ans = textqa_run._call_local(client, system, user, key)
            return {"ok": True, "row": {
                "example_id": rec["example_id"], "film_id": rec["film_id"],
                "q_type": rec["q_type"], "question": rec["question"], "answer": ans,
                "source": args.setting, "answer_model": slug, "caption_model": "none",
                "context_strategy": "full", "transcript_chars": len(user),
                "n_full_scenes": st["n_full"], "n_summary_scenes": st["n_summary"],
                "anchor_in_full": st["anchor_in_full"], "cache_key": key}}
        except Exception as exc:                      # recorded, never dropped
            return {"ok": False, "row": {"example_id": rec["example_id"],
                                         "film_id": rec["film_id"],
                                         "error": f"{type(exc).__name__}: {exc}"[:2000]}}

    order = recs[::-1] if args.reverse else recs
    res = parallel_map(one, order, concurrency=args.concurrency,
                       desc=f"{args.setting} {slug}")
    if args.reverse:
        res = res[::-1]
    good = [r["row"] for r in res if r and r["ok"]]
    bad = [r["row"] for r in res if r and not r["ok"]]
    with open(out_dir / "answers.jsonl", "w") as f:
        for r in good:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "failures.jsonl", "w") as f:
        for r in bad:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    empty = sum(1 for r in good if not (r["answer"] or "").strip())
    print(f"SUMMARY {args.setting} {slug}: asked {len(recs)}  answered {len(good)}  "
          f"failed {len(bad)}  empty {empty}  -> {out_dir}", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
