#!/usr/bin/env python
"""Evaluate the agent on a split (rollout -> LLM-judge + tool-trail metrics).

    python -m lfvqa.experiments.run_eval --config configs/eval.yaml --limit 5

Writes outputs/eval/{rows.jsonl,summary.json,provenance.json,rollouts.json}.
Prereqs (vllm017): the Qwen policy server up (LFVQA_MAIN_BASE_URL); regular-tier
tools also need the tool VLM (LFVQA_TOOL_BASE_URL). Tools run in-process.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lfvqa import paths
from lfvqa.experiments.agent.loop import VideoAgent
from lfvqa.common.config import load_config
from lfvqa.experiments.data.dataset import load_dataset, split_by_film
from lfvqa.experiments.eval.runner import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="eval")
    ap.add_argument("--limit", type=int, default=0, help="cap #examples (0 = all)")
    ap.add_argument("--allow-gold", action="store_true",
                    help="permit gold-granularity trails (smoke only; eval refuses them by default)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    splits = split_by_film(load_dataset(),
                           val_films=cfg.get("val_films", []),
                           test_films=cfg.get("test_films", []))
    examples = splits.get(cfg.get("split", "test"), [])
    if args.limit:
        examples = examples[: args.limit]
    if not examples:
        sys.exit(f"no examples in split {cfg.get('split')!r}; set test_films/val_films "
                 f"or switch split (only one film is shipped today)")

    agent = VideoAgent(max_steps=int(cfg.get("max_steps", 16)))
    evaluate(examples, agent=agent, out_dir=Path(cfg.get("out_dir", paths.RUNS_DIR / "eval")),
             allow_gold=args.allow_gold)


if __name__ == "__main__":
    main()
