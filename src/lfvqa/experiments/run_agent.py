#!/usr/bin/env python
"""Run the agent on a single question (manual inspection).

    python -m lfvqa.experiments.run_agent --film sinners-2025 \
        --question "Who in the room knows Cornbread was killed?"

    # or pull a question straight from the dataset by id:
    python -m lfvqa.experiments.run_agent --example sinners-2025_q1_0001

Prereqs (under vllm017): the Qwen policy server is up and LFVQA_MAIN_BASE_URL is
exported (slurm/serve/agent-vllm.sh). Tools run in-process at fast granularity by
default; regular-tier tools also need the tool VLM (LFVQA_TOOL_BASE_URL).
Prints the trail step by step and the final answer; optionally writes the rollout JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


from lfvqa.experiments.agent.loop import VideoAgent
from lfvqa.experiments.data.dataset import load_dataset
from lfvqa.experiments.env import make_router


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--film")
    ap.add_argument("--question")
    ap.add_argument("--example", help="dataset example id to run")
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--gran", default="fast", choices=("gold", "regular", "fast"),
                    help="default granularity for every tool")
    ap.add_argument("--gran-override", action="append", default=[],
                    metavar="TOOL=GRAN", help="per-tool override, e.g. vqa=regular")
    ap.add_argument("--out", help="write rollout JSON here")
    args = ap.parse_args()

    if args.example:
        ex = next((e for e in load_dataset() if e.id == args.example), None)
        if ex is None:
            sys.exit(f"example {args.example!r} not found")
        film, question = ex.film_id, ex.question
    else:
        if not (args.film and args.question):
            sys.exit("provide --example, or both --film and --question")
        film, question = args.film, args.question

    router = make_router(args.gran, args.gran_override)
    roll = VideoAgent(router=router, max_steps=args.max_steps).run(
        film, question, example_id=args.example or "")

    for s in roll.trail:
        print(f"\n[{s.step}] THOUGHT: {s.thought[:200]}")
        print(f"     {s.tool.value}({json.dumps(s.args)})")
        print(f"     -> {json.dumps(s.observation)[:300]}")
    print("\n=== ANSWER ===\n" + roll.answer)
    print("\nstats:", roll.stats)

    if args.out:
        Path(args.out).write_text(roll.model_dump_json(indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
