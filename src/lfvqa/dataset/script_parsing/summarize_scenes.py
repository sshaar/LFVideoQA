"""Entry point for step 3 of the script-parsing pipeline.

Two LLM passes (both cached locally, see `summarize.py`):
  1. one summary per scene -> written into scene.summary
  2. one description per raw character name -> written to a side-car JSON

Usage:
    lfvqa parse.summarize data/scripts/sinners-2025/gpt-5.4/screenplay.json
    lfvqa parse.summarize data/scripts/sinners-2025/qwen3.5-27b/screenplay.json --backend qwen
    lfvqa parse.summarize data/scripts/sinners-2025/gpt-5.4/screenplay.json --reset-summaries
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lfvqa.common.cache import clear_keys_by_pattern

from .backend import BACKENDS, default_concurrency, default_model, get_backend
from lfvqa.common.logging import get_logger, setup_logging
from .layout import ARTIFACTS
from .summarize import (
    apply_summaries,
    run_scene_summaries,
    run_character_descriptions,
)

log = get_logger("summarize.scenes")


def main():
    parser = argparse.ArgumentParser(
        description="Step 3 — generate per-scene + per-character summaries (sync)."
    )
    parser.add_argument("screenplay", help="Path to a step-2 *_screenplay.json")
    parser.add_argument("--backend", choices=BACKENDS, default="openai",
                        help="LLM backend (default: openai).")
    parser.add_argument("--model", default=None,
                        help="Model id. Default depends on --backend.")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="Number of scenes/characters to process in parallel "
                             "(1 = sequential). Default depends on --backend.")
    parser.add_argument("--output-dir", default=None,
                        help="Where to write outputs (default: alongside the input "
                             "screenplay, i.e. the run folder).")
    parser.add_argument("--scenes-only", action="store_true",
                        help="Only run the scene-summary pass.")
    parser.add_argument("--characters-only", action="store_true",
                        help="Only run the character-description pass.")
    parser.add_argument("--reset-summaries", action="store_true",
                        help="Clear cached scene summaries and re-run.")
    parser.add_argument("--reset-descriptions", action="store_true",
                        help="Clear cached character descriptions and re-run.")
    parser.add_argument("--reset-all", action="store_true",
                        help="Clear both summary and description caches.")
    args = parser.parse_args()

    setup_logging("summarize.scenes")

    if args.scenes_only and args.characters_only:
        log.error("--scenes-only and --characters-only are mutually exclusive.")
        sys.exit(2)

    model = args.model or default_model(args.backend, "text")
    concurrency = args.concurrency or default_concurrency(args.backend)
    backend = get_backend(args.backend, model)

    src = Path(args.screenplay)
    if not src.exists():
        log.error("%s does not exist", src)
        sys.exit(1)

    log.info("Stage 3 (summarize): backend=%s, model=%s; loading screenplay from %s",
             args.backend, model, src)
    with open(src, "r", encoding="utf-8") as f:
        screenplay = json.load(f)

    script_id = screenplay.get("script_id", "unknown")

    if args.reset_all or args.reset_summaries:
        n = clear_keys_by_pattern(f"[{script_id}]:[Scene Summary]:*")
        log.info("Flushed %d cached scene summaries", n)
    if args.reset_all or args.reset_descriptions:
        n = clear_keys_by_pattern(f"[{script_id}]:[Character Description]:*")
        log.info("Flushed %d cached character descriptions", n)

    output_dir = Path(args.output_dir) if args.output_dir else src.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Scene summaries ──
    if not args.characters_only:
        scenes = screenplay.get("scenes", [])
        log.info("=== Summarising %d scenes ===", len(scenes))
        summaries = run_scene_summaries(screenplay, backend, concurrency)
        apply_summaries(screenplay, summaries)

        out_path = output_dir / ARTIFACTS["screenplay_summarized"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(screenplay, f, indent=2)
        log.info("Saved screenplay-with-summaries to %s", out_path)

    # ── Character descriptions ──
    if not args.scenes_only:
        from summarize import extract_character_roster
        roster = extract_character_roster(screenplay)
        log.info("=== Describing %d characters ===", len(roster))
        descriptions = run_character_descriptions(screenplay, backend, concurrency)

        desc_path = output_dir / ARTIFACTS["characters_described"]
        with open(desc_path, "w", encoding="utf-8") as f:
            json.dump(descriptions, f, indent=2)
        log.info("Saved character descriptions to %s", desc_path)

    log.info("=== Stage 3 done ===")


if __name__ == "__main__":
    main()
