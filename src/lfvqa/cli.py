"""``lfvqa`` — one entry point that lists and runs every stage.

    lfvqa                      # the whole pipeline, part by part
    lfvqa beliefs.corpus --help
    lfvqa align.build --film sinners-2025

Each name maps to a module with a ``main()``; ``lfvqa <name> <args...>`` is exactly
``python -m <module> <args...>``, so nothing here can drift from the module CLIs
— it re-executes them rather than reimplementing their arguments.

The point is discoverability. The pipeline is 20-odd stages across three parts,
and ``python -m lfvqa.dataset.script_parsing.submit_jobs`` is not a command anyone
guesses. ``lfvqa`` prints the map.
"""

from __future__ import annotations

import runpy
import sys
from typing import Dict, List, Tuple

#: (part, [(name, module, one-line description)]), in pipeline order.
STAGES: List[Tuple[str, List[Tuple[str, str, str]]]] = [
    ("0. evaluate a model on LFVideoQA", [
        ("evaluate", "lfvqa.metric.evaluate",
         "grade a predictions file with the LLM judge -> recall / precision / F1 / contradiction"),
    ]),
    ("1. dataset creation", [
        ("parse.submit", "lfvqa.dataset.script_parsing.submit_jobs",
         "Slurm: parse a corpus of screenplay PDFs into structured scenes"),
        ("parse.pages", "lfvqa.dataset.script_parsing.parse_pages",
         "stage 1: PDF page images -> raw per-page scene parse"),
        ("parse.combine", "lfvqa.dataset.script_parsing.combine",
         "stage 2: merge continuation scenes across page breaks"),
        ("parse.summarize", "lfvqa.dataset.script_parsing.summarize_scenes",
         "stage 3: per-scene summaries + character descriptions"),
        ("parse.resolve", "lfvqa.dataset.script_parsing.resolve_characters",
         "stage 4: coreference-resolve the cast to one roster"),

        ("beliefs.submit", "lfvqa.dataset.beliefs.submit_jobs",
         "Slurm: run the belief passes over a corpus"),
        ("beliefs.run", "lfvqa.dataset.beliefs.run",
         "belief passes for ONE film"),
        ("beliefs.corpus", "lfvqa.dataset.beliefs.run_corpus",
         "belief passes for MANY films, phase-major"),

        ("characters.fetch", "lfvqa.dataset.characters.fetch",
         "TMDB cast list per film (the character bank)"),
        ("rosters", "lfvqa.dataset.characters.rosters",
         "download the cast photographs those lists point at -> data/rosters/"),

        ("subtitles.download", "lfvqa.dataset.subtitles.download",
         "fetch subtitles, verified against the title we asked for"),
        ("subtitles.verify", "lfvqa.dataset.subtitles.verify",
         "offline audit of the subtitles already on disk"),
        ("align.build", "lfvqa.dataset.align.build_index",
         "match subtitles to screenplays; build the per-film index"),

        ("qa.gate", "lfvqa.dataset.qa.gate", "S0: which films are good enough to build questions from"),
        ("qa.pack", "lfvqa.dataset.qa.pack", "S1a: assemble context packs"),
        ("qa.packgate", "lfvqa.dataset.qa.packgate",
         "S0.5: refuse packs no viewer could answer (free; run before drafting)"),
        ("qa.draft", "lfvqa.dataset.qa.draft", "S1: draft questions"),
        ("qa.lints", "lfvqa.dataset.qa.lints",
         "audit drafted questions for shape defects (free, no model)"),
        ("qa.curate", "lfvqa.dataset.qa.curate",
         "S1c: near-dupes, editorial culls, scene caps — the answer-ready set (free)"),
        ("qa.answer", "lfvqa.dataset.qa.answer", "S2: write gold answers"),
        ("qa.claims", "lfvqa.dataset.qa.claims",
         "S3: verify the claim set, gate the gold, grade arms — THE metric"),
        ("qa.scriptgate", "lfvqa.dataset.qa.scriptgate",
         "P4s: verify every kept claim against the screenplay text; batch-only spend"),
        ("qa.summarygate", "lfvqa.dataset.qa.summarygate",
         "Experiment B: chunks of claims against the whole film in summaries"),
        ("qa.lexical", "lfvqa.dataset.qa.lexical",
         "free lexical proxy for the claims metric — run before paying the judge"),
        ("qa.semantic", "lfvqa.dataset.qa.semantic",
         "free embedding proxy: BERTScore + per-claim cosine (needs a GPU, no spend)"),
        ("qa.trace", "lfvqa.dataset.qa.trace", "S4: teacher trails over the gold tools"),
        ("qa.batch", "lfvqa.dataset.qa.batch", "run S1-S3 through the OpenAI Batch API (50% off)"),
    ]),
    ("2. baselines: text transcripts, captions and whole-film video", [
        ("baselines", "lfvqa.baselines.sweep",
         "plan / status / submit the whole arm matrix — START HERE"),
        ("baselines.prefetch", "lfvqa.baselines.prefetch",
         "download every captioner's weights without holding a GPU"),
        ("segments.detect", "lfvqa.baselines.segments.detect",
         "cut a film into segments (scenedetect and/or uniform windows)"),
        ("segments.media", "lfvqa.baselines.segments.media",
         "extract each segment's clip (video) or stills (keyframes)"),
        ("identity", "lfvqa.identity.run",
         "B2b: who is on screen — detect, track, cluster and name every face"),
        ("annotate", "lfvqa.baselines.annotated.run",
         "B2c: draw each character's name onto their clip (feeds --identity drawn)"),
        ("caption", "lfvqa.baselines.captions.caption",
         "describe every segment with a VLM (Qwen3.6 by default)"),
        ("textqa.transcript", "lfvqa.baselines.textqa.transcript",
         "one time-ordered document: captions, subtitles, or both"),
        ("textqa.batch", "lfvqa.baselines.textqa.batch",
         "answer via the OpenAI Batch API (half price): create/check/download/process"),
        ("textqa.run", "lfvqa.baselines.textqa.run",
         "answer the questions from that document alone (hosted or local)"),
        ("filmqa.reel", "lfvqa.baselines.filmqa.reel",
         "B2d: transcode each film into the reel the full-film arm watches"),
        ("filmqa.run", "lfvqa.baselines.filmqa.run",
         "B5f: answer with the WHOLE 2h film in context — no captions at all"),
    ]),
    ("3. experiments: a tool-using agent (zero-shot)", [
        ("embed.clips", "lfvqa.experiments.embeddings",
         "embed every 10s clip per film (regular-tier find_clips index; 1 GPU pass)"),
        ("agent", "lfvqa.experiments.run_agent", "run the agent on one question"),
        ("zeroshot", "lfvqa.experiments.zeroshot",
         "run the agent zero-shot through the tool environment — START HERE"),
        ("zeroshot.score", "lfvqa.experiments.zeroshot_score",
         "grade a zero-shot arm: free diagnostics, then the dataset rubrics"),
        ("eval", "lfvqa.experiments.run_eval", "rollouts -> judge + tool-trail metrics"),
    ]),
]

MODULES: Dict[str, str] = {name: module
                           for _, stages in STAGES
                           for name, module, _ in stages}


def usage() -> str:
    lines = [__doc__.strip().split("\n")[0], ""]
    for part, stages in STAGES:
        lines.append(part)
        width = max(len(name) for name, _, _ in stages)
        for name, _, description in stages:
            lines.append(f"    {name:<{width}}  {description}")
        lines.append("")
    lines.append("Run `lfvqa <stage> --help` for a stage's own options.")
    lines.append("Slurm templates for the long jobs live in slurm/; see MANUAL.md.")
    return "\n".join(lines)


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0] in {"-h", "--help", "help"}:
        print(usage())
        return

    name = argv[0]
    module = MODULES.get(name)
    if module is None:
        matches = [k for k in MODULES if k.startswith(name)]
        hint = f"\nDid you mean: {', '.join(sorted(matches))}" if matches else ""
        sys.exit(f"unknown stage {name!r}. Run `lfvqa` for the list.{hint}")

    # Hand the rest of the argv to the module and run it as __main__, so its own
    # argparse produces the errors and --help — no duplicated flags to drift.
    sys.argv = [f"python -m {module}", *argv[1:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
