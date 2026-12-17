"""Shared CLI helpers for the belief-extractor entry point(s)."""

from __future__ import annotations

import argparse
from pathlib import Path

from lfvqa import paths
from .backend import BACKENDS, default_concurrency, default_model, model_slug
from .layout import run_dir
from .screenplay import load_screenplay_json, screenplay_title


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("screenplay_path", help="Parsed screenplay JSON (script-parsing output).")
    p.add_argument("--backend", choices=BACKENDS, default="openai",
                   help="LLM backend (default: openai).")
    p.add_argument("--model", default=None, help="Model id. Default depends on --backend.")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Characters processed in parallel per scene (1 = sequential). "
                        "Default depends on --backend.")
    p.add_argument("--output-dir", default=str(paths.BELIEFS_DIR),
                   help="Root for data/beliefs/<film>/<model_slug>/ (default: output).")
    p.add_argument("--recap", dest="recap_summary", default="No recap summary provided.",
                   help="Recap summary: an inline string OR a path to a recap file. "
                        "Used by Pass 1.")
    p.add_argument("--limit-scenes", type=int, default=None,
                   help="Process only the first N scenes (dev runs).")
    p.add_argument("--limit-chars", type=int, default=None,
                   help="Process only the first N characters of the roster (dev runs).")


def resolve_recap(value: str) -> str:
    """If `value` is an existing file, return its contents; else treat as literal."""
    p = Path(value)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return value


def load_inputs(args):
    """Load + dev-limit the screenplay; resolve title / model / concurrency / run dir."""
    screenplay = load_screenplay_json(args.screenplay_path)
    if args.limit_scenes is not None:
        screenplay["scenes"] = screenplay.get("scenes", [])[: args.limit_scenes]
    title = screenplay_title(screenplay)
    model = args.model or default_model(args.backend)
    concurrency = args.concurrency or default_concurrency(args.backend)
    rdir = run_dir(args.output_dir, title, model_slug(args.backend, model))
    return screenplay, title, model, concurrency, rdir
