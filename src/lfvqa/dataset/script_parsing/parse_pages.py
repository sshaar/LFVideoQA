"""Sync entry point for Stage 1 — parse each PDF page as a rendered image.

Renders each PDF page to a PNG and sends it to a vision-capable model, one
request per page, backed by the local JSON cache. Choose the model backend
with --backend:

    --backend openai   structured JSON via the OpenAI Responses API (default)
    --backend qwen     NL prompt + regex parse against a local vLLM Qwen-VL server
"""

import argparse
import json
import os
from pathlib import Path

from lfvqa import paths
from .backend import BACKENDS, default_concurrency, default_model, get_backend, model_slug
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging
from .layout import ARTIFACTS, run_dir
from .pdf_utils import list_script_pdfs, script_id_from_path
from .pdf_image_utils import iter_page_images, page_count, DEFAULT_RENDER_SCALE

log = get_logger("parse.image")

# Directory of screenplay PDFs. Override with the SCRIPTS_DIR env var, or pass
# --pdfs / --scripts-dir explicitly.
DEFAULT_SCRIPTS_DIR = Path(os.environ.get("SCRIPTS_DIR", "scripts"))


def cache_key_for_page_image(script_id: str, page_number: int) -> str:
    return f"[{script_id}]:[Parse-img]:p_{page_number:04d}"


def parse_pdf_image(pdf_path: Path, backend, output_dir: Path, slug: str,
                    render_scale: float = DEFAULT_RENDER_SCALE,
                    concurrency: int = 1) -> dict:
    script_id = script_id_from_path(pdf_path)
    total = page_count(pdf_path)
    log.info("=== %s (%d pages, backend=%s @ scale=%s, concurrency=%d) ===",
             script_id, total, backend.name, render_scale, concurrency)

    # Render all pages up front (CPU, fast); the per-page LLM calls are the slow,
    # independent part, so they fan out concurrently.
    log.debug("%s: rendering %d page image(s) at scale=%s ...",
              script_id, total, render_scale)
    pages = list(iter_page_images(pdf_path, scale=render_scale))
    log.info("%s: rendered %d page(s); dispatching parse calls (concurrency=%d)",
             script_id, len(pages), concurrency)

    def work(item):
        page_num, png_bytes = item
        return backend.parse_page(
            script_id=script_id,
            page_number=page_num,
            total_pages=total,
            png_bytes=png_bytes,
            cache_key=cache_key_for_page_image(script_id, page_num),
        )

    page_parses = parallel_map(work, pages, concurrency=concurrency,
                               desc=f"{script_id} pages")

    # Coverage summary: how much actually came back, and which pages were empty
    # (blank/title pages are normal; a long run of empties hints at a parse or
    # render problem worth a closer look).
    n_scenes = sum(len(p.scenes) for p in page_parses)
    n_events = sum(len(s.events) for p in page_parses for s in p.scenes)
    empty_pages = [p.page_number for p in page_parses if not p.scenes]
    log.info("%s: parsed %d page(s) -> %d scene(s), %d event(s); %d empty page(s)",
             script_id, len(page_parses), n_scenes, n_events, len(empty_pages))
    if empty_pages:
        log.debug("%s: empty pages: %s", script_id, empty_pages)

    out_dir = run_dir(output_dir, script_id, slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ARTIFACTS["parsed_image"]
    payload = {
        "script_id": script_id,
        "total_pages": total,
        "pages": [p.model_dump() for p in page_parses],
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    log.info("Saved image-parse to %s (%d pages parsed)", out_path, len(page_parses))
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Parse screenplay PDFs by sending each page as an image (sync)."
    )
    parser.add_argument("--backend", choices=BACKENDS, default="openai",
                        help="LLM backend (default: openai).")
    parser.add_argument("--scripts-dir", default=str(DEFAULT_SCRIPTS_DIR))
    parser.add_argument("--pdfs", nargs="+",
                        help="Explicit PDF paths to process (overrides --scripts-dir)")
    parser.add_argument("--limit", type=int, default=None,
                        help="With --scripts-dir, process only the first N PDFs")
    parser.add_argument("--model", default=None,
                        help="A vision-capable model. Default depends on --backend "
                             "(openai: gpt-5.4; qwen: a Qwen-VL model).")
    parser.add_argument("--render-scale", type=float, default=DEFAULT_RENDER_SCALE,
                        help=f"PDF render scale (1.0 ≈ 72 DPI). Default {DEFAULT_RENDER_SCALE}.")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="Number of pages to parse in parallel (1 = sequential). "
                             "Default depends on --backend.")
    parser.add_argument("--output-dir", default=str(paths.SCRIPTS_DIR),
                        help="Root for <film>/<model_slug>/ parse artifacts.")
    args = parser.parse_args()

    setup_logging("parse.image")

    model = args.model or default_model(args.backend, "vision")
    concurrency = args.concurrency or default_concurrency(args.backend)
    slug = model_slug(args.backend, args.model)
    backend = get_backend(args.backend, model)

    if args.pdfs:
        pdfs = [Path(p) for p in args.pdfs]
    else:
        pdfs = list_script_pdfs(Path(args.scripts_dir))
        if args.limit is not None:
            pdfs = pdfs[: args.limit]

    log.info("Stage 1 (parse): %d PDF(s), backend=%s, model=%s -> %s/<id>/%s/",
             len(pdfs), args.backend, model, args.output_dir, slug)

    output_dir = Path(args.output_dir)
    failures = 0
    for pdf_path in pdfs:
        try:
            parse_pdf_image(pdf_path, backend, output_dir, slug, args.render_scale, concurrency)
        except Exception:
            failures += 1
            log.exception("[ERROR] parsing failed for %s", pdf_path)
    if failures:
        log.warning("Stage 1 finished with %d/%d PDF(s) failed.", failures, len(pdfs))


if __name__ == "__main__":
    main()
