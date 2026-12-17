"""Step 2 of the script-parsing pipeline: merge continuation scenes.

Walks the per-page output of step 1 and stitches scenes that span multiple
pages into a single flat scene list. A scene marked
`is_continuation_from_prev_page=true` on page N is appended to the last open
scene from page N-1 (events concatenated, characters union'd, page_numbers
extended).

Pure Python, no LLM call — no backend needed.

Usage:
    lfvqa parse.combine data/scripts/sinners-2025/gpt-5.4/parsed_image.json
    # writes screenplay.json next to the input (the run folder) by default

Output: `screenplay.json` in the run folder, matching the `Screenplay`
schema in `schemas.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lfvqa.common.logging import get_logger, setup_logging
from .layout import ARTIFACTS
from .schemas import PageParse, ParsedScene, Scene, Screenplay

log = get_logger("combine")


def _merge_into(prev: Scene, cont: ParsedScene, page_number: int) -> None:
    """Append a continuation `ParsedScene` from `page_number` onto `prev` in place."""
    prev.events.extend(cont.events)
    seen = set(prev.characters)
    for ch in cont.characters:
        if ch and ch not in seen:
            seen.add(ch)
            prev.characters.append(ch)
    if page_number not in prev.page_numbers:
        prev.page_numbers.append(page_number)


def combine(parsed: dict) -> Screenplay:
    """Flatten a step-1 parse payload into a `Screenplay`.

    The first scene on a page may be a continuation; every other scene on the
    same page must start with its own slugline (this is what step 1 promises).
    Continuations attach to the last emitted scene; if none exists yet (e.g. a
    spurious continuation flag on the very first page), the scene is treated
    as a fresh scene with whatever heading info it carries.
    """
    pages = [PageParse.model_validate(p) for p in parsed.get("pages", [])]

    scenes: list[Scene] = []
    next_scene_num = 1
    n_continuations = 0

    for page in pages:
        for idx, ps in enumerate(page.scenes):
            is_continuation = ps.is_continuation_from_prev_page and idx == 0
            if is_continuation and scenes:
                _merge_into(scenes[-1], ps, page.page_number)
                n_continuations += 1
                log.debug("page %s: merged continuation scene into scene #%d (%s)",
                          page.page_number, scenes[-1].scene_number,
                          scenes[-1].heading or "<no heading>")
                continue
            scenes.append(Scene(
                scene_number=next_scene_num,
                heading=ps.heading,
                location=ps.location,
                time_of_day=ps.time_of_day,
                page_numbers=[page.page_number],
                characters=list(ps.characters),
                events=list(ps.events),
                summary="",
            ))
            next_scene_num += 1

    log.info("combined %d page(s) -> %d scene(s) (%d continuation merge(s))",
             len(pages), len(scenes), n_continuations)
    return Screenplay(
        script_id=parsed.get("script_id", "unknown"),
        total_pages=parsed.get("total_pages", len(pages)),
        total_scenes=len(scenes),
        scenes=scenes,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Step 2 — combine continuation scenes from per-page parse output."
    )
    parser.add_argument("parsed_json", help="Path to a step-1 parsed_image.json")
    parser.add_argument("--output-dir", default=None,
                        help="Directory to write the screenplay JSON into "
                             "(default: alongside the input, i.e. the run folder).")
    parser.add_argument("--output-name", default=None,
                        help=f"Override output filename (default: {ARTIFACTS['screenplay']}).")
    args = parser.parse_args()

    setup_logging("combine")

    src = Path(args.parsed_json)
    if not src.exists():
        log.error("%s does not exist", src)
        sys.exit(1)

    log.info("Stage 2 (combine): loading parsed pages from %s", src)
    with open(src, "r", encoding="utf-8") as f:
        parsed = json.load(f)

    screenplay = combine(parsed)

    output_dir = Path(args.output_dir) if args.output_dir else src.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.output_name or ARTIFACTS["screenplay"]
    out_path = output_dir / out_name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(screenplay.model_dump(), f, indent=2)
    log.info("Saved screenplay to %s", out_path)


if __name__ == "__main__":
    main()
