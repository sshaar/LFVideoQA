"""Shared logic for step 3: per-scene + per-character summaries (sync runners).

Two passes, both backed by the local cache:
  - SCENE pass: one summary per scene. Cache key
    `[{script_id}]:[Scene Summary]:s_{nnnn}`.
  - CHARACTER pass: one description per raw character name. Cache key
    `[{script_id}]:[Character Description]:{name}`. (Step 4's coreference resolver
    reuses this pass via `run_character_descriptions` when no descriptions side-car
    exists, so the two stages share these cache entries.)

The runners are backend-pluggable: each unit is handed to the chosen backend
(OpenAI structured output or Qwen NL prompting) and the result collected.
"""

from __future__ import annotations

from .character_context import (
    CHAR_DESCRIPTION_SCENE_LIMIT,
    build_character_scene_context,
    build_character_scene_list,
    extract_character_roster,
    render_scene_text,
)
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger

log = get_logger("summarize")


# ──────────────────── Cache key helpers ────────────────────

def cache_key_for_scene(script_id: str, scene_number: int) -> str:
    return f"[{script_id}]:[Scene Summary]:s_{scene_number:04d}"


def cache_key_for_character(script_id: str, name: str) -> str:
    # Same key shape as the legacy resolver, so caches carry over.
    return f"[{script_id}]:[Character Description]:{name}"


def _describe_vars(name: str,
                   scene_context: dict[str, list[str]],
                   char_scenes: dict[str, list[str]]) -> tuple[str, str]:
    """The two describe-prompt variables (scene_list, scene_summaries) for `name`."""
    scenes = scene_context.get(name, [])
    scene_summaries = "\n".join(scenes[:CHAR_DESCRIPTION_SCENE_LIMIT]) \
        if scenes else "(no scene appearances found)"
    locs = char_scenes.get(name, [])
    scene_list = "\n".join(f"- {s}" for s in locs) if locs else "(none)"
    return scene_list, scene_summaries


# ──────────────────── Sync runners (backend-pluggable) ────────────────────

def run_scene_summaries(screenplay: dict, backend, concurrency: int = 1) -> dict[int, str]:
    """Return {scene_number: summary} for every scene in `screenplay`.

    Scenes are independent, so they are summarised concurrently (see `concurrency`).
    """
    script_id = screenplay.get("script_id", "unknown")
    scenes = list(enumerate(screenplay.get("scenes", []), 1))
    log.info("summarising %d scene(s) for %s (concurrency=%d)",
             len(scenes), script_id, concurrency)

    def work(item):
        i, scene = item
        scene_num = scene.get("scene_number", i)
        summary = backend.summarize_scene(
            script_id=script_id,
            scene_number=scene.get("scene_number", scene_num),
            heading=scene.get("heading", ""),
            scene_text=render_scene_text(scene),
            cache_key=cache_key_for_scene(script_id, scene_num),
        )
        log.debug("scene %d (%s): summary %d chars",
                  scene_num, scene.get("heading", "") or "<no heading>", len(summary))
        return scene_num, summary

    return dict(parallel_map(work, scenes, concurrency=concurrency, desc="scenes"))


def run_character_descriptions(screenplay: dict, backend, concurrency: int = 1) -> dict[str, str]:
    """Return {character_name: description} for every raw name on the roster.

    Characters are independent, so they are described concurrently.
    """
    script_id = screenplay.get("script_id", "unknown")
    roster = extract_character_roster(screenplay)
    scene_context = build_character_scene_context(screenplay)
    char_scenes = build_character_scene_list(screenplay)
    log.info("describing %d character(s) for %s (concurrency=%d)",
             len(roster), script_id, concurrency)

    def work(name):
        scene_list, scene_summaries = _describe_vars(name, scene_context, char_scenes)
        desc = backend.describe_character(
            film_title=script_id,
            character_name=name,
            scene_list=scene_list,
            scene_summaries=scene_summaries,
            cache_key=cache_key_for_character(script_id, name),
        )
        log.debug("character %r: %d scene(s), description %d chars",
                  name, len(char_scenes.get(name, [])), len(desc))
        return name, desc

    return dict(parallel_map(work, roster, concurrency=concurrency, desc="characters"))


# ──────────────────── Output writer ────────────────────

def apply_summaries(screenplay: dict, summaries: dict[int, str]) -> dict:
    """Write summaries back into screenplay scenes (in-place, returns screenplay)."""
    for scene in screenplay.get("scenes", []):
        sn = scene.get("scene_number")
        if sn in summaries:
            scene["summary"] = summaries[sn]
    return screenplay
