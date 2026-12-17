"""Screenplay loading + surface-rendering helpers shared by both backends.

These operate on the parsed-screenplay JSON produced upstream by
`script-parsing` (scenes with `scene_number`, `heading`, `location`,
`characters`, and typed `events`). Nothing here calls a model — they prepare
the strings the prompts embed (roster, scene-as-text, prev/next context) and the
target set used by Pass 2b.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import CanonicalTimeline


def load_sibling_artifact(screenplay_path: str, filename: str) -> dict | None:
    """Load a script-parsing artifact (coref / descriptions) sitting next to the
    input screenplay (same run folder). Returns None when absent."""
    p = Path(screenplay_path).resolve().parent / filename
    if not p.is_file():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ──────────────────── Loading / identity ────────────────────

def load_screenplay_json(filepath: str) -> dict:
    """Load a parsed screenplay JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def screenplay_title(screenplay_data: dict) -> str:
    """The film's stable id. Step-2 output uses `script_id`; `script_name` is a
    legacy fallback."""
    return (screenplay_data.get("script_id")
            or screenplay_data.get("script_name")
            or "Unknown Film")


def extract_character_roster(screenplay_data: dict) -> list[str]:
    """Sorted unique character names from every scene's `characters` field."""
    characters = set()
    for scene in screenplay_data.get("scenes", []):
        for char in scene.get("characters", []) or []:
            if char and char.strip():
                characters.add(char.strip())
    return sorted(characters)


def scene_id_for(scene_data: dict, index: int) -> str:
    """`s_{NNN}` for a raw scene; falls back to a 1-based `index` if the scene
    has no integer `scene_number`."""
    n = scene_data.get("scene_number", index + 1)
    return f"s_{n:03d}" if isinstance(n, int) else f"s_{n}"


def compute_target_set(character_id: str, canonical: CanonicalTimeline) -> list[str]:
    """Other characters `character_id` co-participates / co-witnesses with.

    Used by Pass 2b to bound whose minds c models. Returns every other character
    who shares an event with c in a scene c is present in.
    """
    target_set: set[str] = set()
    for scene in canonical.scenes:
        if character_id in scene.characters_present:
            for event in scene.canonical_events:
                if character_id in event.participants or character_id in event.witnesses:
                    target_set.update(event.participants)
                    target_set.update(event.witnesses)
    target_set.discard(character_id)
    return sorted(target_set)


def bounded_target_set(character_id: str, roster: list[str],
                       scene_present: set[str], prev_present: set[str],
                       carried: set[str]) -> list[str]:
    """Targets c may form meta-beliefs about THIS scene — bounds Pass 2b fan-out.

    Replaces the old "every other character" target set. Union of:
      - ``carried``     — d's c already models (so c can UPDATE them, including
        realizing via ``d_absence`` that an absent d is now out of the loop),
      - ``scene_present`` — co-present this scene (witnessing / told / behavior),
      - ``prev_present`` — present the previous scene (the seed for NEW
        ``d_absence`` beliefs about someone who just left).
    Intersected with the kept ``roster``, minus c. The backend chunks the result
    into small groups, so an ensemble scene stays tractable.
    """
    keep = set(roster)
    cand = (set(scene_present) | set(prev_present) | set(carried)) & keep
    cand.discard(character_id)
    return sorted(cand)


# ──────────────────── Scene-surface rendering ────────────────────

def format_single_scene_as_text(scene_data: dict) -> str:
    """Flat, label-prefixed scene text (the OpenAI pipeline's surface form)."""
    lines = []
    lines.append(f"SCENE {scene_data.get('scene_number', '?')}: {scene_data.get('heading', '')}\n")
    if scene_data.get("location"):
        lines.append(f"Location: {scene_data['location']}\n")
    if scene_data.get("characters"):
        lines.append(f"Characters: {', '.join(scene_data['characters'])}\n")
    lines.append("\n")

    for event in scene_data.get("events", []) or []:
        if event.get("type") == "dialogue":
            char = event.get("character", "")
            paren = event.get("parenthetical", "")
            text = event.get("text", "")
            if paren:
                lines.append(f"{char} ({paren}): {text}\n")
            else:
                lines.append(f"{char}: {text}\n")
        elif event.get("type") == "direction":
            lines.append(f"[{event.get('text', '')}]\n")

    return "".join(lines)


def render_scene(scene: dict) -> str:
    """Readable screenwriter-style prose (the Qwen pipeline's surface form).

    Direction blocks render as plain paragraphs; dialogue renders as a
    ``CHARACTER (parenthetical)`` header with the line indented under it — how a
    human reads a screenplay, which helps the model attend to the
    speaker/action distinction without spelling it out.
    """
    parts: list[str] = []
    for ev in scene.get("events", []) or []:
        ev_type = ev.get("type")
        if ev_type == "direction":
            text = (ev.get("text") or "").strip()
            if text:
                parts.append(text)
                parts.append("")
        elif ev_type == "dialogue":
            char = (ev.get("character") or "").strip() or "UNKNOWN"
            paren = (ev.get("parenthetical") or "").strip()
            text = (ev.get("text") or "").strip()
            header = f"{char}" + (f" ({paren})" if paren else "")
            parts.append(f"        {header}")
            for line in text.splitlines():
                parts.append(f"    {line}")
            parts.append("")
    return "\n".join(parts).rstrip()


# ──────────────────── Prev / next scene context ────────────────────

def scene_context(scene_data: dict | None, summary: str = "") -> str:
    """A brief multi-line block describing a (previous / next) scene.

    One shape for every pass and both backends: scene id, heading, location,
    listed characters, and the scene summary when available. Returns the
    start/end-of-film sentinel for `None` (the boundary cases).
    """
    if scene_data is None:
        return "None (start/end of film)"
    n = scene_data.get("scene_number", "?")
    sid = f"s_{n:03d}" if isinstance(n, int) else f"s_{n}"
    heading = scene_data.get("heading") or "(unknown heading)"
    location = scene_data.get("location") or "(unknown location)"
    characters = ", ".join(scene_data.get("characters") or []) or "(none listed)"
    summary_str = (summary or "").strip() or "(no summary available)"
    return (
        f"Scene {sid}: {heading}\n"
        f"Location: {location}\n"
        f"Characters: {characters}\n"
        f"Summary: {summary_str}"
    )
