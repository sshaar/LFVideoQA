"""Shared character/scene-text helpers for steps 3-4 of script-parsing.

Both the scene/character summariser (step 3, `summarize.py`) and the
coreference resolver (step 4, `resolve_characters.py`) need the same few
derived views over a flattened screenplay: the character roster, the full
text of every scene a character appears in, and a short per-character scene
list. They live here so the two stages stay in lock-step.
"""

from __future__ import annotations

from collections import defaultdict

from .schemas import Scene


# How many of a character's scenes to feed into their description prompt.
# A handful is plenty for a 2-4 sentence description; more just bloats tokens.
CHAR_DESCRIPTION_SCENE_LIMIT = 15


def render_scene_text(scene: dict | Scene) -> str:
    """Flatten a scene's events into a single readable text block.

    Direction events are wrapped in brackets; dialogue events use the
    "CHARACTER (paren): line" format used elsewhere in the pipeline.
    """
    s = scene.model_dump() if isinstance(scene, Scene) else scene
    heading = s.get("heading", "") or "UNKNOWN"
    scene_num = s.get("scene_number", "?")
    lines = [f"SCENE {scene_num}: {heading}"]
    for event in s.get("events", []):
        if event.get("type") == "dialogue":
            char = event.get("character", "")
            paren = event.get("parenthetical", "")
            text = event.get("text", "")
            lines.append(f"{char} ({paren}): {text}" if paren else f"{char}: {text}")
        elif event.get("type") == "direction":
            lines.append(f"[{event.get('text', '')}]")
    return "\n".join(lines)


def extract_character_roster(screenplay: dict) -> list[str]:
    """Sorted unique character names across every scene."""
    chars = set()
    for scene in screenplay.get("scenes", []):
        for ch in scene.get("characters", []):
            if ch and ch.strip():
                chars.add(ch.strip())
    return sorted(chars)


def build_character_scene_context(screenplay: dict) -> dict[str, list[str]]:
    """{character_name: [full scene text, ...]} for every character on roster."""
    context: dict[str, list[str]] = defaultdict(list)
    for scene in screenplay.get("scenes", []):
        scene_text = render_scene_text(scene)
        for char in scene.get("characters", []):
            if char and char.strip():
                context[char.strip()].append(scene_text)
    return dict(context)


def build_character_scene_list(screenplay: dict) -> dict[str, list[str]]:
    """{character_name: ['Scene 1 (INT. KITCHEN)', ...]} — short location-only labels."""
    out: dict[str, list[str]] = defaultdict(list)
    for scene in screenplay.get("scenes", []):
        scene_num = scene.get("scene_number", "?")
        heading = scene.get("heading", "")
        label = f"Scene {scene_num} ({heading})" if heading else f"Scene {scene_num}"
        for char in scene.get("characters", []):
            if char and char.strip():
                out[char.strip()].append(label)
    return dict(out)
