"""Readers for the three alignment-index source assets.

All three are gitignored (``*.json``) but present on disk for 116 films that have
subtitles + parsed script + belief pass-1:

  data/subtitles/<film>/<film>.en.srt                      time, no names
  data/scripts/<film>/<model>/screenplay_resolved.json   names+scenes, no time
  data/scripts/<film>/<model>/characters_resolved.json   alias -> canonical
  data/beliefs/<film>/<model>/canonical.json       scene summaries, s_NNN ids

``screenplay_resolved.scenes[].scene_number`` (1-based) and ``canonical.scenes[].scene_id``
(``s_%03d``) are the same scene; that integer is the only join key the assets share.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa.paths import (BELIEFS_DIR, DEFAULT_ASSET_MODEL, SCRIPTS_DIR,
                              SUBTITLES_DIR)


class MissingAsset(FileNotFoundError):
    """A film lacks an asset the alignment index requires."""


@dataclass
class Scene:
    scene_number: int
    scene_id: str
    heading: str = ""
    location: str = ""
    time_of_day: str = ""
    characters: List[str] = field(default_factory=list)
    summary: str = ""
    dialogue: List[dict] = field(default_factory=list)   # {character, text}
    direction: List[str] = field(default_factory=list)


def scene_id_for(scene_number: int) -> str:
    """1 -> ``s_001``. The belief-extractor convention, verified 1:1 with scripts."""
    return f"s_{scene_number:03d}"


def srt_path(film_id: str) -> Path:
    path = SUBTITLES_DIR / film_id / f"{film_id}.en.srt"
    if not path.exists():
        raise MissingAsset(f"no subtitles for {film_id}: {path}")
    return path


def _asset(base: Path, film_id: str, name: str, model: str) -> Path:
    path = base / film_id / model / name
    if path.exists():
        return path
    # Fall back to any sibling model dir (sinners-2025 also carries gpt-5.4).
    parent = base / film_id
    if parent.is_dir():
        for alt in sorted(parent.iterdir()):
            candidate = alt / name
            if candidate.exists():
                return candidate
    raise MissingAsset(f"no {name} for {film_id} under {parent}")


def load_scenes(film_id: str, model: str = DEFAULT_ASSET_MODEL) -> List[Scene]:
    """Screenplay scenes, enriched with belief-pass-1 summaries where available."""
    raw = json.loads(_asset(SCRIPTS_DIR, film_id, "screenplay_resolved.json", model).read_text())
    scenes: List[Scene] = []
    for entry in raw.get("scenes", []):
        number = entry.get("scene_number")
        if not isinstance(number, int):
            continue
        dialogue, direction = [], []
        for event in entry.get("events", []):
            text = (event.get("text") or "").strip()
            if not text:
                continue
            if event.get("type") == "dialogue":
                dialogue.append({"character": (event.get("character") or "").strip(), "text": text})
            elif event.get("type") == "direction":
                direction.append(text)
        scenes.append(Scene(
            scene_number=number, scene_id=scene_id_for(number),
            heading=entry.get("heading") or "", location=entry.get("location") or "",
            time_of_day=entry.get("time_of_day") or "",
            characters=[c for c in entry.get("characters", []) if c],
            summary=(entry.get("summary") or "").strip(),
            dialogue=dialogue, direction=direction,
        ))
    scenes.sort(key=lambda s: s.scene_number)

    # canonical.json carries better scene summaries + presence than the raw parse.
    # It is pass-1 output and only exists for films that reached the belief pipeline.
    try:
        canonical = json.loads(_asset(BELIEFS_DIR, film_id, "canonical.json", model).read_text())
    except MissingAsset:
        return scenes
    by_id = {s.scene_id: s for s in scenes}
    for entry in canonical.get("scenes", []):
        scene = by_id.get(entry.get("scene_id", ""))
        if scene is None:
            continue
        if entry.get("summary"):
            scene.summary = entry["summary"].strip()
        present = [c for c in entry.get("characters_present", []) if c]
        if present:
            scene.characters = present
    return scenes


def load_alias_map(film_id: str, model: str = DEFAULT_ASSET_MODEL) -> Dict[str, str]:
    """alias (upper) -> canonical name. Empty when the film lacks the asset."""
    try:
        raw = json.loads(_asset(SCRIPTS_DIR, film_id, "characters_resolved.json", model).read_text())
    except MissingAsset:
        return {}
    mapping = {str(k).strip().upper(): str(v).strip()
               for k, v in (raw.get("alias_to_canonical") or {}).items() if k and v}
    for group in raw.get("character_groups", []) or []:
        canonical = (group.get("canonical") or group.get("name") or "").strip()
        if not canonical:
            continue
        mapping.setdefault(canonical.upper(), canonical)
        for alias in group.get("aliases", []) or []:
            if alias:
                mapping.setdefault(str(alias).strip().upper(), canonical)
    return mapping


def load_roster_aliases(film_id: str, model: str = DEFAULT_ASSET_MODEL) -> Dict[str, List[str]]:
    """canonical -> aliases, from belief pass-0 roster. Feeds the naming table."""
    try:
        raw = json.loads(_asset(BELIEFS_DIR, film_id, "roster.json", model).read_text())
    except MissingAsset:
        return {}
    out: Dict[str, List[str]] = {}
    for entry in raw.get("entries", []):
        name = (entry.get("canonical_name") or "").strip()
        if not name:
            continue
        out[name] = [str(a).strip() for a in entry.get("aliases", []) or [] if str(a).strip()]
    return out


def available_films(model: str = DEFAULT_ASSET_MODEL) -> List[str]:
    """Films with subtitles AND a parsed screenplay — the buildable set (116)."""
    if not SUBTITLES_DIR.is_dir():
        return []
    out = []
    for entry in sorted(SUBTITLES_DIR.iterdir()):
        if not entry.is_dir():
            continue
        if (entry / f"{entry.name}.en.srt").exists() and (SCRIPTS_DIR / entry.name).is_dir():
            out.append(entry.name)
    return out
