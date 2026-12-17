"""Load a film's belief-extractor output into one object the checks can query.

Shapes come from ``lfvqa.dataset.beliefs.schemas`` (the authority):

    roster.json      {film_title, entries:[{canonical_name, aliases, salience, ...}]}
    canonical.json   {film_title, character_roster, scenes:[Scene], ...}   (pass 1)
    first_order.json {char_id: FirstOrderTimeline}                          (pass 2a)
    meta_beliefs.json{char_id: MetaBeliefTimeline}                          (pass 2b)
    rationale.json   pass 2a/2b harvested reasoning traces

Scene ids are ``s_%03d``; event ids ``e_{scene}_{n}`` (e.g. ``e_042_1``).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from lfvqa import paths

BELIEF_DIR = paths.BELIEFS_DIR
SUBTITLES_DIR = paths.SUBTITLES_DIR

EVENT_RE = re.compile(r"^e_(\d{3})_(\d+)$")
SCENE_RE = re.compile(r"^s_(\d{3})$")
#: A basis entry may cite a prior belief rather than evidence, e.g. "B12" / "[B12]".
BELIEF_REF_RE = re.compile(r"^\[?B\d+\]?$", re.I)


def scene_index(scene_id: str) -> Optional[int]:
    match = SCENE_RE.match(scene_id or "")
    return int(match.group(1)) if match else None


def event_scene(event_id: str) -> Optional[int]:
    match = EVENT_RE.match(event_id or "")
    return int(match.group(1)) if match else None


@dataclass
class FilmRecords:
    film_id: str
    model: str
    roster: Dict[str, dict] = field(default_factory=dict)      # canonical_name -> entry
    scenes: List[dict] = field(default_factory=list)           # pass1 Scene
    first_order: Dict[str, dict] = field(default_factory=dict)
    meta_beliefs: Dict[str, dict] = field(default_factory=dict)

    # --- derived indices -----------------------------------------------------

    @property
    def scene_ids(self) -> Set[str]:
        return {s.get("scene_id") for s in self.scenes if s.get("scene_id")}

    @property
    def event_ids(self) -> Set[str]:
        return {e.get("event_id") for s in self.scenes
                for e in s.get("canonical_events", []) if e.get("event_id")}

    @property
    def names(self) -> Set[str]:
        """Every name a record may legitimately refer to: roster + aliases + pass1."""
        out: Set[str] = set()
        for name, entry in self.roster.items():
            out.add(name)
            out.update(a for a in entry.get("aliases", []) or [] if a)
        for scene in self.scenes:
            out.update(c for c in scene.get("characters_present", []) or [] if c)
        return out

    def scene(self, scene_id: str) -> Optional[dict]:
        for s in self.scenes:
            if s.get("scene_id") == scene_id:
                return s
        return None

    def events_of(self, scene_id: str) -> List[dict]:
        s = self.scene(scene_id)
        return s.get("canonical_events", []) if s else []

    def dialogue_share(self) -> Dict[str, float]:
        """Rough per-character share of pass1 event participation.

        A stand-in for "screen time" used only by the degeneracy detector: a
        character with a large belief mass and almost no presence is a smell.
        """
        counts: Dict[str, int] = {}
        for scene in self.scenes:
            for event in scene.get("canonical_events", []):
                for who in event.get("participants", []) or []:
                    counts[who] = counts.get(who, 0) + 1
        total = sum(counts.values()) or 1
        return {k: v / total for k, v in counts.items()}


def _model_dir(film_id: str, model: Optional[str]) -> Optional[Path]:
    base = BELIEF_DIR / film_id
    if not base.is_dir():
        return None
    if model and (base / model).is_dir():
        return base / model
    subdirs = sorted(p for p in base.iterdir() if p.is_dir())
    return subdirs[0] if subdirs else None


def _read(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def load_film(film_id: str, model: Optional[str] = "qwen3.5-27b") -> Optional[FilmRecords]:
    base = _model_dir(film_id, model)
    if base is None:
        return None
    canonical = _read(base / "canonical.json")
    if not canonical:
        return None
    roster_raw = _read(base / "roster.json") or {}
    roster = {e["canonical_name"]: e for e in roster_raw.get("entries", [])
              if e.get("canonical_name")}
    return FilmRecords(
        film_id=film_id, model=base.name, roster=roster,
        scenes=canonical.get("scenes", []) or [],
        first_order=_read(base / "first_order.json") or {},
        meta_beliefs=_read(base / "meta_beliefs.json") or {},
    )


def candidate_films(model: Optional[str] = "qwen3.5-27b",
                    require_meta: bool = True) -> List[str]:
    """The QA-generation candidate set: subtitles + pass2a + pass2b.

    ``require_meta`` (default on, maintainer's call 2026-07-15) restricts generation
    to films that have ``meta_beliefs.json``. Without pass2b a film can only support
    the first-order Q-types — Q4, Q5/Q6 and N2 all read ``MetaBelief`` — and belief
    *order* is the difficulty axis the dataset exists to test, so generating from
    pass2a-only films would pad the count while skewing the mix away from
    second-order ToM. Fewer, complete films beats more, shallow ones.

    The set grows as the corpus runs: pass2b coverage is the throughput-bound pass,
    so re-check rather than caching a film list.
    """
    if not BELIEF_DIR.is_dir():
        return []
    out = []
    for entry in sorted(BELIEF_DIR.iterdir()):
        if not entry.is_dir():
            continue
        base = _model_dir(entry.name, model)
        if not base or not (base / "first_order.json").exists():
            continue
        if not (SUBTITLES_DIR / entry.name / f"{entry.name}.en.srt").exists():
            continue
        if require_meta and not (base / "meta_beliefs.json").exists():
            continue
        out.append(entry.name)
    return out
