"""Read side of the Tier-0 index: load once at backend startup, query per call.

Backends hold a :class:`FilmIndex` per film and never touch the source assets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa.paths import INDEX_DIR

UNKNOWN_SPEAKER = -1


class IndexMissing(FileNotFoundError):
    """No index built for this film — run lfvqa.dataset.align.build_index."""


@dataclass
class FilmIndex:
    film_id: str
    manifest: dict
    cues: List[dict]
    scenes: List[dict]
    speaker_idx: Dict[str, int]
    named_at: Dict[str, Optional[float]]

    @property
    def index_version(self) -> str:
        return self.manifest.get("index_version", "")

    @property
    def runtime(self) -> float:
        return float(self.manifest.get("runtime_s", 0.0))

    def name_for_idx(self, idx: int) -> Optional[str]:
        for name, i in self.speaker_idx.items():
            if i == idx:
                return name
        return None

    def cues_in(self, t_start: float, t_end: float) -> List[dict]:
        """Cues overlapping [t_start, t_end], in time order."""
        return [c for c in self.cues if c["t_end"] >= t_start and c["t"] <= t_end]

    def scene_at(self, t: float) -> Optional[dict]:
        for scene in self.scenes:
            if scene["t_start"] <= t <= scene["t_end"]:
                return scene
        return None

    def scenes_in(self, t_start: float, t_end: float) -> List[dict]:
        """Scenes *positively* overlapping the window.

        Scene spans abut exactly, so an inclusive test would return the neighbour of
        every window that lands on a boundary — which once let ``vqa`` read a scene
        outside the window it was asked about. A zero-width query falls back to
        containment so ``scenes_in(t, t)`` still finds the scene at t.
        """
        if t_start == t_end:
            return [s for s in self.scenes if s["t_start"] <= t_start <= s["t_end"]]
        return [s for s in self.scenes if s["t_end"] > t_start and s["t_start"] < t_end]

    def scene_by_id(self, scene_id: str) -> Optional[dict]:
        for scene in self.scenes:
            if scene["scene_id"] == scene_id:
                return scene
        return None

    def is_named_by(self, name: str, t: float) -> bool:
        """Has the film spoken ``name`` aloud at or before ``t``? (Decision 3.)"""
        first = self.named_at.get(name)
        return first is not None and first <= t


def load_index(film_id: str, root: Path = INDEX_DIR) -> FilmIndex:
    base = root / film_id
    manifest_file = base / "manifest.json"
    if not manifest_file.exists():
        raise IndexMissing(
            f"no Tier-0 index for {film_id} at {base}; "
            f"run: python -m lfvqa.dataset.align.build_index --film {film_id}")
    speakers = json.loads((base / "speakers.json").read_text())
    return FilmIndex(
        film_id=film_id,
        manifest=json.loads(manifest_file.read_text()),
        cues=json.loads((base / "cues.json").read_text()),
        scenes=json.loads((base / "scenes.json").read_text()),
        speaker_idx=speakers.get("speaker_idx", {}),
        named_at=speakers.get("named_at", {}),
    )


@lru_cache(maxsize=8)
def load_index_cached(film_id: str, root: str = "") -> FilmIndex:
    """Process-lifetime cache; backends serve many calls per film."""
    return load_index(film_id, Path(root) if root else INDEX_DIR)


def available_indices(root: Path = INDEX_DIR) -> List[str]:
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists())
