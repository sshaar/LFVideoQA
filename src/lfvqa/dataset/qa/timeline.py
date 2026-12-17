"""Read the dvu Tier-0 index: scene->time spans and the as-of-t name budget.

Produced by ``lfvqa.dataset.align.build_index`` (REFACTOR_PLAN Phase 2), consumed here. The
artifacts are plain JSON with a stable layout, so this reads them directly rather
than importing the ``dvu`` package — the two subsystems ship separately and the file
format is the contract.

    $LFVQA_INDEX_DIR/<film_id>/scenes.json    [{scene_id, t_start, t_end, anchored, ...}]
    $LFVQA_INDEX_DIR/<film_id>/speakers.json  {speaker_idx: {...}, named_at: {name: t|null}}
    $LFVQA_INDEX_DIR/<film_id>/manifest.json  {index_version, alignment: {...}, ...}

Two things here are load-bearing for QA generation:

* **scene->time** is what lets a question be anchored in the film's own clock rather
  than in annotation vocabulary. Spans with ``anchored=false`` were interpolated
  between anchored neighbours and localize a scene to a neighbourhood, not a moment
  — questions built on them cannot claim a precise timestamp.
* **named_at** is the as-of-t name binding (Decision 3): a character's name is only
  usable in a question once the film has spoken it. This is the ``name_budget`` the
  S1 drafting prompt requires; without it a question can leak a name the viewer does
  not yet have and become unanswerable-by-watching.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa import paths
INDEX_DIR = paths.INDEX_DIR


class IndexMissing(FileNotFoundError):
    """No Tier-0 index for this film — run lfvqa.dataset.align.build_index --film <id>."""


@dataclass
class Timeline:
    film_id: str
    spans: Dict[str, dict]                 # scene_id -> {t_start, t_end, anchored}
    named_at: Dict[str, Optional[float]]   # canonical name -> first spoken aloud, or None
    manifest: dict

    @property
    def alignment(self) -> dict:
        return self.manifest.get("alignment", {})

    def span(self, scene_id: str) -> Optional[dict]:
        return self.spans.get(scene_id)

    def is_anchored(self, scene_id: str) -> bool:
        span = self.spans.get(scene_id)
        return bool(span and span.get("anchored"))

    def anchored_scenes(self) -> List[str]:
        return [s for s, v in self.spans.items() if v.get("anchored")]

    def name_budget(self, t: float) -> List[str]:
        """Names the film has spoken aloud at or before ``t``.

        A question may only name characters in this list; everyone else must be
        described visually ("the man at the front door"). This is what keeps a
        question answerable by watching rather than by reading the annotations.
        """
        return sorted(n for n, first in self.named_at.items()
                      if first is not None and first <= t)


def load_timeline(film_id: str, root: Path = INDEX_DIR) -> Timeline:
    base = root / film_id
    manifest = base / "manifest.json"
    if not manifest.exists():
        raise IndexMissing(
            f"no Tier-0 index for {film_id} at {base}; build it with: "
            f"python -m lfvqa.dataset.align.build_index --film {film_id}")
    scenes = json.loads((base / "scenes.json").read_text())
    speakers = json.loads((base / "speakers.json").read_text())
    return Timeline(
        film_id=film_id,
        spans={s["scene_id"]: {"t_start": s["t_start"], "t_end": s["t_end"],
                               "anchored": s["anchored"]} for s in scenes},
        named_at=speakers.get("named_at", {}),
        manifest=json.loads(manifest.read_text()),
    )


def indexed_films(root: Path = INDEX_DIR) -> List[str]:
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "manifest.json").exists())
