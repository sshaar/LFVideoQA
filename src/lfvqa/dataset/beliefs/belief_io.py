"""Load / save the belief pipeline's per-pass artifacts.

One run folder per (movie, model) holds the four artifacts (see
`output_layout.ARTIFACTS`); these helpers keep reading/writing them — and the
"run the previous pass first" error — consistent across every entry point.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .schemas import (
    CanonicalTimeline, FirstOrderTimeline, MetaBeliefTimeline,
    Roster,
)


def _dump(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ──────────────────── Save ────────────────────

def save_roster(roster: Roster, path: Path) -> None:
    _dump(roster.model_dump(), path)


def save_roster_review(review: list[dict], path: Path) -> None:
    _dump({"low_confidence_merges": review}, path)


def save_rationale(rationale: list[dict], path: Path) -> None:
    """Harvested <think> traces (Pass 2a/2b) — candidate QA reasoning-trace seeds."""
    _dump({"rationale": rationale}, path)


def save_meta_rejects(rejects: list[dict], path: Path) -> None:
    """Pass V — meta-beliefs dropped as semantically unsupported (for review)."""
    _dump({"rejected": rejects}, path)


def save_canonical(canonical: CanonicalTimeline, path: Path) -> None:
    _dump(canonical.model_dump(), path)


def save_first_order(timelines: dict[str, FirstOrderTimeline], path: Path) -> None:
    _dump({c: t.model_dump() for c, t in timelines.items()}, path)


def save_meta(timelines: dict[str, MetaBeliefTimeline], path: Path) -> None:
    _dump({c: t.model_dump() for c, t in timelines.items()}, path)


# ──────────────────── Load (with "run the previous pass" guard) ────────────────────

def load_roster(path: Path) -> Roster:
    with open(path, encoding="utf-8") as f:
        return Roster.model_validate(json.load(f))


def load_canonical(path: Path) -> CanonicalTimeline:
    if not Path(path).exists():
        print(f"Error: Pass 1 output not found at {path}. Run pass1 first.")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return CanonicalTimeline.model_validate(json.load(f))


def load_first_order(path: Path) -> dict[str, FirstOrderTimeline]:
    if not Path(path).exists():
        print(f"Error: Pass 2a output not found at {path}. Run pass2a first.")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {c: FirstOrderTimeline.model_validate(t) for c, t in data.items()}


def load_meta(path: Path) -> dict[str, MetaBeliefTimeline]:
    if not Path(path).exists():
        print(f"Error: Pass 2b output not found at {path}. Run pass2b first.")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {c: MetaBeliefTimeline.model_validate(t) for c, t in data.items()}
