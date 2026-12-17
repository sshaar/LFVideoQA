"""SRT parsing and text normalization.

The subtitle corpus (``data/subtitles/<film>/<film>.en.srt``) is SRT only —
550 films, no VTT, no speaker labels, millisecond-precision film-clock timestamps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

_TIMECODE = re.compile(r"([\d:,\.]+)\s*-->\s*([\d:,\.]+)")
_TAG = re.compile(r"<[^>]+>")
_PAREN = re.compile(r"\(.*?\)|\[.*?\]")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]")


@dataclass
class Cue:
    """One subtitle cue with real film-clock times."""

    idx: int
    t: float
    t_end: float
    text: str          # display text, markup stripped
    norm: str          # normalized token string, for alignment/search


def parse_timestamp(stamp: str) -> float:
    """``00:01:23,456`` (or ``.456``) -> seconds."""
    stamp = stamp.strip().replace(".", ",")
    hours, minutes, rest = stamp.split(":")
    seconds, _, millis = rest.partition(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis or 0) / 1000.0


def normalize(text: str) -> str:
    """Lowercase alnum token string. Drops markup, parentheticals, and apostrophes.

    Apostrophes go because the two sources disagree on them constantly
    (``dealin'`` vs ``dealing``, curly vs straight), and that disagreement would
    otherwise sink the token alignment.
    """
    text = _TAG.sub(" ", text)
    text = _PAREN.sub(" ", text)
    text = text.lower().replace("'", "").replace("’", "")
    text = _NON_ALNUM.sub(" ", text)
    return " ".join(text.split())


def parse_srt(path: Path) -> List[Cue]:
    """Parse an SRT file into cues, dropping malformed and empty blocks."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    cues: List[Cue] = []
    for block in re.split(r"\n\s*\n", raw):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        match = _TIMECODE.search(lines[1]) or _TIMECODE.search(lines[0])
        if not match:
            continue
        body = " ".join(lines[2:] if _TIMECODE.search(lines[1]) else lines[1:])
        text = _TAG.sub("", body).strip()
        if not text:
            continue
        cues.append(Cue(idx=len(cues), t=parse_timestamp(match.group(1)),
                        t_end=parse_timestamp(match.group(2)),
                        text=text, norm=normalize(body)))
    return cues
