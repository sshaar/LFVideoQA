"""Align parsed-screenplay dialogue to subtitle cues.

Subtitles have time but no names; the screenplay has names but no time. Aligning
them by dialogue text is what makes ``identify_speaker``, ``character_presence``,
``browse_timeline`` and ``vqa`` answerable from the alignment index at all.

Method: one global monotonic alignment over the two *token* streams
(``difflib.SequenceMatcher``), not a per-line search. Per-line matching fails on
this data because screenplay speeches run to ~74 words while cues are ~5, so one
line routinely spans six cues; a token stream absorbs that many-to-many split, and
the global monotonic constraint is what keeps a stray common word from anchoring a
line across the film.

Measured on ``sinners-2025`` (2064 cues / 1042 dialogue lines): ~49% of lines
anchor, covering 50 of 109 scenes and ~61% of runtime, strictly monotonic, median
anchored line span 2.3s. The shortfall is *not* algorithmic — the shooting script
diverges from the final cut, and cut dialogue has no subtitle to match (verified:
several lines share zero bigrams with the SRT). Filtering short matching blocks
was tried and only lowers coverage without tightening spans, so no junk filter is
applied. Callers must treat unanchored scenes as interpolated and label them
``fidelity="script"``.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Sequence

from lfvqa.dataset.align.srt import Cue

# A line must have this fraction of its tokens matched before we trust its span.
# Below it, partial hits on filler words drag spans wide.
MIN_TOKEN_COVERAGE = 0.5

# Lines shorter than this are dropped as anchors: "yeah", "no", "come on" recur so
# often that they match somewhere by chance and pull spans off.
MIN_LINE_TOKENS = 3


@dataclass
class DialogueLine:
    """One screenplay dialogue event, before alignment."""

    scene_number: int
    character: str
    text: str
    norm: str


@dataclass
class Anchor:
    """A dialogue line pinned to a subtitle time span."""

    line_idx: int
    scene_number: int
    character: str
    t: float
    t_end: float
    cue_idxs: List[int]
    coverage: float


def _stream(units: Sequence[str]) -> tuple[List[str], List[int]]:
    """Flatten normalized strings into (tokens, owner_index_per_token)."""
    tokens: List[str] = []
    owners: List[int] = []
    for owner, text in enumerate(units):
        for token in text.split():
            tokens.append(token)
            owners.append(owner)
    return tokens, owners


def align(cues: List[Cue], lines: List[DialogueLine]) -> List[Anchor]:
    """Anchor each screenplay dialogue line to the cues that voice it.

    Returns anchors in time order; lines that do not clear
    :data:`MIN_TOKEN_COVERAGE` are simply absent (they were rewritten or cut).
    """
    if not cues or not lines:
        return []

    cue_tokens, cue_owner = _stream([c.norm for c in cues])
    line_tokens, line_owner = _stream([ln.norm for ln in lines])
    if not cue_tokens or not line_tokens:
        return []

    matcher = SequenceMatcher(None, cue_tokens, line_tokens, autojunk=False)
    hits: Dict[int, List[int]] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            hits.setdefault(line_owner[block.b + offset], []).append(cue_owner[block.a + offset])

    anchors: List[Anchor] = []
    for line_idx, line in enumerate(lines):
        total = len(line.norm.split())
        matched = hits.get(line_idx, [])
        if total < MIN_LINE_TOKENS or not matched:
            continue
        coverage = len(matched) / total
        if coverage < MIN_TOKEN_COVERAGE:
            continue
        lo, hi = min(matched), max(matched)
        anchors.append(Anchor(line_idx=line_idx, scene_number=line.scene_number,
                              character=line.character, t=cues[lo].t, t_end=cues[hi].t_end,
                              cue_idxs=sorted(set(matched)), coverage=coverage))
    anchors.sort(key=lambda a: (a.t, a.t_end))
    return anchors


def scene_spans(anchors: List[Anchor], scene_numbers: List[int],
                runtime: float) -> Dict[int, dict]:
    """Derive a time span for every scene, interpolating the unanchored ones.

    Anchored scenes take the envelope of their anchors. Unanchored runs are spread
    evenly across the gap between their anchored neighbours and flagged
    ``anchored=False`` — honest but crude, and deliberately so: on ``sinners-2025``
    a 17-scene gap (s030..s047) divides one time window, so an interpolated span
    localizes a scene to a neighbourhood, not a moment. Consumers must not present
    interpolated bounds as observed fact.
    """
    envelope: Dict[int, tuple[float, float]] = {}
    for anchor in anchors:
        lo, hi = envelope.get(anchor.scene_number, (anchor.t, anchor.t_end))
        envelope[anchor.scene_number] = (min(lo, anchor.t), max(hi, anchor.t_end))

    ordered = sorted(scene_numbers)
    spans: Dict[int, dict] = {}
    anchored = [n for n in ordered if n in envelope]

    # Enforce monotonicity across anchored scenes: a later scene never starts before
    # an earlier one ends. Alignment is monotonic per line, but a scene's envelope can
    # still overlap its neighbour when a stray line anchors late (1/49 on sinners).
    for prev, cur in zip(anchored, anchored[1:]):
        p_lo, p_hi = envelope[prev]
        c_lo, c_hi = envelope[cur]
        if p_hi > c_lo:
            midpoint = (p_hi + c_lo) / 2.0
            envelope[prev] = (p_lo, min(p_hi, midpoint))
            envelope[cur] = (max(c_lo, midpoint), max(c_hi, midpoint))

    for number in ordered:
        if number in envelope:
            lo, hi = envelope[number]
            spans[number] = {"t_start": round(lo, 3), "t_end": round(hi, 3), "anchored": True}

    for number in ordered:
        if number in spans:
            continue
        prev = [n for n in anchored if n < number]
        nxt = [n for n in anchored if n > number]
        lo = spans[prev[-1]]["t_end"] if prev else 0.0
        hi = spans[nxt[0]]["t_start"] if nxt else runtime
        if hi < lo:
            hi = lo
        # Split the gap evenly among the unanchored run sharing these neighbours.
        run = [n for n in ordered
               if n not in envelope
               and (not prev or n > prev[-1])
               and (not nxt or n < nxt[0])]
        slot = (hi - lo) / max(1, len(run))
        position = run.index(number)
        spans[number] = {"t_start": round(lo + slot * position, 3),
                         "t_end": round(lo + slot * (position + 1), 3),
                         "anchored": False}
    return spans


def speaker_for_cue(anchors: List[Anchor], n_cues: int) -> Dict[int, str]:
    """Back-propagate screenplay speaker names onto timed cues.

    This is the payoff of alignment: the SRT has no speaker labels at all, so
    without this every cue's ``speaker_idx`` would be unknown. A cue claimed by
    more than one anchor goes to the one covering more of it.
    """
    claim: Dict[int, tuple[float, str]] = {}
    for anchor in anchors:
        if not anchor.character:
            continue
        for cue_idx in anchor.cue_idxs:
            best = claim.get(cue_idx)
            if best is None or anchor.coverage > best[0]:
                claim[cue_idx] = (anchor.coverage, anchor.character)
    return {idx: name for idx, (_, name) in claim.items() if 0 <= idx < n_cues}
