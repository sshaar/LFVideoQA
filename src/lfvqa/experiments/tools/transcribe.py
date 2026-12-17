"""``transcribe`` — every line spoken in a window of the film.

    transcribe(t_start, t_end)     # span <= 300s, prefer <= 120s

One tool, one contract, one realization at every granularity (see :mod:`.spec`).

**What it is (restored 2026-09-09).** The dialogue-reading tool: the lines
spoken inside ``[t_start, t_end]`` as ``(t, utterance[, speaker])`` in time
order. It is the way an agent READS a stretch of dialogue once it knows
where to look — ``subtitle_search`` finds where words are said, and this returns
everything said around them.

The 2026-08-31 redesign had turned this into a <=10s "close-read" tool and left
no tool that returned a window of dialogue. The policy never adopted it: on the
first gold sweep 10,336 of 17,648 transcribe calls (59%) errored on the 10s cap,
with the agent asking for a median 22s and p90 83s window — the old contract,
exactly. Those refusals were 92% of every error in the arm and 68% of answers
burned the whole budget on them. The close-read is ``vqa``'s job (a question
about a moment); this tool is the dialogue window again.

**Dialogue source, every tier.** The SRT cues, through the alignment index at
gold and regular and through the fast artifacts at fast — the same text either
way. The user decided (2026-09-09) that the subtitle track stands in for ASR at
the regular tier rather than building a speech model into the loop; the docstring
of :mod:`.subtitle_search` records the same decision.

**Attribution: none, at any tier (user decision 2026-09-10).** The tool returns
the SRT section and nothing else, identically at gold, regular and fast — one
realization, one observation shape. Who spoke a line is something the agent
earns via ``character_presence`` at the line's timestamp. (From 2026-09-09 to
2026-09-10 the gold tier carried the alignment's ``speaker`` as an oracle; the
``attributed`` flag on :func:`from_cues` still implements that binding for
anyone who wants it back, but no realization sets it.)

**Lines, not cues (2026-09-10, user decision).** An SRT cue is a caption
fragment — a median 27 characters, a sentence cut over three cues, and 13% of
cues with no terminal punctuation at all. Rendering cues one per line spent the
40-line budget on fragments: 25 of 85 successful calls on the first gold smoke
were cut mid-scene. So consecutive cues from the same speaker are merged into
one utterance (:func:`merge_cues`), and a two-speaker cue written the subtitle
way — ``- Bye. - Bye.`` — is split into its two lines first. Unattributed cues
merge only when the earlier one is visibly unfinished, so two speakers are not
joined on a guess.

**The span is honest.** The tool caps its own output at :data:`MAX_LINES` /
:data:`MAX_OBS_BYTES` and, when it drops lines, reports ``span.t_end`` as the
first dropped line's ``t`` and carries that same value as ``next_t``. What was
covered is exactly what is shown; the agent continues from ``next_t``. (Until
2026-09-10 the caps layer trimmed the list after the fact and the span still
claimed the whole requested window — five truncated calls on the first smoke
each reported a window 6 to 60 s wider than the lines they returned.)
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field, model_validator

from lfvqa.experiments.tools.spec import Evidence, Span, ToolSpec

#: Hard ceiling on the requested span. The description steers to <=120s: dense
#: dialogue past ~100s is what the byte cap truncates.
MAX_SPAN_S = 300.0
PREFER_SPAN_S = 120.0

#: The evidence workhorse gets the big budget: at 2048 bytes 65% of calls were
#: silently cut to the opening half of the window (TOOL_ISSUES #14).
MAX_OBS_BYTES = 4096
MAX_LINES = 40

#: Merge rule. Same known speaker: join when the gap is short or the earlier
#: line is unfinished (no terminal punctuation) — measured median gap between
#: consecutive same-speaker cues is 2.6 s, p90 4.5 s. Unknown speaker: join
#: only an unfinished line across a short gap.
MERGE_GAP_S = 3.0
MERGE_UNFINISHED_GAP_S = 8.0
_TERMINAL = ('.', '?', '!', '"', "'", '…', ')', '”')


# --- contract ----------------------------------------------------------------

class TranscribeArgs(BaseModel):
    t_start: float
    t_end: float

    @model_validator(mode="after")
    def _ordered(self) -> "TranscribeArgs":
        if self.t_end <= self.t_start:
            raise ValueError("t_end must be greater than t_start")
        return self


class Utterance(BaseModel):
    t: float
    utterance: str
    #: who said it, when the tier knows (gold only). Absent otherwise.
    speaker: Optional[str] = None


class TranscribeObs(BaseModel):
    #: the window actually covered: clamped to the film, and ending at
    #: ``next_t`` when the line cap dropped the tail.
    span: Span = Field(default_factory=lambda: Span(t_start=0.0, t_end=0.0))
    #: the lines spoken inside the span, each at its first cue's timestamp;
    #: ``speaker`` only where the tier knows it.
    dialogue: List[Utterance] = Field(default_factory=list)
    #: present only when the window held more than shown: where to continue.
    next_t: Optional[float] = None


def _validate(args: BaseModel) -> None:
    span = args.t_end - args.t_start
    if span > MAX_SPAN_S:
        raise ValueError(
            f"transcribe span must be <= {MAX_SPAN_S:.0f}s (got {span:.0f}s); "
            f"narrow the window (<= {PREFER_SPAN_S:.0f}s reads best) or page "
            f"through it in consecutive calls.")


DESCRIPTION = (
    f"Every dialogue line spoken in [t_start, t_end] (span <= {MAX_SPAN_S:.0f}s; "
    f"prefer <= {PREFER_SPAN_S:.0f}s) as (t, utterance), in time order. "
    "Use it to READ a stretch of dialogue once you know where to look — "
    "subtitle_search finds where words are said, browse_timeline surveys what is "
    "seen. A line carries `speaker` only when the attribution is known; for any "
    "line without one, call character_presence around its timestamp. If the "
    "result carries `next_t`, the window held more than shown and `span` ends "
    "where the lines end — continue from next_t."
)

SPEC = ToolSpec(
    name="transcribe",
    description=DESCRIPTION,
    args_model=TranscribeArgs,
    obs_model=TranscribeObs,
    evidence=frozenset({Evidence.heard}),
    list_caps={"dialogue": MAX_LINES},
    max_obs_bytes=MAX_OBS_BYTES,
    validate=_validate,
)


# --- realization -------------------------------------------------------------

_DASH_SPLIT = re.compile(r"(?:^|\s)-\s+")


def split_cue(text: str) -> List[str]:
    """A two-speaker cue — ``- Bye. - Bye.`` — as its separate lines.

    Subtitles mark a speaker change inside one cue with a leading dash on each
    part. Only a cue whose FIRST part is dashed is split; a lone dash inside a
    sentence is punctuation and stays."""
    text = " ".join(text.split())
    if not text.startswith("- "):
        return [text] if text else []
    parts = [p.strip() for p in _DASH_SPLIT.split(text)]
    return [p for p in parts if p]


def _unfinished(text: str) -> bool:
    return bool(text) and not text.endswith(_TERMINAL)


def merge_cues(lines: List[dict]) -> List[dict]:
    """Consecutive cues from one speaker as one utterance (2026-09-10).

    Each line is ``{t, t_end, text, speaker}`` (speaker ``None`` when unknown).
    Same known speaker: merged when the gap is <= :data:`MERGE_GAP_S`, or the
    earlier line is unfinished and the gap <= :data:`MERGE_UNFINISHED_GAP_S`.
    Both unattributed: merged only when the earlier line is unfinished within
    :data:`MERGE_GAP_S` — two unlabeled complete sentences may be two people.
    A labeled line never merges with an unlabeled one. The merged line keeps the
    first cue's ``t`` and the last cue's ``t_end``.
    """
    out: List[dict] = []
    for u in lines:
        if out:
            prev = out[-1]
            gap = u["t"] - prev["t_end"]
            same = prev["speaker"] is not None and prev["speaker"] == u["speaker"]
            both_unknown = prev["speaker"] is None and u["speaker"] is None
            join = ((same and (gap <= MERGE_GAP_S or
                               (_unfinished(prev["text"])
                                and gap <= MERGE_UNFINISHED_GAP_S)))
                    or (both_unknown and _unfinished(prev["text"])
                        and gap <= MERGE_GAP_S))
            if join:
                prev["text"] = f"{prev['text']} {u['text']}"
                prev["t_end"] = max(prev["t_end"], u["t_end"])
                continue
        out.append(dict(u))
    return out


def _dialogue(cues: Sequence[dict], attributed: bool) -> List[Utterance]:
    lines: List[dict] = []
    for c in cues:
        parts = split_cue(str(c.get("text") or ""))
        if not parts:
            continue
        speaker = (str(c.get("speaker") or "").strip() or None) if attributed else None
        t = round(float(c["t"]), 3)
        t_end = float(c.get("t_end", c["t"]))
        for text in parts:
            # A split cue carries one alignment label for two voices: the
            # label is kept on neither, since the tool cannot tell which.
            lines.append({"t": t, "t_end": t_end, "text": text,
                          "speaker": speaker if len(parts) == 1 else None})
    return [Utterance(t=l["t"], utterance=l["text"], speaker=l["speaker"])
            for l in merge_cues(lines)]


def _cap(lines: List[Utterance]) -> tuple:
    """``(kept, next_t)``: the prefix that fits the line and byte budgets.

    Bytes are estimated on the rendered JSON shape, so the caps layer (which
    would flag ``truncated`` without fixing the span) never has to trim."""
    budget = MAX_OBS_BYTES - 96
    used = 0
    for i, u in enumerate(lines):
        used += len(u.utterance) + len(u.speaker or "") + 40
        if i >= MAX_LINES or used > budget:
            return lines[:i], lines[i].t
    return lines, None


def from_cues(cues_in: Callable[[float, float], Sequence[dict]], runtime: float,
              args: TranscribeArgs, attributed: bool = False) -> Dict[str, Any]:
    """The cues overlapping the window, in time order. Every tier.

    ``cues_in(t_start, t_end)`` is the source's windowed accessor (the alignment
    index at gold/regular, the fast artifacts at fast). ``t`` and ``text`` are
    always read; the alignment's ``speaker`` is read only when ``attributed``
    (the gold binding), so no other tier can leak it. Cues become lines
    (:func:`split_cue`, :func:`merge_cues`) and the tool caps its own output so
    the span it reports is the span it shows (:func:`_cap`).
    """
    t0 = max(0.0, float(args.t_start))
    t1 = float(args.t_end) if runtime <= 0 else min(float(args.t_end), float(runtime))
    cues = sorted(cues_in(t0, t1), key=lambda c: float(c["t"]))
    kept, next_t = _cap(_dialogue(cues, attributed))
    span = Span(t_start=t0, t_end=max(t0, t1) if next_t is None else next_t)
    return TranscribeObs(span=span, dialogue=kept, next_t=next_t
                         ).model_dump(exclude_none=True)
