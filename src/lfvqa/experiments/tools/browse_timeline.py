"""``browse_timeline`` — what happens on screen across a span of the film.

    browse_timeline()                 -> the whole film
    browse_timeline(t_start, t_end)   -> that window

One tool, one contract, three realizations, in one file (see :mod:`.spec` for why).

**What it is.** An *undirected* description: what happens here, with no question
asked. That is the split from ``vqa``, which is question-directed. Coarseness is not
a mode the agent selects from a fixed menu, it is a consequence of how wide a window
it asks about: the observation always comes back as at most
:data:`MAX_SEGMENTS` segments, so a whole-film call is a coarse map and a 60s call is
a detailed one. Zooming in means re-calling on a sub-window.

This replaces a ``granularity: film|act|scene`` enum whose bucket counts each backend
chose for itself — 3/8/per-scene at Tier-0 against 6/10/16 at the index, the same call
returning two different maps of the same film (``GOLD_TOOLS.md`` §6.2). With
granularity gone there is no bucket count left to disagree about; both realizations
below route through :func:`_assemble`.

**Realizations (2026-08-31 granularity redesign).**

``from_scenes`` (gold) — the time-stamped screenplay's scene summaries, retrieved for
the window; the film's overall summary when no window is given. Note the evidence
waiver on :data:`SPEC`: a scene summary narrates intent ("Don continues to fail to
grasp the meaning behind her words"), which is ``read``-class under
``GOLD_TOOLS.md`` §2 and is admitted here by explicit decision, not by oversight.

``from_video`` (regular) — one live VLM call over the span, sampled at a fixed
frame budget (:data:`MAX_FRAMES`) regardless of width. Coarseness is therefore
physical, not prompted: a whole film arrives as one frame per couple of minutes,
a 60s window at 2fps. The model reports segments by *frame index*; frame->time is
mapped linearly here, so the model never does clock arithmetic.

``from_captions`` (fast, restored 2026-09-09) — the precomputed 10s captions
bucketed over the window, through the same :func:`_assemble` gold uses, no model
in the loop. From 2026-08-31 to 2026-09-09 fast was an alias for ``from_video``
(a user decision at the time), which made the "precomputed" tier need a
multimodal server for its two most-called tools and put it in the path of the
video transport bug that killed 95% of the first fast sweep. A caption-bucket
map is what the old index backend served, and it is what a model-free rollout
tier can afford.
"""

from __future__ import annotations

import re
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, model_validator

from lfvqa.experiments.tools.spec import Evidence, Span, ToolSpec

#: Most segments any single observation returns. The agent controls detail by
#: choosing a window width, so this is the one knob it does NOT control — it is what
#: keeps a whole-film call and a 60s call the same size on the wire.
MAX_SEGMENTS = 12

#: Frames the regular realization samples over the span, however wide it is. The
#: fixed budget is what makes a single VLM call serve a whole-film browse: 64
#: frames of a two-hour film is one per ~2 minutes, which is the "coarse rate" a
#: wide window is supposed to come back at.
MAX_FRAMES = 64

#: This tool's byte budget. Larger than the 2048 default because a description is
#: the whole point of the tool: at 2048 a dozen scene summaries arrive as stubs.
MAX_OBS_BYTES = 4096

#: Never trim a description below this, even when the budget is tight. A 40-char
#: description is not a coarse answer, it is a broken one; better to return fewer
#: segments (the caps layer pops the tail and says so) than twelve fragments.
MIN_DESCRIPTION_CHARS = 180

#: Serialized cost of a segment's scaffolding — two floats and three keys — so the
#: description budget is what is actually left over, not the whole cap.
_SEGMENT_OVERHEAD_BYTES = 64

#: How many times :func:`_assemble` may re-clip to land inside the byte budget.
#: A budget is counted in characters and the cap in bytes, and the two diverge on
#: any text with an escape or a non-ASCII character in it — a curly apostrophe in a
#: scene summary is one character and six JSON bytes. Estimating that gap is
#: guesswork; measuring it is not, so the assembler measures and re-clips.
_FIT_PASSES = 5


#: Captioners open on the apparatus rather than the film — "The video shows a man
#: entering", "This clip depicts". Stripped so a dozen segments do not spend a
#: quarter of the byte budget restating that they are captions.
_PREAMBLE = re.compile(
    r"^(?:the\s+)?(?:video|clip|scene|image|footage|shot)\s+"
    r"(?:begins?|opens?|starts?)?\s*"
    r"(?:with|by|shows?|displays?|depicts?|features?|presents?|captures?|is)\s+", re.I)


def strip_caption_preamble(text: str) -> str:
    """Drop a captioner's opening apparatus phrase, if dropping it leaves anything.

    A caption that IS its preamble ("The video shows.") survives whole: an empty
    description reads as a gap in the timeline rather than as a dull moment.
    """
    text = " ".join((text or "").split())
    return _PREAMBLE.sub("", text, count=1) or text


# --- contract ----------------------------------------------------------------

class BrowseTimelineArgs(BaseModel):
    """Both bounds, or neither. There is no span cap: this is the one tool allowed
    to look at the whole film, because orienting is what it is for."""

    t_start: Optional[float] = None
    t_end: Optional[float] = None

    @model_validator(mode="after")
    def _both_or_neither(self) -> "BrowseTimelineArgs":
        if (self.t_start is None) != (self.t_end is None):
            raise ValueError(
                "browse_timeline takes both t_start and t_end, or neither "
                "(omit both to describe the whole film)")
        if self.t_start is not None and self.t_end <= self.t_start:
            raise ValueError(
                f"t_end must be greater than t_start (got {self.t_start:.0f} -> "
                f"{self.t_end:.0f}); to describe the whole film, omit both")
        return self

    @property
    def whole_film(self) -> bool:
        return self.t_start is None


class TimelineSegment(BaseModel):
    t_start: float
    t_end: float
    description: str = ""


class BrowseTimelineObs(BaseModel):
    """``span`` is what the tool answered about, which is not always what was asked:
    a window past the end of the film comes back narrowed, and a whole-film call
    comes back as the film's real bounds — which is how the agent learns the runtime
    without being told it."""

    #: Defaulted so an empty observation is constructible generically (the
    #: simulated backend's fallback does ``obs_model()``). A zero-width span is the
    #: honest reading of that fallback: the tool covered nothing.
    span: Span = Field(default_factory=lambda: Span(t_start=0.0, t_end=0.0))
    segments: List[TimelineSegment] = Field(default_factory=list)


DESCRIPTION = (
    "Describe what happens on screen over a span of the film. Call with no arguments "
    "for the whole film; call with (t_start, t_end) for a window. Returns up to "
    f"{MAX_SEGMENTS} (t_start, t_end, description) segments covering the span, so a "
    "wide window comes back coarse and a narrow one detailed — zoom in by re-calling "
    "on a sub-window. Use it to orient and to find where to look; use vqa when you "
    "have a specific question about a specific moment."
)

SPEC = ToolSpec(
    name="browse_timeline",
    description=DESCRIPTION,
    args_model=BrowseTimelineArgs,
    obs_model=BrowseTimelineObs,
    evidence=frozenset({Evidence.seen, Evidence.read}),
    waiver=(
        "The gold realization returns screenplay scene summaries verbatim, and those "
        "narrate intent and comprehension as well as surface action. Admitted by "
        "explicit decision (2026-08-31) as the definition of the gold tool, not by "
        "oversight. The cost is that a gold browse hands the agent some "
        "interpretation for free; if that shows up as unearned certainty in traces, "
        "the fix is a surface-only rewrite of the summaries offline, not a change "
        "here — the tool's job is to return what the gold source says."
    ),
    list_caps={"segments": MAX_SEGMENTS},
    max_obs_bytes=MAX_OBS_BYTES,
)


# --- shared assembly ---------------------------------------------------------

#: Items a multi-item bucket draws on before taking leading sentences. A
#: whole-film caption browse puts ~60 ten-second captions in each of 12 buckets;
#: sixty leading sentences clip to the first three, which describes the bucket's
#: opening half-minute and calls it ten minutes. Spread evenly, eight sentences
#: are eight moments across the stretch.
_MAX_ITEMS_PER_BUCKET = 8


def first_sentence(text: str) -> str:
    """First sentence, for when several items must share one segment's budget.

    Scene summaries and captions both lead with what happens and follow with
    elaboration, so the first sentence is the part worth keeping when a bucket holds
    fifteen of them.
    """
    text = (text or "").strip()
    for end in (". ", "? ", "! "):
        i = text.find(end)
        if i > 0:
            return text[: i + 1]
    return text


def _spread(items: Sequence, k: int) -> list:
    """At most ``k`` of ``items``, evenly spaced, first and last kept."""
    n = len(items)
    if n <= k:
        return list(items)
    return [items[round(i * (n - 1) / (k - 1))] for i in range(k)]


def _bucket(items: Sequence, k: int) -> List[list]:
    """Split into at most ``k`` contiguous buckets of near-equal size.

    Every item lands in exactly one bucket, so the segments returned are gapless and
    span the same interval the items did. A bucketing that dropped the remainder
    would tell the agent the film ends early — the failure the index backend's
    original comment warns about.
    """
    n = len(items)
    if n <= k:
        return [[it] for it in items]
    size, extra = divmod(n, k)
    out, i = [], 0
    for b in range(k):
        take = size + (1 if b < extra else 0)
        out.append(list(items[i:i + take]))
        i += take
    return out


def _description_budget(n_segments: int) -> int:
    """Chars each description may use so ``n`` of them fit the tool's byte budget."""
    if n_segments <= 0:
        return MIN_DESCRIPTION_CHARS
    free = MAX_OBS_BYTES - 64 - _SEGMENT_OVERHEAD_BYTES * n_segments
    return max(MIN_DESCRIPTION_CHARS, free // n_segments)


def _clip(text: str, budget: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= budget:
        return text
    return text[:budget].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def _assemble(items: Sequence, bounds: Callable[[Any], Tuple[float, float]],
              text: Callable[[Any], str], span: Span) -> Dict[str, Any]:
    """Turn source items into the observation. The single shape both realizations
    share — so a divergence between them has to be a difference in the *source*,
    which is the honest kind, not a difference in how they bucket, which is not.

    The result is fitted to this tool's byte budget here, rather than left to the
    caps layer. That layer trims by *popping segments*, which spends coverage to buy
    detail: an agent reading a browse whose tail was dropped concludes the film ends
    early. Clipping descriptions gives up detail instead, and detail is the thing a
    narrower window can always buy back.
    """
    if not items:
        return BrowseTimelineObs(span=span).model_dump()

    buckets = _bucket(items, MAX_SEGMENTS)
    bodies = []
    for bucket in buckets:
        if len(bucket) == 1:
            bodies.append(text(bucket[0]))
        else:
            # A bucket covering fifteen scenes cannot be described by the first of
            # them. Leading sentences of all of them is a real precis of the stretch
            # and degrades evenly; one full summary would be a lie about the rest.
            bodies.append(" ".join(first_sentence(text(it))
                                   for it in _spread(bucket, _MAX_ITEMS_PER_BUCKET)))

    parts = [(bounds(b[0])[0], bounds(b[-1])[1], body)
             for b, body in zip(buckets, bodies)]
    return _fit(parts, span)


def cover(parts: Sequence[Tuple[float, float, str]], span: Span
          ) -> List[Tuple[float, float, str]]:
    """The parts stretched to the span's ends.

    The model is told the parts must together cover every frame or item and
    regularly stops short: on the 2026-09-10 regular smoke four whole-film
    browses ended at 5,478 to 6,897 s of a 7,883 s film, so the agent read a
    film with no ending. A browse reports what its span holds; the first part
    starts where the span starts and the last ends where it ends.
    """
    if not parts:
        return []
    out = [tuple(p) for p in parts]
    lo, hi, body = out[0]
    out[0] = (min(lo, span.t_start), hi, body)
    lo, hi, body = out[-1]
    out[-1] = (lo, max(hi, span.t_end), body)
    return out


def merge_to(parts: Sequence[Tuple[float, float, str]], k: int
             ) -> List[Tuple[float, float, str]]:
    """At most ``k`` parts covering the same span: adjacent parts are merged,
    shortest pair first, descriptions joined.

    The model is asked for at most 12 parts and regularly returns 20 or 30 —
    two frames each on a whole-film browse. Keeping the first 12 (what both
    model realizations did until 2026-09-10) silently cut the browse to the
    opening third of the film: the gold and fast whole-film browses stopped at
    4,500 s of 7,883, and the regular one at frame 24 of 64. Coverage is what a
    browse is for; detail is what a narrower window buys back.
    """
    out = [tuple(p) for p in parts]
    while len(out) > k:
        i = min(range(len(out) - 1),
                key=lambda j: (out[j][1] - out[j][0]) + (out[j + 1][1] - out[j + 1][0]))
        a, b = out[i], out[i + 1]
        out[i:i + 2] = [(a[0], b[1], f"{a[2]} {b[2]}".strip())]
    return out


def _fit(parts: Sequence[Tuple[float, float, str]], span: Span) -> Dict[str, Any]:
    """(t_start, t_end, body) parts -> the observation, fitted to the byte budget
    by re-clipping descriptions (never by dropping a part — see :func:`_assemble`)."""
    if not parts:
        return BrowseTimelineObs(span=span).model_dump()
    budget = _description_budget(len(parts))
    obs: Dict[str, Any] = {}
    for _ in range(_FIT_PASSES):
        obs = BrowseTimelineObs(
            span=span,
            segments=[TimelineSegment(t_start=lo, t_end=hi,
                                      description=_clip(body, budget))
                      for lo, hi, body in parts],
        ).model_dump()
        over = len(json.dumps(obs)) - MAX_OBS_BYTES
        if over <= 0 or budget <= MIN_DESCRIPTION_CHARS:
            break
        budget = max(MIN_DESCRIPTION_CHARS,
                     budget - -(-over // len(parts)) - 4)
    return obs


def _resolve_span(args: BrowseTimelineArgs, runtime: float) -> Span:
    """The interval actually answered about, clamped to the film."""
    if args.whole_film:
        return Span(t_start=0.0, t_end=float(runtime))
    t0 = max(0.0, float(args.t_start))
    t1 = float(args.t_end) if runtime <= 0 else min(float(args.t_end), float(runtime))
    return Span(t_start=t0, t_end=max(t0, t1))


# --- realizations ------------------------------------------------------------
#
# Both take a ``lookup(t_start, t_end) -> items`` rather than a list, so the
# whole-film-vs-window decision stays here, in one place, instead of half here and
# half in each backend — and so each backend can hand over its own indexed accessor
# (bisect over captions, overlap scan over scenes) without this module knowing how
# the source is stored.

def from_scenes(lookup: Callable[[float, float], Sequence[dict]], runtime: float,
                args: BrowseTimelineArgs, film_summary: str = "") -> Dict[str, Any]:
    """Gold: scene summaries from the time-stamped screenplay.

    Whole film -> the film's overall summary when one has been built, otherwise a
    coarse map assembled from the scene summaries themselves. The fallback is not a
    poor stand-in for the artifact: twelve buckets of leading sentences *is* a map,
    and a synopsis is not, and an agent orienting on a 3h film wants the map. It is
    the fallback rather than the default only because the definition of this tool
    asks for the synopsis.

    Scene bounds come from the subtitle<->script alignment, which anchors roughly a
    third to a half of scenes; the rest are interpolated. Nothing here distinguishes
    them — filtering to anchored scenes would blank out most of the film. Which
    scenes are eligible is the caller's decision (``GOLD_TOOLS.md`` §5 rule 1), so a
    stricter policy stays a one-line change in the backend rather than a rewrite.
    """
    span = _resolve_span(args, runtime)
    if args.whole_film and film_summary.strip():
        return BrowseTimelineObs(
            span=span,
            segments=[TimelineSegment(
                t_start=span.t_start, t_end=span.t_end,
                description=_clip(film_summary, _description_budget(1)))],
        ).model_dump()

    return _assemble(list(lookup(span.t_start, span.t_end)),
                     bounds=lambda s: (float(s["t_start"]), float(s["t_end"])),
                     text=lambda s: s.get("summary") or s.get("heading") or "",
                     span=span)


#: System prompt for the regular realization's summarizer. Surface-only and
#: refusal-tolerant, mirroring the vqa reader's discipline: an undirected browse
#: that narrates motive hands the agent conclusions it is supposed to earn.
VIDEO_SYSTEM = (
    "You describe what happens in a clip sampled from a film. Report only what is "
    "visible: actions, settings, who does what. Do not guess names, motives, or "
    "anything the frames do not show."
)

_VIDEO_PROMPT = (
    "This clip holds {n} frames sampled uniformly and in order from one "
    "continuous stretch of a film ({minutes:.1f} minutes of story time; about "
    "{spacing:.0f} seconds between consecutive frames).\n"
    "Split the stretch into at most {k} consecutive parts, where each part covers "
    "a run of adjacent frames that belong together, and describe what happens in "
    "each. Respond with ONLY a JSON object of this shape:\n"
    '{{"parts": [{{"first_frame": 1, "last_frame": 9, "description": "..."}}, ...]}}\n'
    "Frames are numbered 1..{n}. Parts must be in order, must not overlap, and "
    "together must cover all frames."
)


def from_captions(lookup: Callable[[float, float], Sequence], runtime: float,
                  args: BrowseTimelineArgs) -> Dict[str, Any]:
    """Fast: the precomputed 10s captions over the span, bucketed.

    ``lookup`` is the perception's ``captions_in``; items carry ``t_start``,
    ``t_end`` and ``text``. Captioner preamble is stripped so a dozen segments do
    not spend a quarter of the budget restating that they are captions.
    """
    span = _resolve_span(args, runtime)
    return _assemble(list(lookup(span.t_start, span.t_end)),
                     bounds=lambda c: (float(c.t_start), float(c.t_end)),
                     text=lambda c: strip_caption_preamble(getattr(c, "text", "")),
                     span=span)


#: Output budget for the browse reply. Twelve parts of one or two sentences is
#: ~1,000 tokens; the reader's default 512 cut every reply on the first regular
#: probe (2026-09-10) at ~1,700 characters, mid-JSON, and the whole fenced,
#: truncated blob came back as ONE segment — the agent could not zoom at all.
VIDEO_MAX_TOKENS = 2048

_PART_RE = re.compile(
    r'\{\s*"first_frame"\s*:\s*(\d+)\s*,\s*"last_frame"\s*:\s*(\d+)\s*,'
    r'\s*"description"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', re.S)


def salvage_parts(reply: str) -> list:
    """The complete ``{first_frame, last_frame, description}`` objects in a reply
    that is not valid JSON as a whole — fenced, trailing prose, or cut off by
    the token cap. A part the cap sliced through is dropped; the ones before it
    are the observation, which beats one blob of the raw text."""
    out = []
    for m in _PART_RE.finditer(reply or ""):
        try:
            desc = json.loads('"' + m.group(3) + '"')
        except json.JSONDecodeError:
            desc = m.group(3)
        out.append({"first_frame": int(m.group(1)), "last_frame": int(m.group(2)),
                    "description": desc})
    return out


# --- text realizations: a model summarises the tier's substrate (2026-09-10) ----
#
# User decision: browse at gold and fast is the same operation as at regular — a
# model reads the window and splits it into described parts — over the tier's
# own substrate instead of frames: the 10 s captions at fast, the screenplay's
# scene text at gold. Until now fast returned raw caption buckets (leading
# sentences of eight captions glued together) and gold the precomputed scene
# summaries; neither was a description of the window, and a rollout could not
# tell a browse of the film from a browse of somebody's notes about it.

#: Items handed to the summariser per call. A whole film is ~800 captions or
#: ~150 scenes; the spread keeps the call at a few thousand tokens and the
#: model still sees the whole span, evenly.
MAX_TEXT_ITEMS = 96
#: Per-item text budget in the prompt (a caption is ~150 chars; a scene's
#: script text can be thousands).
MAX_ITEM_CHARS = 600
TEXT_MAX_TOKENS = 2048

TEXT_SYSTEM = {
    "captions": (
        "You summarise a stretch of a film from descriptions of its consecutive "
        "clips. Report only what the descriptions say is visible: actions, "
        "settings, who does what. Do not guess names, motives, or anything the "
        "descriptions do not say."),
    "script": (
        "You summarise a stretch of a film from its screenplay. Report what a "
        "viewer would see and hear: actions, settings, who does what, what is "
        "said. Do not narrate thoughts or motives the screenplay states but a "
        "viewer could not observe."),
}

_TEXT_PROMPT = (
    "Below are {n} numbered {what}, in order, from one continuous stretch of a "
    "film ({minutes:.1f} minutes of story time). Each is labelled with the film "
    "seconds it covers.\n"
    "Split the stretch into at most {k} consecutive parts, where each part covers "
    "a run of adjacent items that belong together, and describe what happens in "
    "each in one to three sentences. Respond with ONLY a JSON object of this "
    "shape:\n"
    '{{"parts": [{{"first_item": 1, "last_item": 9, "description": "..."}}, ...]}}\n'
    "Items are numbered 1..{n}. Parts must be in order, must not overlap, and "
    "together must cover all items.\n\n{items}"
)

_ITEM_RE = re.compile(
    r'\{\s*"first_item"\s*:\s*(\d+)\s*,\s*"last_item"\s*:\s*(\d+)\s*,'
    r'\s*"description"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', re.S)


def salvage_items(reply: str) -> list:
    """:func:`salvage_parts` for the item-keyed reply."""
    out = []
    for m in _ITEM_RE.finditer(reply or ""):
        try:
            desc = json.loads('"' + m.group(3) + '"')
        except json.JSONDecodeError:
            desc = m.group(3)
        out.append({"first_item": int(m.group(1)), "last_item": int(m.group(2)),
                    "description": desc})
    return out


def from_text(ask_text: Callable[..., str], items: Sequence[Tuple[float, float, str]],
              runtime: float, args: BrowseTimelineArgs, what: str) -> Dict[str, Any]:
    """Gold and fast: the tool model summarises ``items`` over the window.

    ``items`` are ``(t_start, t_end, text)`` in time order — captions at fast
    (``what="captions"``), scene texts at gold (``what="script"``). Spread to
    :data:`MAX_TEXT_ITEMS`, clipped to :data:`MAX_ITEM_CHARS` each, numbered,
    and the model reports parts by ITEM index; the mapping back to film seconds
    happens here from the items' own bounds, as :func:`from_video` does with
    frames. A reply that is not the JSON degrades the same way: its prose is one
    segment over the span.
    """
    from lfvqa.common.jsonparse import loads_lenient

    span = _resolve_span(args, runtime)
    chosen = [it for it in items if it[1] > span.t_start and it[0] < span.t_end]
    if not chosen:
        return BrowseTimelineObs(span=span).model_dump()
    chosen = _spread(chosen, MAX_TEXT_ITEMS)
    n = len(chosen)
    listing = "\n".join(
        f"[{i + 1}] {lo:.0f}-{hi:.0f}s: {_clip(' '.join(str(text).split()), MAX_ITEM_CHARS)}"
        for i, (lo, hi, text) in enumerate(chosen))
    label = {"captions": "clip descriptions", "script": "screenplay scenes"}[what]
    reply = ask_text(TEXT_SYSTEM[what],
                     _TEXT_PROMPT.format(n=n, what=label, k=MAX_SEGMENTS,
                                         minutes=(span.t_end - span.t_start) / 60.0,
                                         items=listing),
                     max_tokens=TEXT_MAX_TOKENS)

    data = loads_lenient(reply)
    raw_parts = (data.get("parts") or []) if isinstance(data, dict) else []
    if not raw_parts:
        raw_parts = salvage_items(reply)
    parts: list = []
    for raw in raw_parts:
        try:
            first = min(max(int(raw["first_item"]), 1), n)
            last = min(max(int(raw["last_item"]), first), n)
            body = str(raw.get("description") or "").strip()
        except (KeyError, TypeError, ValueError):
            continue
        if not body:
            continue
        lo = max(span.t_start, chosen[first - 1][0])
        hi = min(span.t_end, chosen[last - 1][1])
        if parts and lo < parts[-1][1]:
            lo = parts[-1][1]
        if hi <= lo:
            continue
        parts.append((round(lo, 2), round(hi, 2), body))
    if not parts:
        prose = " ".join((reply or "").split())
        if not prose:
            return BrowseTimelineObs(span=span).model_dump()
        parts = [(span.t_start, span.t_end, prose)]
    return _fit(cover(merge_to(parts, MAX_SEGMENTS), span), span)


def scene_items(scenes: Sequence[dict], events_for: Callable[[Any], Sequence[dict]]
                ) -> List[Tuple[float, float, str]]:
    """Gold items: one per scene — heading, then the scene's direction and
    dialogue in script order (dialogue unattributed, as the gold vqa reader
    sees it). The summariser reads the script, not the summary of it."""
    out = []
    for sc in scenes:
        lines = [str(sc.get("heading") or sc.get("location") or "").strip()]
        for e in events_for(sc) or []:
            body = " ".join(str(e.get("text") or "").split())
            if not body:
                continue
            lines.append(f'- "{body}"' if e.get("type") == "dialogue" else body)
        out.append((float(sc["t_start"]), float(sc["t_end"]),
                    " ".join(line for line in lines if line)))
    return out


def from_video(ask: Callable[..., str], runtime: float,
               args: BrowseTimelineArgs) -> Dict[str, Any]:
    """Regular: one VLM call over the span at a fixed frame budget.

    ``ask(t_start, t_end, system, user, max_frames)`` is the host's cut-and-ask
    (:class:`lfvqa.experiments.video.VideoReader`), injected so this stays testable
    with a fake. The model reports parts by **frame index** and the mapping back
    to film seconds happens here, linearly — the model is never asked to do clock
    arithmetic over a two-hour span, which it reliably gets wrong.

    A reply that is not the asked-for JSON is still an observation: the prose
    becomes one segment covering the whole span. Degraded, not broken — the agent
    reads a coarser answer, not an error it paid budget for.
    """
    from lfvqa.common.jsonparse import loads_lenient

    span = _resolve_span(args, runtime)
    width = max(1e-6, span.t_end - span.t_start)
    n = MAX_FRAMES
    reply = ask(span.t_start, span.t_end, VIDEO_SYSTEM,
                _VIDEO_PROMPT.format(n=n, minutes=width / 60.0,
                                     spacing=width / n, k=MAX_SEGMENTS),
                max_frames=n, max_tokens=VIDEO_MAX_TOKENS)

    parts: list = []
    data = loads_lenient(reply)
    raw_parts = (data.get("parts") or []) if isinstance(data, dict) else []
    if not raw_parts:
        raw_parts = salvage_parts(reply)
    for raw in raw_parts:
        try:
            # A part covering frames [f..l] covers film time [(f-1)/n .. l/n] of
            # the span: frame f's bucket starts where frame f-1's ended.
            first = min(max(float(raw["first_frame"]), 1.0), float(n))
            last = min(max(float(raw["last_frame"]), first), float(n))
            lo = span.t_start + (first - 1.0) / n * width
            hi = span.t_start + last / n * width
            body = str(raw.get("description") or "").strip()
        except (KeyError, TypeError, ValueError):
            continue
        if not body or hi <= lo:
            continue
        if parts and lo < parts[-1][1]:      # overlaps are clamped, not dropped
            lo = parts[-1][1]
            if hi <= lo:
                continue
        parts.append((round(lo, 2), round(min(hi, span.t_end), 2), body))

    if not parts:
        prose = " ".join((reply or "").split())
        if not prose:
            return BrowseTimelineObs(span=span).model_dump()
        parts = [(span.t_start, span.t_end, prose)]
    return _fit(cover(merge_to(parts, MAX_SEGMENTS), span), span)
