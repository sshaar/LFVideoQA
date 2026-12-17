"""``find_clips`` — where in the film does this happen?

    find_clips(query, k=5)                   -> up to k scored (t_start, t_end) spans
    find_clips(query, in_range=[{...}])      -> restricted to ONE window

One tool, one contract, three realizations, in one file (see :mod:`.spec`).

**What it is.** Visual retrieval: the spans where what the query names is most
likely *seen*. The observation is timestamps + scores ONLY — never captions,
summaries, or any text — because text leak turns retrieval into end-to-end QA
(the caption is the answer, and the agent stops looking). ``score`` is a
relative ranking signal normalized to the call's best hit (1.0), identical in
meaning at every granularity; it is not a probability.

**Realizations (2026-08-31 granularity redesign).**

``from_scenes`` (gold) — BM25 over the time-stamped screenplay's **scene
summaries**; a hit returns its scene's aligned ``(t_start, t_end)``. Spans are
scene-wide on purpose: screenplay direction is written at scene resolution, and
inventing a 10s span inside one would be precision the source does not have
(``GOLD_TOOLS.md`` §4.2). The summaries narrate intent — ``read``-class — but
only steer where retrieval lands; the observation carries no text.

``from_embeddings`` (regular) — text→video embedding retrieval, the literature
standard (Deep Video Discovery, VideoDeepResearch, ViCLIP): per-film visual
embeddings of every 10s clip are precomputed once (``lfvqa embed.clips``,
:mod:`lfvqa.experiments.embeddings`), and at call time only the *query* is
embedded. No captioner in the loop, so no captioner-vocabulary ceiling.

``from_captions`` (fast) — BM25 over the 10s-clip caption transcript. The
ceiling is the captioner: a moment nobody described is not findable, however
visible it was.

The embedding and caption realizations both score fixed 10s windows, so they
share one pipeline (:func:`from_windows`): **adjacent hits merge into one
span** — a 40s scene matches as four consecutive windows, and unmerged it spent
four of the agent's k slots on one moment (measured: 41% of calls) — and a
merged span never exceeds :data:`MAX_CLIP_S`, so every clip these tiers return
can be fed straight to ``vqa``. Gold's scene spans are exempt from both: merging
and clamping are window bookkeeping, and a scene is already one span.
"""

from __future__ import annotations

import re

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from lfvqa.experiments.tools.spec import Evidence, Range, ToolSpec, resolve_window

#: Most results a single call returns; also the ceiling ``k`` is clamped to.
MAX_HITS = 10

#: Longest search query, in words. The median real query is 1 word; the failure
#: this guards is the opposite — a whole sentence pasted as a query, which
#: retrieval scores everywhere and nowhere.
MAX_QUERY_WORDS = 10

#: Window hits this close together are one moment. The 10s grid is contiguous,
#: so anything under a boundary's slack is adjacency.
MERGE_GAP_S = 0.5

#: A merged clip never exceeds the ``vqa`` span cap, so every windowed-tier clip
#: can be inspected without a span-cap error. A pointer the agent cannot follow
#: is a worse answer than two pointers it can.
MAX_CLIP_S = 90.0

#: Raw hits examined per requested clip before merging. Merging collapses hits,
#: so searching only k deep would return fewer clips than the agent asked for.
MERGE_LOOKAHEAD = 4


# --- contract ----------------------------------------------------------------

class FindClipsArgs(BaseModel):
    query: str
    k: int = 5
    in_range: Optional[List[Range]] = None


class ClipHit(BaseModel):
    t_start: float
    t_end: float
    #: relative ranking signal: 1.0 is this call's best hit. Not a probability.
    score: float


class FindClipsObs(BaseModel):
    results: List[ClipHit] = Field(default_factory=list)


def _validate(args: BaseModel) -> None:
    q = (getattr(args, "query", "") or "").strip()
    if not q:
        raise ValueError("query must not be empty")
    if len(q.split()) > MAX_QUERY_WORDS:
        raise ValueError(
            f"query is {len(q.split())} words (max {MAX_QUERY_WORDS}); search for "
            "a distinctive phrase, not a sentence")
    if getattr(args, "k", 1) < 1:
        raise ValueError("k must be at least 1")


DESCRIPTION = (
    f"Retrieve up to k (max {MAX_HITS}) clips whose VISUALS match a short text "
    "query. Returns (t_start, t_end, score) only — no descriptions; score is "
    "relative to the call's best hit (1.0). Optionally restrict to ONE in_range "
    "window. Use it to locate where something happens, then inspect the span "
    "with vqa or read its dialogue with transcribe. 0 results means nothing "
    "matched — rephrase toward what would be visible on screen."
)

SPEC = ToolSpec(
    name="find_clips",
    description=DESCRIPTION,
    args_model=FindClipsArgs,
    obs_model=FindClipsObs,
    evidence=frozenset({Evidence.seen, Evidence.read}),
    waiver=(
        "The gold realization ranks scenes by their screenplay summaries, which "
        "narrate intent and are read-class. Admitted (2026-08-31) because only "
        "timestamps and scores reach the observation: the read text decides "
        "where retrieval lands, and is never shown to the agent."
    ),
    list_caps={"results": MAX_HITS},
    validate=_validate,
)


# --- shared plumbing ---------------------------------------------------------

def _clamped_k(args: FindClipsArgs) -> int:
    return max(1, min(int(args.k or 5), MAX_HITS))


def _normalized(spans: List[Tuple[float, float, float]], k: int) -> Dict[str, Any]:
    """Top-k spans as the observation, scores mapped onto (0, 1] with best = 1.

    One rule for every realization, so the agent never learns tier-specific
    score magnitudes. BM25 scores are already positive; cosine similarities can
    be negative, so scores are shifted to positive first when needed — the
    *ordering* is the signal either way.
    """
    if not spans:
        return FindClipsObs().model_dump()
    spans = sorted(spans, key=lambda s: -s[2])[:k]
    lo = min(s for _, _, s in spans)
    shift = -lo + 1e-6 if lo <= 0 else 0.0
    best = spans[0][2] + shift
    return FindClipsObs(results=[
        ClipHit(t_start=round(a, 3), t_end=round(b, 3),
                score=round((s + shift) / best, 4))
        for a, b, s in spans
    ]).model_dump()


def from_windows(scored: Sequence[Tuple[float, float, float]],
                 args: FindClipsArgs) -> Dict[str, Any]:
    """Scored fixed windows -> merged, ranked, normalized observation.

    The shared back half of the embedding and caption realizations: merge
    adjacent windows (gap <= MERGE_GAP_S) while the merged span stays a legal
    ``vqa`` window (<= MAX_CLIP_S), keeping each merged span's best score.
    """
    k = _clamped_k(args)
    spans: List[Tuple[float, float, float]] = []
    for lo, hi, sc in sorted(scored, key=lambda w: w[0]):
        if spans and lo - spans[-1][1] <= MERGE_GAP_S and hi - spans[-1][0] <= MAX_CLIP_S:
            spans[-1] = (spans[-1][0], hi, max(spans[-1][2], sc))
        else:
            spans.append((lo, hi, sc))
    return _normalized(spans, k)


# --- realizations ------------------------------------------------------------

def from_scenes(search: Callable, scenes: Sequence[dict], runtime: float,
                args: FindClipsArgs) -> Dict[str, Any]:
    """Gold: rank scenes by their summaries; a hit is its scene's aligned span.

    ``search(query, candidates)`` is a BM25 over the per-scene summary text
    (heading as fallback), built once per film by the host. Scene bounds come
    from the subtitle<->script alignment — interpolated where unanchored, which
    localizes to a neighbourhood rather than a moment; that is a data property
    the trace inherits (``GOLD_TOOLS.md`` §5), not something to hide here.
    """
    t0, t1 = resolve_window(args.in_range, runtime)
    cands = [i for i, sc in enumerate(scenes)
             if float(sc["t_end"]) > t0 and float(sc["t_start"]) < t1]
    if not cands:
        return FindClipsObs().model_dump()
    ranked = search(args.query, cands)
    spans = [(float(scenes[i]["t_start"]), float(scenes[i]["t_end"]), float(s))
             for i, s in ranked]
    return _normalized(spans, _clamped_k(args))


# --- gold: direction lines, bracketed by the dialogue around them (2026-09-10) --
#
# User decision: gold find_clips searches what the screenplay says is SEEN — the
# direction lines — not the precomputed scene summaries, so every tier searches
# its own visual surface (captions at fast, frames at regular). The alignment
# times dialogue cues, not direction lines, so each direction line takes the gap
# between the last matched cue before it and the first after it in script order;
# a line with no dialogue on one side takes the scene boundary there, and a scene
# with no matched dialogue falls back to its (possibly interpolated) span.

#: Token overlap below which a dialogue event and a cue are not the same line.
MATCH_JACCARD = 0.4
#: Cues searched ahead of the last match for the next dialogue event.
MATCH_LOOKAHEAD = 8
#: Floor on a bracketed span, widened around its midpoint.
MIN_BRACKET_S = 4.0

_NON_WORD = re.compile(r"[^a-z0-9 ]+")


def _tokens(text: str) -> set:
    return set(_NON_WORD.sub(" ", str(text or "").lower()).split())


def _same_line(event_text: str, cue_norm: str) -> bool:
    a, b = _tokens(event_text), _tokens(cue_norm)
    if not a or not b:
        return False
    inter = len(a & b)
    return inter / len(a | b) >= MATCH_JACCARD or inter == len(b) or inter == len(a)


def direction_docs(scenes: Sequence[dict], events_for: Callable[[Any], Sequence[dict]],
                   cues: Sequence[dict]) -> List[dict]:
    """One document per direction line, plus one per scene heading:
    ``{t_start, t_end, text, scene}``.

    Per scene: the cues inside its span, in time order; dialogue events are
    matched to them monotonically by token overlap; each direction event is
    bracketed by the nearest matched cue on either side.
    """
    docs: List[dict] = []
    for sc in scenes:
        lo, hi = float(sc["t_start"]), float(sc["t_end"])
        sc_cues = sorted((c for c in cues if lo <= float(c["t"]) <= hi),
                         key=lambda c: float(c["t"]))
        # The heading names the place and time of day ("INT. BOWLING ALLEY -
        # NIGHT"): what is seen throughout the scene, so it is a document over
        # the whole scene span.
        heading = " ".join(str(sc.get("heading") or sc.get("location") or "").split())
        if heading:
            docs.append({"t_start": round(lo, 3), "t_end": round(hi, 3), "text": heading,
                         "scene": sc.get("scene_number")})
        evs = list(events_for(sc) or [])
        matched: List[Optional[Tuple[float, float]]] = [None] * len(evs)
        pos = 0
        for i, e in enumerate(evs):
            if e.get("type") != "dialogue":
                continue
            for j in range(pos, min(len(sc_cues), pos + MATCH_LOOKAHEAD)):
                if _same_line(e.get("text", ""), sc_cues[j].get("norm") or sc_cues[j].get("text", "")):
                    c = sc_cues[j]
                    matched[i] = (float(c["t"]), float(c.get("t_end", c["t"])))
                    pos = j + 1
                    break
        for i, e in enumerate(evs):
            if e.get("type") != "direction":
                continue
            text = " ".join(str(e.get("text") or "").split())
            if not text:
                continue
            before = [m[1] for m in matched[:i] if m]
            after = [m[0] for m in matched[i + 1:] if m]
            a = max(before) if before else lo
            b = min(after) if after else hi
            if b <= a:
                a, b = min(a, b), max(a, b)
            if b - a < MIN_BRACKET_S:
                mid = (a + b) / 2
                a, b = max(lo, mid - MIN_BRACKET_S / 2), min(hi, mid + MIN_BRACKET_S / 2)
            docs.append({"t_start": round(a, 3), "t_end": round(b, 3), "text": text,
                         "scene": sc.get("scene_number")})
    return docs


def from_directions(search: Callable, docs: Sequence[dict], runtime: float,
                    args: FindClipsArgs) -> Dict[str, Any]:
    """Gold: BM25 over the direction lines; a hit is its bracketed span.

    ``search(query, candidates)`` is the host's BM25 over ``docs``' text.
    Hits from one scene whose spans touch are merged (a long action may be
    split over several direction lines), scores normalized as everywhere.
    """
    t0, t1 = resolve_window(args.in_range, runtime)
    cands = [i for i, d in enumerate(docs) if d["t_end"] > t0 and d["t_start"] < t1]
    if not cands:
        return FindClipsObs().model_dump()
    k = _clamped_k(args)
    ranked = search(args.query, cands)[: k * MERGE_LOOKAHEAD]
    hits = sorted(((docs[i]["t_start"], docs[i]["t_end"], float(s), docs[i]["scene"])
                   for i, s in ranked), key=lambda h: h[0])
    merged: List[list] = []
    for a, b, s_, sc in hits:
        if merged and merged[-1][3] == sc and a <= merged[-1][1] + MERGE_GAP_S:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] = max(merged[-1][2], s_)
        else:
            merged.append([a, b, s_, sc])
    spans = sorted(((a, b, s_) for a, b, s_, _sc in merged), key=lambda h: -h[2])
    return _normalized(spans, k)


def from_captions(search: Callable, captions: Sequence, runtime: float,
                  args: FindClipsArgs) -> Dict[str, Any]:
    """Fast: BM25 over the 10s-clip caption transcript.

    ``captions`` rows carry ``t_start``/``t_end``; ``search`` is the host's BM25
    over their text. Narrowing happens through BM25's ``candidates`` rather than
    by filtering afterwards, so an ``in_range`` search still returns up to k.
    """
    t0, t1 = resolve_window(args.in_range, runtime)
    window = [i for i, c in enumerate(captions)
              if float(c.t_start) < t1 and float(c.t_end) > t0]
    if not window:
        return FindClipsObs().model_dump()
    k = _clamped_k(args)
    ranked = search(args.query, window)[: k * MERGE_LOOKAHEAD]
    scored = [(float(captions[i].t_start), float(captions[i].t_end), float(s))
              for i, s in ranked]
    return from_windows(scored, args)


def from_embeddings(embed_query: Callable, clips, args: FindClipsArgs,
                    runtime: float) -> Dict[str, Any]:
    """Regular: cosine retrieval over precomputed per-clip visual embeddings.

    ``clips`` is a :class:`~lfvqa.experiments.embeddings.ClipIndex` (parallel
    ``t_start``/``t_end``/unit-vector rows); ``embed_query(text)`` returns the
    query as a unit vector — the only model call, and the only part that runs
    at call time.
    """
    t0, t1 = resolve_window(args.in_range, runtime)
    idxs = [i for i in range(len(clips))
            if clips.t_start[i] < t1 and clips.t_end[i] > t0]
    if not idxs:
        return FindClipsObs().model_dump()
    q = embed_query(args.query)
    k = _clamped_k(args)
    scored = sorted(((i, float(clips.vectors[i] @ q)) for i in idxs),
                    key=lambda x: -x[1])[: k * MERGE_LOOKAHEAD]
    return from_windows(
        [(float(clips.t_start[i]), float(clips.t_end[i]), s) for i, s in scored],
        args)
