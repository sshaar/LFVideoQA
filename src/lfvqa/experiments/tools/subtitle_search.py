"""``subtitle_search`` — which dialogue lines say something like this?

    subtitle_search(query)                   -> up to 10 (t, t_end, utterance) hits
    subtitle_search(query, in_range=[{...}]) -> restricted to ONE window

One tool, one contract, three realizations, in one file (see :mod:`.spec`).

**What it is.** Lexical search over what the film SAYS. Hits come back in **time
order** (relevance picks the ten, the clock orders them), unattributed — no
speaker field at ANY granularity: the only speaker labels in the corpus come
from the screenplay, and handing one over would answer the exact attribution
question this benchmark asks. Who spoke a line is worked out with
``character_presence`` around its timestamp. Matching is lexical (BM25) — words
people would actually SAY, not concepts; 0 hits means the wording differs, which
was 22% of real calls when queries were single concept-words.

**Realizations (2026-08-31 granularity redesign).**

``from_script`` (gold) — BM25 over the parsed screenplay's own dialogue lines
(the same parse the alignment index was built from; the manifest records it).
The utterance returned is the SCRIPT's wording, which is not always the film's.
Script lines carry no clock, so a hit gets its scene's aligned span — then
**snapped to the matching SRT cues** inside that span when a strong lexical
match exists, so most hits still land at cue precision; a paraphrased or
unanchored line stays scene-wide, which is the alignment's known ~44% ceiling
inherited honestly, not hidden. The script's ``character`` label is read and
deliberately dropped: dialogue text is ``heard``-class, the attribution is not.

``from_cues`` (regular) — BM25 over the shipped SRT cue index, exact cue
timestamps. The film's own clock; also the one place the environment reads an
asset a first-time viewer would not have. The user decided (2026-09-09) that
the subtitle track stands in for ASR at the regular tier rather than building a
speech model into the loop — the realistic arm is dialogue-exact and
vision-live, and the paper says so. An ASR transcript behind this same
interface stays the ablation to run if the gap is ever questioned.

``from_grid`` (fast) — the same SRT text grouped onto the uniform 10s clip grid:
each window is one document, a hit is the window's span plus its dialogue. On
this tier everything — captions, embeddings, dialogue — lives on one grid, and a
hit is directly a ``vqa``/``transcribe``-able window.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from lfvqa.dataset.align.bm25 import tokenize
from lfvqa.experiments.tools.spec import Evidence, Range, Span, ToolSpec, resolve_window

#: Hits a single call returns (also the list cap).
MAX_HITS = 10

#: Longest query, in words — same guard as find_clips, same reason.
MAX_QUERY_WORDS = 10

#: This tool exists to return dialogue text, so it gets more room than the 2048
#: default; ten grid windows of dialogue would otherwise arrive clipped.
MAX_OBS_BYTES = 3072

#: Per-hit utterance ceiling. A cue is well under this; a 10s grid window's
#: concatenated dialogue occasionally is not.
MAX_UTTERANCE_CHARS = 240

#: Gold cue-snapping: minimum token overlap (fraction of the shorter side) for a
#: cue to count as "this script line, as spoken". Below it the hit keeps its
#: scene span rather than borrowing a wrong cue's precision.
SNAP_MIN_OVERLAP = 0.5

#: A neighbouring cue joins a snapped span when it still overlaps this much —
#: long script lines split across two or three SRT cues.
SNAP_EXTEND_OVERLAP = 0.3

#: Neighbouring cues further apart than this are different moments, not a
#: continuation of the same line.
SNAP_EXTEND_GAP_S = 2.0


# --- contract ----------------------------------------------------------------

class SubtitleSearchArgs(BaseModel):
    query: str
    in_range: Optional[List[Range]] = None


class SubtitleHit(BaseModel):
    t: float
    t_end: float
    utterance: str
    #: who said it, when the tier knows (gold only). Absent otherwise.
    speaker: Optional[str] = None


class SubtitleSearchObs(BaseModel):
    #: the window actually searched, clamped to the film. On an empty result
    #: this is the whole observation — and the difference between "never said"
    #: and "not said here": 47% of windowed calls in the first gold sweep came
    #: back empty, and without the span the agent could not tell which.
    span: Span = Field(default_factory=lambda: Span(t_start=0.0, t_end=0.0))
    hits: List[SubtitleHit] = Field(default_factory=list)


def _validate(args: BaseModel) -> None:
    q = (getattr(args, "query", "") or "").strip()
    if not q:
        raise ValueError("query must not be empty")
    if len(q.split()) > MAX_QUERY_WORDS:
        raise ValueError(
            f"query is {len(q.split())} words (max {MAX_QUERY_WORDS}); search for "
            "a distinctive phrase, not a sentence")


DESCRIPTION = (
    "Search spoken dialogue for a short text query, across the whole film or "
    "within ONE in_range window. Lexical match — use words people would actually "
    f"SAY, not concepts. Returns span (the window actually searched) and up to "
    f"{MAX_HITS} (t, t_end, utterance) hits in time order. A hit carries "
    "`speaker` only when the attribution is known; otherwise check "
    "character_presence around its timestamp. 0 hits means those words are not "
    "said inside span — widen the window, rephrase, or transcribe a suspected "
    "stretch."
)

SPEC = ToolSpec(
    name="subtitle_search",
    description=DESCRIPTION,
    args_model=SubtitleSearchArgs,
    obs_model=SubtitleSearchObs,
    #: dialogue text is heard-class in every realization; the script's speaker
    #: labels would be read-class, and are dropped before the observation.
    evidence=frozenset({Evidence.heard}),
    list_caps={"hits": MAX_HITS},
    max_obs_bytes=MAX_OBS_BYTES,
    validate=_validate,
)


# --- shared plumbing ---------------------------------------------------------

def _clip_utterance(text: str) -> str:
    text = " ".join((text or "").split())
    if len(text) <= MAX_UTTERANCE_CHARS:
        return text
    return text[:MAX_UTTERANCE_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def _span(t0: float, t1: float, runtime: float) -> Span:
    """The window searched, clamped to the film. With no runtime known and no
    window given the end is unknowable; a zero-width span says so rather than
    inventing one."""
    t0, t1 = max(0.0, float(t0)), float(t1)
    if runtime > 0:
        t1 = min(t1, float(runtime))
    elif t1 == float("inf"):
        t1 = t0
    return Span(t_start=t0, t_end=max(t0, t1))


def _obs(span: Span, hits: List[tuple]) -> Dict[str, Any]:
    """Relevance picked them; the clock orders them. A 4th tuple item is the
    speaker (gold), rendered only when non-empty."""
    hits.sort(key=lambda h: h[0])
    return SubtitleSearchObs(span=span, hits=[
        SubtitleHit(t=round(h[0], 3), t_end=round(h[1], 3),
                    utterance=_clip_utterance(h[2]),
                    speaker=(str(h[3]).strip() or None) if len(h) > 3 and h[3] else None)
        for h in hits
    ]).model_dump(exclude_none=True)


# --- realizations ------------------------------------------------------------

def from_cues(search: Callable, cues: Sequence[dict], runtime: float,
              args: SubtitleSearchArgs) -> Dict[str, Any]:
    """Regular: BM25 over the SRT cue index; hits at the film's own clock."""
    t0, t1 = resolve_window(args.in_range, runtime)
    span = _span(t0, t1, runtime)
    window = [i for i, c in enumerate(cues)
              if float(c["t"]) < t1 and float(c.get("t_end", c["t"])) > t0]
    if not window:
        return _obs(span, [])
    ranked = search(args.query, window)[:MAX_HITS]
    return _obs(span, [(float(cues[i]["t"]), float(cues[i].get("t_end", cues[i]["t"])),
                        str(cues[i]["text"])) for i, _s in ranked])


def from_grid(search: Callable, windows: Sequence[dict], runtime: float,
              args: SubtitleSearchArgs) -> Dict[str, Any]:
    """Fast: BM25 over 10s grid windows; a hit is the window plus its dialogue.

    ``windows`` rows carry ``t_start``/``t_end``/``text`` (the window's cues
    concatenated), built once per film by the host.
    """
    t0, t1 = resolve_window(args.in_range, runtime)
    span = _span(t0, t1, runtime)
    pool = [i for i, w in enumerate(windows)
            if float(w["t_start"]) < t1 and float(w["t_end"]) > t0]
    if not pool:
        return _obs(span, [])
    ranked = search(args.query, pool)[:MAX_HITS]
    return _obs(span, [(float(windows[i]["t_start"]), float(windows[i]["t_end"]),
                        str(windows[i]["text"])) for i, _s in ranked])


def _snap(line_text: str, scene_cues: Sequence[dict]
          ) -> Optional[Tuple[float, float]]:
    """The cue span where this script line is actually spoken, if findable.

    Token-overlap match (plural-stripping tokenizer shared with BM25) against
    the cues inside the line's scene window: the best cue anchors the span, and
    contiguous neighbours that still match extend it — a long script line splits
    across two or three SRT cues. Returns None when nothing matches well enough,
    and the caller keeps the honest scene span.
    """
    line = set(tokenize(line_text))
    if not line:
        return None

    def overlap(cue: dict) -> float:
        toks = set(tokenize(str(cue.get("text", ""))))
        if not toks:
            return 0.0
        return len(line & toks) / min(len(line), len(toks))

    scored = [(overlap(c), i) for i, c in enumerate(scene_cues)]
    if not scored:
        return None
    best_score, best_i = max(scored)
    if best_score < SNAP_MIN_OVERLAP:
        return None
    lo_i = hi_i = best_i
    while lo_i > 0 and scored[lo_i - 1][0] >= SNAP_EXTEND_OVERLAP and \
            float(scene_cues[lo_i]["t"]) - float(scene_cues[lo_i - 1].get(
                "t_end", scene_cues[lo_i - 1]["t"])) <= SNAP_EXTEND_GAP_S:
        lo_i -= 1
    while hi_i + 1 < len(scene_cues) and scored[hi_i + 1][0] >= SNAP_EXTEND_OVERLAP and \
            float(scene_cues[hi_i + 1]["t"]) - float(scene_cues[hi_i].get(
                "t_end", scene_cues[hi_i]["t"])) <= SNAP_EXTEND_GAP_S:
        hi_i += 1
    return (float(scene_cues[lo_i]["t"]),
            float(scene_cues[hi_i].get("t_end", scene_cues[hi_i]["t"])))


def from_script(search: Callable, lines: Sequence[dict],
                cues_in: Callable[[float, float], Sequence[dict]],
                runtime: float, args: SubtitleSearchArgs) -> Dict[str, Any]:
    """Gold: BM25 over the screenplay's dialogue lines.

    ``lines`` rows carry ``text`` (the script's wording — what is returned),
    ``t_start``/``t_end`` (the containing scene's aligned span) and ``speaker``
    (the script's label — returned since 2026-09-09: the oracle arm has gold),
    built once per film by the host from the same parse the index names. Each
    hit's span is refined by :func:`_snap` against the cues inside its scene; a
    miss keeps the scene span.
    """
    t0, t1 = resolve_window(args.in_range, runtime)
    window = _span(t0, t1, runtime)
    pool = [i for i, ln in enumerate(lines)
            if float(ln["t_start"]) < t1 and float(ln["t_end"]) > t0]
    if not pool:
        return _obs(window, [])
    ranked = search(args.query, pool)[:MAX_HITS]
    hits = []
    for i, _s in ranked:
        ln = lines[i]
        span = _snap(str(ln["text"]),
                     cues_in(float(ln["t_start"]), float(ln["t_end"])))
        lo, hi = span if span else (float(ln["t_start"]), float(ln["t_end"]))
        hits.append((lo, hi, str(ln["text"]), ln.get("speaker") or ""))
    return _obs(window, hits)
