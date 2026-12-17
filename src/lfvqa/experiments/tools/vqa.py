"""``vqa`` — a free-form question about a specific span.

    vqa(t_start, t_end, question)      # span <= 90s

One tool, one contract, three realizations, in one file (see :mod:`.spec`).

**What it is.** The question-directed look at a moment: the one tool that can
answer something nobody anticipated about a specific span of the picture. Use
it after narrowing the window; the survey tools exist so its span never needs
to be wide.

**Realizations (2026-08-31 granularity redesign).**

``from_scene`` (gold) — an LLM reads the containing scene's script text and
answers ONLY from it, refusal-first. The text is the same **unattributed**
assembly ``transcribe`` gold returns (one ``scene_text``, speaker labels
stripped — user decision), so the reader cannot attribute a line the agent
never earned. The prompt carries the ``GOLD_TOOLS.md`` D2 surface guard: answer
from what a viewer could see or hear; screenplay direction that narrates a mind
("Don isn't following this at all") is the annotation talking, and repeating it
would answer a theory-of-mind question with a tool call. (D2's offline
direction-line classifier remains future work; this prompt is the shipped
guard.)

``from_video`` (regular) — the tool VLM over the cut clip, up to
:data:`MAX_FRAMES` frames at <= :data:`MAX_FPS` fps, clip cached on scratch and
shared across rollouts. Frames only: no served Qwen3.5/3.6 checkpoint has an
audio tower.

``from_captions_qa`` (fast, 2026-09-10, user decision) — the tool model answers
the question from the span's precomputed 10s captions, refusal-first: text QA
over the captions, the way gold is text QA over the script. A text call, so a
fast server stays language-model-only. (``from_captions``, which returned the
captions themselves with no model in the loop, was the fast realization from
2026-09-09 to 2026-09-10 and is kept as a function only.)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Sequence

from pydantic import BaseModel

from lfvqa.experiments.tools.browse_timeline import (first_sentence,
                                                   strip_caption_preamble)
from lfvqa.experiments.tools.spec import Evidence, ToolSpec

#: Span ceiling. Above it the model summarises instead of answering, and every
#: clip find_clips returns fits under it by construction.
MAX_SPAN_S = 90.0

#: Regular-tier sampling: up to 2fps, never more than 128 frames — a 90s clip
#: arrives at ~1.4fps, a 10s clip at the full 2.
MAX_FPS = 2.0
MAX_FRAMES = 128

#: Answer budget, in chars (the spec's text cap).
MAX_ANSWER_CHARS = 1200

#: Scene text handed to the gold reader. Matches the old tier0 reader's budget.
MAX_SCENE_CHARS = 6000


# --- contract ----------------------------------------------------------------

class VqaArgs(BaseModel):
    t_start: float
    t_end: float
    question: str


class VqaObs(BaseModel):
    text: str = ""


def _validate(args: BaseModel) -> None:
    if not (args.question or "").strip():
        raise ValueError("question must not be empty")
    span = args.t_end - args.t_start
    if span > MAX_SPAN_S:
        raise ValueError(
            f"vqa clip must be <= {MAX_SPAN_S:.0f}s (got {span:.0f}s); narrow "
            "the window first — locate the moment with find_clips or "
            "subtitle_search")


DESCRIPTION = (
    f"Answer a free-form question about a short clip [t_start, t_end] (span <= "
    f"{MAX_SPAN_S:.0f}s). Use it AFTER narrowing the window — locate moments "
    "with find_clips or subtitle_search first. Returns a short text answer; "
    "when the clip does not show enough to answer, it says so rather than "
    "guessing."
)

SPEC = ToolSpec(
    name="vqa",
    description=DESCRIPTION,
    args_model=VqaArgs,
    obs_model=VqaObs,
    evidence=frozenset({Evidence.heard, Evidence.seen, Evidence.read}),
    waiver=(
        "The gold realization's reader sees the scene's script text, whose "
        "direction mixes seen surface with read narration. Admitted 2026-08-31 "
        "with two guards: the text is the unattributed transcribe-gold assembly "
        "(speaker labels stripped), and the reader prompt instructs answering "
        "only from what a viewer could see or hear, refusing interiority."
    ),
    text_caps={"text": MAX_ANSWER_CHARS},
    validate=_validate,
)


# --- realizations ------------------------------------------------------------

VIDEO_SYSTEM = (
    "You answer questions about a short clip from a film. Report only what is "
    "visible in the clip. If it does not show enough to answer, say so plainly "
    "rather than guessing."
)

GOLD_SYSTEM = (
    "You answer questions about a film scene using ONLY the scene text "
    "provided. Answer only from what a viewer of the film could SEE or HEAR — "
    "actions, settings, spoken lines. If the text narrates a character's "
    "unspoken thoughts or feelings, do not use that: it is not something a "
    "viewer observes. If the text does not settle the question, say you cannot "
    "tell from this scene. Answer in one or two sentences. No preamble."
)


def from_video(ask: Callable[..., str], args: VqaArgs) -> Dict[str, Any]:
    """Regular: the tool VLM over the cut clip.

    ``ask(t_start, t_end, system, user, max_frames, max_fps)`` is the host's
    cut-and-ask; the span it cuts is the span asked (widened only below the
    4s watchability floor).
    """
    reply = ask(args.t_start, args.t_end, VIDEO_SYSTEM, args.question,
                max_frames=MAX_FRAMES, max_fps=MAX_FPS)
    return VqaObs(text=(reply or "").strip()).model_dump()


#: Fast-tier preface, so the agent reads a description as a description and
#: not as a model's answer to its question.
_CAPTION_PREFACE = "No model watched this clip. Precomputed description of "


def from_captions(captions_in: Callable, runtime: float,
                  args: VqaArgs) -> Dict[str, Any]:
    """Fast: the span's precomputed captions, preamble stripped, no model.

    Whole captions when they fit the answer budget; leading sentences of each
    when they do not, so a 90s span comes back as nine moments rather than the
    first three captions and a cut.
    """
    caps = list(captions_in(args.t_start, args.t_end))
    if not caps:
        return VqaObs(text="No description is available for this span.").model_dump()
    t0, t1 = float(caps[0].t_start), float(caps[-1].t_end)
    head = f"{_CAPTION_PREFACE}{t0:.0f}-{t1:.0f}s: "
    texts = [strip_caption_preamble(getattr(c, "text", "")) for c in caps]
    body = " ".join(t for t in texts if t)
    if len(head) + len(body) > MAX_ANSWER_CHARS:
        body = " ".join(first_sentence(t) for t in texts if t)
    return VqaObs(text=head + body).model_dump()


CAPTIONS_SYSTEM = (
    "You answer questions about a short stretch of a film using ONLY the "
    "descriptions of its consecutive clips provided. Report what the "
    "descriptions say is visible — actions, settings, who does what. If they do "
    "not settle the question, say you cannot tell from this stretch. Answer in "
    "one or two sentences. No preamble."
)


def from_captions_qa(ask_text: Callable[..., str], captions_in: Callable,
                     runtime: float, args: VqaArgs) -> Dict[str, Any]:
    """Fast (2026-09-10, user decision): text QA over the span's 10 s captions.

    The captions are listed with their seconds and the tool model answers the
    question from them, refusal-first, exactly as the gold reader answers from
    the scene text — so fast ``vqa`` is an answer, not a description the agent
    has to read for itself (which is what ``from_captions`` returned).
    """
    caps = list(captions_in(args.t_start, args.t_end))
    if not caps:
        return VqaObs(text="No description is available for this span.").model_dump()
    listing = "\n".join(
        f"[{float(c.t_start):.0f}-{float(c.t_end):.0f}s] "
        f"{strip_caption_preamble(getattr(c, 'text', ''))}" for c in caps)
    user = (f"Clip descriptions for {args.t_start:.0f}s-{args.t_end:.0f}s:\n{listing}\n\n"
            f"Question: {args.question}")
    return VqaObs(text=(ask_text(CAPTIONS_SYSTEM, user) or "").strip()).model_dump()


def scene_text(scene: dict, events: Sequence[dict]) -> str:
    """One scene as prose: heading, then events in script order.

    Dialogue is rendered unattributed — ``- "line"`` — per the 2026-08-31
    decision; direction lines pass through verbatim. Lived in ``transcribe``
    while that tool read scenes; it is the gold reader's context now.
    """
    lines = [str(scene.get("heading") or scene.get("location") or "").strip()]
    for e in events:
        kind = e.get("type")
        body = str(e.get("text") or "").strip()
        if not body:
            continue
        if kind == "dialogue":
            lines.append(f'- "{body}"')
        elif kind == "direction":
            lines.append(body)
    return "\n".join(line for line in lines if line)


def from_scene(ask_text: Callable[[str, str], str], scenes_in: Callable,
               events_for: Callable[[Any], Sequence[dict]],
               args: VqaArgs) -> Dict[str, Any]:
    """Gold: an LLM answers from the scene text, or says it cannot.

    ``ask_text(system, user)`` is the host's text-only call to the tool
    endpoint. The context is the unattributed :func:`scene_text` assembly.
    """
    scenes = scenes_in(args.t_start, args.t_end)
    if not scenes:
        return VqaObs(text="No scene text covers that window.").model_dump()
    context = "\n\n".join(scene_text(sc, events_for(sc)) for sc in scenes)
    context = context[:MAX_SCENE_CHARS]
    user = (f"Scene text for {args.t_start:.0f}s-{args.t_end:.0f}s:\n{context}\n\n"
            f"Question: {args.question}")
    return VqaObs(text=(ask_text(GOLD_SYSTEM, user) or "").strip()).model_dump()
