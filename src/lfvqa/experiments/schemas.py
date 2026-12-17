"""The on-disk schema: tool I/O models + the trail / QA-example records.

Two things live here, merged into one module so the dataset, the agent and the
eval all share one source of truth:

1. **Tool inventory I/O** — typed arg/obs models for the 6 perception tools.
   Field names match the QA dataset **byte-for-byte**
   (``data/qa/*_qa_examples.json``), so a ``trail`` the agent produces and a gold
   ``trail`` from the dataset are the same shape — which is what makes
   process-level eval on trails work.

2. **Trail records** — ``Step`` (one ``thought -> tool -> args -> observation``
   node, with grounding ``meta``), ``QAExample`` (one ``(question, answer,
   trail)`` record) and ``Rollout`` (one agent run).

Tool inventory (three granularities per tool, see
:class:`lfvqa.experiments.tools.spec.Granularity`):

    B  browse_timeline    (t_start?, t_end?)              -> {span, segments:[{t_start,t_end,description}]}
    F  find_clips         (query, k=5, in_range?)         -> {results:[{t_start,t_end,score}]}
    R  subtitle_search    (query, in_range?)              -> {hits:[{t,t_end,utterance}]}
    A  transcribe         (t_start, t_end)                -> {span, dialogue:[{t,utterance}]}    (span <= 300s)
    C  character_presence (name? | t_start,t_end?)        -> {ranges:[…]} or {faces:[…]}   (exactly one key)
    V  vqa                (t_start, t_end, question)      -> {text: str}                    (span <= 90s)

There is no separate speaker-identification tool: speaker identity is answered
by ``character_presence`` at a line's timestamp.

Each tool's contract lives in its own module under ``lfvqa.experiments.tools``
(one file per tool, three realizations — gold / regular / fast); this module
re-exports those models so ``TOOL_IO`` and every importer share them. All
timestamps are float seconds from film start.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ToolName(str, Enum):
    browse_timeline = "browse_timeline"
    find_clips = "find_clips"
    subtitle_search = "subtitle_search"
    transcribe = "transcribe"
    character_presence = "character_presence"
    vqa = "vqa"
    #: sentinel for an error step whose attempted tool name was not a real tool
    #: (error steps must not be mislabeled as a real tool). Not a
    #: callable tool, so it has no TOOL_IO entry and is never built by the registry.
    invalid = "invalid"


# --- shared sub-objects ------------------------------------------------------

from lfvqa.experiments.tools.spec import Range  # noqa: E402  (single definition)

InRange = Optional[List[Range]]


# --- B: browse_timeline ------------------------------------------------------
# Contract, caps and all realizations live in lfvqa.experiments.tools.browse_timeline
# (one file per tool -- see tools/spec.py). Re-exported here so TOOL_IO and every
# existing importer keep working while the other tools are migrated.

from lfvqa.experiments.tools.browse_timeline import (  # noqa: E402
    BrowseTimelineArgs, BrowseTimelineObs, TimelineSegment,
)


# --- F: find_clips -----------------------------------------------------------
# Contract, caps and all realizations live in lfvqa.experiments.tools.find_clips.

from lfvqa.experiments.tools.find_clips import (  # noqa: E402
    ClipHit, FindClipsArgs, FindClipsObs,
)


# --- R: subtitle_search ------------------------------------------------------
# Contract, caps and all realizations live in lfvqa.experiments.tools.subtitle_search.

from lfvqa.experiments.tools.subtitle_search import (  # noqa: E402
    SubtitleHit, SubtitleSearchArgs, SubtitleSearchObs,
)


# --- A: transcribe -----------------------------------------------------------
# Contract, caps and all realizations live in lfvqa.experiments.tools.transcribe.
# A window of dialogue {span, dialogue}, span <= 300s.

from lfvqa.experiments.tools.transcribe import (  # noqa: E402
    TranscribeArgs, TranscribeObs, Utterance,
)


# --- C: character_presence (merges who_on_screen + locate_appearance) --------
# Contract, caps and all realizations live in
# lfvqa.experiments.tools.character_presence.

from lfvqa.experiments.tools.character_presence import (  # noqa: E402
    CharacterPresenceArgs, CharacterPresenceObs, Face,
)


# --- V: vqa ------------------------------------------------------------------
# Contract, caps and all realizations live in lfvqa.experiments.tools.vqa.

from lfvqa.experiments.tools.vqa import VqaArgs, VqaObs  # noqa: E402


# --- lookup table ------------------------------------------------------------

#: tool name -> (args model, observation model). ``ToolName.invalid`` is a
#: sentinel (error steps), not a callable tool, so it is intentionally absent.
TOOL_IO = {
    ToolName.browse_timeline: (BrowseTimelineArgs, BrowseTimelineObs),
    ToolName.find_clips: (FindClipsArgs, FindClipsObs),
    ToolName.subtitle_search: (SubtitleSearchArgs, SubtitleSearchObs),
    ToolName.transcribe: (TranscribeArgs, TranscribeObs),
    ToolName.character_presence: (CharacterPresenceArgs, CharacterPresenceObs),
    ToolName.vqa: (VqaArgs, VqaObs),
}


# --- provenance / trail records ----------------------------------------------

class ObsMeta(BaseModel):
    """Grounding provenance stamped onto every observation.

    ``granularity`` is the tier the *arm asked for* (part of the arm id and the
    cache key); ``source`` names what actually answered — ``script-scenes``,
    ``captions-10s``, ``vlm:<model>``, ``srt-bm25`` — so a fast tier that falls
    through to the regular realization is still attributable. Gold observations
    read the screenplay, so a gold-tier run is the oracle setting, not a
    measurement of watching the film; ``lfvqa eval`` refuses such trails.
    """
    granularity: Literal["gold", "regular", "fast"]
    source: str = ""       # what answered: artifact or model behind the call
    model: str = ""        # model id when a model was in the loop
    truncated: bool = False


class Step(BaseModel):
    """One node of a trail: a thought, a tool call, and its observation.

    ``error`` is set when the call failed; in that case ``tool`` still holds the
    *attempted* tool name (``ToolName.invalid`` if the name was not a real tool)
    so the trail and its metrics stay honest.
    """
    step: int
    #: the short prose summary the model wrote alongside the call. REPLAYED into
    #: later turns, so it is capped.
    thought: str = ""
    #: the model's native chain of thought for this turn. RECORDED for analysis
    #: only, never replayed into later turns:
    #: feeding a model its own prior raw CoT as assistant content is a
    #: distribution the base model never saw.
    reasoning: str = ""
    tool: ToolName
    args: Dict[str, Any] = Field(default_factory=dict)
    # Raw observation dict (already validated against the tool's *Obs model).
    observation: Dict[str, Any] = Field(default_factory=dict)
    meta: Optional[ObsMeta] = None
    error: Optional[str] = None


class QAExample(BaseModel):
    """One (question, answer, trail) record — the unit of the dataset."""
    id: str
    film_id: str
    q_type: str = ""
    question: str
    # ``gold_answer`` on dataset records; ``answer`` on agent runs.
    gold_answer: Optional[str] = None
    answer: Optional[str] = None
    trail: List[Step] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def final_answer(self) -> str:
        return self.answer or self.gold_answer or ""


class Rollout(BaseModel):
    """An agent run over one question: the trail plus bookkeeping."""
    example_id: str
    film_id: str
    question: str
    answer: str = ""
    trail: List[Step] = Field(default_factory=list)
    # n tool calls actually executed, stop reason, token counts, wall time, etc.
    stats: Dict[str, Any] = Field(default_factory=dict)

    def to_example(self, q_type: str = "") -> QAExample:
        return QAExample(
            id=self.example_id,
            film_id=self.film_id,
            q_type=q_type,
            question=self.question,
            answer=self.answer,
            trail=self.trail,
            metadata={"rollout": True, **self.stats},
        )
