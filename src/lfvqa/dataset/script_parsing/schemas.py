"""Pydantic schemas for the script-parsing pipeline.

`PageParse` / `ParsedScene` / `ParsedEvent` are the per-page output of step 1
(the LLM receives one PDF page at a time). `Scene` and `Screenplay` are the
flat per-screenplay shapes produced by step 2 (continuation merge) and consumed
by every later step.

Empty strings stand in for missing optional fields so the JSON schema sent to
OpenAI can stay strict (no nullable types).
"""

from typing import Literal

from pydantic import BaseModel, Field


class ParsedEvent(BaseModel):
    type: Literal["direction", "dialogue"] = Field(
        description="'direction' for action/scene description, 'dialogue' for spoken lines"
    )
    character: str = Field(
        default="",
        description="Speaker for dialogue events (canonical screenplay form, "
                    "e.g. 'JOHN'). Empty string for direction events.",
    )
    parenthetical: str = Field(
        default="",
        description="Parenthetical stage direction attached to a dialogue line "
                    "(e.g. 'whispering'). Empty string when none or for direction.",
    )
    text: str = Field(
        description="Dialogue text or action description, verbatim from the page "
                    "(line breaks normalised to spaces)."
    )


class ParsedScene(BaseModel):
    is_continuation_from_prev_page: bool = Field(
        description="True if this scene began on an earlier page and continues here. "
                    "Only the FIRST scene on the page can be a continuation."
    )
    heading: str = Field(
        default="",
        description="The scene slugline as it appears on the page "
                    "(e.g. 'INT. KITCHEN - DAY'). Empty string when "
                    "is_continuation_from_prev_page is true and no slugline appears."
    )
    location: str = Field(
        default="",
        description="Location component of the slugline (e.g. 'KITCHEN'). "
                    "Empty when unknown."
    )
    time_of_day: str = Field(
        default="",
        description="Time-of-day component of the slugline (e.g. 'DAY', 'NIGHT', "
                    "'CONTINUOUS'). Empty when unknown."
    )
    characters: list[str] = Field(
        description="All characters appearing in or referenced by this scene's "
                    "portion on this page (speakers and named participants in "
                    "action). Use the canonical screenplay form."
    )
    events: list[ParsedEvent] = Field(
        description="Direction and dialogue events in the order they appear on "
                    "the page. Dialogue events keep their parenthetical, if any."
    )


class PageParse(BaseModel):
    page_number: int = Field(
        description="1-indexed page number this parse describes."
    )
    scenes: list[ParsedScene] = Field(
        description="All scenes that begin or continue on this page, in reading order."
    )


# ──────────────────── Step 2+ shapes (post continuation-merge) ────────────────────

class Scene(BaseModel):
    """A flat, screenplay-level scene — what step 2 emits per merged scene.

    Differs from `ParsedScene` by:
      - dropping `is_continuation_from_prev_page` (no longer meaningful once
        continuations have been stitched together)
      - adding `scene_number` (1-indexed within the script)
      - adding `page_numbers` (every page this scene's content came from, in order)
      - adding `summary` (filled in by step 3; empty until then)
    """

    scene_number: int = Field(
        description="1-indexed scene number within the screenplay."
    )
    heading: str = Field(
        default="",
        description="The scene slugline (e.g. 'INT. KITCHEN - DAY')."
    )
    location: str = Field(default="")
    time_of_day: str = Field(default="")
    page_numbers: list[int] = Field(
        description="All PDF page numbers that contributed content to this scene."
    )
    characters: list[str] = Field(
        description="Deduped union of characters from every page-portion of the scene."
    )
    events: list[ParsedEvent] = Field(
        description="Direction and dialogue events in screenplay order, "
                    "concatenated across continuation pages."
    )
    summary: str = Field(
        default="",
        description="One-paragraph scene summary. Empty until step 3 runs."
    )


class Screenplay(BaseModel):
    """Top-level screenplay JSON — the artifact every post-step-2 stage reads.

    Step 2 produces this shape; step 3 fills in `summary` on each scene; step 4
    rewrites `characters` and dialogue cues using canonical names.
    """

    script_id: str
    total_pages: int
    total_scenes: int
    scenes: list[Scene]


# ──────────────────── Step 3 LLM-output schema ────────────────────

class SceneSummary(BaseModel):
    summary: str = Field(
        description="2-4 sentence summary of what happens in this scene: who is "
                    "present, what they do, and what changes or is revealed. "
                    "Based only on this scene (no surrounding context)."
    )


# ──────────────────── Step 4 coreference schemas ────────────────────

class CharacterDescription(BaseModel):
    character_name: str
    description: str = Field(description="2-4 sentence description of who this character is and what they do in the film")


class CharacterDescriptionList(BaseModel):
    characters: list[CharacterDescription]


class CharacterGroup(BaseModel):
    canonical_name: str = Field(
        description="The single best canonical name for this character"
    )
    aliases: list[str] = Field(
        description="All raw names from the input that refer to this character, including the canonical form"
    )


class CoreferenceResult(BaseModel):
    character_groups: list[CharacterGroup] = Field(
        description="Each group is one unique character/entity. Every input name must appear in exactly one group."
    )
