"""Pydantic schemas for the character-belief pipeline — the shared contract.

These are the data shapes every stage produces and consumes, and — crucially —
the shapes BOTH backends fill. The OpenAI backend returns schema-valid JSON
directly (structured output); the Qwen backend prompts in natural language,
regex-parses the prose, and assembles the SAME objects. So every downstream
stage reads identical JSON regardless of which model produced it.

  Pass 1   `Scene` / `CanonicalEvent` / `CanonicalTimeline`
  Pass 2a  `FirstOrderUpdate` / `FirstOrderTimeline`
  Pass 2b  `MetaBelief` / `MetaBeliefUpdate` / `MetaBeliefTimeline`

Empty strings / empty lists stand in for missing optional fields so the JSON
schema sent to OpenAI can stay strict (no nullable types — see
`lfvqa.common.openai.responses.enforce_additional_properties`).
"""

from pydantic import BaseModel, Field
from typing import Literal
from enum import Enum


# ---------- Enums ----------

class Presence(str, Enum):
    ON_SCREEN = "on_screen"
    OFFSCREEN_AWARE = "offscreen_aware"
    OFFSCREEN_UNAWARE = "offscreen_unaware"
    ABSENT_UNMENTIONED = "absent_unmentioned"


class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class MetaBeliefType(str, Enum):
    FIRST_ORDER_ABOUT_D = "first_order_about_d"      # c thinks d believes p about the world
    ABOUT_SELF = "about_self"                         # c thinks d believes p about c
    ABOUT_THIRD_PARTY = "about_third_party"           # c thinks d believes p about e


class Salience(str, Enum):
    """Pass 0 roster classification — decides who gets a belief timeline.

    Derived ONLY from the upstream character description (a structural/identity
    signal); never used as belief content. Only ``character`` and the named
    ``collective`` get timelines; ``background`` / ``non_agent`` are dropped.
    """
    CHARACTER = "character"        # a real named individual mind
    COLLECTIVE = "collective"      # a named group acting with one will (TWINS, a search party)
    BACKGROUND = "background"      # crowd / extras with no individual mind (CROWD, PATRONS, BAND)
    NON_AGENT = "non_agent"        # not a mind at all (PIANO, BANJO, a VOICE)


class MetaBeliefSource(str, Enum):
    SHARED_WITNESSING = "shared_witnessing"
    OBSERVED_D_TOLD = "observed_d_told"
    OBSERVED_D_BEHAVIOR = "observed_d_behavior"
    C_TOLD_D = "c_told_d"
    D_ABSENCE = "d_absence"
    SHARED_PRIOR_CONTEXT = "shared_prior_context"


# ---------- Pass 1: Canonical events ----------

class CanonicalEvent(BaseModel):
    event_id: str = Field(description="Stable ID, format e_{scene}_{n}, e.g. e_042_1")
    description: str = Field(description="Atomic event in one sentence, character-agnostic")
    participants: list[str] = Field(description="Character IDs who act in or are acted upon in this event")
    witnesses: list[str] = Field(description="Character IDs who directly perceive this event")
    recap_grounded: bool = Field(description="Whether this event appears in the recap summary")


class Scene(BaseModel):
    scene_id: str = Field(description="Format s_{n:03d}, e.g. s_042")
    location: str
    summary: str = Field(description="One-sentence neutral scene summary")
    characters_present: list[str]
    canonical_events: list[CanonicalEvent]


class CanonicalTimeline(BaseModel):
    film_title: str
    character_roster: list[str] = Field(description="All named characters with stable IDs")
    scenes: list[Scene]
    recap_events_unlocated: list[str] = Field(
        description="Events mentioned in recap that could not be placed in any scene"
    )


# ---------- Pass 2a: First-order beliefs ----------

class Inference(BaseModel):
    claim: str
    basis: list[str] = Field(description="event_ids, scene_ids, or prior belief references")
    confidence: Confidence


class ToldProposition(BaseModel):
    proposition: str = Field(description="Claim conveyed, not the utterance")
    source_character: str
    scene_id: str
    believed_by_c: bool = Field(description="Does c accept the proposition as true?")


class Revision(BaseModel):
    prior_belief: str = Field(description="The belief being revised, verbatim from an earlier scene")
    revised_to: str = Field(description="What c now believes instead")
    trigger_event_ids: list[str]


class FirstOrderUpdate(BaseModel):
    scene_id: str
    presence: Presence
    witnessed_event_ids: list[str]
    told: list[ToldProposition]
    inferred: list[Inference]
    false_beliefs_held: list[str] = Field(
        description="Beliefs c holds in this scene that are factually wrong per canonical events"
    )
    revisions: list[Revision] = Field(
        description="Explicit corrections to prior beliefs triggered this scene"
    )
    emotional_state: str = Field(description="Brief phrase, c's disposition at scene end")


class BeliefCheckpoint(BaseModel):
    """A consolidated snapshot of c's belief state, produced by the Pass 2a v5
    consolidation ("GC") call to bound prompt growth. From this scene on, the belief
    state rendered into later scenes is this snapshot plus the updates AFTER
    ``scene_id`` — not the full per-scene log. The trigger is deterministic and the
    call is cached, so a resumed run reproduces the same checkpoints."""
    scene_id: str = Field(description="Consolidation applied to the state entering this scene")
    beliefs: list[str]
    false_beliefs: list[str] = Field(default_factory=list)
    emotional_state: str = Field(default="", description="Carried emotion at the checkpoint")


class FirstOrderTimeline(BaseModel):
    character_id: str
    initial_beliefs: list[str] = Field(description="What c believes before scene 1")
    updates: list[FirstOrderUpdate]
    checkpoints: list[BeliefCheckpoint] = Field(
        default_factory=list,
        description="v5 consolidation snapshots (bounded belief state); empty for v4")


# ---------- Pass 2b: Meta-beliefs ----------

class MetaBelief(BaseModel):
    about: str = Field(description="Character ID whose mind c is modeling")
    claim: str = Field(description="What c believes about d's mental state")
    type: MetaBeliefType
    source: MetaBeliefSource
    basis: list[str] = Field(description="event_ids, scene_ids, or belief references grounding this")
    confidence: Confidence


class MetaBeliefUpdate(BaseModel):
    scene_id: str
    new_or_changed: list[MetaBelief] = Field(
        description="Only meta-beliefs added or changed this scene. Empty list if none."
    )


class MetaBeliefTimeline(BaseModel):
    character_id: str
    target_set: list[str] = Field(description="Characters c has reason to model")
    updates: list[MetaBeliefUpdate]


# ---------- Pass 0: Roster (who gets a belief timeline) ----------

class RosterEntry(BaseModel):
    canonical_name: str = Field(description="Canonical character id (from coref).")
    aliases: list[str] = Field(default_factory=list,
                               description="All raw names that resolve to this entry.")
    salience: Salience = Field(description="Classification deciding inclusion; see Salience.")
    is_collective: bool = Field(default=False,
                                description="True for a named group modeled as one agent.")
    review_flag: str = Field(
        default="",
        description="Non-empty when an identity decision was low-confidence and needs "
                    "human review (the reason). Processing proceeds regardless.")


class Roster(BaseModel):
    """Pass 0 output: the canonical, salience-filtered roster for a film.

    ``kept_names`` (a convenience) is the subset of entries with salience
    ``character`` or ``collective`` — exactly the ids Pass 2a/2b iterate over.
    """
    film_title: str
    entries: list[RosterEntry]

    @property
    def kept_names(self) -> list[str]:
        return [e.canonical_name for e in self.entries
                if e.salience in (Salience.CHARACTER, Salience.COLLECTIVE)]
