"""What the annotate stage writes.

Two files, because two different questions are asked of one run and answering
both from one shape made an earlier version of this project worse at both. The
manifest answers "can this segment be captioned, and with which names" — the only
thing the captioner needs. The track table answers "why that name and not the
other one", which is what a precision argument is made of and what a threshold
is re-tuned against.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

#: How sure the bank is about a track. ``confirmed`` and ``provisional`` are both
#: drawn on the frame and differ only in how much evidence backed them;
#: ``ambiguous`` (two cast members within the margin) and ``unknown`` (nothing
#: cleared the threshold) are both drawn as ``Unknown N``.
IdentityStatus = Literal["confirmed", "provisional", "ambiguous", "unknown"]


class AnnotatedClip(BaseModel):
    """One segment's annotated clip, and what was drawn on it."""

    segment_id: str
    index: int = Field(description="0-based position in the film, from the segment.")
    t_start: float = Field(description="Seconds from the start of the film.")
    t_end: float
    strategy: str
    clip: Optional[str] = Field(
        default=None,
        description="Path to the annotated clip, relative to the film's "
                    "annotated dir. None when encoding failed.")
    names: List[str] = Field(
        default_factory=list,
        description="Cast names drawn on this clip, in first-appearance order. "
                    "This is the list handed to the captioner, and it is what "
                    "makes the arm's cache key — a clip drawn with different "
                    "names is a different artifact.")
    unknown_tracks: int = Field(
        default=0,
        description="Tracks drawn as 'Unknown N'. Reported because a segment "
                    "with six unknowns and no names is a coverage failure, and "
                    "an empty `names` list alone cannot tell that apart from a "
                    "segment with nobody in it.")
    shot_cuts: int = Field(
        default=0, description="Hard cuts inside the segment; every one reset every track.")
    frames: int = Field(default=0, description="Frames written to the clip.")
    duration: float = Field(default=0.0, description="Encoded seconds, for the short-clip check.")
    status: Literal["completed", "failed"] = "completed"
    error: Optional[str] = None


class TrackRow(BaseModel):
    """One tracked face in one segment, with the evidence for its name."""

    segment_id: str
    track_id: str = Field(description="Unique within the film: '<segment>_track_0003'.")
    name: str = Field(description="What was drawn — a cast name, or 'Unknown N'.")
    status: IdentityStatus
    score: float = Field(description="Mean cosine to the winning character's best template.")
    runner_up: Optional[str] = None
    runner_up_score: float = -1.0
    margin: float = Field(description="score - runner_up_score. Below the engine's "
                                      "margin the name is refused as a coin flip.")
    observations: int = Field(description="Embeddings pooled into the decision.")
    t_first: float
    t_last: float
    frames: int = Field(description="Frames this track was drawn on, inside the segment.")
