"""The records the spine writes, and the one every consumer already reads.

``Identified`` is unchanged from the retired ``captions.identify`` stage, field
for field, and that is deliberate: the captioner and the agent's film index both
read it, and a refactor that also changed the artifact would have made every
difference in a downstream number ambiguous between "the new recogniser is
better" and "the file means something else now". The new information the spine
has — how sure it was, how big the face was, which cluster the name came from —
is in *added* optional fields, so an old reader keeps working and a new one can
ask.

``Appearance`` is the genuinely new artifact: one row per person per segment,
carrying the geometry that per-segment name lists threw away. It is what lets
``identify_speaker`` rank the faces in a crowded window by how much of the frame
they occupy instead of refusing to answer, and what a query-time face match at a
timestamp reads.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class Identified(BaseModel):
    """Who is on screen in one segment. The artifact every consumer reads."""

    segment_id: str
    t_start: float
    t_end: float
    names: List[str] = Field(
        description="Cast names found in this segment, most-visible first. Only "
                    "names the reference bank could bind; never a guess.")
    model: str = Field(description="What produced this — provenance, and why two "
                                   "recognisers can share a directory.")
    strategy: str
    mode: str
    smoothed: bool = False

    # -- added by the face spine; absent in the retired VLM tiers' files -------
    anon: List[str] = Field(
        default_factory=list,
        description="Recurring faces in this segment that the cast bank could "
                    "not name, as stable per-film ids. A person nobody can name "
                    "is still evidence that someone is there.")
    scores: List[float] = Field(
        default_factory=list,
        description="Match score of each name in `names`, in the same order.")
    visibility: List[float] = Field(
        default_factory=list,
        description="Fraction of this segment's sampled frames each name in "
                    "`names` was detected in, same order. What separates 'in the "
                    "room throughout' from 'in one shot of twelve'.")


class Appearance(BaseModel):
    """One person's presence in one segment, with geometry.

    Written per (segment, person) rather than per frame: a frame-level table for
    a corpus of ten films is tens of millions of rows to answer a question always
    asked about a span. The fields here are the aggregate a span-shaped question
    actually needs, and ``t_first``/``t_last`` keep the instant recoverable.
    """

    segment_id: str
    t_start: float
    t_end: float
    label: str = Field(description="Cast name, or the cluster's anon id.")
    named: bool = Field(description="Whether `label` is a real cast name.")
    cluster_id: int
    frames: int = Field(description="Sampled frames this person was detected in.")
    frames_total: int = Field(description="Sampled frames in the segment at all.")
    max_height: float = Field(
        description="Largest face height as a fraction of frame height, over the "
                    "segment. How close the camera got to this person — the "
                    "evidence that ranks who a moment is about.")
    mean_height: float
    t_first: float
    t_last: float

    @property
    def visibility(self) -> float:
        """Fraction of the segment's sampled frames this person was in."""
        return self.frames / max(1, self.frames_total)
