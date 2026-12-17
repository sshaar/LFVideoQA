"""The record types the baseline passes between its stages.

Timestamps are **seconds from the start of the film**, as floats — the same unit
the QA anchors use (``lfvqa.dataset.qa`` writes ``t_start`` / ``t_end`` from the
subtitle-aligned index), so a caption and a question can be compared directly
without a conversion step. Getting this wrong is the one error that silently
produces a plausible but unanswerable transcript.

Every record carries the axes of the experiment that produced it — segmentation
strategy, input mode, model. The baseline exists to compare those, so a record
that does not say which arm it came from is unusable, and putting them in the
filename alone means a merged file loses them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator, List, Literal, Optional

from pydantic import BaseModel, Field

#: How a film was cut up.
#:
#: ``scenedetect``  content-aware shot boundaries (PySceneDetect). Segments follow
#:                  the edit, so each one is a single continuous view — but their
#:                  count and length are entirely film-dependent.
#: ``uniform``      fixed-length windows. Ignores the edit completely, which is
#:                  the point: it is the control that shows whether shot-awareness
#:                  buys anything, and it costs a predictable number of calls.
Strategy = Literal["scenedetect", "uniform"]

#: What the captioner is shown for each segment.
#:
#: ``video``      the actual clip. Needs a video-capable VLM, and is the honest
#:                version — motion, continuity and who-moves-where survive.
#: ``keyframes``  N stills sampled from the segment, for image-only models.
InputMode = Literal["video", "keyframes"]


class Segment(BaseModel):
    """One span of film: a detected shot, or a fixed window."""

    segment_id: str = Field(description="Zero-padded so lexical order is temporal: 'seg_00042'.")
    index: int = Field(description="0-based position in the film.")
    t_start: float = Field(description="Seconds from the start of the film.")
    t_end: float
    strategy: Strategy
    keyframes: List[float] = Field(
        default_factory=list,
        description="Timestamps sampled from within this segment. Populated by "
                    "`media --mode keyframes`; empty in video mode.")
    clip: Optional[str] = Field(
        default=None,
        description="Path to this segment's extracted clip, relative to the "
                    "film's media dir. Populated by `media --mode video`.")

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


class Caption(BaseModel):
    """What the captioner said about one segment."""

    segment_id: str
    t_start: float
    t_end: float
    text: str = Field(description="Free-text description of the segment.")
    model: str = Field(description="Model id that produced it — provenance, and why "
                                   "two models' captions can share a directory.")
    strategy: Strategy
    mode: InputMode
    #: Filled only when the captioner was shown the subtitle line(s) overlapping
    #: the segment. Recorded because a caption written with dialogue in view is a
    #: different artifact, and the comparison is only fair if you know which.
    dialogue: Optional[str] = None


class TranscriptSegment(BaseModel):
    """One line of the flat transcript the text-QA stage reads."""

    t_start: float
    t_end: float
    text: str


class BaselineAnswer(BaseModel):
    """One question answered from a transcript, with the arm that produced it."""

    film_id: str
    q_type: Optional[str] = None
    draft_index: Optional[int] = None
    question: str
    answer: str
    #: Every axis of the arm. `score` groups by this, and a stray record from
    #: another arm in the same file would otherwise be invisible.
    strategy: Strategy
    mode: InputMode
    caption_model: str
    answer_model: str
    #: What the transcript was made of, and what the captioner was told about who
    #: was on screen — see lfvqa.baselines.arms. Defaulted so records written before
    #: these axes existed still parse; a record without them came from the plain
    #: caption arm, which is what the defaults say.
    source: str = "vlm"
    identity: str = "none"
    #: How the transcript was fitted into the answering model's context.
    #: "full" | "chunked:<n>" — see `textqa.run`. Recorded because it changes
    #: what the score means, and a silently truncated run is indistinguishable
    #: from a weak baseline otherwise.
    context_strategy: str = "full"
    transcript_chars: int = 0
    #: Full-film baseline only. What the model actually watched — frame rate,
    #: frame height and EVS pruning rate, e.g. "1fps.288p.evs75". Recorded
    #: because it is the axis that arm carries instead of a captioner, and a
    #: number without it cannot be placed against another full-film number.
    reel: Optional[str] = None
    #: Visual tokens that reel cost, after pruning. The full-film equivalent of
    #: transcript_chars: it says how much of the film actually reached the model.
    visual_tokens: int = 0


# --------------------------------------------------------------------------- #
# JSONL I/O
#
# Every stage streams: a feature is tens of thousands of segments, and holding
# them all in memory to write one array buys nothing. JSONL also makes a killed
# job resumable — callers read back the ids already on disk.
# --------------------------------------------------------------------------- #

def write_jsonl(path: Path, records: Iterable[BaseModel]) -> int:
    """Write records one per line, creating parent dirs. Returns the count.

    **Atomic: a process-unique temp file, then a rename.** Writing in place with
    ``"w"`` truncates the file first, so any concurrent reader sees an empty or
    half-written one — and every reader here is ``read_jsonl``, which skips a
    malformed line rather than raising. The failure is therefore silent and looks
    exactly like a short run: a captioning pass that read the segments file mid-
    rewrite captions the segments it happened to see and reports that count as
    though it were the film.

    That is not hypothetical for this pipeline. Two captioner lanes run
    concurrently against one segments tree, and ``segments.media`` rewrites
    ``segments.<strategy>.jsonl`` to record what it extracted while both of them
    are reading it. ``os.replace`` is atomic within a filesystem, so a reader gets
    the whole old file or the whole new one.

    Same contract as ``qa.ids._write`` and ``selftest.apply_to_rubrics``, for the
    same reason and after the same lesson.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    n = 0
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for record in records:
                f.write(record.model_dump_json() + "\n")
                n += 1
        os.replace(tmp, path)
    except BaseException:
        # Leave no debris behind for the next run to trip over, and leave the
        # existing file untouched — a partial write must not become the record.
        tmp.unlink(missing_ok=True)
        raise
    return n


def read_jsonl(path: Path, model: type[BaseModel]) -> Iterator[BaseModel]:
    """Parse each line into ``model``. A missing file yields nothing.

    A truncated final line (a job killed mid-write) is skipped rather than
    raised: the caller's resume logic then simply recomputes that one record.
    """
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield model.model_validate_json(line)
            except (ValueError, json.JSONDecodeError):
                continue
