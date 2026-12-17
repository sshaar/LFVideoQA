"""What an *arm* of the baseline is, and which arms the matrix contains.

One place, because the baseline's whole job is to be run many ways over the same
films and compared, and every stage has to agree on what "the same way" means.
Before this module the axes were loose keyword arguments threaded through five
call sites, and they had already drifted: the Batch-API path built its cache keys
without the identity tier, so a hosted answerer could only ever answer the
``none`` arm — every other tier silently replayed ``none``'s answers.

The axes
--------
**source** — what the transcript is *made of*. The headline ablation:

``srt``
    The film's own subtitles, nothing else. No VLM, no GPU, no identity. What a
    plain speech transcript gets you, and the honest floor for anything that
    claims to need vision.
``srt-speaker``
    The same lines with the speaker resolved by the subtitle-to-screenplay
    alignment. Isolates one variable: does knowing *who is speaking* carry the
    benchmark? An upper bound, not a fair arm — it reads the screenplay.
``vlm``
    Segment captions from a vision-language model. What the film *looks* like,
    with no access to speech.
``vlm+srt`` / ``vlm+srt-speaker``
    Captions with the subtitle lines interleaved verbatim beneath each segment,
    unattributed and attributed. A caption summarising a line destroys the
    propositional content the rubrics test ("promises violent retaliation" became
    "mentions telling others to call her"), so the lines are carried through
    word for word rather than through the captioner.

**identity** (``vlm`` sources only) — what the captioner is told about *who* is on
screen. See ``captions.identity``: ``none``, ``free``, ``roster``, ``faces``,
``dialogue``, ``speakers``.

**strategy**, **mode**, **captioner**, **answerer** — as before.

A source that carries no VLM has no captioner, mode or identity, and its arm id
says so by omitting them rather than by spelling a placeholder.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

from . import models

#: What the transcript is made of. Ordered floor-first, which is also the order
#: they should be read in a results table — except ``script``, which is the
#: CEILING and sits beside the floor only because neither needs a GPU.
SOURCES = ("srt", "srt-speaker", "script", "script-summary",
           "vlm", "vlm+srt", "vlm+srt-speaker")

#: Sources that need captions, and therefore a captioner, a mode and a GPU.
VLM_SOURCES = tuple(s for s in SOURCES if s.startswith("vlm"))

#: Sources that read the screenplay. Recorded because it is the one thing a model
#: watching the film could not have, so these are upper bounds and must be
#: reported as such rather than ranked beside the fair arms.
#:
#: ``srt-speaker`` and ``vlm+srt-speaker`` take only the resolved speaker labels
#: from it. ``script`` reads the whole document, which makes it the strongest
#: upper bound in the matrix and a different kind of measurement: every question
#: in this corpus was written from the screenplay, so an arm that answers from
#: the screenplay is being asked to recover an answer from the document the
#: answer came out of. That is a diagnostic of the QUESTIONS, not of perception.
#: ``script-summary`` is that same document compressed to one paragraph per
#: scene. The pair is a single-axis ablation — identical scaffolding, full text
#: against summary — and it asks on the screenplay side the question the caption
#: ladder asks on the video side: how much of what these questions test survives
#: summarisation.
SCRIPT_SOURCES = ("srt-speaker", "script", "script-summary", "vlm+srt-speaker")

#: Closed-book sources: the answerer is given the film's TITLE and year and
#: nothing from the film itself. They sit below the floor, and they are kept out
#: of ``SOURCES`` on purpose so that the matrix slices, the sweep's discovery
#: loop and the compare viewer — all of which iterate ``SOURCES`` — behave
#: exactly as they did before these arms existed.
#:
#: ``title``
#:     Title + year + question. Measures what the reader's pretraining alone
#:     recovers: the closed-book baseline.
#: ``title-summary``
#:     The same model first writes a plot summary of the film from title + year
#:     alone, then answers each question grounded ONLY in that summary. A
#:     film-memorisation probe: how much of what the questions test the model can
#:     reproduce about the film unprompted. See ``lfvqa.baselines.textqa.closedbook``.
#:
#: ``question``
#:     The question and nothing else — not even the title. The floor under
#:     ``title``: what the question's own wording lets a model guess. The film's
#:     contribution to the ``title`` score is ``title`` minus this arm, so
#:     ``title`` must never be read as a memorisation figure on its own.
#:
#: None needs captions, video, subtitles or a screenplay, so the VLM axes
#: (strategy, mode, captioner, identity) are pinned to fixed values for them —
#: see ``Arm.__post_init__``.
CLOSED_BOOK_SOURCES = ("title", "title-summary", "question")

#: Every source an Arm may carry. What validation and the CLIs accept.
ALL_SOURCES = SOURCES + CLOSED_BOOK_SOURCES


def _slug(name: Optional[str]) -> str:
    return models.artifact_slug(name) if name else "-"


@dataclass(frozen=True)
class Arm:
    """One fully specified baseline run: a transcript recipe plus a reader."""

    source: str = "vlm"
    answerer: str = models.DEFAULT_OPENAI_ANSWERER
    #: VLM sources only. Left at their defaults for srt sources, where they have
    #: no meaning and do not appear in the arm id.
    strategy: str = "uniform"
    mode: str = "video"
    captioner: str = models.DEFAULT_CAPTIONER
    identity: str = "none"

    def __post_init__(self) -> None:
        if self.source not in ALL_SOURCES:
            raise ValueError(f"unknown source {self.source!r}; "
                             f"expected one of {', '.join(ALL_SOURCES)}")
        if self.source in CLOSED_BOOK_SOURCES:
            # Neutralise the axes that have no meaning without a film to look
            # at, so a stray --identity/--caption-model can neither change the
            # arm id nor make it look as if it read captions or the screenplay.
            # The captioner is pinned to the answerer: nothing is captioned, and
            # this keeps it a valid registry key for code that resolves it.
            object.__setattr__(self, "strategy", "uniform")
            object.__setattr__(self, "mode", "video")
            object.__setattr__(self, "identity", "none")
            object.__setattr__(self, "captioner", self.answerer)

    @property
    def closed_book(self) -> bool:
        """Title-only and question-only arms: no transcript of the film at all."""
        return self.source in CLOSED_BOOK_SOURCES

    # -- what this arm needs ------------------------------------------------- #

    @property
    def needs_vlm(self) -> bool:
        """Does producing this arm's transcript require a served model?"""
        return self.source in VLM_SOURCES

    @property
    def needs_speakers(self) -> bool:
        """Does it read the screenplay-resolved speaker labels?"""
        return self.source in SCRIPT_SOURCES or self.identity == "speakers"

    @property
    def reads_script(self) -> bool:
        """True for arms that are upper bounds rather than fair comparisons."""
        return self.needs_speakers or self.identity in ("dialogue", "speakers")

    # -- names --------------------------------------------------------------- #

    @property
    def transcript_id(self) -> str:
        """Names the transcript, with no reader in it.

        Two arms that differ only in answerer share one transcript, and the
        cross-answerer ablation depends on that being addressable on its own.
        """
        if not self.needs_vlm:
            return self.source
        return (f"{self.source}.{self.strategy}.{self.mode}"
                f".{_slug(self.captioner)}.{self.identity}")

    @property
    def id(self) -> str:
        """Directory name for this arm's answers and grades."""
        return f"{self.transcript_id}.{_slug(self.answerer)}"

    def __str__(self) -> str:
        return self.id

    # -- the cache tag ------------------------------------------------------- #

    def cache_tag(self) -> str:
        """The arm's identity inside an answer cache key.

        Every axis, so two arms answering the same question never share an
        entry — otherwise the second replays the first and the "comparison" is
        between a run and itself. This is the string the old code assembled by
        concatenating ``+identity`` and ``+verbatim`` onto the captioner name,
        which is why the batch path (which did not do the concatenation) built
        different keys from the sync path for every tier above ``none``.

        The answerer is canonicalised through ``artifact_slug`` — the *checkpoint*
        — and not through ``slug``, which slugs whatever string it was handed.
        The two agree for Qwen and disagree for InternVL and Keye, so
        ``--answer-model internvl3.5-8b`` and
        ``--answer-model OpenGVLab/InternVL3_5-8B`` used to produce ONE arm
        directory and TWO cache namespaces: the second spelling silently
        recomputed every answer and overwrote the first's file. Same fix, same
        reason, as ``_slug`` on the captioner side — an alias is our shorthand,
        the checkpoint is what actually answered.
        """
        return f"{_slug(self.answerer)}:{self.transcript_id}"

    def with_answerer(self, answerer: str) -> "Arm":
        return replace(self, answerer=answerer)


def transcript_arms(arms: Iterable[Arm]) -> List[Arm]:
    """One representative arm per distinct transcript, in a stable order.

    The captioning stages are per *transcript*; only answering is per arm. A
    sweep that iterates arms instead would caption the same film once per
    answerer.
    """
    seen: dict = {}
    for arm in arms:
        seen.setdefault(arm.transcript_id, arm)
    return [seen[k] for k in sorted(seen)]


# --------------------------------------------------------------------------- #
# The matrix.
#
# A full cross product is not the experiment. 5 sources x 6 identity tiers x 13
# captioners x 14 answerers x 5 films is nonsense arithmetic — it would spend
# months of A100 time to vary things nobody asked about together. The matrix is
# deliberately a set of SLICES through the cross product, each holding everything
# fixed but one axis, which is what makes a difference in the number attributable
# to that axis.
# --------------------------------------------------------------------------- #

#: The captioner every non-captioner slice is measured with. Strong, video-capable
#: and already in the local weights cache, so the slices that are not *about* the
#: captioner do not wait on a download.
PRIMARY_CAPTIONER = "qwen3.6-27b"

#: The identity tier every non-identity slice is measured at. ``faces`` is the
#: strongest tier a model that only watches the film could have (``dialogue`` and
#: ``speakers`` read the screenplay), so it is the right constant for a fair
#: captioner comparison.
PRIMARY_IDENTITY = "faces"

#: The reader every non-answerer slice is measured with: the transcript's own
#: captioner. Answering with the model that wrote the description is the arm that
#: needs no second server, and it is the one an open-source-only setup would run.
SELF_ANSWERER = "self"


def captioner_slice(captioners: Sequence[str], *,
                    identity: str = PRIMARY_IDENTITY,
                    answerer: str = SELF_ANSWERER) -> List[Arm]:
    """Vary the captioner, hold everything else. "Which VLM describes a film best?"

    ``mode`` follows each model's capability rather than being chosen: vLLM drops
    a modality the model has no encoder for, so sending video to an image-only
    checkpoint produces captions of nothing at all.
    """
    out = []
    for key in captioners:
        spec = models.resolve(key)
        out.append(Arm(source="vlm", captioner=key, identity=identity,
                       mode="video" if spec.video else "keyframes",
                       answerer=key if answerer == SELF_ANSWERER else answerer))
    return out


def identity_slice(tiers: Sequence[str], *, captioner: str = PRIMARY_CAPTIONER,
                   answerer: str = SELF_ANSWERER) -> List[Arm]:
    """Vary what the captioner knows about who is on screen. The ladder."""
    spec = models.resolve(captioner)
    return [Arm(source="vlm", captioner=captioner, identity=tier,
                mode="video" if spec.video else "keyframes",
                answerer=captioner if answerer == SELF_ANSWERER else answerer)
            for tier in tiers]


def source_slice(sources: Sequence[str] = SOURCES, *,
                 captioner: str = PRIMARY_CAPTIONER,
                 identity: str = PRIMARY_IDENTITY,
                 answerer: str = SELF_ANSWERER) -> List[Arm]:
    """Vary what the transcript is made of. The headline ablation."""
    spec = models.resolve(captioner)
    ans = captioner if answerer == SELF_ANSWERER else answerer
    return [Arm(source=src, captioner=captioner, identity=identity,
                mode="video" if spec.video else "keyframes", answerer=ans)
            for src in sources]


def answerer_slice(answerers: Sequence[str], *, base: Optional[Arm] = None
                   ) -> List[Arm]:
    """Vary the reader over ONE transcript. "How much of the gap is the reader?"

    The cheapest slice in the matrix and the most diagnostic: the transcripts
    already exist, so it costs answering alone, and it separates "the description
    is poor" from "the model reading it is poor". A baseline reported without it
    cannot tell those apart.
    """
    base = base or Arm(source="vlm", captioner=PRIMARY_CAPTIONER,
                       identity=PRIMARY_IDENTITY)
    return [base.with_answerer(a) for a in answerers]


def dedupe(arms: Iterable[Arm]) -> List[Arm]:
    """Distinct arms, in first-seen order. Slices overlap at their pivots."""
    seen: dict = {}
    for arm in arms:
        seen.setdefault(arm.id, arm)
    return list(seen.values())


def describe(arms: Sequence[Arm]) -> str:
    """The matrix as a table, for ``--list``/``--dry-run``."""
    rows = [f"{'arm':<62} {'gpu':>3}  reads",
            "-" * 78]
    for arm in arms:
        gpu = models.resolve(arm.captioner).min_gpus if arm.needs_vlm else 0
        reads = "script" if arm.reads_script else "film"
        rows.append(f"{arm.id:<62} {gpu:>3}  {reads}")
    return "\n".join(rows)
