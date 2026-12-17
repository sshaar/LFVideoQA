"""The text-QA prompts, the cache keys, and the context plan.

One module so the three ways of answering — hosted sync, hosted batch, local
vLLM — build byte-identical prompts and address the same cache entries. If each
built its own, the batch path would quietly stop being the cheap version of the
sync path and start being a different experiment.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Optional

from pydantic import BaseModel, Field

from .. import models

#: Bumped when any prompt below changes. Part of every cache key.
#:
#: v2 (2026-07-29): `question_id` was `film|q_type|draft_index`, which is a
#: BUCKET, not an id — 699 corpus questions collapsed into 211 of them, so 488
#: (70%) of every arm's answers were the cached answer to a *different* question
#: in the same bucket. The version bump is what stops those entries replaying
#: under the corrected id; without it a fixed key would still find a poisoned
#: neighbour for any question that happened to hash into an old one.
PROMPT_VERSION = "v2"

#: The baseline's whole claim is "no tools, no video, just this text". Saying so
#: also stops the model answering from its own memory of the film, which for a
#: well-known title is a real and easy-to-miss leak — the score would then be
#: measuring pretraining, not the transcript.
SYSTEM = (
    "You answer questions about a film using ONLY the shot-by-shot description "
    "below. It is the complete record available to you: there is no video, no "
    "script and no subtitles. If the description does not settle the question, "
    "say what it does and does not show rather than filling the gap from prior "
    "knowledge of this film. Write 120-220 words of plain prose, no headings."
)

#: Used when the transcript had to be chunked: each chunk is read for what it
#: contributes, and a second call writes the answer from those notes.
SYSTEM_EXTRACT = (
    "You are reading one excerpt of a shot-by-shot description of a film, to "
    "answer a question about it. List only what THIS excerpt shows that bears on "
    "the question, each with its timecode. If it shows nothing relevant, reply "
    "exactly: NOTHING RELEVANT. Do not answer the question yet, and do not use "
    "prior knowledge of the film."
)

SYSTEM_SYNTHESIZE = (
    "You answer a question about a film from notes taken across its shot-by-shot "
    "description. The notes are the complete record available to you. If they do "
    "not settle the question, say what they do and do not show rather than "
    "filling the gap from prior knowledge. Write 120-220 words of plain prose, "
    "no headings."
)


class AnswerOut(BaseModel):
    """Structured output, so the hosted path returns prose and nothing else."""

    answer: str = Field(description="120-220 words of plain prose answering the question.")


class NotesOut(BaseModel):
    notes: str = Field(description="Relevant moments with timecodes, or NOTHING RELEVANT.")


@dataclass(frozen=True)
class ContextPlan:
    """How one film's transcript is fitted into one model's context.

    ``label`` goes into the answer record. A run that silently truncated is
    indistinguishable from a weak baseline once the number is written down, so
    the fitting strategy travels with the result.
    """

    chunks: List[str]
    label: str          # "full" | "chunked:<n>"

    @property
    def chunked(self) -> bool:
        return len(self.chunks) > 1


#: Tokens held back from the context window for the system prompt, the question,
#: the answer, and tokenizer disagreement. Being wrong in this direction costs a
#: little redundancy; being wrong the other way costs a 400 mid-run.
RESERVE_TOKENS = 8_000


def _estimate_tokens(text: str) -> int:
    from lfvqa.common.openai.batch import count_tokens

    return count_tokens(text)


def plan_context(transcript: str, model: str, *,
                 reserve: int = RESERVE_TOKENS,
                 budget: Optional[int] = None) -> ContextPlan:
    """Split ``transcript`` into as few pieces as fit ``model``'s context.

    A feature's transcript is large — roughly 15k segments at ~30 tokens each is
    ~450k tokens, past every current context window. The options are a
    long-context model, or map-reduce. Truncating to the first N tokens is the
    one thing not to do: it makes every third-act question unanswerable in a way
    the score cannot distinguish from the baseline being weak.

    ``budget`` overrides the model's window outright, in tokens. Two uses: cap
    the spend on a long-context model (input tokens dominate this stage's bill),
    and force the map-reduce path on a film that would otherwise fit, to compare
    the two on the same questions.

    Splits on line boundaries, so a transcript line (one timecoded segment) is
    never cut in half.
    """
    budget = budget if budget is not None else max(
        models.context_window(model) - reserve, 4_000)
    total = _estimate_tokens(transcript)
    if total <= budget:
        return ContextPlan(chunks=[transcript], label="full")

    lines = transcript.splitlines()
    chunks: List[str] = []
    current: List[str] = []
    current_tokens = 0
    for line in lines:
        line_tokens = _estimate_tokens(line) + 1
        if current and current_tokens + line_tokens > budget:
            chunks.append("\n".join(current))
            current, current_tokens = [], 0
        current.append(line)
        current_tokens += line_tokens
    if current:
        chunks.append("\n".join(current))
    return ContextPlan(chunks=chunks, label=f"chunked:{len(chunks)}")


def build_answer_prompt(question: str, transcript: str) -> tuple:
    """(system, user) for the single-call case."""
    return SYSTEM, f"FILM DESCRIPTION:\n{transcript}\n\nQUESTION:\n{question}"


def build_extract_prompt(question: str, chunk: str) -> tuple:
    """(system, user) for one chunk of a chunked run."""
    return SYSTEM_EXTRACT, f"EXCERPT:\n{chunk}\n\nQUESTION:\n{question}"


def build_synthesize_prompt(question: str, notes: List[str]) -> tuple:
    """(system, user) for the reduce call of a chunked run."""
    body = "\n\n".join(n for n in notes if n and "NOTHING RELEVANT" not in n)
    return SYSTEM_SYNTHESIZE, f"NOTES:\n{body or '(none)'}\n\nQUESTION:\n{question}"


def answer_key(question_id: str, arm_tag: str) -> str:
    """Cache key for a single-call answer.

    ``arm_tag`` is ``Arm.cache_tag()`` — every axis of the arm in one string. Two
    arms answering the same question must not share an entry, or the second
    replays the first and the "comparison" is between a run and itself.

    The tag arrives pre-assembled rather than as keyword arguments precisely
    because it used to be assembled per call site, and the sync path and the
    Batch-API path assembled it differently: the batch path never appended the
    identity tier, so every hosted arm above ``none`` addressed ``none``'s keys.
    One string built in one place cannot drift that way.
    """
    return f"[baseline-textqa-{PROMPT_VERSION}]:[{arm_tag}]:[{question_id}]"


def extract_key(question_id: str, chunk_index: int, arm_tag: str) -> str:
    return f"{answer_key(question_id, arm_tag)}:[chunk={chunk_index}]"


def synthesize_key(question_id: str, n_chunks: int, arm_tag: str) -> str:
    return f"{answer_key(question_id, arm_tag)}:[reduce={n_chunks}]"


def question_id(record: dict) -> str:
    """Stable, collision-free id for one question.

    **The question text is the only unique identifier**, and this is the second
    place in the baseline to learn it the hard way. ``q_type`` is a *type* (Q1-Q8,
    N1-N3) and ``draft_index`` is its position within a draft, so
    ``film|q_type|draft_index`` is a bucket holding up to eleven distinct
    questions: 699 corpus questions collapse into 211 buckets, 70% of them
    sharing.

    Because this id is the answer cache key, sharing meant the second question in
    a bucket was never asked — it replayed the first one's answer, about a
    different scene, and was then graded against its own rubric. It scores ~0
    without ever raising, so it reads as a weak baseline rather than a broken
    join. Every arm measured before this fix measured that.

    Normalised for whitespace and case only, matching ``score.rubric_key``, so a
    question that round-tripped through a different writer still lands on the
    same id. The digest is *appended* to the readable part rather than replacing
    it, so a cache key is still greppable by film and question type.
    """
    text = " ".join(str(record.get("question") or "").split()).lower()
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return (f"{record.get('film_id')}|{record.get('q_type')}|"
            f"{record.get('draft_index')}|{digest}")
