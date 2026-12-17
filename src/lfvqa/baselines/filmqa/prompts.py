"""The full-film prompts, the cache keys, and the one ordering rule that matters.

**Everything constant comes before anything per-question.** The film, then the
subtitles, then the question — in that order, always.

This is not a style preference. vLLM reuses a cached KV prefix only up to the
first token that differs between two requests, so putting the question above the
subtitles would move the divergence point to the top of the prompt and every one
of a film's ~70 questions would prefill the whole two-hour film again. The
ordering is worth roughly a factor of seventy on this stage, and it is invisible
in the output: a run with the parts in the wrong order returns the same answers,
just after a day instead of an hour. ``run`` asserts the invariant rather than
trusting this docstring.
"""

from __future__ import annotations

import hashlib
from typing import Optional

#: Bumped when any prompt below changes. Part of every cache key.
PROMPT_VERSION = "v1"

#: The realism principle this project holds everywhere: the model gets the film
#: and nothing else. Naming it in the prompt also suppresses answering from
#: pretraining, which for a released feature film is a real leak — the score
#: would otherwise be measuring how well-known the title is.
SYSTEM = (
    "You are watching a complete feature film. Answer questions about it using "
    "ONLY what the film itself shows and, where provided, its subtitles. You have "
    "no screenplay, no plot summary and no critical writing about it. If the film "
    "does not settle the question, say what it does and does not show rather than "
    "filling the gap from prior knowledge of this title. Write 120-220 words of "
    "plain prose, no headings."
)

SYSTEM_SILENT = (
    "You are watching a complete feature film with no sound. Answer questions "
    "about it using ONLY what is visible on screen. You have no dialogue, no "
    "screenplay, no plot summary and no critical writing about it. If the images "
    "do not settle the question, say what they do and do not show rather than "
    "filling the gap from prior knowledge of this title. Write 120-220 words of "
    "plain prose, no headings."
)

#: Introduces the subtitle block. Constant, so it stays inside the shared prefix.
SUBTITLE_HEADER = (
    "The film's subtitles follow, with timecodes. They are the spoken dialogue "
    "only: they do not say who is speaking, and they describe nothing that is not "
    "said aloud. Read them alongside what you see.\n\n"
)

#: Introduces the question. Also constant — the divergence point is the question
#: text itself, which is as late in the prompt as it can be.
QUESTION_HEADER = "\n\nQuestion about the film above:\n"


def system_prompt(subtitles: bool) -> str:
    return SYSTEM if subtitles else SYSTEM_SILENT


def shared_text(subtitle_block: Optional[str]) -> str:
    """The part of the user text that every question for one film shares.

    Empty for a silent arm. Returned separately from the question so ``run`` can
    assert that the prompt it is about to send really does start with it.
    """
    if not subtitle_block:
        return ""
    return SUBTITLE_HEADER + subtitle_block.strip()


def user_text(subtitle_block: Optional[str], question: str) -> str:
    """Shared part first, question last. See the module docstring."""
    return shared_text(subtitle_block) + QUESTION_HEADER + question.strip()


def question_id(rec: dict) -> str:
    """A stable id for one question.

    Hashed from the question TEXT, not from ``(film, q_type, draft_index)``. That
    triple is a bucket, not an id — the text baseline discovered it was collapsing
    699 questions into 211 cache entries, so 70% of every arm's answers were the
    cached answer to a different question. The text cannot collide that way.
    """
    digest = hashlib.sha1(rec["question"].strip().encode("utf-8")).hexdigest()[:12]
    return f"{rec.get('film_id')}|{rec.get('q_type')}|{rec.get('draft_index')}|{digest}"


def answer_key(qid: str, tag: str) -> str:
    return f"[filmqa-{PROMPT_VERSION}]:[{tag}]:[{qid}]"
