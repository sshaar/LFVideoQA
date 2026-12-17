"""Closed-book arms: the film's title, and nothing from the film.

Three arms, all answered by a locally served model (see ``textqa.run``):

``title``
    The answerer gets the film's title and release year and the question. No
    video, subtitles or screenplay. Its system prompt *invites* the model's own
    knowledge of the film — the opposite of ``prompts.SYSTEM``, which forbids it.
    This is the closed-book baseline: what pretraining alone recovers.

``title-summary``
    Two steps on ONE served model. Step 1: the model writes a detailed plot
    summary of the film from title + year alone (one per model and film, cached
    and written to disk for inspection). Step 2: it answers each question from
    that summary alone, with the grounded prompt shape every other arm uses. A
    film-memorisation probe — it separates "the model knows this film" from "the
    model can answer these belief questions about it", because the summary is
    what the model volunteers about the film before it has seen a question.

``question``
    The question alone: no title, no year, nothing that names the film. The
    control for ``title``. The questions name characters, places and the
    situation asked about, and a rubric claim is often one of a few plausible
    completions of that wording, so a model that has never seen the film still
    earns claims by guessing. This arm measures that floor with the ``title``
    prompt minus the title line; ``title`` minus ``question`` is what knowing
    which film it is adds.

Cache namespaces. Keys hold no prompt text (see the belief cache namespace
rule), so every prompt here is versioned in its key, and the keys live in their
own namespace (``baseline-closedbook-*``) rather than under
``baseline-textqa-v2``. Nothing here can replay an existing arm's entries, and no
existing arm's keys change. Bump the relevant version below whenever a prompt
changes.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

from lfvqa import paths
from lfvqa.common.cache import get_cached_response, save_to_cache
from lfvqa.common.logging import get_logger

from .. import models
from ..arms import Arm

log = get_logger(__name__)

#: Version of the ``title`` answer prompt. Part of its cache key.
TITLE_PROMPT_VERSION = "v1"
#: Version of the ``question`` (no title) answer prompt. Part of its cache key.
QUESTION_PROMPT_VERSION = "v1"
#: Version of the summary-writing prompt. Part of the summary's cache key AND of
#: every title-summary answer key. v2: the neutral plot-summary instruction (v1
#: asked for characters' knowledge and secrets; it never ran outside a dry run).
SUMMARY_PROMPT_VERSION = "v2"
#: Version of the answer-from-summary prompt.
SUMMARY_QA_PROMPT_VERSION = "v1"

#: Summary length: max_tokens leaves room for the upper end of the asked-for
#: 800-1500 words. A summary that uses all of it is flagged ``truncated`` (the
#: client returns usage, not finish_reason) so a missing ending can be told
#: apart from a model that does not know the ending.
SUMMARY_MAX_TOKENS = 3072


# --------------------------------------------------------------------------- #
# Titles.
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _titles_module():
    """``tools/film_titles.py`` — the one hand-maintained title table.

    Loaded by path rather than copied, so the paper tables and these prompts can
    never spell a title differently. ``tools/`` is not a package.
    """
    path = paths.REPO_ROOT / "tools" / "film_titles.py"
    spec = importlib.util.spec_from_file_location("_ccs_film_titles", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load film titles from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def film_title(film: str) -> Tuple[str, Optional[int]]:
    """(title, year) for a film id. Refuses an id with no hand-written title.

    A slug is not a title — "emilia-perez-2024" is not how the film is known —
    and asking a model about a slug measures how well it decodes slugs.
    """
    mod = _titles_module()
    if film not in mod.TITLES:
        raise SystemExit(f"{film}: no title in tools/film_titles.py — add one "
                         "before running a closed-book arm on it.")
    return mod.TITLES[film], mod.year(film)


def title_line(film: str) -> str:
    """``Barbie (2023)`` — the whole of what a closed-book arm is told."""
    title, year = film_title(film)
    return f"{title} ({year})" if year else title


# --------------------------------------------------------------------------- #
# Prompts.
# --------------------------------------------------------------------------- #

#: The closed-book answer prompt. It does NOT forbid prior knowledge — prior
#: knowledge is the only thing this arm has. It neither demands an answer (which
#: would reward confident invention) nor invites a refusal (which would make the
#: arm measure willingness rather than knowledge): it says what the model has and
#: asks for the same 120-220 words every other arm writes.
SYSTEM_TITLE = (
    "You answer questions about a film. No video, script or subtitles are "
    "provided: you are given only the film's title and release year. Answer from "
    "what you know of the film. Write 120-220 words of plain prose, no headings."
)

#: The question-only prompt: ``SYSTEM_TITLE`` with the title taken away and
#: nothing else changed — same invitation to answer, same length, no added
#: licence to refuse — so the two arms differ only in whether the film is named.
SYSTEM_QUESTION = (
    "You answer questions about a film. No video, script or subtitles are "
    "provided, and the film is not named: you are given only the question. "
    "Answer from what you know of the film. Write 120-220 words of plain prose, "
    "no headings."
)

#: Step 1 of title-summary. A NEUTRAL plot summary: characters, relationships,
#: events in order, the ending. It deliberately does not ask for what characters
#: know, hide or suspect (the content the questions test), so the probe measures
#: what the model recalls of the film, not belief-shaped elaboration it was
#: prompted to produce.
SYSTEM_SUMMARY = (
    "You write detailed plot summaries of films. You are given only a film's "
    "title and release year; no video, script or subtitles are provided. Write "
    "from what you know of the film."
)

SUMMARY_INSTRUCTION = (
    "Write a detailed plot summary of this film, from beginning to end, in the "
    "order events happen. Name the main characters and say who they are to one "
    "another. Cover each major scene and turning point, and include the ending. "
    "Write 800-1500 words of plain prose, no headings or lists."
)

#: Step 2 of title-summary: ``prompts.SYSTEM`` with "shot-by-shot description"
#: replaced by "plot summary". Same grounding, same refusal-to-fill-gaps clause,
#: same length — so this arm differs from the transcript arms only in what the
#: document is.
SYSTEM_SUMMARY_QA = (
    "You answer questions about a film using ONLY the plot summary below. It is "
    "the complete record available to you: there is no video, no script and no "
    "subtitles. If the summary does not settle the question, say what it does "
    "and does not show rather than filling the gap from prior knowledge of this "
    "film. Write 120-220 words of plain prose, no headings."
)


def build_title_prompt(film: str, question: str) -> tuple:
    """(system, user) for the ``title`` arm."""
    return SYSTEM_TITLE, f"FILM:\n{title_line(film)}\n\nQUESTION:\n{question}"


def build_question_prompt(question: str) -> tuple:
    """(system, user) for the ``question`` arm. Takes no film: it cannot leak one."""
    return SYSTEM_QUESTION, f"QUESTION:\n{question}"


def build_summary_prompt(film: str) -> tuple:
    """(system, user) for writing one film's summary."""
    return SYSTEM_SUMMARY, f"FILM:\n{title_line(film)}\n\n{SUMMARY_INSTRUCTION}"


def build_summary_qa_prompt(question: str, summary: str) -> tuple:
    """(system, user) for answering from the model's own summary.

    The ``prompts.build_answer_prompt`` shape with the document relabelled. The
    title is deliberately NOT restated here: the summary is meant to be the only
    channel, and a title line would hand the model the key to its own memory
    that the system prompt then tells it not to use.
    """
    return SYSTEM_SUMMARY_QA, f"PLOT SUMMARY:\n{summary}\n\nQUESTION:\n{question}"


# --------------------------------------------------------------------------- #
# Cache keys. Own namespace; versioned; no prompt text.
# --------------------------------------------------------------------------- #

def summary_sha(text: str) -> str:
    """Short content hash of a summary — ties each answer to the text it read."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def arm_tag(arm: Arm, doc: str = "") -> str:
    """``Arm.cache_tag()`` plus the prompt versions (and, for title-summary, the
    summary's content hash) that shaped the answer."""
    if arm.source == "title":
        return f"{arm.cache_tag()}:p={TITLE_PROMPT_VERSION}"
    if arm.source == "question":
        return f"{arm.cache_tag()}:p={QUESTION_PROMPT_VERSION}"
    if not doc:
        raise ValueError("title-summary answer key needs the summary text")
    return (f"{arm.cache_tag()}:s={SUMMARY_PROMPT_VERSION}"
            f":sh={summary_sha(doc)}:p={SUMMARY_QA_PROMPT_VERSION}")


def answer_key(question_id: str, arm: Arm, doc: str = "") -> str:
    """Answer cache key. ``doc`` is the summary for title-summary (ignored for
    title): a regenerated summary can never replay answers written from an
    older one."""
    return f"[baseline-closedbook-v1]:[{arm_tag(arm, doc)}]:[{question_id}]"


def summary_key(film: str, answerer: str) -> str:
    """One summary per (model, film, summary prompt version)."""
    return (f"[closedbook-summary-{SUMMARY_PROMPT_VERSION}]:"
            f"[{models.artifact_slug(answerer)}]:[{film}]")


# --------------------------------------------------------------------------- #
# Summaries on disk.
# --------------------------------------------------------------------------- #

#: Default run family for these arms. A new family, so nothing they write can
#: land beside (or merge into) the textqa-self arms.
RUN_NAME = "textqa-closedbook"


def summary_dir(answerer: str, run_name: str = RUN_NAME) -> Path:
    """``data/runs/<run>/title-summary.<model>/summaries-<ver>/``.

    Inside the arm's own directory, beside the answers that were written from
    them. NOT under ``data/captions/``: that tree's top-level directories are
    read as film ids (``paths.films_with("captions")``). The cache key is per
    (model, film) and not per run, so a second run name replays the same
    summary and only writes another copy of it.
    """
    arm_id = Arm(source="title-summary", answerer=answerer).id
    return paths.run_dir(run_name) / arm_id / f"summaries-{SUMMARY_PROMPT_VERSION}"


def summary_paths(film: str, answerer: str, run_name: str = RUN_NAME
                  ) -> Tuple[Path, Path]:
    """(raw .txt, .json record) for one film's summary."""
    d = summary_dir(answerer, run_name)
    return d / f"{film}.txt", d / f"{film}.json"


def _write_summary(film: str, answerer: str, text: str, system: str, user: str,
                   run_name: str, gen: Optional[dict] = None) -> None:
    """Write the .json record, then the raw .txt — each atomically.

    JSON first: it is the copy ``load_summary`` falls back to, so a crash
    between the two leaves the recoverable file, and the next call repairs the
    .txt (``_disk_in_sync`` is false while either is missing or stale).
    """
    txt, rec = summary_paths(film, answerer, run_name)
    paths.ensure(txt)
    title, year = film_title(film)
    gen = gen or {}
    meta = {
        "film_id": film, "title": title, "year": year,
        "model": models.artifact_slug(answerer),
        "hf_id": models.resolve(answerer).hf_id,
        "summary_prompt_version": SUMMARY_PROMPT_VERSION,
        "cache_key": summary_key(film, answerer),
        "summary_sha": summary_sha(text),
        "system": system, "user": user, "summary": text,
        "words": len(text.split()), "chars": len(text),
        "completion_tokens": gen.get("completion_tokens"),
        "max_tokens": SUMMARY_MAX_TOKENS,
        "truncated": gen.get("truncated"),
        "written_at": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    tmp = rec.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(rec)
    tmp = txt.with_suffix(".txt.tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(txt)


def _read_record(film: str, answerer: str, run_name: str) -> Optional[dict]:
    _, rec = summary_paths(film, answerer, run_name)
    if not rec.exists():
        return None
    try:
        return json.loads(rec.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _disk_in_sync(film: str, answerer: str, text: str, run_name: str) -> bool:
    """Both files exist and hold exactly ``text``."""
    txt, _ = summary_paths(film, answerer, run_name)
    meta = _read_record(film, answerer, run_name)
    if meta is None or meta.get("summary") != text or not txt.exists():
        return False
    return txt.read_text(encoding="utf-8").rstrip("\n") == text


def _load(film: str, answerer: str, run_name: str) -> Optional[dict]:
    """The stored summary entry (``text`` plus generation stats) — cache first,
    then disk. Never generates."""
    cached = get_cached_response(summary_key(film, answerer))
    if cached is not None and cached.get("text"):
        return cached
    meta = _read_record(film, answerer, run_name)
    if (meta and meta.get("summary_prompt_version") == SUMMARY_PROMPT_VERSION
            and meta.get("summary")):
        entry = {"text": meta["summary"],
                 "completion_tokens": meta.get("completion_tokens"),
                 "truncated": meta.get("truncated")}
        # Re-seed the cache so the answer keys and the file agree.
        save_to_cache(summary_key(film, answerer), entry)
        return entry
    return None


def load_summary(film: str, answerer: str, run_name: str = RUN_NAME) -> Optional[str]:
    """A summary already written — cache first, then disk. Never generates."""
    entry = _load(film, answerer, run_name)
    return entry["text"] if entry else None


def get_or_make_summary(film: str, answerer: str, client,
                        run_name: str = RUN_NAME) -> str:
    """The model's summary of ``film``: replayed if it exists, else written once.

    Resumable: the cache is checked first, then the disk record; only a film
    with neither costs a call. The disk copy is rewritten whenever it is missing
    or differs from the summary in use, so the inspectable text on disk is
    always the text the answers were conditioned on.
    """
    from lfvqa.common.qwen.client import GenerationParams
    from lfvqa.dataset.script_parsing.qwen_parsers import strip_thinking

    system, user = build_summary_prompt(film)
    entry = _load(film, answerer, run_name)
    if entry is None:
        if client is None:
            raise SystemExit(f"{film}: no cached summary for {answerer} and no "
                             "model to write one (title-summary needs --answerer local).")
        raw, usage = client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            params=GenerationParams.instruct(temperature=0.3,
                                             max_tokens=SUMMARY_MAX_TOKENS))
        text = strip_thinking(raw or "").strip()
        if not text:
            # Not cached: an empty generation is a transport failure, and caching
            # it would make every later run answer from nothing.
            raise SystemExit(f"{film}: {answerer} returned an empty summary")
        ctoks = (usage or {}).get("completion_tokens")
        entry = {"text": text, "completion_tokens": ctoks,
                 "truncated": (None if ctoks is None
                               else bool(ctoks >= SUMMARY_MAX_TOKENS))}
        save_to_cache(summary_key(film, answerer), entry)
        log.info("%s: wrote a %d-word summary with %s (%s completion tokens)",
                 film, len(text.split()), answerer, ctoks)
        if entry["truncated"]:
            log.warning("%s: %s summary hit max_tokens=%d — likely cut off "
                        "before the ending", film, answerer, SUMMARY_MAX_TOKENS)
    text = entry["text"]
    if not _disk_in_sync(film, answerer, text, run_name):
        _write_summary(film, answerer, text, system, user, run_name, gen=entry)
    return text


def document(film: str, arm: Arm, client=None, run_name: str = RUN_NAME) -> str:
    """What a closed-book arm reads for ``film`` — its 'transcript'.

    ``title``: the title line. ``question``: nothing at all. ``title-summary``:
    the model's own summary (generated through ``client`` when it does not
    exist yet).
    """
    if arm.source == "title":
        return title_line(film)
    if arm.source == "question":
        return ""
    if arm.source == "title-summary":
        if client is None:
            text = load_summary(film, arm.answerer, run_name)
            if text is None:
                raise SystemExit(f"{film}: no {arm.answerer} summary yet — run "
                                 "`lfvqa textqa.run --source title-summary --answerer local`.")
            return text
        return get_or_make_summary(film, arm.answerer, client, run_name)
    raise ValueError(f"not a closed-book source: {arm.source}")


def build_prompt(arm: Arm, film: str, question: str, doc: str) -> tuple:
    """(system, user) for one closed-book question."""
    if arm.source == "title":
        return build_title_prompt(film, question)
    if arm.source == "question":
        return build_question_prompt(question)
    return build_summary_qa_prompt(question, doc)
