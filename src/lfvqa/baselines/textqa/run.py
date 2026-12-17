"""Stage B5 — answer the belief questions from one arm's transcript alone.

    # the subtitle floor — no VLM, no GPU, nothing to serve first:
    lfvqa textqa.run --source srt --answerer local --answer-model qwen3.6-27b

    # captions, with the identity ladder:
    lfvqa textqa.run --source vlm --identity identify --answerer local

    # hosted answerer, via the Batch API (half price) — see textqa.batch:
    lfvqa textqa.batch create && lfvqa textqa.batch check --wait
    lfvqa textqa.batch download && lfvqa textqa.batch process
    lfvqa textqa.run                                # replays from cache, $0

Writes ``data/runs/baseline-textqa/<arm>/answers.jsonl``. ``<arm>`` names every
axis — see ``lfvqa.baselines.arms``, which is where an arm is defined and the only
place that knows how one is spelled.

Grade the result with ``lfvqa textqa.score``, which uses the dataset's own rubrics
so the number is comparable to the agent's.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa import paths
from lfvqa.common.cache import get_cached_response, save_to_cache
from lfvqa.common.concurrency import parallel_map
from lfvqa.common.logging import get_logger, setup_logging

from .. import models
from ..arms import ALL_SOURCES, Arm
from ..captions.identity import TIERS
from ..schemas import BaselineAnswer, read_jsonl, write_jsonl
from ..segments.detect import STRATEGIES
from ..segments.media import MODES
from . import closedbook, prompts, transcript

log = get_logger(__name__)

RUN_NAME = "baseline-textqa"


def out_path(arm: Arm, run_name: str = RUN_NAME) -> Path:
    return paths.run_dir(run_name) / arm.id / "answers.jsonl"


def load_questions(films: Optional[List[str]] = None, limit: int = 0,
                   src: Optional[Path] = None) -> Dict[str, List[dict]]:
    """Questions grouped by film, from the dataset stage's answers file.

    Only ``film_id``, ``q_type``, ``draft_index`` and ``question`` are read — the
    gold answer stays unread on purpose, and the scorer loads it separately.

    ``src`` overrides the file, so a baseline can be pointed at a *candidate*
    question set — an S1 drafts file, say — without that set having gold answers or
    rubrics yet. The four fields read are all present on a draft record, and the
    answer cache is keyed on the question TEXT, so a run over new questions can
    never collide with the same arm's run over the old ones.
    """
    src = Path(src) if src else paths.ANSWERS_DIR / "answers.jsonl"
    if not src.exists():
        raise SystemExit(
            f"No questions at {src}. Generate the dataset first — see docs/dataset.md.")
    by_film: Dict[str, List[dict]] = defaultdict(list)
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not (rec.get("film_id") and rec.get("question")):
                continue
            if films and rec["film_id"] not in films:
                continue
            by_film[rec["film_id"]].append(
                {k: rec.get(k) for k in ("film_id", "q_type", "draft_index", "question")})
    if limit:
        for film in by_film:
            by_film[film] = by_film[film][:limit]
    return dict(by_film)


# --------------------------------------------------------------------------- #
# The two answerers. Both go through the same prompts and the same cache keys,
# so an arm answered by one and replayed by the other is impossible.
# --------------------------------------------------------------------------- #

class NotBatchedYet(RuntimeError):
    """A hosted call has no cached result and replay-only mode forbids paying for it."""


def _call_hosted(system: str, user: str, schema, key: str, model: str,
                 replay_only: bool) -> str:
    """Hosted answerer. In replay-only mode a cache miss raises instead of billing.

    Without this guard `lfvqa textqa.run` after an unprocessed batch would silently
    re-ask every question at full price — the exact charge the Batch API path
    exists to avoid, and invisible until the invoice.
    """
    from lfvqa.common.openai.llm import ensure_client, run_pass

    ensure_client()
    if replay_only and get_cached_response(key) is None:
        raise NotBatchedYet(key)
    got = run_pass(system, user, schema, cache_key=key, model=model)
    return got.answer if hasattr(got, "answer") else got.notes


def _call_local(client, system: str, user: str, key: str) -> str:
    """Local vLLM. Caches by hand — there is no run_pass on this path."""
    from lfvqa.common.qwen.client import GenerationParams
    from lfvqa.dataset.script_parsing.qwen_parsers import strip_thinking

    cached = get_cached_response(key)
    if cached is not None:
        return cached["text"]
    text, _usage = client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        params=GenerationParams.instruct(temperature=0.3, max_tokens=1024))
    text = strip_thinking(text).strip()
    save_to_cache(key, {"text": text})
    return text


def answer_question(question: str, qid: str, plan: prompts.ContextPlan, *,
                    answerer: str, arm: Arm, client,
                    replay_only: bool = False, film: str = "") -> str:
    """Answer one question from a planned transcript.

    One call when the transcript fits; otherwise read each chunk for what it
    contributes and write the answer from those notes. Both waves are cached
    per chunk, so a killed run resumes at the chunk it reached.
    """
    tag = arm.cache_tag()

    if arm.closed_book:
        # Own prompts and own key namespace (see textqa.closedbook). The document
        # is a title line, nothing, or a ~1.5k-word summary: never chunked.
        if answerer != "local":
            raise SystemExit("closed-book arms are answered by a local model only")
        doc = plan.chunks[0]
        system, user = closedbook.build_prompt(arm, film, question, doc)
        return _call_local(client, system, user, closedbook.answer_key(qid, arm, doc))

    def call(system: str, user: str, schema, key: str) -> str:
        if answerer == "local":
            return _call_local(client, system, user, key)
        return _call_hosted(system, user, schema, key, arm.answerer, replay_only)

    if not plan.chunked:
        system, user = prompts.build_answer_prompt(question, plan.chunks[0])
        return call(system, user, prompts.AnswerOut, prompts.answer_key(qid, tag))

    notes: List[str] = []
    for i, chunk in enumerate(plan.chunks):
        system, user = prompts.build_extract_prompt(question, chunk)
        notes.append(call(system, user, prompts.NotesOut,
                          prompts.extract_key(qid, i, tag)))
    system, user = prompts.build_synthesize_prompt(question, notes)
    return call(system, user, prompts.AnswerOut,
                prompts.synthesize_key(qid, len(plan.chunks), tag))


def run_arm(films: List[str], questions: Dict[str, List[dict]], arm: Arm, *,
            run_name: str = RUN_NAME,
            answerer: str, concurrency: int, replay_only: bool = False,
            max_context: Optional[int] = None,
            base_url: Optional[str] = None) -> int:
    """Answer every question for one arm. Returns answers written."""
    client = None
    if answerer == "local":
        from lfvqa.common.qwen.client import DEFAULT_BASE_URL, VLLMClient

        client = VLLMClient(model=models.resolve(arm.answerer).hf_id,
                            base_url=base_url or DEFAULT_BASE_URL)

    records: List[BaselineAnswer] = []
    unbatched = 0

    if arm.closed_book and answerer != "local":
        raise SystemExit(f"{arm.source}: closed-book arms run only with "
                         "--answerer local (a locally served model)")
    if arm.source == "title-summary":
        # Step 1 for every film up front and in parallel — one call per film,
        # resumable from the cache — so the answer loop below only replays them.
        def summarise(film: str) -> Optional[str]:
            try:
                return closedbook.get_or_make_summary(film, arm.answerer, client,
                                                      run_name)
            except (Exception, SystemExit) as exc:   # one film must not kill the arm
                log.error("%s: summary failed: %s", film, exc)
                return None
        todo = [f for f in films if questions.get(f)]
        got = parallel_map(summarise, todo, concurrency=concurrency,
                           desc="summaries")
        log.info("summaries: %d of %d film(s) ready", sum(1 for g in got if g),
                 len(todo))

    for film in films:
        film_questions = questions.get(film, [])
        if not film_questions:
            continue
        try:
            # title-summary reads with client=None: step 1 above already wrote
            # every summary it could, so a film whose summary failed is skipped
            # here rather than retried outside any error handling.
            text = (closedbook.document(film, arm, None, run_name)
                    if arm.closed_book else transcript.build(film, arm))
        except (Exception, SystemExit) as exc:   # one film must not kill the arm
            log.warning("%s: skipped: %s", film, exc)
            continue
        plan = (prompts.ContextPlan(chunks=[text], label=arm.source)
                if arm.closed_book
                else prompts.plan_context(text, arm.answerer, budget=max_context))
        log.info("%s [%s]: %d question(s), %d char transcript, context %s",
                 film, arm.id, len(film_questions), len(text), plan.label)

        def one(rec: dict) -> Optional[BaselineAnswer]:
            nonlocal unbatched
            qid = prompts.question_id(rec)
            try:
                answer = answer_question(rec["question"], qid, plan,
                                         answerer=answerer, arm=arm,
                                         client=client, replay_only=replay_only,
                                         film=film)
            except NotBatchedYet:
                unbatched += 1
                return None
            except Exception as exc:      # one bad question must not kill the arm
                log.error("%s: %s failed: %s", film, qid, exc)
                return None
            return BaselineAnswer(
                film_id=film, q_type=rec.get("q_type"),
                draft_index=rec.get("draft_index"), question=rec["question"],
                answer=answer, strategy=arm.strategy, mode=arm.mode,
                source=arm.source, identity=arm.identity,
                # A closed-book arm read no captions; say so rather than
                # recording the default captioner as srt arms do.
                caption_model=("none" if arm.closed_book
                               else models.artifact_slug(arm.captioner)),
                answer_model=models.artifact_slug(arm.answerer),
                context_strategy=plan.label, transcript_chars=len(text))

        records += [r for r in parallel_map(one, film_questions,
                                            concurrency=concurrency,
                                            desc=f"answer {film}") if r]

    if unbatched:
        log.warning("%d question(s) had no batched result and were skipped "
                    "(run `lfvqa textqa.batch create/check/download/process`, or "
                    "pass --sync to pay full price)", unbatched)
    out = out_path(arm, run_name)

    # An arm file holds EVERY film, but a --film run only re-answers some of
    # them. Writing `records` alone would silently delete the rest — and an arm
    # that answered nothing at all (a dead endpoint, say) would truncate the
    # file to zero. So carry forward every film this run did not cover, and
    # refuse to drop a covered film's existing answers for an empty result.
    covered, answered = set(films), {r.film_id for r in records}
    existing = list(read_jsonl(out, BaselineAnswer))
    stale = covered & answered              # re-answered: the new records win
    kept = [r for r in existing if r.film_id not in stale]
    for film in sorted({r.film_id for r in existing} & covered - answered):
        log.warning("%s: this run produced no answers — kept the existing ones", film)

    n = write_jsonl(out, kept + records)
    log.info("%d answer(s) this run, %d in the arm -> %s", len(records), n, out)
    return len(records)


def add_arm_args(p: argparse.ArgumentParser) -> None:
    """The arm axes, shared by `run`, `batch` and `score` so they agree.

    One function rather than three copies because they had already drifted: the
    batch path took no ``--identity``, so it built a different cache key from the
    sync path for every tier above ``none`` and a hosted answerer could only ever
    answer the ``none`` arm.
    """
    p.add_argument("--film", nargs="+",
                   help="Film slug(s). Default: every film with questions and a transcript.")
    p.add_argument("--source", choices=ALL_SOURCES, default="vlm",
                   help="What the transcript is made of. srt/srt-speaker are the "
                        "no-vision floor and need no captions; script is the "
                        "screenplay itself — the ceiling, and the sanity check on "
                        "the questions; script-summary is that screenplay at one "
                        "paragraph per scene; vlm+srt* interleave the subtitle "
                        "lines verbatim under each caption. title (closed book: "
                        "title + year only), question (the question alone, no "
                        "title: the guessing floor under title) and "
                        "title-summary (the model answers from its own "
                        "title-only plot summary) need --answerer "
                        "local and nothing on disk but the title table.")
    p.add_argument("--identity", choices=TIERS, default="none",
                   help="Which caption identity tier to answer from. Must match "
                        "the tier the captions were written with.")
    p.add_argument("--strategy", choices=STRATEGIES, default="uniform",
                   help="Which segmentation's captions to read.")
    p.add_argument("--mode", choices=MODES, default="video",
                   help="Which captioner input mode's captions to read.")
    p.add_argument("--caption-model", default=models.DEFAULT_CAPTIONER,
                   help="Which captioner's output to read.")
    p.add_argument("--answer-model", default=None,
                   help="Answering model. Default: the hosted default, or the local "
                        "default with --answerer local.")
    p.add_argument("--limit", type=int, default=0, help="Cap questions per film (0 = all).")
    p.add_argument("--questions", type=Path, default=None, metavar="JSONL",
                   help="Answer THESE questions instead of the dataset's own "
                        "answers.jsonl. Any JSONL with film_id/q_type/draft_index/"
                        "question — an S1 drafts file works.")
    p.add_argument("--run-name", default=RUN_NAME, metavar="NAME",
                   help=f"Output goes to data/runs/<NAME>/<arm>/ (default "
                        f"{RUN_NAME}). Use a distinct name for a run over a "
                        "different question set, or its answers land beside the "
                        "old ones under the same arm id.")
    p.add_argument("--max-context", type=int, default=None, metavar="TOKENS",
                   help="Override the answering model's context budget. Forces the "
                        "map-reduce path below the model's real window — use it to "
                        "cap spend, or to compare full vs chunked on one film.")


def resolve_answer_model(args, answerer: str) -> str:
    if args.answer_model:
        return args.answer_model
    return (models.DEFAULT_LOCAL_ANSWERER if answerer == "local"
            else models.DEFAULT_OPENAI_ANSWERER)


def arm_from_args(args, answerer: str) -> Arm:
    """One Arm from the shared flags. The only place the CLI becomes an arm."""
    return Arm(source=args.source, strategy=args.strategy, mode=args.mode,
               captioner=args.caption_model, identity=args.identity,
               answerer=resolve_answer_model(args, answerer))


def candidate_films(args) -> List[str]:
    """Films to answer for.

    Defaults to films with *questions*, not films with captions: the subtitle
    sources need no captions at all, and defaulting to the captions tree made
    ``--source srt`` silently skip every film that had not been captioned yet.
    """
    if args.film:
        return list(args.film)
    src = paths.ANSWERS_DIR / "answers.jsonl"
    if not src.exists():
        return sorted(paths.films_with("captions"))
    seen = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            try:
                film = json.loads(line).get("film_id")
            except json.JSONDecodeError:
                continue
            if film and film not in seen:
                seen.append(film)
    return sorted(seen)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Answer the belief questions from one arm's transcript alone.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_arm_args(p)
    p.add_argument("--base-url", default=None,
                   help="local answerer: vLLM endpoint (env VLLM_BASE_URL). "
                        "Pointing this at a server that is not running answers "
                        "nothing, so it is worth being explicit.")
    p.add_argument("--answerer", choices=("openai", "local"), default="openai",
                   help="openai: hosted model (batch it — see `lfvqa textqa.batch`). "
                        "local: an open-source model on a vLLM endpoint.")
    p.add_argument("--sync", action="store_true",
                   help="openai answerer: call the API directly instead of replaying "
                        "the Batch API's results. Full price — small runs only.")
    p.add_argument("--concurrency", type=int, default=8, help="Questions in flight.")
    args = p.parse_args()
    setup_logging("textqa.run")

    arm = arm_from_args(args, args.answerer)
    films = candidate_films(args)
    questions = load_questions(films, args.limit, src=args.questions)
    films = [f for f in films if questions.get(f)]
    if not films:
        raise SystemExit(
            "No film has questions. Generate the dataset first — see docs/dataset.md.")

    if args.answerer == "openai" and not args.sync:
        # Replay-only: every call should be a cache hit written by `textqa.batch
        # process`. A miss here means the batch has not been processed, and the
        # sync path would silently bill full price for it.
        log.info("replaying cached Batch API results (add --sync to call the API)")

    n = run_arm(films, questions, arm, run_name=args.run_name,
                answerer=args.answerer,
                concurrency=args.concurrency, base_url=args.base_url,
                replay_only=(args.answerer == "openai" and not args.sync),
                max_context=args.max_context)
    sys.exit(0 if n else 1)


if __name__ == "__main__":
    main()
