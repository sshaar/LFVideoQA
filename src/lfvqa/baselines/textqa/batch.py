"""Batch-API path for the hosted answerer — the same calls, half price.

    lfvqa textqa.batch create --film sinners-2025     # build + submit
    lfvqa textqa.batch check --wait                   # poll until done
    lfvqa textqa.batch download
    lfvqa textqa.batch process                        # write results into the cache
    lfvqa textqa.run --film sinners-2025              # replay from cache, $0

Why: nothing here is latency-sensitive — a whole corpus of questions answered
from a transcript is exactly the "latency-tolerant bulk run" the 50% discount is
for. The dataset stage already works this way (``lfvqa qa.batch``); this is the
same shape for the baseline.

How: **the cache is the interface.** This module never writes an answers file.
It collects the prompts ``textqa.run`` would have sent, submits them, and writes
each result back under the key the sync path would have used. Replaying
``lfvqa textqa.run`` then materialises the JSONL out of cache, spending nothing —
and because the prompts come from ``textqa.prompts``, the batch and sync paths
cannot drift apart.

Chunked films resolve in **two waves**: the per-chunk extracts first, then the
synthesis that reads them. ``create`` reports what it collected; collecting
nothing means everything is cached and ready to replay.

Caveat: batch spend bypasses ``lfvqa.common.telemetry`` — watch the OpenAI
dashboard, not usage.jsonl.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa import paths
from lfvqa.common.cache import get_cached_response, save_to_cache
from lfvqa.common.logging import get_logger, setup_logging
from lfvqa.common.openai import batch as ob
from lfvqa.common.openai.llm import ensure_client

from .. import models
from ..arms import Arm
from . import prompts, run, transcript

log = get_logger(__name__)

BATCH_DIR = paths.run_dir(run.RUN_NAME) / "batch"
BATCH_IDS = BATCH_DIR / "batch_ids.jsonl"
OUTPUT_DIR = BATCH_DIR / "output"

#: What one `create` may collect. A guard against a mis-scoped run submitting the
#: whole corpus by accident, not a real ceiling — raise it deliberately.
MAX_REQUESTS = 20_000


class _Unit:
    """One prompt to send: an answer, an extract, or a synthesis."""

    __slots__ = ("kind", "qid", "question", "chunk_index", "n_chunks", "payload")

    def __init__(self, kind: str, qid: str, question: str, payload: str,
                 chunk_index: int = 0, n_chunks: int = 1):
        self.kind = kind                 # "answer" | "extract" | "synthesize"
        self.qid = qid
        self.question = question
        self.payload = payload           # transcript, chunk, or joined notes
        self.chunk_index = chunk_index
        self.n_chunks = n_chunks


def _key(unit: _Unit, arm: Arm) -> str:
    tag = arm.cache_tag()
    if unit.kind == "answer":
        return prompts.answer_key(unit.qid, tag)
    if unit.kind == "extract":
        return prompts.extract_key(unit.qid, unit.chunk_index, tag)
    return prompts.synthesize_key(unit.qid, unit.n_chunks, tag)


def _request(unit: _Unit, arm: Arm) -> dict:
    """One batch line, built by the SAME prompt code the sync path uses."""
    if unit.kind == "answer":
        system, user = prompts.build_answer_prompt(unit.question, unit.payload)
        schema = prompts.AnswerOut
    elif unit.kind == "extract":
        system, user = prompts.build_extract_prompt(unit.question, unit.payload)
        schema = prompts.NotesOut
    else:
        system, user = prompts.build_synthesize_prompt(unit.question, [unit.payload])
        schema = prompts.AnswerOut
    return ob.make_batch_request(
        custom_id=_key(unit, arm), system=system, user=user, schema=schema,
        model=arm.answerer,
        # Requests sharing a film's transcript share a long opening prefix;
        # keying them together routes them to one machine and turns that prefix
        # into a cache hit rather than re-billed input tokens.
        prompt_cache_key=f"textqa-{unit.qid.split('|')[0]}",
    )


def collect(args, arm: Arm) -> List[_Unit]:
    """Every prompt not yet in the cache, in wave order.

    A synthesis whose extracts are not all cached is *not* collected: its prompt
    embeds their output, so it cannot be built until they exist. That is the
    second wave, and it is why `create` may need running twice.
    """
    films = run.candidate_films(args)
    questions = run.load_questions(films, args.limit,
                                   src=getattr(args, 'questions', None))
    units: List[_Unit] = []
    waves_pending = 0

    for film in films:
        film_questions = questions.get(film, [])
        if not film_questions:
            continue
        try:
            text = transcript.build(film, arm)
        except SystemExit as exc:
            log.warning("%s: %s", film, exc)
            continue
        plan = prompts.plan_context(text, arm.answerer,
                                    budget=getattr(args, "max_context", None))
        log.info("%s [%s]: %d question(s), context %s", film, arm.id,
                 len(film_questions), plan.label)

        for rec in film_questions:
            qid = prompts.question_id(rec)
            question = rec["question"]
            if not plan.chunked:
                units.append(_Unit("answer", qid, question, plan.chunks[0]))
                continue
            notes: List[str] = []
            missing = False
            for i, chunk in enumerate(plan.chunks):
                key = prompts.extract_key(qid, i, arm.cache_tag())
                cached = get_cached_response(key)
                if cached is None:
                    units.append(_Unit("extract", qid, question, chunk,
                                       chunk_index=i, n_chunks=len(plan.chunks)))
                    missing = True
                else:
                    notes.append(cached.get("notes", ""))
            if missing:
                waves_pending += 1
                continue
            joined = "\n\n".join(n for n in notes if n and "NOTHING RELEVANT" not in n)
            units.append(_Unit("synthesize", qid, question, joined,
                               n_chunks=len(plan.chunks)))

    if waves_pending:
        log.info("%d question(s) still need their extracts before synthesis — "
                 "run create again after process", waves_pending)
    return units


def cmd_create(args) -> int:
    arm = run.arm_from_args(args, 'openai')
    if arm.closed_book:
        raise SystemExit(f"{arm.source}: closed-book arms are answered by local "
                         "models only (`textqa.run --answerer local`), never batched.")
    units = collect(args, arm)
    if not units:
        print("Nothing to batch — every prompt is already cached. "
              "Replay with `lfvqa textqa.run`.")
        return 0
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    files = ob.build_unit_requests(
        units,
        cache_key_fn=lambda u: _key(u, arm),
        build_request_fn=lambda u: _request(u, arm),
        output_fp=BATCH_DIR / "textqa_batch.jsonl",
        timestamp=stamp,
        max_requests=MAX_REQUESTS,
    )
    if not files:
        print("Nothing to submit.")
        return 0
    if args.no_submit:
        # Reading the request file before spending is the cheapest possible check
        # that an arm is what you think it is: the prompt, the model and the
        # transcript are all right there.
        print(f"\n(--no-submit) {len(files)} batch file(s) written, nothing sent:")
        for fp in files:
            print(f"  {fp}")
        return 0
    ensure_client()
    # Submit one file at a time and stop at the first failure. The files are
    # already on disk and submitted ids are already recorded in BATCH_IDS, so a
    # failure here loses no work — but re-running `create` before `process` would
    # re-collect and RE-SUBMIT the ones that did go through, since a submitted
    # request is not cached until its result comes back. Say so, loudly.
    submitted = 0
    for fp in files:
        try:
            ob.submit_batch(fp, BATCH_IDS)
        except Exception as exc:
            print(f"\nSubmission failed on {fp.name}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            print(f"  {submitted} of {len(files)} file(s) were submitted.", file=sys.stderr)
            print(f"  The request files are written and nothing is lost. Fix the cause, "
                  f"then submit the rest by hand rather than re-running `create` — "
                  f"a re-run would duplicate the {submitted} already sent.", file=sys.stderr)
            return 1
        submitted += 1
    print(f"\nSubmitted {submitted} batch file(s). Next: `lfvqa textqa.batch check --wait`")
    return 0


def cmd_check(args) -> int:
    ensure_client()
    if not BATCH_IDS.exists():
        print(f"No batches submitted yet ({BATCH_IDS} is missing).")
        return 1
    import json

    while True:
        pending = 0
        for line in BATCH_IDS.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            state, _retried = ob.check_and_retry_batch(
                rec["id"], rec.get("input_file_id"),
                batch_ids_path=BATCH_IDS, retry=args.retry)
            print(f"  {rec['id']}  {state}")
            if state not in ("completed", "failed", "cancelled", "expired"):
                pending += 1
        if not (args.wait and pending):
            return 0
        print(f"  {pending} pending; sleeping {args.interval}s")
        time.sleep(args.interval)


def cmd_download(args) -> int:
    ensure_client()
    if not BATCH_IDS.exists():
        print(f"No batches submitted yet ({BATCH_IDS} is missing).")
        return 1
    import json

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    got = 0
    for line in BATCH_IDS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out = OUTPUT_DIR / f"batch-{rec['id']}.jsonl"
        if out.exists() and not args.force:
            continue
        if ob.download_batch_output(rec["id"], OUTPUT_DIR, force=args.force):
            got += 1
    print(f"Downloaded {got} new output file(s) -> {OUTPUT_DIR}")
    return 0


def cmd_process(args) -> int:
    """Write every batch result into the cache under the sync path's key.

    The custom_id IS the cache key (see `_request`), so this is a direct
    transfer with no join table to get wrong.
    """
    if not OUTPUT_DIR.is_dir():
        print(f"Nothing downloaded yet ({OUTPUT_DIR} is missing).")
        return 1
    written = skipped = 0
    for out in sorted(OUTPUT_DIR.glob("batch-*.jsonl")):
        for custom_id, payload in ob.load_batch_output(out).items():
            if get_cached_response(custom_id) is not None and not args.force:
                skipped += 1
                continue
            save_to_cache(custom_id, payload)
            written += 1
    print(f"Cached {written} result(s)"
          + (f", {skipped} already present" if skipped else ""))
    print("Next: `lfvqa textqa.run` to materialize answers.jsonl from cache ($0).")
    return 0


def main() -> None:
    p = argparse.ArgumentParser(
        description="Answer the baseline's questions through the OpenAI Batch API.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    create = sub.add_parser("create", help="Collect uncached prompts and submit them.")
    run.add_arm_args(create)
    create.add_argument("--no-submit", action="store_true",
                        help="Write the batch request file but do not send it.")
    create.set_defaults(fn=cmd_create)

    check = sub.add_parser("check", help="Poll batch status.")
    check.add_argument("--wait", action="store_true", help="Block until all finish.")
    check.add_argument("--interval", type=int, default=120, help="Seconds between polls.")
    check.add_argument("--retry", action="store_true",
                       help="Resubmit any batch that failed or expired.")
    check.set_defaults(fn=cmd_check)

    download = sub.add_parser("download", help="Fetch completed batch outputs.")
    download.add_argument("--force", action="store_true", help="Re-download existing files.")
    download.set_defaults(fn=cmd_download)

    process = sub.add_parser("process", help="Write batch results into the response cache.")
    process.add_argument("--force", action="store_true", help="Overwrite cached entries.")
    process.set_defaults(fn=cmd_process)

    args = p.parse_args()
    setup_logging("textqa.batch")
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
