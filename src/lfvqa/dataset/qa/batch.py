"""Batch-API path for the prompting stages S1–S3b — the same calls, half price.

    python -m lfvqa.dataset.qa.batch create --stage s1 --sample 400        # build + submit
    python -m lfvqa.dataset.qa.batch create --stage s2                     # everything pending
    python -m lfvqa.dataset.qa.batch check                                 # poll, --retry to resubmit
    python -m lfvqa.dataset.qa.batch download
    python -m lfvqa.dataset.qa.batch process
    # then replay the ordinary stage command — every call is a cache hit, $0:
    python -m lfvqa.dataset.qa.draft --sample 400 --max-calls 400

Why this exists: the sync path pays standard-tier prices call by call. The Batch
API is 50% off with a 24h window, and nothing in S1–S3b is latency-sensitive —
these stages are exactly the "latency-tolerant bulk run" the discount is for.
(S4 cannot batch: an agent turn depends on the previous tool result.)

How it works — the cache is the interface. Every stage call is already cached
by ``lfvqa.common.cache``, so this module never touches the stage outputs at all:

  1. ``create`` runs the REAL stage functions with ``run_pass`` swapped for a
     collector twin (build_prompt_traces' cache-only twin, pointed forward):
     a cache hit returns normally and the stage logic keeps going; a miss
     records the exact (system, user, schema, key) and aborts that unit. The
     collected requests are submitted as one Batch job. Because it is the
     stage's own code building every prompt, batch and sync requests cannot
     drift apart.
  2. ``process`` writes each result back into the cache under the key the
     sync path would have used (same model namespace, same effort suffix
     rules — the twin captures both at collect time, which matters because
     selftest runs UN-namespaced while S1–S3 namespace by model).
  3. Replaying the normal stage command materializes the JSONLs from cache —
     record assembly, dedupe, flags, gates all run unchanged, spending $0.

Chained calls resolve in waves. S3's P5b prompt embeds P5's output and P6
embeds P5b's, so round 1 collects P5 (+P5b/P6 for questions whose earlier
calls are already cached), and each create→process cycle unlocks the next
wave; ``create`` reports what it collected, and collecting nothing means the
stage is fully cached and ready to replay. k>1 S1 drafts wave the same way
(draft0 first). Expect 1 round for S1/S2/S3b and up to 3 for S3.

Caveats: batch spend bypasses ``lfvqa.common.telemetry`` (watch the OpenAI dashboard,
not usage.jsonl), and a second ``create`` before ``process`` re-collects the
same misses — heed the pending-batch warning it prints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from lfvqa import paths

BATCH_DIR = paths.BATCH_DIR

#: What one create run may collect. Same "refuse rather than overspend" ethos as
#: the stages' --max-calls, sized for production sweeps rather than samples.
DEFAULT_MAX_CALLS = 5000

STAGES = ("s1", "s2", "s3", "s3b", "verify", "s2b", "cgrade", "scriptgate",
          "summarygate", "fgrade", "fgradepack")

#: requests the twin collected this run:
#: final cache key (post effort-suffix, pre namespace) -> request parts.
_COLLECTED: Dict[str, dict] = {}


class _Pending(Exception):
    """Raised by the twin on a cache miss, aborting the unit being collected."""


def _twin(system: str, user: str, schema, cache_key: str,
          model: str = "gpt-5.4-nano", images=None, effort=None, verbosity=None):
    """Stand-in for ``run_pass``: serve hits from cache, collect misses, never call."""
    from lfvqa.common.cache import get_active_model, get_cached_response
    from lfvqa.common.openai.llm import DEFAULT_EFFORT, DEFAULT_VERBOSITY

    if images:
        raise RuntimeError("batch collector does not handle image calls")
    effort = effort or DEFAULT_EFFORT
    verbosity = verbosity or DEFAULT_VERBOSITY
    # Mirror run_pass's key contract exactly: non-default settings get their own
    # namespace, and the model namespace is applied inside the cache layer.
    if effort != DEFAULT_EFFORT or verbosity != DEFAULT_VERBOSITY:
        cache_key = f"{cache_key}:[eff={effort},verb={verbosity}]"
    cached = get_cached_response(cache_key)
    if cached is not None:
        return schema.model_validate(cached)
    _COLLECTED[cache_key] = {
        "system": system, "user": user, "schema": schema, "model": model,
        "effort": effort, "verbosity": verbosity,
        "namespace_model": get_active_model(),
    }
    raise _Pending(cache_key)


def is_collecting() -> bool:
    """True inside a ``_collector`` block — a stage may then let a cache miss
    reach ``run_pass`` knowing the twin will record it rather than call out.

    Detected from the patched function, not a module flag: ``lfvqa qa.batch``
    runs this file as ``__main__`` while a stage imports it as
    ``lfvqa.dataset.qa.batch``, so a flag set here is invisible there. The
    ``llm`` module is one object for both."""
    import lfvqa.common.openai.llm as llm
    return getattr(llm.run_pass, "__name__", "") == "_twin"


def is_pending(exc: BaseException) -> bool:
    """The twin's ``_Pending`` from EITHER module instance (see is_collecting)."""
    return type(exc).__name__ in ("_Pending", "Pending")


class _collector:
    """Patch ``lfvqa.common.openai.llm.run_pass`` with the twin for the with-block.

    The stage functions import ``run_pass`` lazily inside their bodies, so
    swapping the module attribute reaches every call site. ``nested=True`` is
    for a stage that wants the twin's cache-or-raise behaviour inside its own
    replay (scriptgate's spend discipline) without resetting an outer
    collection.
    """

    def __init__(self, nested: bool = False):
        self._nested = nested

    def __enter__(self):
        import lfvqa.common.openai.llm as llm
        self._real, llm.run_pass = llm.run_pass, _twin
        if not self._nested:
            _COLLECTED.clear()
        return self

    def __exit__(self, *exc):
        import lfvqa.common.openai.llm as llm
        llm.run_pass = self._real
        return False


# --------------------------------------------------------------------------- #
# Per-stage collection — each mirrors its stage main()'s unit enumeration.
# --------------------------------------------------------------------------- #

def collect_s1(args) -> None:
    from lfvqa.dataset.qa.draft import draft, eligible_films
    from lfvqa.dataset.qa.context import packs_for
    from lfvqa.dataset.qa.pack import Q_TYPES
    from lfvqa.dataset.qa.records import load_film
    from lfvqa.dataset.qa.select import cap_cells, select
    from lfvqa.dataset.qa.timeline import load_timeline

    if not args.sample:
        raise SystemExit("--stage s1 needs --sample N (mirrors lfvqa.dataset.qa.draft)")
    films = args.film or eligible_films()
    q_types = args.q_type or list(Q_TYPES)
    pool = []
    for film_id in films:
        try:
            film, timeline = load_film(film_id), load_timeline(film_id)
        except Exception:
            continue
        if film is None:
            continue
        for q in q_types:
            pool.extend(packs_for(film, timeline, q))
    pool = cap_cells(pool, args.pool_per_cell)
    for pack in select(pool, args.sample, args.seed, mode=args.select):
        try:
            draft(pack, k=args.k, model=args.model, effort=args.effort)
        except _Pending:
            pass


def collect_s2(args) -> None:
    from lfvqa.dataset.qa.answer import ANSWER_DIR, answer_for, load_drafts

    path = ANSWER_DIR / "answers.jsonl"
    seen = {json.loads(l)["question"] for l in path.read_text().splitlines()
            if l.strip()} if path.exists() else set()
    drafts = (load_drafts(args.drafts) if getattr(args, "drafts", None)
              else load_drafts())
    for draft in drafts:
        if draft["question"] in seen:
            continue
        try:
            answer_for(draft, args.model, effort=args.effort)
        except _Pending:
            pass


def _stratified(answers: List[dict], n: int) -> List[dict]:
    """``n`` answers spread evenly over q_types, round-robin.

    A prefix of the file is not a sample: it is ordered by generation and skews
    hard by film and type. Per-type rates are the whole point of a pilot subset
    — a rate needs a comparable count in every cell.
    """
    buckets: Dict[str, List[dict]] = {}
    for a in answers:
        buckets.setdefault(a["q_type"], []).append(a)
    out, exhausted = [], False
    while len(out) < n and not exhausted:
        exhausted = True
        for q in sorted(buckets):
            if buckets[q] and len(out) < n:
                out.append(buckets[q].pop(0))
                exhausted = False
    return out


def collect_s3(args) -> None:
    from lfvqa.dataset.qa.rubric import RUBRIC_DIR, _film, basis_for, compile_rubric, load_answers

    path = RUBRIC_DIR / "rubrics.jsonl"
    seen = {json.loads(l)["question"] for l in path.read_text().splitlines()
            if l.strip()} if path.exists() else set()
    answers = load_answers()
    if args.film:
        answers = [a for a in answers if a["film_id"] in set(args.film)]
    if args.q_type:
        answers = [a for a in answers if a["q_type"] in set(args.q_type)]
    if args.sample:
        answers = _stratified(answers, args.sample)
    print(f"collecting s3 over {len(answers)} answer(s)"
          + (f" (sample of {args.sample}, stratified by q_type)" if args.sample else ""))
    for ans in answers:
        if ans["question"] in seen:
            continue
        try:
            basis = basis_for(ans["film_id"], ans["q_type"], ans["holder"],
                              ans["anchor"]["scene_id"])
            if basis is None:
                print(f"  !! basis gone for {ans['film_id']}/{ans['q_type']} — skipped")
                continue
            # Must mirror the replay's --no-propose: collecting P5b/P6 calls the
            # replay will never make just pays for results nothing reads.
            compile_rubric(ans, basis, _film(ans["film_id"]), args.model,
                           effort=args.effort,
                           propose=not getattr(args, "no_propose", False))
        except _Pending:
            pass


def collect_s3b(args) -> None:
    from lfvqa.dataset.qa.answer import ANSWER_DIR
    from lfvqa.dataset.qa.rubric import RUBRIC_DIR
    from lfvqa.dataset.qa.ids import example_id as _eid
    from lfvqa.dataset.qa.selftest import selftest_one
    from lfvqa.common.cache import set_active_model

    answers = {_eid(a): a for a in
               (json.loads(l) for l in (ANSWER_DIR / "answers.jsonl")
                .read_text().splitlines() if l.strip())}
    rubrics = {_eid(r): r for r in
               (json.loads(l) for l in (RUBRIC_DIR / "rubrics.jsonl")
                .read_text().splitlines() if l.strip())}
    # selftest_one never namespaces its keys; clear whatever a prior stage set
    # in this process so collected keys match a real selftest run's.
    set_active_model(None)
    for eid in rubrics:
        if eid not in answers:
            continue
        try:
            selftest_one(answers[eid], rubrics[eid], args.model)
        except _Pending:
            pass


def collect_verify(args) -> None:
    """Claims metric S3 (+S3b with --selftest). Chained like s3: the PJ selftest
    reads the kept claims, which exist only after the P4 results are processed —
    so a --selftest create resolves in two waves, verify first."""
    from lfvqa.dataset.qa.claims import (evidence_for, selftest_gold,
                                       verify_question)
    from lfvqa.dataset.qa.claims import load_answers as load_gold_answers
    from lfvqa import paths as _paths

    answers = load_gold_answers(getattr(args, "answers", None)
                                or _paths.ANSWERS_DIR / "answers.jsonl")
    if args.film:
        answers = [a for a in answers if a["film_id"] in set(args.film)]
    if args.sample:
        answers = answers[: args.sample]
    cache: Dict[tuple, object] = {}
    for ans in answers:
        bkey = (ans["film_id"], ans["q_type"], ans.get("holder"),
                (ans.get("anchor") or {}).get("scene_id"))
        if bkey not in cache:
            cache[bkey] = evidence_for(ans)
        evidence = cache[bkey]
        if evidence is None:
            continue
        try:
            rec = verify_question(ans, evidence["basis"], args.model,
                                  args.effort, scenes=evidence["scenes"])
            if getattr(args, "selftest", False) and not rec["retired"]:
                selftest_gold(rec, effort=args.effort)
        except _Pending:
            pass


def collect_s2b(args) -> None:
    """Claims metric S2b: prose repair for prose_stale records, then the gate
    re-certifies the new prose. Two waves, like verify --selftest: the repair
    calls resolve first; once processed, a second create collects the PJ gate
    calls on the repaired golds."""
    from lfvqa.dataset.qa.claims import (evidence_for, repair_prose, selftest_gold,
                                       verify_question)
    from lfvqa.dataset.qa.claims import load_answers as load_gold_answers
    from lfvqa import paths as _paths

    answers = load_gold_answers(getattr(args, "answers", None)
                                or _paths.ANSWERS_DIR / "answers.jsonl")
    cache: Dict[tuple, object] = {}
    for ans in answers:
        bkey = (ans["film_id"], ans["q_type"], ans.get("holder"),
                (ans.get("anchor") or {}).get("scene_id"))
        if bkey not in cache:
            cache[bkey] = evidence_for(ans)
        evidence = cache[bkey]
        if evidence is None:
            continue
        try:
            rec = verify_question(ans, evidence["basis"], args.model,
                                  args.effort, scenes=evidence["scenes"])
            if rec["retired"] or not rec["prose_stale"]:
                continue
            rec["gold_answer"] = repair_prose(rec, args.model, args.effort)
            selftest_gold(rec)
        except _Pending:
            pass


def collect_cgrade(args) -> None:
    """Claims metric S6 over one arm's answers file (--grade)."""
    from lfvqa.dataset.qa.claims import _join_key, grade_answer, load_claims

    if not getattr(args, "grade", None):
        raise SystemExit("--stage cgrade needs --grade ANSWERS_JSONL")
    claims_path = getattr(args, "claims", None)
    rows = load_claims(claims_path) if claims_path else load_claims()
    by_key = {_join_key(c["film_id"], c["question"]): c
              for c in rows if not c["retired"]}
    for line in Path(args.grade).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec = by_key.get(_join_key(row.get("film_id", ""),
                                   row.get("question", "")))
        if rec is None:
            continue
        try:
            grade_answer(rec, row.get("answer", ""), args.model, args.effort)
        except _Pending:
            pass


def collect_fgrade(args) -> None:
    """Answer factuality against the whole screenplay (lfvqa.dataset.qa.factuality)
    over an answers file (--grade). One call per (question, answer text)."""
    from lfvqa.dataset.qa.claims import _join_key, load_claims
    from lfvqa.dataset.qa.factuality import core_claims, judge_answer

    if not getattr(args, "grade", None):
        raise SystemExit("--stage fgrade needs --grade ANSWERS_JSONL")
    claims_path = getattr(args, "claims", None)
    rows = load_claims(claims_path) if claims_path else load_claims()
    by_key = {_join_key(c["film_id"], c["question"]): c
              for c in rows if not c["retired"]}
    # Film order, so one film's requests (one shared screenplay prefix) sit
    # together in the batch file.
    todo = []
    for line in Path(args.grade).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec = by_key.get(_join_key(row.get("film_id", ""),
                                   row.get("question", "")))
        if rec is not None and core_claims(rec):
            todo.append((rec, row.get("answer", "")))
    todo.sort(key=lambda t: (t[0]["film_id"], t[0]["example_id"]))
    for rec, answer in todo:
        try:
            judge_answer(rec, answer, args.model, args.effort)
        except _Pending:
            pass


def collect_fgradepack(args) -> None:
    """Packed factuality: every answer to a question in the --grade file, --pack
    answers per request (one screenplay per request instead of one per answer)."""
    from collections import defaultdict
    from lfvqa.dataset.qa.claims import _join_key, load_claims
    from lfvqa.dataset.qa.factuality import core_claims, judge_pack, packs

    if not getattr(args, "grade", None):
        raise SystemExit("--stage fgradepack needs --grade ANSWERS_JSONL")
    claims_path = getattr(args, "claims", None)
    rows = load_claims(claims_path) if claims_path else load_claims()
    by_key = {_join_key(c["film_id"], c["question"]): c
              for c in rows if not c["retired"]}
    per_q = defaultdict(list)
    for line in Path(args.grade).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = _join_key(row.get("film_id", ""), row.get("question", ""))
        if key in by_key and core_claims(by_key[key]):
            per_q[key].append(row.get("answer", ""))
    for key in sorted(per_q, key=lambda k: (by_key[k]["film_id"],
                                            by_key[k]["example_id"])):
        for ordered in packs(by_key[key], per_q[key], args.pack):
            try:
                judge_pack(by_key[key], ordered, args.model, args.effort)
            except _Pending:
                pass


def collect_scriptgate(args) -> None:
    """P4s: every kept claim against the screenplay (lfvqa.dataset.qa.scriptgate).
    Chained like s2b when --repair-prose / --selftest are passed: the gate's
    verdicts must be processed before the repair and gold-gate calls on the
    records it changed can be collected, so expect up to three waves."""
    from lfvqa.dataset.qa import scriptgate as sg

    drafts = sg.load_drafts(getattr(args, "drafts", None)
                            or sg.paths.DRAFTS_DIR / "curated.jsonl")
    if getattr(args, "from_drafts", False):
        rows = sg.select(sg.drafts_as_claims(drafts.values()), args)
    else:
        rows = sg.select(sg.load_claims(getattr(args, "claims", None)
                                        or sg.paths.CLAIMS_DIR / "claims.jsonl"), args)
    print(f"collecting scriptgate over {len(rows)} live question(s)"
          + (" (outline mode)" if getattr(args, "from_drafts", False) else ""))
    sg.run(rows, drafts, args, out_dir=None)


def collect_summarygate(args) -> None:
    """Experiment B: chunks of claims against the whole film in summaries
    (lfvqa.dataset.qa.summarygate). One call per (film, chunk); --chunk must match
    the replay's."""
    from lfvqa.dataset.qa import scriptgate as sg
    from lfvqa.dataset.qa import summarygate as sm

    rows = sg.select(sg.load_claims(getattr(args, "claims", None)
                                    or sg.paths.CLAIMS_DIR / "claims.jsonl"), args)
    print(f"collecting summarygate over {len(rows)} live question(s)")
    sm.run(rows, args, out_dir=None)


_COLLECTORS = {"s1": collect_s1, "s2": collect_s2, "s3": collect_s3,
               "s3b": collect_s3b, "verify": collect_verify,
               "s2b": collect_s2b, "cgrade": collect_cgrade,
               "scriptgate": collect_scriptgate, "summarygate": collect_summarygate,
               "fgrade": collect_fgrade, "fgradepack": collect_fgradepack}


def _stage_default_model(stage: str) -> str:
    if stage == "s3b":
        from lfvqa.dataset.qa.selftest import DEFAULT_JUDGE
        return DEFAULT_JUDGE
    if stage == "verify":
        from lfvqa.dataset.qa.claims import DEFAULT_VERIFIER
        return DEFAULT_VERIFIER
    if stage in ("cgrade", "fgrade", "fgradepack"):
        from lfvqa.dataset.qa.claims import DEFAULT_JUDGE as CLAIMS_JUDGE
        return CLAIMS_JUDGE
    if stage in ("scriptgate", "summarygate"):
        from lfvqa.dataset.qa.scriptgate import DEFAULT_VERIFIER as P4S_VERIFIER
        return P4S_VERIFIER
    from lfvqa.dataset.qa.draft import DEFAULT_MODEL
    return DEFAULT_MODEL


# --------------------------------------------------------------------------- #
# Subcommands
# --------------------------------------------------------------------------- #

def _pending_batches(batch_ids_path: Path) -> List[dict]:
    """Submitted batches whose output has not been downloaded+processed."""
    if not batch_ids_path.exists():
        return []
    out = []
    for line in batch_ids_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done = (batch_ids_path.parent / "output-files" /
                f"batch-{rec['id']}.jsonl").exists()
        if not done:
            out.append(rec)
    return out


_TYPE_IN_ID = re.compile(r"_(?:Q|N)\d_")


def prompt_cache_key_for(stage: str, cache_key: str) -> str:
    """The routing hint sent with a request (NOT the call-cache key).

    OpenAI's prompt cache only serves a prefix from the backend that built it,
    and the hint decides the backend. One hint per stage puts every film on the
    same machine and the film-sized STORY CONTEXT prefixes evict each other:
    the 30-film run cached 0%, bucket B 24%. For the script gate the prefix is
    per film, so the hint is per film too."""
    if stage in ("scriptgate", "summarygate", "fgrade", "fgradepack"):
        parts = cache_key.split(":[")
        if len(parts) >= 3:
            film = _TYPE_IN_ID.split(parts[2].rstrip("]"))[0]
            return f"qagen-{stage}-{film}"
    return f"qagen-{stage}"


def cmd_create(args) -> int:
    from lfvqa.dataset.qa.draft import _ensure_client
    from lfvqa.common.openai.batch import (RateLimiter, get_model_rate_limits,
                                    submit_batch, write_batch_files)
    from lfvqa.common.openai.responses import build_responses_body

    _ensure_client()
    pending = _pending_batches(args.batch_dir / "batch_ids.jsonl")
    if pending:
        print(f"WARNING: {len(pending)} submitted batch(es) not yet processed "
              f"({', '.join(b['id'] for b in pending[:3])}…) — their results are "
              f"not in the cache, so this run will RE-COLLECT the same requests. "
              f"Run download+process first unless you mean to resubmit.")

    with _collector():
        _COLLECTORS[args.stage](args)
        collected = dict(_COLLECTED)

    if not collected:
        print(f"nothing to batch for {args.stage} — every call is already cached; "
              f"replay the stage command to materialize records")
        return 0
    if len(collected) > args.max_calls:
        raise SystemExit(f"{len(collected)} requests > --max-calls "
                         f"{args.max_calls}. Raise it deliberately.")

    timestamp = int(time.time())
    requests, manifest = [], []
    for cache_key, parts in collected.items():
        # The namespace is part of the identity: the same question collected
        # under two models (a terra pilot and a sol comparison, 2026-09-02)
        # shares a cache key and must not share a custom_id, or the second
        # batch's result silently overwrites the first at process time.
        custom_id = hashlib.sha1(
            f"{parts['namespace_model']}|{cache_key}".encode()).hexdigest()[:24]
        # Grouping by stage biases same-prefix requests onto the same backend
        # machine, which is what makes the shared system prompt actually hit
        # the prompt cache (see make_batch_request's contract notes).
        body = build_responses_body(
            parts["system"], parts["user"], parts["schema"], parts["model"],
            effort=parts["effort"], verbosity=parts["verbosity"],
            prompt_cache_key=prompt_cache_key_for(args.stage, cache_key),
            prompt_cache_retention="24h")
        requests.append({"custom_id": custom_id, "method": "POST",
                         "url": "/v1/responses", "body": body})
        manifest.append({"custom_id": custom_id, "cache_key": cache_key,
                         "namespace_model": parts["namespace_model"],
                         "stage": args.stage, "model": parts["model"]})

    input_dir = args.batch_dir / "input-files"
    input_dir.mkdir(parents=True, exist_ok=True)
    manifest_fp = input_dir / f"manifest-{args.stage}-{timestamp}.jsonl"
    manifest_fp.write_text("".join(json.dumps(m) + "\n" for m in manifest))

    limits = get_model_rate_limits(args.model)
    # File size bounds how many same-prefix requests travel together. The
    # default comes from the (stale, Tier-1) rate table; Tier 5 (2026-09-09)
    # allows files an order of magnitude larger — pass --max-file-tokens.
    files = write_batch_files(
        requests, input_dir / f"qagen-{args.stage}-{timestamp}.jsonl",
        max_tokens=args.max_file_tokens or int(limits["tpm"] * 0.8))
    print(f"collected {len(requests)} request(s) for {args.stage} "
          f"(manifest: {manifest_fp.name})")

    if args.no_submit:
        print("--no-submit: files written, nothing submitted")
        return 0
    # MODEL_RATE_LIMITS understates the account ~44x (tpd 900k vs 40M TPM live,
    # checked 2026-08-28), so the limiter drip-feeds two files a day. Bypass it
    # on request and let a real 429 from the API be the signal.
    limiter = (None if args.no_rate_limit
               else RateLimiter(tpm=limits["tpm"], tpd=limits["tpd"]))
    for fp in files:
        if fp.stat().st_size:
            submit_batch(fp, args.batch_dir / "batch_ids.jsonl", rate_limiter=limiter)
    return 0


def unsubmitted_files(batch_dir: Path) -> List[Path]:
    """Input files under ``batch_dir`` that no batch_ids.jsonl record names —
    what a ``create --no-submit`` left behind, in name order so one create
    run's files stay together (see cmd_create on why that matters)."""
    ids_path = batch_dir / "batch_ids.jsonl"
    done = set()
    if ids_path.exists():
        for line in ids_path.read_text().splitlines():
            if line.strip():
                done.add(Path(json.loads(line)["batch_file"]).name)
    return [fp for fp in sorted((batch_dir / "input-files").glob("qagen-*.jsonl"))
            if fp.name not in done and fp.stat().st_size]


def cmd_submit(args) -> int:
    """Submit the input files a ``create --no-submit`` wrote, and nothing else.

    Built and sent are separate steps here on purpose: the user confirms every
    submission, so a batch is built first, sized and inspected, and sent later.
    Re-running ``create`` would re-collect the same requests into a second set
    of files and leave the first unsent."""
    from lfvqa.common.openai.batch import (RateLimiter, get_model_rate_limits,
                                         submit_batch)
    from lfvqa.dataset.qa.draft import _ensure_client

    files = unsubmitted_files(args.batch_dir)
    if not files:
        print(f"nothing to submit under {args.batch_dir}: every input file is "
              f"already in batch_ids.jsonl")
        return 0
    manifests = _manifests(args.batch_dir)
    models = {e["model"] for entries in manifests.values() for e in entries.values()}
    model = args.model or (sorted(models)[0] if models else "")
    print(f"submitting {len(files)} file(s) from {args.batch_dir} (model {model})")
    _ensure_client()
    limiter = None
    if not args.no_rate_limit:
        limits = get_model_rate_limits(model)
        limiter = RateLimiter(tpm=limits["tpm"], tpd=limits["tpd"])
    for fp in files:
        submit_batch(fp, args.batch_dir / "batch_ids.jsonl", rate_limiter=limiter)
    return 0


def cmd_check(args) -> int:
    from lfvqa.dataset.qa.draft import _ensure_client
    from lfvqa.common.openai.batch import check_and_retry_batch, update_batch_ids_file

    _ensure_client()
    ids_path = args.batch_dir / "batch_ids.jsonl"
    if not ids_path.exists():
        print("no batches submitted yet")
        return 1
    batches = [json.loads(l) for l in ids_path.read_text().splitlines() if l.strip()]
    updated = False
    for rec in batches:
        new_id, resubmitted = check_and_retry_batch(
            rec["id"], rec.get("input_file_id"), ids_path, retry=args.retry)
        if resubmitted:
            rec["id"] = new_id
            updated = True
    if updated:
        update_batch_ids_file(ids_path, batches)
    return 0


def cmd_download(args) -> int:
    from lfvqa.dataset.qa.draft import _ensure_client
    from lfvqa.common.openai.batch import download_batch_output

    _ensure_client()
    ids_path = args.batch_dir / "batch_ids.jsonl"
    if not ids_path.exists():
        print("no batches submitted yet")
        return 1
    for line in ids_path.read_text().splitlines():
        if line.strip():
            download_batch_output(json.loads(line)["id"],
                                  args.batch_dir / "output-files")
    return 0


def _schema_for(cache_key: str):
    """Stage schema by key prefix — validation before a result may enter the cache."""
    if cache_key.startswith("[qagen-s1]"):
        from lfvqa.dataset.qa.draft import DraftQA
        return DraftQA
    if cache_key.startswith("[qagen-s2]"):
        from lfvqa.dataset.qa.answer import GoldAnswer
        return GoldAnswer
    if cache_key.startswith("[qagen-s3-p5]"):
        from lfvqa.dataset.qa.rubric import _RewriteOut
        return _RewriteOut
    if cache_key.startswith("[qagen-s3-p5b]"):
        from lfvqa.dataset.qa.rubric import _ProposeOut
        return _ProposeOut
    if cache_key.startswith("[qagen-s3-p6]"):
        from lfvqa.dataset.qa.rubric import _VerifyOut
        return _VerifyOut
    if cache_key.startswith("[qagen-s3-selftest]"):
        from lfvqa.dataset.qa.selftest import RubricVerdicts
        return RubricVerdicts
    if cache_key.startswith("[qagen-claims-verify]"):
        from lfvqa.dataset.qa.claims import VerifyOut
        return VerifyOut
    if cache_key.startswith("[qagen-claims-grade]"):
        from lfvqa.dataset.qa.claims import GradeOut
        return GradeOut
    if cache_key.startswith("[qagen-claims-factuality-pack]"):
        from lfvqa.dataset.qa.factuality import FactPackOut
        return FactPackOut
    if cache_key.startswith("[qagen-claims-factuality]"):
        from lfvqa.dataset.qa.factuality import FactOut
        return FactOut
    if cache_key.startswith("[qagen-claims-scriptgate]"):
        from lfvqa.dataset.qa.scriptgate import GateOut
        return GateOut
    if cache_key.startswith("[qagen-claims-repair]"):
        from lfvqa.dataset.qa.claims import RepairOut
        return RepairOut
    if cache_key.startswith(("[qagen-claims-draftgate]", "[qagen-claims-salvage]")):
        from lfvqa.dataset.qa.scriptgate import DraftGateOut
        return DraftGateOut
    if cache_key.startswith("[qagen-claims-summarygate]"):
        from lfvqa.dataset.qa.summarygate import SumOut
        return SumOut
    return None


def _manifests(batch_dir: Path) -> Dict[str, Dict[str, dict]]:
    """manifest timestamp -> {custom_id: entry}, one per create run."""
    out: Dict[str, Dict[str, dict]] = {}
    for fp in sorted((batch_dir / "input-files").glob("manifest-*.jsonl")):
        stamp = fp.stem.rsplit("-", 1)[-1]
        entries = out.setdefault(stamp, {})
        for line in fp.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                entries[rec["custom_id"]] = rec
    return out


def _manifest_of(batch_dir: Path, batch_id: str,
                 manifests: Dict[str, Dict[str, dict]]) -> Optional[Dict[str, dict]]:
    """The manifest written by the create run that submitted ``batch_id`` —
    joined through batch_ids.jsonl's input-file name, which carries the same
    timestamp. Two create runs may collect the SAME cache key under different
    models (namespaces); only the matching manifest knows which this was."""
    ids_path = batch_dir / "batch_ids.jsonl"
    if not ids_path.exists():
        return None
    for line in ids_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("id") != batch_id:
            continue
        name = Path(rec.get("batch_file", "")).stem          # qagen-<stage>-<ts>[_NNN]
        stamp = name.split("_")[0].rsplit("-", 1)[-1]
        return manifests.get(stamp)
    return None


def cmd_process(args) -> int:
    from lfvqa.common.cache import save_to_cache, set_active_model
    from lfvqa.common.openai.batch import load_batch_output

    manifests = _manifests(args.batch_dir)
    keymap: Dict[str, dict] = {}
    for entries in manifests.values():
        keymap.update(entries)

    out_dir = args.batch_dir / "output-files"
    # (custom_id, manifest entry) pairs, resolved per output file so that two
    # creates sharing a custom_id (pre-fix batches) each map to their own entry.
    resolved: List[tuple] = []
    for fp in sorted(out_dir.glob("batch-*.jsonl")):
        batch_id = fp.stem[len("batch-"):]
        own = _manifest_of(args.batch_dir, batch_id, manifests)
        for custom_id, data in load_batch_output(fp).items():
            rec = (own or {}).get(custom_id) or keymap.get(custom_id)
            resolved.append((custom_id, rec, data))
    results = {cid: data for cid, _, data in resolved}
    if not resolved:
        print(f"no downloaded outputs under {out_dir} — run: "
              f"python -m lfvqa.dataset.qa.batch download")
        return 1

    counts: Dict[str, int] = {}
    bad = 0
    for custom_id, rec, data in resolved:
        if rec is None:
            print(f"  [WARN] {custom_id}: no manifest entry — skipped")
            continue
        schema = _schema_for(rec["cache_key"])
        if schema is not None:
            try:
                schema.model_validate(data)
            except Exception as exc:
                print(f"  [BAD] {rec['cache_key'][:60]}…: {type(exc).__name__} "
                      f"— not cached")
                bad += 1
                continue
        set_active_model(rec["namespace_model"])
        save_to_cache(rec["cache_key"], data)
        counts[rec["stage"]] = counts.get(rec["stage"], 0) + 1
    set_active_model(None)

    # Read back what we just wrote. `save_to_cache` raising is not the only way a
    # write can fail to stick: CACHE_DIR lives on node-local scratch, and on
    # 2026-08-18 a remount mid-run swapped the filesystem out from under a
    # completed process run — it reported "734 result(s) written" while only 95
    # were readable afterwards, and the next stage silently re-billed the rest.
    # A count of save calls is not evidence the cache holds them; a read is.
    from lfvqa.common.cache import get_cached_response
    for stage in sorted(counts):
        present = 0
        for custom_id, rec, _ in resolved:
            if rec is None or rec["stage"] != stage:
                continue
            set_active_model(rec["namespace_model"])
            present += get_cached_response(rec["cache_key"]) is not None
        set_active_model(None)
        note = "" if present == counts[stage] else (
            f"  ** ONLY {present} READ BACK — the cache did not keep them; "
            f"re-run process before the next stage or it will re-bill **")
        print(f"{stage}: {counts[stage]} result(s) written to cache{note}")
    if bad:
        print(f"{bad} malformed result(s) skipped — re-run create for that stage "
              f"to re-collect them")
    replay = {"s1": "python -m lfvqa.dataset.qa.draft --sample N --max-calls N",
              "s2": "python -m lfvqa.dataset.qa.answer --all --max-calls N",
              "s3": "python -m lfvqa.dataset.qa.rubric --all --max-calls N   "
                    "(then create --stage s3 again: P5b/P6 may still be pending)",
              "s3b": "python -m lfvqa.dataset.qa.selftest --all --apply",
              "verify": "python -m lfvqa.dataset.qa.claims --all [--selftest]   "
                        "(with --selftest, create verify again: the PJ gold "
                        "gate is a second wave)",
              "cgrade": "python -m lfvqa.dataset.qa.claims --grade "
                        "<arm>/answers.jsonl",
              "fgrade": "python -m lfvqa.dataset.qa.factuality --report "
                        "<answers.jsonl>",
              "scriptgate": "lfvqa qa.scriptgate --ids/--sample/--all [--salvage "
                            "--allow-retype --repair-prose --selftest]   (then create "
                            "--stage scriptgate again with the same flags: salvage, "
                            "repair and gold gate are later waves)",
              "summarygate": "lfvqa qa.summarygate --ids/--sample/--all --model M "
                             "[--chunk N]  (same selection, chunk and model)"}
    for stage in sorted(counts):
        hint = replay.get(stage, "(no replay hint)")
        print(f"  replay {stage}: {hint}  (all cache hits, $0)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--batch-dir", type=Path, default=BATCH_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="collect pending stage calls, submit as a batch")
    c.add_argument("--stage", choices=STAGES, required=True)
    c.add_argument("--model", default=None,
                   help="stage model (default: the stage's own default; for s3b "
                        "this is the judge)")
    c.add_argument("--effort", default="medium",
                   help="reasoning effort for s1/s2/s3 (s3b keeps the judge default); "
                        "non-default values live in their own cache namespace")
    c.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    c.add_argument("--no-submit", action="store_true")
    c.add_argument("--no-rate-limit", action="store_true",
                   help="submit every file back-to-back; the local rate table "
                        "is stale and would sleep a day after two files")
    c.add_argument("--max-file-tokens", type=int, default=None,
                   help="estimated input tokens per batch file (default: 0.8 x "
                        "the rate table's TPM, ~400k); bigger files keep a "
                        "film's requests together for the prompt cache")
    c.add_argument("--no-propose", action="store_true",
                   help="s3 only: skip the P5b/P6 nuance layer. Must match the "
                        "flag used on the replay.")
    # Selection knobs. s1 mirrors lfvqa.dataset.qa.draft so the replay picks the same
    # packs; s3 also honours --film/--q-type/--sample, where --sample is stratified
    # by q_type so a pilot subset yields comparable per-type rates.
    c.add_argument("--sample", type=int, default=None)
    c.add_argument("-k", type=int, default=1)
    c.add_argument("--q-type", action="append", default=None)
    c.add_argument("--film", action="append", default=None)
    c.add_argument("--pool-per-cell", type=int, default=0,
                   help="cap per (film, q_type) AFTER ranking; 0 = no cap. "
                        "See lfvqa.dataset.qa.select.cap_cells for why the old "
                        "default of 40 was a prefix, not a sample")
    c.add_argument("--select", choices=("coverage", "scored", "random"),
                   default="coverage",
                   help="'coverage' spreads the draw over scenes, holders "
                        "and runtime as well as q_type; 'scored' and "
                        "'random' are the pre-coverage control arms")
    c.add_argument("--seed", type=int, default=20260715)
    c.add_argument("--selftest", action="store_true",
                   help="verify stage only: also collect the PJ gold-gate calls "
                        "(resolves in a second wave after the P4 results land)")
    c.add_argument("--grade", type=Path, default=None, metavar="ANSWERS_JSONL",
                   help="cgrade/fgrade: the arm answers file to grade")
    c.add_argument("--pack", type=int, default=8,
                   help="fgradepack: answers per request")
    c.add_argument("--drafts", type=Path, default=None,
                   help="s2/scriptgate: draft file override (pilot sets, waves)")
    c.add_argument("--answers", type=Path, default=None,
                   help="verify stage only: gold answers file override")
    c.add_argument("--claims", type=Path, default=None,
                   help="cgrade/scriptgate: claims file override")
    c.add_argument("--ids", type=Path, default=None,
                   help="scriptgate/summarygate: file of example_ids, one per line")
    c.add_argument("--chunk", type=int, default=None,
                   help="summarygate: claims per call (default 50; match the replay)")
    c.add_argument("--from-drafts", action="store_true",
                   help="scriptgate: outline mode over --drafts (gold + claims + verdicts in one call)")
    c.add_argument("--context", choices=("whole", "window"), default=None,
                   help="scriptgate: STORY CONTEXT span (default whole; match the replay)")
    c.add_argument("--repair-prose", action="store_true",
                   help="scriptgate: also collect the S2b repair calls for "
                        "records the gate changed (a later wave)")
    c.add_argument("--salvage", action="store_true",
                   help="scriptgate: also collect the second call on no-core "
                        "retirements with >=2 survivors and a replacement question "
                        "(a later wave; pair with --allow-retype to match the replay)")
    c.add_argument("--allow-retype", action="store_true",
                   help="scriptgate: accept a replacement of another type; decides "
                        "which salvage candidates are collected")
    c.set_defaults(fn=cmd_create)

    s = sub.add_parser("submit", help="submit the input files a `create --no-submit` "
                                      "wrote (skips files already in batch_ids.jsonl)")
    s.add_argument("--model", default=None,
                   help="for the rate limiter only (default: the manifests' model)")
    s.add_argument("--no-rate-limit", action="store_true",
                   help="submit every file back-to-back; the local rate table is stale")
    s.set_defaults(fn=cmd_submit)

    k = sub.add_parser("check", help="poll batch status")
    k.add_argument("--retry", action="store_true",
                   help="resubmit terminal failures / retry partial failures")
    k.set_defaults(fn=cmd_check)

    d = sub.add_parser("download", help="fetch completed batch outputs")
    d.set_defaults(fn=cmd_download)

    r = sub.add_parser("process", help="write downloaded results into the call cache")
    r.set_defaults(fn=cmd_process)

    args = p.parse_args(argv)
    if args.cmd == "create" and args.model is None:
        args.model = _stage_default_model(args.stage)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
