"""Generic OpenAI Batch API helpers: build, submit, poll, retry, download, parse.

These have no project-specific knowledge — pass-specific request creation and
result processing belong in the calling project.
"""

import json
import time
from pathlib import Path
from typing import Callable, Iterable

from pydantic import BaseModel

from ..cache import get_cached_response, save_to_cache
from .llm import get_client
from .responses import build_responses_body


# ----------    Rate limits    ----------

# Per-model sync TPM / TPD from the OpenAI tier doc. Used as a conservative
# budget for both per-batch sizing and submission pacing — even though the
# Batch API has its own queue limits, treating sync limits as the ceiling
# avoids the failure mode of submitting batches whose tokens exceed the
# org's daily/minute capacity.
MODEL_RATE_LIMITS: dict[str, dict[str, int]] = {
    # gpt-5.x flagship
    "gpt-5":               {"tpm": 500_000, "tpd":   900_000},
    "gpt-5.1":             {"tpm": 500_000, "tpd":   900_000},
    "gpt-5.2":             {"tpm": 500_000, "tpd":   900_000},
    "gpt-5.3":             {"tpm": 500_000, "tpd":   900_000},
    "gpt-5.4":             {"tpm": 500_000, "tpd":   900_000},
    "gpt-5.5":             {"tpm": 500_000, "tpd":   900_000},
    "gpt-5.6-sol":         {"tpm": 500_000, "tpd":   900_000},
    "gpt-5.6-terra":       {"tpm": 500_000, "tpd":   900_000},
    # The judge, and the only entry here that is a real measurement rather than
    # a doc figure. `tpd` is the BATCH QUEUE limit, which is what a submission
    # consumes — not a daily token budget.
    #
    # THESE ARE PER-ACCOUNT. The grading key moved from claire to personal on
    # 2026-09-15 when claire's credit ran out, and the two are different tiers:
    #
    #   claire   tier 5   RPM 30,000   TPM 180,000,000   batch queue 15,000,000,000
    #   personal tier 4   RPM 10,000   TPM  10,000,000   batch queue unverified
    #
    # claire's numbers came off its limits page (2026-09-10); personal's sync
    # numbers are from the live x-ratelimit-limit-* headers (2026-09-15). The
    # tier-4 batch queue limit has not been confirmed against the API, so the
    # figure below is deliberately the one that cannot over-promise: a 40M-token
    # grading run clears it either way, and a submission that really is too big
    # gets a specific error from the API rather than a silent day-long sleep.
    # The entry is the SMALLER of the two accounts for the same reason the
    # tier-1 figure was wrong to keep: being wrong high costs a rejected batch.
    # A big run on claire should pass --max-file-tokens and --no-rate-limit,
    # which is what every grading batch so far has done.
    "gpt-5.6-luna":        {"tpm": 10_000_000, "tpd": 5_000_000_000},
    "gpt-5-codex":         {"tpm": 500_000, "tpd":   900_000},
    "gpt-5-pro":           {"tpm":  30_000, "tpd":    90_000},
    # mini
    "gpt-5-mini":          {"tpm": 2_000_000, "tpd": 20_000_000},
    "gpt-5.1-mini":        {"tpm": 2_000_000, "tpd": 20_000_000},
    "gpt-5.2-mini":        {"tpm": 2_000_000, "tpd": 20_000_000},
    "gpt-5.3-mini":        {"tpm": 2_000_000, "tpd": 20_000_000},
    "gpt-5.4-mini":        {"tpm": 2_000_000, "tpd": 20_000_000},
    # nano
    "gpt-5-nano":          {"tpm": 2_000_000, "tpd": 20_000_000},
    "gpt-5.1-nano":        {"tpm": 2_000_000, "tpd": 20_000_000},
    "gpt-5.4-nano":        {"tpm": 2_000_000, "tpd": 20_000_000},
    # chat-latest
    "gpt-5.1-chat-latest": {"tpm":  30_000, "tpd":   900_000},
    # long-context variants
    "gpt-5-long":          {"tpm": 400_000, "tpd": 2_000_000},
}

DEFAULT_RATE_LIMITS = {"tpm": 200_000, "tpd": 2_000_000}


def get_model_rate_limits(model: str) -> dict[str, int]:
    """Look up TPM/TPD for `model`, falling back to the longest matching prefix."""
    if model in MODEL_RATE_LIMITS:
        return MODEL_RATE_LIMITS[model]
    for key in sorted(MODEL_RATE_LIMITS.keys(), key=len, reverse=True):
        if model.startswith(key):
            return MODEL_RATE_LIMITS[key]
    return DEFAULT_RATE_LIMITS


# ----------    Token counting    ----------

_ENCODER = None


def _get_encoder():
    global _ENCODER
    if _ENCODER is None:
        try:
            import tiktoken
            _ENCODER = tiktoken.get_encoding("o200k_base")
        except Exception:
            _ENCODER = False
    return _ENCODER


def count_tokens(text: str) -> int:
    enc = _get_encoder()
    if enc:
        return len(enc.encode(text))
    return max(1, len(text) // 4)  # rough char-based fallback


def estimate_request_tokens(req: dict) -> int:
    """Estimate input tokens for a /v1/responses batch request."""
    body = req.get("body", {}) or {}
    inp = body.get("input", "")
    if isinstance(inp, str):
        return count_tokens(inp)
    if isinstance(inp, list):
        # message-list shape: sum text segments
        total = 0
        for msg in inp:
            content = msg.get("content", "") if isinstance(msg, dict) else ""
            if isinstance(content, str):
                total += count_tokens(content)
            elif isinstance(content, list):
                for c in content:
                    t = c.get("text", "") if isinstance(c, dict) else ""
                    total += count_tokens(t)
        return total
    return 0


# ----------    Submission rate limiter    ----------

class RateLimiter:
    """Sliding-window TPM + TPD limiter for batch submissions.

    `wait(tokens)` blocks until adding `tokens` would not breach either window,
    then records the submission. A request larger than a single window's limit
    is allowed through with a warning (we cannot split a single batch across
    submissions).
    """

    def __init__(self, tpm: int, tpd: int):
        self.tpm = tpm
        self.tpd = tpd
        self._minute: list[tuple[float, int]] = []
        self._day: list[tuple[float, int]] = []

    @staticmethod
    def _prune(events: list[tuple[float, int]], window: float, now: float) -> None:
        cutoff = now - window
        # events stay in submission order; drop from the front
        while events and events[0][0] <= cutoff:
            events.pop(0)

    def _wait_one(self, events: list[tuple[float, int]], limit: int,
                  window: float, tokens: int, label: str) -> None:
        while True:
            now = time.time()
            self._prune(events, window, now)
            current = sum(n for _, n in events)
            if current + tokens <= limit:
                return
            # find the soonest moment enough events age out so the new one fits.
            need_to_free = current + tokens - limit
            freed = 0
            sleep_until = now
            for ts, n in events:
                freed += n
                if freed >= need_to_free:
                    sleep_until = ts + window
                    break
            sleep_for = max(1.0, sleep_until - now + 0.5)
            print(f"  [THROTTLE/{label}] used {current:,} + want {tokens:,} > "
                  f"{limit:,} — sleeping {sleep_for:.0f}s")
            time.sleep(sleep_for)

    def wait(self, tokens: int) -> None:
        if tokens > self.tpd:
            print(f"  [WARN] request {tokens:,} tokens exceeds TPD limit "
                  f"{self.tpd:,} — submitting anyway; expect failure.")
        elif tokens > self.tpm:
            print(f"  [WARN] request {tokens:,} tokens exceeds TPM limit "
                  f"{self.tpm:,} — submitting anyway; expect throttle on next.")
        self._wait_one(self._day, self.tpd, 86400.0, tokens, "TPD")
        self._wait_one(self._minute, self.tpm, 60.0, tokens, "TPM")
        ts = time.time()
        self._minute.append((ts, tokens))
        self._day.append((ts, tokens))


def make_batch_request(custom_id: str, system: str, user: str,
                       schema: type[BaseModel], model: str,
                       prompt_cache_key: str | None = None,
                       prompt_cache_retention: str | None = "24h",
                       images: list[str] | None = None) -> dict:
    """Build one /v1/responses batch request line (text, or text + image).

    Pass ``images`` (a list of data URLs) to attach page/figure images; the
    text instructions remain the cacheable prefix. See ``responses.py``.

    Prompt-cache contract (see https://developers.openai.com/api/docs/guides/prompt-caching):
    - Caching engages on prefixes ≥ 1024 tokens. Below that, no hit, no discount.
    - Cache hits require an EXACT prefix match. We concatenate `{system}\\n\\n{user}`
      so `system` is the prefix; callers are responsible for ordering their
      `user` template static-first / dynamic-last so all requests sharing a
      `prompt_cache_key` also share the longest possible run of opening tokens.
    - The structured-output JSON schema participates in the cached prefix, so
      passing the same `schema` across calls is required for hits.

    `prompt_cache_key` biases backend routing: requests sharing a key land on
    the same machine, raising prefix-cache hit rate. Use the most specific key
    that's still shared by ≥2 requests (e.g. `{title}:{scene_id}` when the
    per-scene content is identical across characters).

    `prompt_cache_retention` defaults to "24h" because batches have a 24h
    completion window and the default in-memory cache (5–10 min) would evict
    before later requests in the same batch run. Pass `None` to fall back to
    the model's default, or `"in_memory"` to opt out explicitly. Note:
    extended retention is documented for gpt-5/5.1/5.2/5.4/5.5/4.1; on other
    models passing "24h" may error and you should set it to None.
    """
    # effort/verbosity stay high/high to preserve the batch path's behavior;
    # the body (incl. any images) is built by the shared responses helper.
    body = build_responses_body(
        system, user, schema, model,
        images=images,
        effort="high", verbosity="high",
        prompt_cache_key=prompt_cache_key,
        prompt_cache_retention=prompt_cache_retention,
    )
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": body,
    }


def get_completed_batch_paths(batch_ids_path: Path,
                              output_files_dir: Path) -> set[str]:
    """Return set of batch_file paths whose output has already been downloaded."""
    if not batch_ids_path.exists():
        return set()
    completed = set()
    with open(batch_ids_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            batch_id = record.get("id")
            batch_file = record.get("batch_file")
            if not batch_id or not batch_file:
                continue
            if (output_files_dir / f"batch-{batch_id}.jsonl").exists():
                completed.add(batch_file)
    return completed


def _chunk_requests(requests: list[dict], max_requests: int | None,
                    max_tokens: int | None) -> list[list[dict]]:
    """Greedy split into chunks honoring max_requests and/or max_tokens.

    A request whose token estimate alone exceeds max_tokens is placed in its
    own chunk (with a warning) — splitting one request is not possible.
    """
    if max_requests is None and max_tokens is None:
        return [list(requests)]

    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_tokens = 0
    for req in requests:
        req_tokens = estimate_request_tokens(req) if max_tokens else 0
        would_exceed_count = max_requests is not None and len(cur) >= max_requests
        would_exceed_tokens = (
            max_tokens is not None and cur and cur_tokens + req_tokens > max_tokens
        )
        if would_exceed_count or would_exceed_tokens:
            chunks.append(cur)
            cur, cur_tokens = [], 0
        if max_tokens is not None and req_tokens > max_tokens:
            print(f"  [WARN] request {req.get('custom_id')} is {req_tokens:,} tokens "
                  f"(> max_tokens={max_tokens:,}); placing in its own chunk")
        cur.append(req)
        cur_tokens += req_tokens
    if cur:
        chunks.append(cur)
    return chunks


def write_batch_files(requests: list[dict], batch_fp: Path,
                      max_requests: int | None = None,
                      skip_paths: set[str] | None = None,
                      max_tokens: int | None = None) -> list[Path]:
    """Write requests to one or more JSONL files.

    Splits when either `max_requests` or `max_tokens` would be exceeded.
    Chunks are numbered: `{stem}_001{suffix}`, `{stem}_002{suffix}`, ...
    Skips chunks whose path matches an entry in skip_paths.
    """
    batch_fp.parent.mkdir(parents=True, exist_ok=True)
    skip_paths = skip_paths or set()

    if not requests:
        # Empty file lets callers detect "nothing to submit" via st_size == 0.
        batch_fp.touch()
        print(f"Created batch file: {batch_fp} (0 requests)")
        return [batch_fp]

    chunks = _chunk_requests(requests, max_requests, max_tokens)

    if len(chunks) == 1:
        if str(batch_fp) in skip_paths:
            print(f"Skipping {batch_fp} (output already downloaded)")
            return []
        chunk_tokens = sum(estimate_request_tokens(r) for r in chunks[0])
        with open(batch_fp, "w") as f:
            for req in chunks[0]:
                f.write(json.dumps(req) + "\n")
        print(f"Created batch file: {batch_fp} "
              f"({len(chunks[0])} requests, ~{chunk_tokens:,} input tokens)")
        return [batch_fp]

    stem = batch_fp.stem
    suffix = batch_fp.suffix
    paths: list[Path] = []
    skipped = 0
    for i, chunk in enumerate(chunks, start=1):
        chunk_fp = batch_fp.parent / f"{stem}_{i:03d}{suffix}"
        if str(chunk_fp) in skip_paths:
            print(f"Skipping {chunk_fp} (output already downloaded)")
            skipped += 1
            continue
        chunk_tokens = sum(estimate_request_tokens(r) for r in chunk)
        with open(chunk_fp, "w") as f:
            for req in chunk:
                f.write(json.dumps(req) + "\n")
        print(f"Created batch file: {chunk_fp} "
              f"({len(chunk)} requests, ~{chunk_tokens:,} input tokens)")
        paths.append(chunk_fp)

    print(f"Split {len(requests)} requests into {len(chunks)} batch files"
          + (f" ({skipped} skipped as already completed)" if skipped else ""))
    return paths


def estimate_batch_file_tokens(batch_fp: Path) -> int:
    """Sum input-token estimates for every request line in a JSONL batch file."""
    total = 0
    with open(batch_fp) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += estimate_request_tokens(json.loads(line))
    return total


def submit_batch(batch_fp: Path, batch_ids_path: Path,
                 rate_limiter: "RateLimiter | None" = None) -> str:
    """Upload a batch file, submit it, append id record. Returns the batch id.

    If `rate_limiter` is provided, blocks before submitting until the
    estimated input-token cost of this batch fits the configured TPM/TPD.
    """
    tokens = estimate_batch_file_tokens(batch_fp)
    if rate_limiter is not None:
        print(f"Submitting {batch_fp.name} (~{tokens:,} input tokens) — "
              "checking rate limits...")
        rate_limiter.wait(tokens)
    client = get_client()
    file_obj = client.files.create(file=open(batch_fp, "rb"), purpose="batch")
    batch = client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/responses",
        completion_window="24h",
    )
    batch_ids_path.parent.mkdir(parents=True, exist_ok=True)
    with open(batch_ids_path, "a") as f:
        f.write(json.dumps({
            "id": batch.id,
            "input_file_id": file_obj.id,
            "batch_file": str(batch_fp),
            "estimated_tokens": tokens,
        }) + "\n")
    print(f"Submitted batch {batch.id} (input file: {file_obj.id}, "
          f"~{tokens:,} input tokens)")
    return batch.id


def update_batch_ids_file(batch_ids_path: Path, batches: list[dict]) -> None:
    with open(batch_ids_path, "w") as f:
        for batch in batches:
            f.write(json.dumps(batch) + "\n")
    print(f"Updated {batch_ids_path}")


def check_and_retry_batch(batch_id: str, input_file_id: str | None = None,
                          batch_ids_path: Path | None = None,
                          retry_dir: Path | None = None,
                          retry: bool = False) -> tuple[str, bool]:
    """Check batch status; when `retry` is True, resubmit on terminal failure
    or build a retry batch for partially-failed completions. When `retry` is
    False (default), only report status.

    Returns (current_or_new_id, was_resubmitted_with_new_id).

    retry_dir defaults to `batch_ids_path.parent / "input-files"` when needed.
    """
    client = get_client()
    batch = client.batches.retrieve(batch_id)
    print(f"Batch {batch_id} status: {batch.status}")
    print(f"  Requests -- total: {batch.request_counts.total}, "
          f"completed: {batch.request_counts.completed}, "
          f"failed: {batch.request_counts.failed}")

    if batch.status == "completed" and batch.request_counts.failed == 0:
        print("✅  Batch completed successfully.")
        return batch_id, False

    if batch.status == "completed" and batch.request_counts.failed > 0:
        if not retry:
            print(f"  Batch completed with {batch.request_counts.failed} failed request(s). "
                  "Pass --retry to create a retry batch for the failures.")
            return batch_id, False
        print(f"  Batch completed with {batch.request_counts.failed} failed request(s). "
              "Creating retry batch for failures...")
        retry_requests: list[str] = []
        if batch.error_file_id:
            error_content = client.files.content(batch.error_file_id)
            for line in error_content.text.splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                custom_id = record.get("custom_id")
                print(f"    Failed: {custom_id} -- {record.get('error', {})}")
                retry_requests.append(custom_id)

        if not retry_requests:
            print("  No failed requests found in error file.")
            return batch_id, False

        file_id = input_file_id or batch.input_file_id
        input_content = client.files.content(file_id)
        failed_bodies = []
        for line in input_content.text.splitlines():
            if not line.strip():
                continue
            req = json.loads(line)
            if req.get("custom_id") in retry_requests:
                failed_bodies.append(req)

        if not failed_bodies:
            print("  Could not find failed requests in input file.")
            return batch_id, False

        if retry_dir is None:
            retry_dir = (batch_ids_path.parent / "input-files") if batch_ids_path else Path("input-files")
        retry_fp = retry_dir / f"retry-{batch_id}.jsonl"
        [retry_fp] = write_batch_files(failed_bodies, retry_fp)
        retry_file_obj = client.files.create(file=open(retry_fp, "rb"), purpose="batch")
        new_batch = client.batches.create(
            input_file_id=retry_file_obj.id,
            endpoint="/v1/responses",
            completion_window="24h",
        )
        print(f"  Retry batch submitted: {new_batch.id} ({len(failed_bodies)} requests)")
        if batch_ids_path:
            with open(batch_ids_path, "a") as f:
                f.write(json.dumps({
                    "id": new_batch.id,
                    "input_file_id": retry_file_obj.id,
                    "batch_file": str(retry_fp),
                }) + "\n")
        return batch_id, False

    if batch.status in ("failed", "expired", "cancelled"):
        if not retry:
            print(f"❌  Batch {batch.status}. Pass --retry to re-submit.")
            return batch_id, False
        print(f"  Batch {batch.status}. Re-submitting...")
        file_id = input_file_id or batch.input_file_id
        new_batch = client.batches.create(
            input_file_id=file_id,
            endpoint="/v1/responses",
            completion_window=batch.completion_window or "24h",
            metadata=batch.metadata or {},
        )
        print(f"  New batch submitted: {new_batch.id}")
        return new_batch.id, True

    if batch.status in ("validating", "in_progress", "finalizing"):
        print(f"⏳  Batch is still processing (status: {batch.status}). Check back later.")
        return batch_id, False

    print(f"  Unknown status: {batch.status}")
    return batch_id, False


def download_batch_output(batch_id: str, output_dir: Path,
                          force: bool = False) -> Path | None:
    output_path = output_dir / f"batch-{batch_id}.jsonl"
    if output_path.exists() and not force:
        print(f"Skipping {output_path} (already downloaded; pass force=True to overwrite)")
        return output_path

    client = get_client()
    batch = client.batches.retrieve(batch_id)
    if batch.status != "completed":
        print(f"Batch {batch_id} is not completed (status: {batch.status}). Cannot download.")
        return None
    if not batch.output_file_id:
        print(f"Batch {batch_id} has no output file.")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    file_content = client.files.content(batch.output_file_id)
    with open(output_path, "wb") as f:
        f.write(file_content.read())
    print(f"Downloaded batch output to {output_path}")
    return output_path


def build_unit_requests(
    units: Iterable,
    *,
    cache_key_fn: Callable[[object], str],
    build_request_fn: Callable[[object], dict | None],
    output_fp: Path,
    timestamp: int | None = None,
    max_requests: int | None = None,
    skip_paths: set[str] | None = None,
    max_tokens: int | None = None,
    skip_predicate: Callable[[object], bool] | None = None,
    skip_label: str = "",
) -> list[Path]:
    """Build per-unit batch requests, skipping cached and pre-filtered units, then write JSONL.

    `units` is any iterable of pipeline-defined unit specs. Each unit is passed to
    `cache_key_fn` (cache lookup) and `build_request_fn` (returns one batch JSONL
    line, or `None` to skip). `skip_predicate(unit)` runs before the cache check,
    e.g. to drop empty source pages.

    The output filename has `_<timestamp>` injected into the stem when `timestamp`
    is provided, so concurrent runs don't clobber each other's input files.
    """
    requests: list[dict] = []
    cached_skipped = 0
    pre_skipped = 0
    for unit in units:
        if skip_predicate is not None and skip_predicate(unit):
            pre_skipped += 1
            continue
        cache_key = cache_key_fn(unit)
        if get_cached_response(cache_key) is not None:
            cached_skipped += 1
            continue
        req = build_request_fn(unit)
        if req is None:
            continue
        requests.append(req)
    if cached_skipped:
        print(f"  Skipped {cached_skipped} units already in cache")
    if pre_skipped:
        label = skip_label or "units"
        print(f"  Skipped {pre_skipped} {label}")
    if not requests:
        print("  Nothing to batch")

    if timestamp is not None:
        output_fp = output_fp.with_stem(f"{output_fp.stem}_{timestamp}")

    return write_batch_files(
        requests, output_fp,
        max_requests=max_requests, skip_paths=skip_paths, max_tokens=max_tokens,
    )


def lookup_unit_result(custom_id: str, cache_key: str,
                       results: dict[str, dict],
                       schema: type[BaseModel]) -> tuple[BaseModel | None, str]:
    """Resolve one unit's parse from batch output, falling back to local cache.

    Returns `(parse, source)` where `source` is `'batch'`, `'cache'`, or
    `'missing'`. A batch hit is also written back to the cache so subsequent
    runs can short-circuit without rerunning the merge.
    """
    if custom_id in results:
        save_to_cache(cache_key, results[custom_id])
        return schema.model_validate(results[custom_id]), "batch"
    cached = get_cached_response(cache_key)
    if cached is not None:
        return schema.model_validate(cached), "cache"
    return None, "missing"


def merge_unit_results(
    units: Iterable,
    *,
    results: dict[str, dict],
    custom_id_fn: Callable[[object], str],
    cache_key_fn: Callable[[object], str],
    schema: type[BaseModel],
    on_missing: str = "skip",
    print_counts: bool = True,
) -> list[tuple[object, BaseModel | None]]:
    """Walk units, look up each in batch results / cache, return `(unit, parse)`.

    `on_missing='skip'` drops missing units; `'keep'` yields them with `parse=None`.
    Prints a one-line summary of `{n from batch, n from cache, n missing}` unless
    `print_counts=False` (useful when the caller calls this in a loop and wants
    to print its own roll-up).
    """
    out: list[tuple[object, BaseModel | None]] = []
    counts = {"batch": 0, "cache": 0, "missing": 0}
    for unit in units:
        custom_id = custom_id_fn(unit)
        cache_key = cache_key_fn(unit)
        parse, source = lookup_unit_result(custom_id, cache_key, results, schema)
        counts[source] += 1
        if source == "missing":
            print(f"  [MISSING] {custom_id} -- not in batch output or cache")
            if on_missing == "skip":
                continue
        out.append((unit, parse))
    if print_counts:
        msg = f"  {counts['batch']} from batch, {counts['cache']} from cache"
        if counts["missing"]:
            msg += f", {counts['missing']} missing"
        print(msg)
    return out


def load_batch_output(output_path: Path) -> dict[str, dict]:
    """Parse a batch output JSONL into {custom_id: response_json}."""
    results: dict[str, dict] = {}
    with open(output_path) as f:
        for line in f:
            record = json.loads(line)
            custom_id = record["custom_id"]
            if record.get("error"):
                print(f"  [ERROR] {custom_id}: {record['error']}")
                continue
            response_body = record.get("response", {}).get("body", {})
            if response_body.get("status") == "incomplete":
                reason = (response_body.get("incomplete_details") or {}).get("reason")
                print(f"  [INCOMPLETE] {custom_id}: {reason or 'unknown reason'} -- skipping")
                continue
            output_text = response_body.get("output_text")
            if output_text is None:
                outputs = response_body.get("output", [])
                for out in outputs:
                    if out.get("type") == "message" and out.get("content"):
                        for content in out["content"]:
                            if content.get("type") == "output_text":
                                output_text = content.get("text")
                                break
                    if output_text:
                        break
            if output_text:
                try:
                    results[custom_id] = json.loads(output_text)
                except json.JSONDecodeError as e:
                    print(f"  [WARN] {custom_id}: malformed JSON output ({e}) -- skipping")
            else:
                print(f"  [WARN] {custom_id}: no output_text found in response")
    return results
