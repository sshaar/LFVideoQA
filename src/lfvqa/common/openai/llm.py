"""OpenAI client + structured-JSON pass runner (text + image) with local caching."""

import json
import os

from openai import OpenAI
from pydantic import BaseModel

from ..cache import get_cached_response, save_to_cache
from ..telemetry import record_usage
from .responses import build_responses_body, enforce_additional_properties

# Re-exported so existing callers can keep importing it from here.
__all__ = ["init_client", "get_client", "ensure_client",
           "enforce_additional_properties", "run_pass"]


_client: OpenAI | None = None

#: Where a key may live, in the order tried. The file fallback exists because a
#: rotated key leaves a STALE one in .env, and a stale key fails as a 401 on the
#: first call of a long run rather than at startup — after the batch is built.
#: Point ``OPENAI_API_KEY_FILE`` somewhere else to override.
_KEY_FILE_DEFAULT = "~/.qagen_openai_key"


def init_client(api_key: str) -> OpenAI:
    global _client
    _client = OpenAI(api_key=api_key)
    return _client


def get_client() -> OpenAI:
    if _client is None:
        raise RuntimeError("OpenAI client not initialized. Call init_client() first.")
    return _client


def _key_from_file(path: str) -> str | None:
    """First ``sk-...`` token in a file, or None. Accepts a bare key or KEY=value."""
    import re
    from pathlib import Path

    p = Path(path).expanduser()
    if not p.is_file():
        return None
    match = re.search(r"(sk-[A-Za-z0-9_\-]+)", p.read_text())
    return match.group(1) if match else None


def ensure_client() -> OpenAI:
    """Initialize the shared client once, from the first key source that has one.

    Order: ``OPENAI_API_KEY`` in the environment, then the repo-root ``.env``,
    then ``$OPENAI_API_KEY_FILE`` (default ``~/.qagen_openai_key``).

    The file fallback is not redundant. Keys get rotated and the old one stays in
    ``.env``; the failure then arrives as a 401 on the first real call, which for
    a batch run is *after* the requests are built and submitted. Trying a second
    source costs nothing and turns that into a non-event.
    """
    global _client
    if _client is not None:
        return _client

    from dotenv import load_dotenv

    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        load_dotenv(_repo_env_path())
        key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        key = _key_from_file(os.environ.get("OPENAI_API_KEY_FILE", _KEY_FILE_DEFAULT)) or ""
    if not key:
        raise SystemExit(
            "No OpenAI API key. Set OPENAI_API_KEY, put it in the repo-root .env, "
            f"or write it to {_KEY_FILE_DEFAULT} (override with OPENAI_API_KEY_FILE).")
    return init_client(key)


def _repo_env_path():
    from lfvqa import paths

    return paths.REPO_ROOT / ".env"


def _is_local(client) -> bool:
    """Is this client pointed at a self-hosted endpoint rather than OpenAI?"""
    host = str(getattr(client, "base_url", "") or "")
    return any(h in host for h in ("127.0.0.1", "localhost", "0.0.0.0", "://10.", "://192.168."))


def _run_pass_local(client, system: str, user: str, schema, model: str, images):
    """Same prompt and schema, sent over chat completions with thinking OFF.

    Two reasons this cannot just reuse the Responses path:

    * vLLM serves ``/v1/responses``, but it **ignores** ``chat_template_kwargs``
      there — so a thinking model keeps thinking, and structured output makes
      that far worse. Measured on Qwen3.5-27B with a judge-shaped rubric call:
      thinking on 16.9 s / 463 tokens, thinking off **1.4 s / 36 tokens**, for
      byte-identical output. Across a large grading run's judge calls that is
      the difference between hours and minutes.
    * Constrained decoding and a ``<think>`` block are fighting each other: the
      schema forbids the very tokens the model wants to emit first.

    The prompt, the schema and the cache key are unchanged, so a verdict from
    here is the same *kind* of judgement as the hosted path — a different judge
    model, but not a different question.
    """
    content = [{"type": "text", "text": user}]
    for url in images or []:
        content.insert(0, {"type": "image_url", "image_url": {"url": url}})
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": content if images else user}],
        max_tokens=2048, temperature=0.0,
        response_format={"type": "json_schema", "json_schema": {
            "name": schema.__name__, "schema": enforce_additional_properties(
                schema.model_json_schema()), "strict": True}},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    text = response.choices[0].message.content or ""
    return schema.model_validate_json(text), response


#: What this runner has always sent. Kept as named constants because they are now
#: overridable, and the cache namespacing below keys off "is this the default?".
DEFAULT_EFFORT = "medium"
DEFAULT_VERBOSITY = "low"


def run_pass(system: str, user: str, schema: type[BaseModel], cache_key: str,
             model: str = "gpt-5.4-nano", images: list[str] | None = None,
             effort: str = DEFAULT_EFFORT, verbosity: str = DEFAULT_VERBOSITY):
    """Call /v1/responses with a structured-JSON format and cache the result.

    Pass ``images`` (a list of data URLs, e.g. from
    ``lfvqa.common.images.png_to_data_url``) to send a vision request; omit it for the
    text-only path. Both paths share the body builder in ``responses.py``.

    ``effort`` / ``verbosity`` change what the model returns, but ``cache_key``
    describes only the *prompt* — so a non-default setting must not replay an
    answer generated under the default one (the same trap the model namespace
    guards against in ``lfvqa.common.cache``). Non-default values are therefore folded
    into the key, giving each setting its own namespace. Leaving them at the
    default keeps every existing cache entry addressable, so raising effort is
    additive rather than an invalidation of the ~1M entries already stored.
    """
    if effort != DEFAULT_EFFORT or verbosity != DEFAULT_VERBOSITY:
        cache_key = f"{cache_key}:[eff={effort},verb={verbosity}]"

    cached = get_cached_response(cache_key)
    if cached is not None:
        print(f"[CACHE HIT] {cache_key}")
        return schema.model_validate(cached)

    print(f"[CACHE MISS] Calling {'vision API' if images else 'API'} for {cache_key}")

    # OPENAI_SERVICE_TIER=flex halves the bill for latency-tolerant runs; unset
    # keeps standard. Env-scoped so batch scripts opt in without touching call
    # sites, and a flex 429 (Resource Unavailable, not charged) surfaces as an
    # ordinary API error to retry.
    client = get_client()
    if _is_local(client):
        parsed, response = _run_pass_local(client, system, user, schema, model, images)
        save_to_cache(cache_key, parsed.model_dump())
        record_usage("local", model, getattr(response, "usage", None))
        return parsed

    body = build_responses_body(system, user, schema, model, images=images,
                                effort=effort, verbosity=verbosity,
                                service_tier=os.environ.get("OPENAI_SERVICE_TIER") or None)
    response = client.responses.create(**body)

    # Only real calls are recorded — a cache hit returns above, having spent
    # nothing. The stage label is the leading bracketed token of the key
    # (e.g. "[qagen-s1]:[...]" -> "qagen-s1") so no call site has to pass one.
    stage = cache_key.split("]", 1)[0].lstrip("[") if cache_key.startswith("[") else "unknown"
    record_usage(stage, model, getattr(response, "usage", None),
                 effort=effort, verbosity=verbosity)

    response_data = json.loads(response.output_text)
    save_to_cache(cache_key, response_data)
    print(f"[CACHE] Saved to {cache_key}")

    return schema.model_validate(response_data)
