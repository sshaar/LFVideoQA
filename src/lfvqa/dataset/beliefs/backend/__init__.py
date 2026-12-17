"""Pluggable LLM backends for belief-extraction.

    from .backend import get_backend
    backend = get_backend("openai", model="gpt-5.4-nano")   # or "qwen", "Qwen/Qwen3.5-27B"
    update = backend.first_order_update(...)

See `base.py` for the operation contract; the design is in
docs/dataset.md and docs/adding-a-component.md.
"""

from __future__ import annotations

import re

BACKENDS = ("openai", "qwen")

# Default model per backend. Override with --model on any entry point.
DEFAULT_MODELS = {
    "openai": "gpt-5.4-nano",
    "qwen": "Qwen/Qwen3.5-27B",
}


def default_model(name: str) -> str:
    return DEFAULT_MODELS[name]


def model_slug(name: str, model: str | None = None) -> str:
    """Folder-safe slug identifying the model a run used (for the output layout).

    `data/beliefs/<film>/<model_slug>/...`. Falls back to the backend's default model
    when none is given, so e.g. openai -> 'gpt-5.4-nano', qwen -> 'qwen3.5-27b'.
    """
    m = model or default_model(name)
    base = m.rsplit("/", 1)[-1].lower()          # drop any org/ prefix
    return re.sub(r"[^a-z0-9.+-]+", "-", base).strip("-")


# Default in-flight concurrency per backend. This is the global cap on
# concurrent vLLM requests (QwenBackend._sem) — the ONLY real ceiling on GPU
# load; max_movies × movie_concurrency threads just park on it. Qwen runs
# locally and vLLM continuous-batches, so it goes high — but NOT unbounded:
# above the KV sweet spot (~58 concurrent on 1×A100/Qwen3.5-27B) the KV cache
# pins at 100% with requests WAITING and vLLM preempts/recomputes resident
# sequences, collapsing aggregate throughput. 56 sits just below that cliff —
# full batch, KV headroom, no eviction mid-decode. Re-confirm per hardware/
# context-length by sweeping against vLLM /metrics (num_requests_waiting < ~25,
# gpu_cache_usage_perc not pinned at 1.0). OpenAI is API-rate-limited, so lower.
# Override with --max-inflight on any entry point (1 = sequential).
DEFAULT_CONCURRENCY = {"openai": 8, "qwen": 56}


def default_concurrency(name: str) -> int:
    return DEFAULT_CONCURRENCY[name]


def get_backend(name: str, model: str, *, max_inflight: int | None = None,
                max_tokens: int | None = None):
    """Return a backend instance for `name` ('openai' | 'qwen').

    `max_inflight` caps total concurrent server requests (used by the corpus
    runner, which shares one backend across many movies); qwen-only, ignored by
    openai. `max_tokens` caps the generation length of qwen thinking calls (also
    qwen-only); None keeps the backend default. Imports are lazy so using one
    backend never requires the other's deps.
    """
    if name == "openai":
        from .openai_backend import OpenAIBackend
        return OpenAIBackend(model)
    if name == "qwen":
        from .qwen_backend import QwenBackend
        kwargs: dict = {"max_inflight": max_inflight}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return QwenBackend(model, **kwargs)
    raise ValueError(f"unknown backend {name!r}; choose one of {BACKENDS}")
