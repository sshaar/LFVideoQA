"""Pluggable LLM backends for script-parsing.

    from .backend import get_backend
    backend = get_backend("openai", model="gpt-5.4-nano")   # or "qwen", "Qwen/Qwen3.5-27B"
    summary = backend.summarize_scene(...)

See `base.py` for the operation contract; the design is in
docs/dataset.md and docs/adding-a-component.md.
"""

from __future__ import annotations

import re

BACKENDS = ("openai", "qwen")

# Default model per backend and call kind. "vision" is used by Stage 1
# (page parsing); "text" by Stages 3-4. Override with --model on any entry point.
# Qwen3.5 is multimodal, so one model covers both kinds; swap the vision entry
# for a smaller VL model (e.g. Qwen/Qwen2.5-VL-7B-Instruct) if you want cheaper
# page parsing.
DEFAULT_MODELS = {
    "openai": {"vision": "gpt-5.4", "text": "gpt-5.4-nano"},
    "qwen": {"vision": "Qwen/Qwen3.5-27B", "text": "Qwen/Qwen3.5-27B"},
}


def default_model(name: str, kind: str = "text") -> str:
    """Default model id for backend `name` and `kind` ('text' | 'vision')."""
    return DEFAULT_MODELS[name][kind]


def model_slug(name: str, model: str | None = None) -> str:
    """Folder-safe slug identifying the model a run used (for the output layout).

    `data/scripts/<film>/<model_slug>/...`. Falls back to the backend's headline
    model when none is given, so e.g. openai -> 'gpt-5.4', qwen -> 'qwen3.5-27b'.
    """
    m = model or default_model(name, "vision")
    base = m.rsplit("/", 1)[-1].lower()          # drop any org/ prefix
    return re.sub(r"[^a-z0-9.+-]+", "-", base).strip("-")


# Default in-flight concurrency per backend (a stage's units are independent, so
# they fan out). Qwen runs locally — a vLLM server continuous-batches many
# requests — so it goes high; OpenAI is bounded by API rate limits, so lower.
# Override with --concurrency on any entry point (1 = sequential).
DEFAULT_CONCURRENCY = {"openai": 8, "qwen": 64}


def default_concurrency(name: str) -> int:
    return DEFAULT_CONCURRENCY[name]


def get_backend(name: str, model: str):
    """Return a backend instance for `name` ('openai' | 'qwen').

    Imports are lazy so using one backend never requires the other's deps
    (e.g. the OpenAI path doesn't import the vLLM/Qwen client).
    """
    if name == "openai":
        from .openai_backend import OpenAIBackend
        return OpenAIBackend(model)
    if name == "qwen":
        from .qwen_backend import QwenBackend
        return QwenBackend(model)
    raise ValueError(f"unknown backend {name!r}; choose one of {BACKENDS}")
