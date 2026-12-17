"""Qwen (vLLM) natural-language backend.

The mirror image of ``openai_backend.py``: instead of structured JSON output,
every operation prompts a local vLLM Qwen server in natural language (prompts
in ``prompts/qwen/*.jinja``, each ``*_system`` defining a strict regex-friendly
PLAIN-TEXT format), strips the ``<think>`` trace, and regex-parses the prose
back into the same schema objects (``qwen_parsers.py``). ``parse_page`` sends the
rendered page as an image data URL to a Qwen-VL model via ``image_user_message``.

Caching follows the belief-extractor pattern: the RAW model text (thinking +
answer) is stored under the operation's ``cache_key`` as ``{"text": ...}``.
``set_active_model(model)`` namespaces every Qwen cache entry by model so they
never collide with the OpenAI backend's unprefixed keys (the two backends cache
different value shapes — JSON vs raw prose — under the same logical key).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from lfvqa.common.cache import get_cached_response, save_to_cache, set_active_model
from lfvqa.common.images import png_to_data_url
from lfvqa.common.jinja import make_renderer
from lfvqa.common.qwen.client import (
    DEFAULT_BASE_URL, GenerationParams, VLLMClient, image_user_message,
)

from lfvqa.common.logging import get_logger
from ..schemas import CoreferenceResult, PageParse
from ..qwen_parsers import parse_coref, parse_page, strip_thinking

log = get_logger("qwen.backend")

_PROMPTS = Path(__file__).resolve().parent.parent / "prompts" / "qwen"
_render = make_renderer(_PROMPTS)

PAGE_IMAGE_SYSTEM = _render("page_image_system")
SCENE_SUMMARY_SYSTEM = _render("scene_summary_system")
DESCRIBE_SYSTEM = _render("describe_system")
COREF_SYSTEM = _render("coref_system")

# Per-stage sampling. The single global preset was wrong for the two extraction
# stages: a presence penalty fights the repeated structural tokens / names their
# formats require, and 0.7 temperature adds needless format drift.
#
# Page parse — extraction: deterministic (low temp), no presence penalty.
_PAGE_PARAMS = GenerationParams.instruct(
    max_tokens=8192, temperature=0.1, top_p=0.8, presence_penalty=0.0,
)
# Pilot: QWEN_PARSE_THINKING=1 flips the page parse to reasoning mode — slower
# and more tokens, but stronger on dense / messy scans. Needs a bigger budget so
# the answer survives after the <think> trace.
if os.environ.get("QWEN_PARSE_THINKING", "") not in ("", "0", "false", "False"):
    _PAGE_PARAMS = GenerationParams(
        max_tokens=16384, temperature=0.6, top_p=0.95, top_k=20,
        presence_penalty=0.0, enable_thinking=True,
    )

# Coreference — a reasoning task (weigh descriptions + scene co-occurrence + name
# morphology), so thinking is ON. No presence penalty: the output repeats names
# by design (the canonical name appears in its own alias list).
_COREF_PARAMS = GenerationParams(
    max_tokens=12288, temperature=0.6, top_p=0.95, top_k=20,
    presence_penalty=0.0, enable_thinking=True,
)

# Scene summary / character description — free-text generation; the instruct
# preset is right and 2-4 sentences fit easily.
_TEXT_PARAMS = GenerationParams.instruct(max_tokens=1024)

# Warn (don't fail) when a prompt is very long, so it's easy to spot which units
# blow up the context. WORD count (whitespace split) is a cheap proxy for tokens —
# a real tokenizer would add per-call overhead. Override with the env var.
_PROMPT_WORD_LIMIT = int(os.environ.get("SCRIPT_PARSING_PROMPT_WORD_LIMIT", "10000"))


def _user_text(user_message: dict) -> str:
    """The prompt TEXT from a user message, handling the multimodal page-parse
    message (content is a list of parts) — image parts contribute no words."""
    content = user_message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content
                        if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _warn_if_long_prompt(system: str, user_message: dict, cache_key: str) -> None:
    """Log a warning if system+user exceeds the word limit. Reports the unit
    (movie / stage / inputs from the cache_key) but NOT the prompt text."""
    words = len(system.split()) + len(_user_text(user_message).split())
    if words <= _PROMPT_WORD_LIMIT:
        return
    # cache_key shape: "[movie]:[stage]:rest" (rest varies by stage — film-level
    # for whole-film coref, p_/s_/name for page / scene / character stages).
    m = re.match(r"\[(?P<movie>.*?)\]:\[(?P<stage>.*?)\](?::(?P<rest>.*))?$", cache_key)
    if m:
        log.warning("LONG PROMPT: %d words (limit %d) — movie=%s | stage=%s | "
                    "inputs=%s (prompt not shown)", words, _PROMPT_WORD_LIMIT,
                    m.group("movie"), m.group("stage"), m.group("rest") or "(film-level)")
    else:
        log.warning("LONG PROMPT: %d words (limit %d) — key=%s (prompt not shown)",
                    words, _PROMPT_WORD_LIMIT, cache_key)


class QwenBackend:
    """Natural-language vLLM backend. See module docstring."""

    name = "qwen"

    def __init__(self, model: str):
        # base_url / api_key default to VLLM_BASE_URL / VLLM_API_KEY (read by
        # the client module at import). Constructing the client opens no socket
        # until the first .chat(...) call, so this is safe with the server down.
        self.model = model
        self._client = VLLMClient(model=model)
        # Surface exactly which endpoint + auth the prompting will use — the
        # first thing to check when the server answers 401 Unauthorized. We log
        # whether a key is configured, never the key itself.
        base_url = os.environ.get("VLLM_BASE_URL", DEFAULT_BASE_URL)
        api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        log.info("QwenBackend ready: model=%s base_url=%s api_key=%s",
                 model, base_url,
                 "EMPTY (default)" if api_key == "EMPTY" else "<set>")
        # Namespace Qwen's cache entries by model so they stay separate from the
        # OpenAI backend's unprefixed keys (different value shapes, same keys).
        set_active_model(model)

    # ---- internal: cache-aware single chat call returning post-strip text ----

    def _generate(self, *, system: str, user_message: dict, cache_key: str,
                  params: GenerationParams) -> str:
        """Return the model's post-``<think>``-strip answer text for one call.

        Reads/writes the RAW response under ``cache_key`` as ``{"text": ...}``
        (belief-extractor format), so re-runs are free and the thinking trace is
        preserved in the cache for debugging.
        """
        _warn_if_long_prompt(system, user_message, cache_key)
        cached = get_cached_response(cache_key)
        if isinstance(cached, dict) and "text" in cached:
            log.debug("cache HIT  %s (%d raw chars)", cache_key, len(cached["text"]))
            return strip_thinking(cached["text"])

        log.debug("cache MISS %s -> vLLM call (model=%s, max_tokens=%d, temp=%.2f, "
                  "thinking=%s, image=%s)", cache_key, self.model, params.max_tokens,
                  params.temperature, params.enable_thinking,
                  isinstance(user_message.get("content"), list))
        messages = [
            {"role": "system", "content": system},
            user_message,
        ]
        try:
            text, usage = self._client.chat(messages, params)
        except Exception as e:
            # Make the failing call self-describing in the log before it
            # propagates (parallel_map aborts the stage on the first raise).
            log.error("vLLM call FAILED for %s: %s: %s",
                      cache_key, type(e).__name__, e)
            raise
        answer = strip_thinking(text)
        log.debug("vLLM resp  %s: %d raw chars (answer %d, think=%s, usage=%s)",
                  cache_key, len(text), len(answer), "<think>" in text, usage)
        if text and not answer:
            log.warning("%s: response was ALL thinking, empty answer after strip "
                        "(raw %d chars) — bump max_tokens or check the prompt.",
                        cache_key, len(text))
        save_to_cache(cache_key, {"text": text})
        return answer

    # ---- protocol methods ----

    def parse_page(self, *, script_id: str, page_number: int, total_pages: int,
                   png_bytes: bytes, cache_key: str) -> PageParse:
        user = _render("page_image_user", script_id=script_id,
                       page_number=page_number, total_pages=total_pages)
        user_message = image_user_message(
            user, image_data_urls=[png_to_data_url(png_bytes)]
        )
        answer = self._generate(system=PAGE_IMAGE_SYSTEM,
                                user_message=user_message, cache_key=cache_key,
                                params=_PAGE_PARAMS)
        result = parse_page(answer, page_number)
        n_events = sum(len(s.events) for s in result.scenes)
        log.debug("parse_page %s p%d/%d: %d scene(s), %d event(s)",
                  script_id, page_number, total_pages, len(result.scenes), n_events)
        # A non-empty answer that yields no scenes usually means the model broke
        # the SCENE-block format the regex parser expects (not a blank page).
        if answer and not result.scenes and "NO SCENES" not in answer.upper():
            log.warning("parse_page %s p%d: answer had %d chars but parsed to 0 "
                        "scenes — likely a format mismatch. First 200 chars: %r",
                        script_id, page_number, len(answer), answer[:200])
        return result

    def summarize_scene(self, *, script_id: str, scene_number, heading: str,
                        scene_text: str, cache_key: str) -> str:
        user = _render("scene_summary_user", script_id=script_id,
                       scene_number=scene_number, heading=heading,
                       scene_text=scene_text)
        answer = self._generate(system=SCENE_SUMMARY_SYSTEM,
                                user_message={"role": "user", "content": user},
                                cache_key=cache_key, params=_TEXT_PARAMS)
        return answer.strip()

    def describe_character(self, *, film_title: str, character_name: str,
                           scene_list: str, scene_summaries: str,
                           cache_key: str) -> str:
        user = _render("describe_user", film_title=film_title,
                       character_name=character_name, scene_list=scene_list,
                       scene_summaries=scene_summaries)
        answer = self._generate(system=DESCRIBE_SYSTEM,
                                user_message={"role": "user", "content": user},
                                cache_key=cache_key, params=_TEXT_PARAMS)
        answer = answer.strip()
        return answer if answer else f"{character_name} — minor character"

    def resolve_coref(self, *, film_title: str, names: list[str],
                      characters_with_descriptions: str,
                      characters_with_scenes: str, cache_key: str) -> CoreferenceResult:
        user = _render("coref_user", film_title=film_title, names=names,
                       characters_with_descriptions=characters_with_descriptions,
                       characters_with_scenes=characters_with_scenes)
        answer = self._generate(system=COREF_SYSTEM,
                                user_message={"role": "user", "content": user},
                                cache_key=cache_key, params=_COREF_PARAMS)
        result = parse_coref(answer, names)
        log.debug("resolve_coref %s: %d name(s) -> %d group(s)",
                  film_title, len(names), len(result.character_groups))
        return result
