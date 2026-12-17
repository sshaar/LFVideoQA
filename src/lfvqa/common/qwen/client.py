"""Thin OpenAI-SDK client for the local vLLM Qwen3.5 server.

Implements the call pattern from the Qwen3.5-27B model card
(https://huggingface.co/Qwen/Qwen3.5-27B) verbatim: open an
``openai.OpenAI`` pointed at the vLLM endpoint and post Chat Completions
requests with the recommended sampling knobs. ``top_k`` and
``chat_template_kwargs`` are not first-class fields on the OpenAI Chat
Completions schema, so they ride along under ``extra_body`` exactly as
the model card's Python snippet shows.

Sampling defaults match the HF "text-only input, thinking mode" preset:

    temperature=1.0, top_p=0.95, top_k=20,
    presence_penalty=1.5, max_tokens=32768

Use ``GenerationParams.instruct()`` to disable thinking — this flips
``enable_thinking=False`` under ``chat_template_kwargs`` and drops the
defaults to ``temperature=0.7, top_p=0.8, presence_penalty=1.0``.

Vision: when the server hosts a multimodal Qwen model (e.g. Qwen2.5-VL /
Qwen3-VL, served WITHOUT ``--language-model-only``), ``image_user_message``
builds an OpenAI chat-completions image message — a ``text`` part plus one
``image_url`` part per data URL — that ``.chat(...)`` forwards as-is. Encode
images with ``lfvqa.common.images.png_to_data_url`` (shared with the OpenAI path).

Public surface:
    VLLMClient         — wraps ``openai.OpenAI`` and exposes ``.chat(...)``.
    GenerationParams   — sampling knobs, with HF defaults baked in.
    BatchResult        — one slot in the result list, with per-request error capture.
    batch_complete()   — fans many chat requests out concurrently via a thread pool.
    image_user_message — build a (multimodal) user message for vision models.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Sequence

from openai import OpenAI
from tqdm import tqdm


def image_user_message(text: str, image_data_urls: Sequence[str] | None = None) -> dict:
    """Build a chat user message, optionally multimodal.

    With ``image_data_urls`` (base64 data URLs from
    ``lfvqa.common.images.png_to_data_url``), returns OpenAI chat-completions content
    parts — a ``text`` part followed by one ``image_url`` part per URL — which a
    vision model served by vLLM consumes. Without images, returns a plain
    string-content message (identical to a normal text turn).
    """
    if not image_data_urls:
        return {"role": "user", "content": text}
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for url in image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": content}


DEFAULT_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
DEFAULT_TIMEOUT = 3600
#: Retries the OpenAI SDK makes on a timeout. Its own default is 2, which on a
#: local vLLM means one wedged request costs ``3 * DEFAULT_TIMEOUT`` before it
#: raises — three hours, in the case that ended the gemma whole-film arm on a
#: single film. A retry is worth having for a flaky network; this client talks
#: to a server on the same node, where a timeout means the server is stuck and
#: asking again will not unstick it. Callers that want the SDK's behaviour can
#: still pass ``max_retries=2``.
DEFAULT_MAX_RETRIES = 0
# Set VLLM_DEBUG=1 in the environment to have the client print the first
# raw response per process. Useful for verifying that vLLM is actually
# returning `reasoning_content` when the server has `--reasoning-parser qwen3`.
_DEBUG_FIRST_RESPONSE = os.environ.get("VLLM_DEBUG", "") not in ("", "0", "false", "False")
_debug_dumped = False


@dataclass
class GenerationParams:
    """Sampling knobs for one Chat Completions call.

    Defaults are the Qwen3.5-27B HF model-card recommendation for
    text-only input in thinking mode.
    """

    max_tokens: int = 32768
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5
    enable_thinking: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def instruct(cls, **overrides: Any) -> "GenerationParams":
        """Non-thinking preset — direct answers, no ``<think>`` block."""
        base: dict[str, Any] = dict(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            presence_penalty=1.0,
            enable_thinking=False,
        )
        base.update(overrides)
        return cls(**base)


@dataclass
class BatchResult:
    """One slot in a batched call's result list, indexed back to its input."""

    index: int
    text: str | None
    error: str | None = None
    usage: dict[str, int] | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class VLLMClient:
    """Wrap ``openai.OpenAI`` against a local vLLM endpoint.

    The HF model card's Python snippet:

        client = OpenAI()
        client.chat.completions.create(
            model=..., messages=...,
            max_tokens=81920, temperature=1.0, top_p=0.95,
            presence_penalty=1.5,
            extra_body={"top_k": 20},
        )

    This class is that call, packaged so a script can reuse one client
    across many scenes without re-opening sockets.
    """

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = DEFAULT_API_KEY,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout,
                              max_retries=max_retries)

    def chat(
        self,
        messages: list[dict],
        params: GenerationParams | None = None,
    ) -> tuple[str, dict[str, int] | None]:
        params = params or GenerationParams()

        extra_body: dict[str, Any] = dict(params.extra_body)
        extra_body["top_k"] = params.top_k
        # Set enable_thinking EXPLICITLY both ways — don't trust the
        # server-side default, since vLLM's effective default depends on
        # how the chat template was built and which --reasoning-parser
        # flag the server was launched with.
        ct = dict(extra_body.get("chat_template_kwargs", {}))
        ct["enable_thinking"] = bool(params.enable_thinking)
        extra_body["chat_template_kwargs"] = ct

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            presence_penalty=params.presence_penalty,
            extra_body=extra_body,
        )
        msg = resp.choices[0].message

        # vLLM with `--reasoning-parser qwen3` splits the thinking trace
        # into `message.reasoning_content` and leaves only the final answer
        # in `message.content`. The OpenAI Python SDK stores unknown fields
        # in Pydantic v2 extras, which `model_dump()` flattens reliably
        # across SDK versions (plain `getattr` is unreliable for extras
        # in some SDK pins). We re-wrap the trace as `<think>...</think>`
        # so downstream `strip_thinking()` / `extract_thinking()` helpers
        # see one consistent shape regardless of how the server was launched.
        msg_dump = msg.model_dump() if hasattr(msg, "model_dump") else {}
        text = msg_dump.get("content") or msg.content or ""
        reasoning = (
            msg_dump.get("reasoning_content")
            or msg_dump.get("reasoning")
            or getattr(msg, "reasoning_content", None)
        )

        global _debug_dumped
        if _DEBUG_FIRST_RESPONSE and not _debug_dumped:
            _debug_dumped = True
            import json as _json
            print("=" * 60)
            print("[VLLM_DEBUG] first raw response from server (model_dump):")
            print(_json.dumps(msg_dump, indent=2, default=str)[:4000])
            print(f"[VLLM_DEBUG] reasoning_content present: "
                  f"{bool(reasoning)} (len={len(reasoning) if reasoning else 0})")
            print("=" * 60)

        if reasoning:
            text = f"<think>{reasoning}</think>{text}"
        usage = resp.usage.model_dump() if resp.usage else None
        return text, usage


def batch_complete(
    client: VLLMClient,
    inputs: Sequence[list[dict]],
    params: GenerationParams | None = None,
    *,
    max_concurrency: int = 16,
    raise_on_error: bool = False,
    progress: bool = False,
) -> list[BatchResult]:
    """Run many chat requests concurrently against the vLLM server.

    Each item in ``inputs`` is a chat-style ``messages`` list. Results
    are returned in input order; per-request errors are captured on the
    ``BatchResult`` rather than raised, so one bad scene does not abort
    the whole batch (unless ``raise_on_error=True``).
    """
    n = len(inputs)
    results: list[BatchResult] = [BatchResult(i, None) for i in range(n)]

    def run_one(i: int, messages: list[dict]) -> BatchResult:
        try:
            text, usage = client.chat(messages, params)
            return BatchResult(i, text, usage=usage)
        except Exception as e:
            if raise_on_error:
                raise
            return BatchResult(i, None, error=f"{type(e).__name__}: {e}")

    want_thinking = (params or GenerationParams()).enable_thinking
    thinking_seen = False
    thinking_missing = 0

    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        futures = [pool.submit(run_one, i, msgs) for i, msgs in enumerate(inputs)]
        iterator = as_completed(futures)
        if progress:
            iterator = tqdm(iterator, total=n, desc="vLLM batch", unit="req")
        for fut in iterator:
            br = fut.result()
            results[br.index] = br
            if want_thinking and br.ok and br.text is not None:
                if "<think>" in br.text:
                    thinking_seen = True
                else:
                    thinking_missing += 1

    if want_thinking and n > 0 and not thinking_seen:
        print("  [warn] enable_thinking=True but NO response contained a <think> "
              "block — verify the server was started with `--reasoning-parser qwen3` "
              "and that the chat template supports it.")
    elif want_thinking and thinking_missing:
        print(f"  [warn] {thinking_missing}/{n} responses missing <think> blocks "
              f"despite enable_thinking=True.")
    return results
