"""Thin client for the main Qwen3.5 orchestrator (OpenAI-compatible vLLM).

Mirrors the Code repo's ``src/lfvqa/common/qwen/client.py`` conventions (thinking-mode
sampling defaults, ``extra_body`` for top_k / chat_template_kwargs) but adds
tool-calling: it passes the router's function schemas as ``tools=[...]`` and
returns parsed tool calls. Point it at the vLLM server with ``LFVQA_MAIN_BASE_URL``
(or via the service registry entry for ``main``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

#: default model id when neither the env nor the caller pins one. Overridable via
#: LFVQA_MAIN_MODEL; the agent normally talks to whatever the vLLM server serves.
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

try:                                  # repo root is on sys.path under qagen (S4)
    from lfvqa.common.telemetry import record_usage
except ImportError:                   # dvu used standalone — telemetry is optional
    def record_usage(*_args, **_kwargs) -> None:  # type: ignore[misc]
        return None


@dataclass
class GenerationParams:
    """Sampling knobs. Defaults match Qwen3.5's text-only thinking mode. Every field
    is Optional and ``None`` means *do not send this knob at all*, so main models that
    reject a parameter can drop it rather than pass a value the server 400s on —
    ``top_k`` / ``enable_thinking`` for non-Qwen models (MiniCPM-V, VideoLLaMA), and
    the sampling knobs for hosted reasoning models (see :meth:`openai_reasoning`)."""
    max_tokens: Optional[int] = 32768
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 20
    presence_penalty: Optional[float] = 1.5
    enable_thinking: Optional[bool] = True
    #: Hosted-reasoning knob (``reasoning_effort`` on /v1/chat/completions).
    #: ``None`` sends nothing, i.e. the provider's own default — which is what
    #: this loop has always done. vLLM rejects it, so it stays out of the
    #: Qwen profiles.
    reasoning_effort: Optional[str] = None

    @classmethod
    def instruct(cls) -> "GenerationParams":
        return cls(temperature=0.7, top_p=0.8, presence_penalty=1.0,
                   enable_thinking=False)

    @classmethod
    def openai_reasoning(cls) -> "GenerationParams":
        """For OpenAI's reasoning models (gpt-5.x) driving this loop.

        They reject every knob below: ``top_k``/``chat_template_kwargs`` are vLLM
        extensions, ``temperature``/``top_p``/``presence_penalty`` must stay at their
        defaults, and the token cap is ``max_completion_tokens``, not ``max_tokens``.
        Sending any of them is a 400, so the profile sends none. Used by the S4
        privileged teacher, which runs this exact loop against api.openai.com.

        ``reasoning_effort`` is the one knob these models *do* take, and it is the
        only thing that moves reasoning-token count — which bills at the output
        rate and dominates S4. It reads ``LFVQA_MAIN_EFFORT`` so a cost comparison
        can sweep it without threading a parameter through the loop; unset means
        send nothing, preserving the behaviour of every run so far."""
        return cls(max_tokens=None, temperature=None, top_p=None, top_k=None,
                   presence_penalty=None, enable_thinking=None,
                   reasoning_effort=os.environ.get("LFVQA_MAIN_EFFORT") or None)

    @classmethod
    def for_endpoint(cls, base_url: Optional[str] = None,
                     instruct: bool = False) -> "GenerationParams":
        """A profile the endpoint will actually accept.

        Whether the vLLM knobs are legal is a property of *where the request goes*, not
        of the caller: the same tier0 vqa reader is pointed at a self-hosted Qwen in a
        GPU run and at OpenAI on a CPU-only box. Dispatching on the URL keeps that a
        deployment detail instead of a decision every call site has to thread through.
        """
        url = base_url or os.environ.get("LFVQA_MAIN_BASE_URL", "")
        if "api.openai.com" in url:
            return cls.openai_reasoning()
        return cls.instruct() if instruct else cls()

    def extra_body(self) -> Dict[str, Any]:
        eb: Dict[str, Any] = {}
        if self.top_k is not None:
            eb["top_k"] = self.top_k
        if self.enable_thinking is not None:
            eb["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        return eb


@dataclass
class ChatResult:
    content: str
    reasoning: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    #: Why the server stopped ("stop", "length", "tool_calls") and how much it
    #: wrote. The one record of an EMPTY turn: a rollout that ends with no call
    #: and no content is otherwise indistinguishable from one the model never
    #: answered (three of 26 on the 2026-09-10 gold smoke, 2 s each, nothing on
    #: the trail to say why).
    finish_reason: str = ""
    completion_tokens: int = 0
    raw: Any = None

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


class MainModel:
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        params: Optional[GenerationParams] = None,
    ) -> None:
        from openai import OpenAI  # lazy: keeps data/train/schema imports openai-free

        self.model = model or os.environ.get("LFVQA_MAIN_MODEL", DEFAULT_MODEL)
        self.base_url = base_url or os.environ.get("LFVQA_MAIN_BASE_URL", "http://localhost:8000/v1")
        self.api_key = api_key or os.environ.get("LFVQA_MAIN_API_KEY", "EMPTY")
        self.params = params or GenerationParams()
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=3600)

    @property
    def use_responses(self) -> bool:
        """Hosted OpenAI goes through /v1/responses; local vLLM stays on chat.

        Not a preference — a requirement. As of 2026-07 the hosted reasoning
        models reject function tools on /v1/chat/completions outright
        ("Function tools with reasoning_effort are not supported"), and the
        gpt-5.6 family always carries implicit reasoning effort, so every
        tool-calling turn 400s there. /v1/responses accepts tools + effort.
        """
        return "api.openai.com" in self.base_url

    def _chat_responses(self, messages: List[Dict[str, Any]],
                        tools: Optional[List[dict]], p: GenerationParams) -> ChatResult:
        """The same turn via /v1/responses, translated to and from its shapes."""
        items: List[Dict[str, Any]] = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                if (m.get("content") or "").strip():
                    items.append({"role": "assistant", "content": m["content"]})
                for tc in m["tool_calls"]:
                    fn = tc["function"]
                    args = fn["arguments"]
                    items.append({"type": "function_call", "call_id": tc["id"],
                                  "name": fn["name"],
                                  "arguments": args if isinstance(args, str)
                                  else json.dumps(args)})
            elif m["role"] == "tool":
                items.append({"type": "function_call_output",
                              "call_id": m["tool_call_id"], "output": m["content"]})
            else:
                items.append({"role": m["role"], "content": m["content"]})

        kwargs: Dict[str, Any] = dict(model=self.model, input=items)
        tier = os.environ.get("OPENAI_SERVICE_TIER")
        if tier:
            kwargs["service_tier"] = tier    # flex = 50% off, occasional 429
        if p.max_tokens is not None:
            kwargs["max_output_tokens"] = p.max_tokens
        if p.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": p.reasoning_effort}
        if tools:
            kwargs["tools"] = [{"type": "function", "name": t["function"]["name"],
                                "description": t["function"].get("description", ""),
                                "parameters": t["function"].get("parameters", {})}
                               for t in tools]
        resp = self.client.responses.create(**kwargs)
        record_usage(os.environ.get("LFVQA_USAGE_STAGE", "dvu-agent"), self.model,
                     getattr(resp, "usage", None),
                     effort=p.reasoning_effort, n_tools=len(tools or []))

        content, tool_calls = [], []
        for item in resp.output or []:
            kind = getattr(item, "type", None)
            if kind == "message":
                for part in item.content or []:
                    if getattr(part, "text", None):
                        content.append(part.text)
            elif kind == "function_call":
                tool_calls.append({"id": item.call_id, "name": item.name,
                                   "arguments": item.arguments})
        return ChatResult(content="\n".join(content), reasoning="",
                          tool_calls=tool_calls, raw=resp)

    def chat(self, messages: List[Dict[str, Any]],
             tools: Optional[List[dict]] = None,
             params: Optional[GenerationParams] = None) -> ChatResult:
        p = params or self.params
        if self.use_responses:
            return self._chat_responses(messages, tools, p)
        kwargs: Dict[str, Any] = dict(model=self.model, messages=messages)
        # Only send the knobs that are set: None means the server would reject this
        # parameter, not that it should get a default (see GenerationParams).
        for field_name, value in (("max_tokens", p.max_tokens),
                                  ("temperature", p.temperature),
                                  ("top_p", p.top_p),
                                  ("presence_penalty", p.presence_penalty),
                                  ("reasoning_effort", p.reasoning_effort)):
            if value is not None:
                kwargs[field_name] = value
        extra = p.extra_body()
        if extra:
            kwargs["extra_body"] = extra
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = self.client.chat.completions.create(**kwargs)
        # Reasoning and cached-prefix counts live only on ``usage`` and are not
        # recoverable later — ``raw`` holds them in memory but nothing persists
        # it. This is the sole record of what a turn actually cost.
        record_usage(os.environ.get("LFVQA_USAGE_STAGE", "dvu-agent"), self.model,
                     getattr(resp, "usage", None),
                     effort=p.reasoning_effort, n_tools=len(tools or []))
        choice = resp.choices[0]
        msg = choice.message
        tool_calls = []
        for tc in (msg.tool_calls or []):
            tool_calls.append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,  # JSON string
            })
        return ChatResult(
            content=msg.content or "",
            # vLLM has renamed the channel: this 0.17 returns it as ``reasoning``,
            # older builds as ``reasoning_content``. Reading only the old name
            # meant a server running --reasoning-parser handed back its
            # reasoning and the loop recorded "" (measured 2026-09-09: 167
            # chars in `reasoning`, nothing in `reasoning_content`).
            reasoning=(getattr(msg, "reasoning", None)
                       or getattr(msg, "reasoning_content", None) or ""),
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None) or "",
            completion_tokens=int(getattr(getattr(resp, "usage", None),
                                          "completion_tokens", 0) or 0),
            raw=resp,
        )
