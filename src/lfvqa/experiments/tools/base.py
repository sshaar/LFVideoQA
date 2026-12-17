"""Tool abstraction: one ``Tool`` object per tool the agent can call.

A ``Tool`` owns its pydantic arg/obs models (looked up from
:data:`lfvqa.experiments.schemas.TOOL_IO` by name) so it can validate I/O and emit
an OpenAI function-calling schema, plus a ``run(film_id, args)`` that returns a
:class:`ToolResult` — the (capped) observation, a ``truncated`` flag, and the
:class:`Provenance` behind it.

Every tool is answered by the in-process
:class:`~lfvqa.experiments.tools.host.ToolHost` at the granularity its map names
(the 2026-08-31 redesign removed the HTTP serving layer: index lookups are
cheapest in-process, and a live model is just an OpenAI-compatible endpoint the
host's reader talks to directly).

Two cross-cutting policies live here so they apply to every realization
uniformly:

* **Cache keys include provenance** (CRITIQUE D7): the memoize payload carries
  ``(granularity, source, model, version)`` so toggling a tool's granularity —
  the whole point of the redesign — can never replay another tier's observation.
* **Observation size caps** (CRITIQUE D2):
  :func:`~lfvqa.experiments.tools.caps.apply_obs_caps` trims oversized
  observations and reports ``truncated``.

Tools are wired up by :mod:`lfvqa.experiments.tools.registry`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel, Field

from lfvqa.common.logging import get_logger
from lfvqa.common.toolcache import memoize
from lfvqa.experiments.schemas import TOOL_IO, ToolName
from lfvqa.experiments.tools.caps import apply_obs_caps
from lfvqa.experiments.tools.coerce import coerce_args

log = get_logger("lfvqa.experiments.tools")

#: optional extra validation on a parsed args model, e.g. a clip-length cap.
Validator = Callable[[BaseModel], None]


class Provenance(BaseModel):
    """Who/what produced an observation — the identity a cache key and an
    :class:`~lfvqa.experiments.schemas.ObsMeta` are built from."""
    granularity: str = "regular"
    source: str = ""
    model: str = ""
    #: realization version + per-film source version; changes on any rebuild.
    version: str = ""


class ToolResult(BaseModel):
    obs: Dict[str, Any] = Field(default_factory=dict)
    truncated: bool = False
    provenance: Provenance = Field(default_factory=Provenance)
    #: the arguments the tool actually ran on — after transport repair
    #: (:mod:`.coerce`) and validation. The trail records THESE, not what the
    #: XML parser handed over: 33% of steps in the first gold sweep held
    #: ``"t_start": "0.0"`` and ``in_range`` as a JSON string while the tool ran
    #: on the repaired dict, so anything reading the trail (SFT, process eval)
    #: had to re-coerce, and the coerce docstring's promise was false.
    args: Dict[str, Any] = Field(default_factory=dict)


def build_cache_payload(tool: ToolName, film_id: str, args: BaseModel,
                        prov: Provenance) -> Dict[str, Any]:
    """The memoize payload — includes the full provenance so a granularity or
    model swap changes the key (CRITIQUE D7). Exposed for testing that contract."""
    return {
        "tool": tool.value,
        "film_id": film_id,
        "args": args.model_dump(),
        "granularity": prov.granularity,
        "source": prov.source,
        "model": prov.model,
        "version": prov.version,
    }


class Tool:
    """One callable tool, bound to the host that answers it."""

    def __init__(self, name: ToolName, description: str, host,
                 validate: Optional[Validator] = None) -> None:
        self.name = name
        self.args_model, self.obs_model = TOOL_IO[name]
        self.description = description
        self.host = host
        self._validate = validate

    def openai_schema(self) -> Dict[str, Any]:
        """Function-calling schema for the OpenAI/vLLM ``tools=[...]`` field."""
        return {
            "type": "function",
            "function": {
                "name": self.name.value,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }

    def validate_args(self, args: Dict[str, Any]) -> BaseModel:
        # Repair transport-level damage first (a structured argument arriving as a
        # JSON string from the XML tool parser), then validate. Semantic limits —
        # span caps and the like — are enforced below and never repaired; see
        # lfvqa.experiments.tools.coerce for where that line is drawn and why.
        v = self.args_model.model_validate(coerce_args(self.args_model, args))
        if self._validate is not None:
            self._validate(v)
        return v

    def validate_obs(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        # exclude_none: an absent field is absent, not rendered as `"x": null`.
        # Observation bytes are the agent's evidence budget (MAX_OBS_BYTES pops
        # list items when it overflows), so a constant null key on every segment
        # crowds out actual evidence.
        return self.obs_model.model_validate(obs).model_dump(exclude_none=True)

    def provenance(self, film_id: str) -> Provenance:
        gran, source, model, version = self.host.provenance(self.name, film_id)
        return Provenance(granularity=gran, source=source, model=model,
                          version=version)

    def run(self, film_id: str, args: Dict[str, Any], use_cache: bool = True) -> ToolResult:
        validated = self.validate_args(args)
        prov = self.provenance(film_id)
        payload = build_cache_payload(self.name, film_id, validated, prov)

        def compute() -> Dict[str, Any]:
            obs = self.validate_obs(self.host.handle(self.name, film_id, validated))
            capped, truncated = apply_obs_caps(self.name, obs)
            return {"obs": capped, "truncated": truncated}

        data = memoize(f"tool/{self.name.value}", payload, compute) if use_cache else compute()
        return ToolResult(obs=data["obs"], truncated=data["truncated"], provenance=prov,
                          args=validated.model_dump(exclude_none=True))
