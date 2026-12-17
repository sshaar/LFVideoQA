"""Backend protocol for the belief-extractor LLM operations.

A *backend* is how a pass talks to a model. Both backends turn the SAME inputs
into the SAME schema objects (`schemas.py`), so the pass orchestration — the
sequential scene loop, the within-scene character fan-out, history threading,
output writing (`passes.py`) — is backend-agnostic; only the prompt + call +
parse differ:

  * OpenAIBackend — structured JSON output (the model returns schema-valid JSON
    via the Responses API). One call -> one validated Pydantic object.
  * QwenBackend   — natural-language prompting against a local vLLM Qwen server,
    then regex-parsing the prose back into the schema object. Multi-call: it
    splits an op into 2-3 focused calls and assembles the result.

The three operations below cover every LLM call in the pipeline:

    canonical_scene     Pass 1   one scene            -> Scene
    first_order_update  Pass 2a  one (character,scene) -> FirstOrderUpdate
    meta_belief_update  Pass 2b  one (character,scene) -> MetaBeliefUpdate

Each backend owns its OWN caching, keyed off `(film_title, ..., scene_id)`, so
existing cache namespaces (and the Qwen backend's per-model namespacing) carry
over and repeated runs are free regardless of backend.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..schemas import (
    FirstOrderUpdate, MetaBeliefUpdate, Scene,
)


@runtime_checkable
class BeliefBackend(Protocol):
    """The contract every backend implements. See module docstring."""

    name: str
    model: str

    def canonical_scene(self, *, film_title: str, character_roster: list[str],
                        scene: dict, scene_number: int, prev_ctx: str,
                        next_ctx: str, recap_summary: str) -> Scene:
        """Extract one scene's canonical events (Pass 1). `scene` is the raw
        parsed-screenplay scene dict."""
        ...

    def first_order_update(self, *, film_title: str, character: str,
                           scene_canonical: Scene, scene_raw: dict,
                           prev_ctx: str, next_ctx: str,
                           prior_history: list[FirstOrderUpdate]) -> FirstOrderUpdate:
        """One character's first-order belief update for one scene (Pass 2a).

        `prior_history` is the character's accumulated updates for every prior
        scene, in order — the cross-scene dependency the runner threads forward.
        """
        ...

    def meta_belief_update(self, *, film_title: str, character: str,
                           target_set: list[str], scene_canonical: Scene,
                           scene_raw: dict, c_first_order_update: FirstOrderUpdate,
                           prev_ctx: str, next_ctx: str,
                           prior_history: list[MetaBeliefUpdate]) -> MetaBeliefUpdate:
        """One character's meta-belief update for one scene (Pass 2b)."""
        ...
