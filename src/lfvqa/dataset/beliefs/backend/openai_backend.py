"""OpenAI structured-output backend.

Every operation prompts an OpenAI model that returns schema-valid JSON via the
Responses API (`lfvqa.common.openai.llm.run_pass`), which validates against the Pydantic
schema and caches the result under `cache_key`. Prompts live in
`prompts/openai/*.jinja` (the history variants for Pass 2a/2b, since the runner
threads full per-scene history). Cache-key namespaces match the legacy
history-aware pipeline so existing cache entries are reused.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from lfvqa.common.jinja import make_renderer
from lfvqa.common.openai.llm import init_client, run_pass

from lfvqa.common.logging import get_logger
from ..schemas import (
    FirstOrderUpdate, MetaBeliefUpdate, Scene,
)
from ..screenplay import format_single_scene_as_text, scene_context

log = get_logger("openai.backend")

_PROMPTS = Path(__file__).resolve().parent.parent / "prompts" / "openai"
_render = make_renderer(_PROMPTS)

PASS1_SYSTEM = _render("pass1_scene_system")
PASS2A_SYSTEM = _render("pass2a_scene_history_system")
PASS2B_SYSTEM = _render("pass2b_scene_history_system")


class OpenAIBackend:
    """Structured-JSON backend. See module docstring."""

    name = "openai"

    def __init__(self, model: str):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            log.error("OPENAI_API_KEY environment variable not set "
                      "(required for --backend openai).")
            sys.exit(1)
        init_client(api_key)
        self.model = model
        log.info("OpenAIBackend ready: model=%s", model)

    # ---- Pass 1 ----

    def canonical_scene(self, *, film_title: str, character_roster: list[str],
                        scene: dict, scene_number: int, prev_ctx: str,
                        next_ctx: str, recap_summary: str) -> Scene:
        scene_id = f"s_{scene_number:03d}"
        user = _render("pass1_scene_user", film_title=film_title,
                       character_roster=json.dumps(character_roster),
                       recap_summary=recap_summary,
                       prev_scene_context=prev_ctx,
                       scene_json=json.dumps(scene),
                       next_scene_context=next_ctx)
        result = run_pass(PASS1_SYSTEM, user, Scene,
                          cache_key=f"[{film_title}]:[Canonical Timeline]:{scene_id}",
                          model=self.model)
        result.scene_id = scene_id  # trust the input numbering over the model's
        return result

    # ---- Pass 2a ----

    def first_order_update(self, *, film_title: str, character: str,
                           scene_canonical: Scene, scene_raw: dict,
                           prev_ctx: str, next_ctx: str,
                           prior_history: list[FirstOrderUpdate],
                           prompt_version: str = "v4",
                           checkpoint: dict | None = None) -> FirstOrderUpdate:
        # prompt_version / checkpoint are qwen-only concepts (v4/v5 seam + belief
        # consolidation); accepted for a uniform runner signature and ignored here
        # (this backend has one prompt/namespace and threads full history as JSON).
        sid = scene_canonical.scene_id
        user = _render(
            "pass2a_scene_history_user", film_title=film_title,
            prev_scene_context=prev_ctx,
            scene_canonical_json=scene_canonical.model_dump_json(),
            scene_screenplay=format_single_scene_as_text(scene_raw),
            next_scene_context=next_ctx, character_id=character,
            character_description=f"{character} - character in {film_title}",
            prior_updates_json=json.dumps([u.model_dump() for u in prior_history]),
        )
        result = run_pass(
            PASS2A_SYSTEM, user, FirstOrderUpdate,
            cache_key=f"[{film_title}]:[First-order beliefs (history)]:{character}:{sid}",
            model=self.model)
        result.scene_id = sid
        return result

    # ---- Pass 2b ----

    def meta_belief_update(self, *, film_title: str, character: str,
                           target_set: list[str], scene_canonical: Scene,
                           scene_raw: dict, c_first_order_update: FirstOrderUpdate,
                           prev_ctx: str, next_ctx: str,
                           prior_history: list[MetaBeliefUpdate]) -> MetaBeliefUpdate:
        sid = scene_canonical.scene_id
        user = _render(
            "pass2b_scene_history_user", film_title=film_title, scene_id=sid,
            prev_scene_context=prev_ctx,
            scene_canonical_json=scene_canonical.model_dump_json(),
            scene_screenplay=format_single_scene_as_text(scene_raw),
            next_scene_context=next_ctx, character_id=character,
            target_set=json.dumps(target_set),
            c_scene_update_json=c_first_order_update.model_dump_json(),
            prior_meta_updates_json=json.dumps([u.model_dump() for u in prior_history]),
        )
        result = run_pass(
            PASS2B_SYSTEM, user, MetaBeliefUpdate,
            cache_key=f"[{film_title}]:[Meta-beliefs (history)]:{character}:{sid}",
            model=self.model)
        result.scene_id = sid
        return result
