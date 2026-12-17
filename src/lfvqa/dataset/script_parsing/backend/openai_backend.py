"""OpenAI structured-output backend.

Every operation prompts an OpenAI model that returns schema-valid JSON via the
Responses API (`lfvqa.common.openai.run_pass`), which validates against the Pydantic
schema and caches the result under `cache_key`. `parse_page` sends the rendered
page as an image data URL. Prompts live in `prompts/openai/*.jinja`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from lfvqa.common.jinja import make_renderer
from lfvqa.common.openai.llm import init_client, run_pass
from lfvqa.common.images import png_to_data_url

from lfvqa.common.logging import get_logger
from ..schemas import (
    CharacterDescriptionList, CoreferenceResult, PageParse, SceneSummary,
)

log = get_logger("openai.backend")

_PROMPTS = Path(__file__).resolve().parent.parent / "prompts" / "openai"
_render = make_renderer(_PROMPTS)

PAGE_IMAGE_SYSTEM = _render("page_image_system")
SCENE_SUMMARY_SYSTEM = _render("scene_summary_system")
DESCRIBE_SYSTEM = _render("describe_system")
COREF_SYSTEM = _render("coref_system")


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

    def parse_page(self, *, script_id: str, page_number: int, total_pages: int,
                   png_bytes: bytes, cache_key: str) -> PageParse:
        user = _render("page_image_user", script_id=script_id,
                       page_number=page_number, total_pages=total_pages)
        return run_pass(
            system=PAGE_IMAGE_SYSTEM, user=user, schema=PageParse,
            cache_key=cache_key, model=self.model,
            images=[png_to_data_url(png_bytes)],
        )

    def summarize_scene(self, *, script_id: str, scene_number, heading: str,
                        scene_text: str, cache_key: str) -> str:
        user = _render("scene_summary_user", script_id=script_id,
                       scene_number=scene_number, heading=heading,
                       scene_text=scene_text)
        result = run_pass(system=SCENE_SUMMARY_SYSTEM, user=user, schema=SceneSummary,
                          cache_key=cache_key, model=self.model)
        return result.summary

    def describe_character(self, *, film_title: str, character_name: str,
                           scene_list: str, scene_summaries: str,
                           cache_key: str) -> str:
        user = _render("describe_user", film_title=film_title,
                       character_name=character_name, scene_list=scene_list,
                       scene_summaries=scene_summaries)
        result = run_pass(system=DESCRIBE_SYSTEM, user=user,
                          schema=CharacterDescriptionList,
                          cache_key=cache_key, model=self.model)
        return (result.characters[0].description if result.characters
                else f"{character_name} — minor character")

    def resolve_coref(self, *, film_title: str, names: list[str],
                      characters_with_descriptions: str,
                      characters_with_scenes: str, cache_key: str) -> CoreferenceResult:
        user = _render("coref_user", film_title=film_title, names=names,
                       characters_with_descriptions=characters_with_descriptions,
                       characters_with_scenes=characters_with_scenes)
        return run_pass(system=COREF_SYSTEM, user=user, schema=CoreferenceResult,
                        cache_key=cache_key, model=self.model)
