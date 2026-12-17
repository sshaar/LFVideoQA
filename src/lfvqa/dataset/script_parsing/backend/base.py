"""Backend protocol for the script-parsing LLM operations.

A *backend* is how a stage talks to a model. Both backends turn the SAME
inputs into the SAME schema objects (`schemas.py`), so the stage orchestration
— PDF rendering, scene combining, character-context building, output writing —
is backend-agnostic; only the prompt + call + parse differ:

  * OpenAIBackend — structured JSON output (the model returns schema-valid JSON
    via the Responses API). One call -> one validated Pydantic object.
  * QwenBackend   — natural-language prompting against a local vLLM Qwen server,
    then regex-parsing the prose back into the schema object. Vision-capable
    (sends page images to a Qwen-VL model).

The four operations below cover every LLM call in the pipeline (Stage 2,
continuation-merging, is pure Python and uses no backend):

    parse_page          Stage 1   PDF page image  -> PageParse
    summarize_scene     Stage 3a  one scene        -> summary string
    describe_character  Stage 3b  one character    -> description string
    resolve_coref       Stage 4   roster chunk     -> CoreferenceResult

Stage 4 calls `resolve_coref` repeatedly: two chunked reduction rounds (≤16
names per call) shrink the roster, then a final call merges all survivors at
once, so there's no separate merge operation and a roster larger than one chunk
still resolves to its true size (it is not forced to fit a single 16-name call).

Each method takes a `cache_key` and is responsible for caching its own result
under that key, so repeated runs are free regardless of backend.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..schemas import CoreferenceResult, PageParse


@runtime_checkable
class ScriptParsingBackend(Protocol):
    """The contract every backend implements. See module docstring."""

    name: str
    model: str

    def parse_page(self, *, script_id: str, page_number: int, total_pages: int,
                   png_bytes: bytes, cache_key: str) -> PageParse:
        """Parse one rendered screenplay page into structured scenes/events."""
        ...

    def summarize_scene(self, *, script_id: str, scene_number, heading: str,
                        scene_text: str, cache_key: str) -> str:
        """Return a 2-4 sentence neutral summary of one scene."""
        ...

    def describe_character(self, *, film_title: str, character_name: str,
                           scene_list: str, scene_summaries: str,
                           cache_key: str) -> str:
        """Return a 2-4 sentence description of one character."""
        ...

    def resolve_coref(self, *, film_title: str, names: list[str],
                      characters_with_descriptions: str,
                      characters_with_scenes: str, cache_key: str) -> CoreferenceResult:
        """Group the explicit `names` (raw character cues) into canonical characters.

        `names` is the definitive roster the result must cover; it's passed
        through to the prompt and used to guarantee every name lands in exactly
        one group.
        """
        ...
