"""Shared /v1/responses request-body construction for text + image prompting.

Both the synchronous runner (`llm.run_pass`) and the Batch-API builder
(`batch.make_batch_request`) send the same structured-JSON `/v1/responses`
payload; they differ only in (a) whether images accompany the text, (b)
reasoning effort / text verbosity, and (c) the prompt-cache fields batch jobs
use. Centralizing the body here keeps the text, image, sync, and batch call
sites from drifting apart (they each used to hand-roll this dict).
"""

from pydantic import BaseModel


def enforce_additional_properties(schema: dict) -> dict:
    """Make a Pydantic-generated schema OpenAI strict-mode compliant.

    Recursively (1) sets additionalProperties: false on every object schema and
    (2) forces `required` to list every key in `properties`. OpenAI strict mode
    rejects schemas where any property is missing from `required`, even if the
    Pydantic model gave it a default — defaults aren't honored there, so the
    field must always be emitted (use empty-string sentinels in the model).
    """
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            schema["additionalProperties"] = False
            if "properties" in schema:
                schema["required"] = list(schema["properties"].keys())
        for value in schema.values():
            if isinstance(value, dict):
                enforce_additional_properties(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        enforce_additional_properties(item)
    return schema


def build_responses_body(
    system: str,
    user: str,
    schema: type[BaseModel],
    model: str,
    *,
    images: list[str] | None = None,
    effort: str = "medium",
    verbosity: str = "low",
    prompt_cache_key: str | None = None,
    prompt_cache_retention: str | None = None,
    service_tier: str | None = None,
) -> dict:
    """Compose kwargs for ``client.responses.create(**body)``.

    ``images`` is an optional list of image data URLs (see
    ``lfvqa.common.images.png_to_data_url``). When present, the prompt is sent as a
    single user message whose content is the text instructions followed by each
    image, so the cacheable prefix stays text-only and different images can
    still share the leading prompt prefix. When absent, the prompt is sent as a
    plain string ``input`` — byte-for-byte the original text-only shape.

    ``effort`` / ``verbosity`` are explicit parameters because the call sites
    historically differ (the sync runner used medium/low, the batch builder
    high/high). They are threaded through rather than hardcoded so each caller
    preserves its existing behavior; harmonize them later if desired.
    """
    json_schema = enforce_additional_properties(schema.model_json_schema())
    full_prompt = f"{system}\n\n{user}"

    model_input: object
    if images:
        content: list[dict] = [{"type": "input_text", "text": full_prompt}]
        content.extend({"type": "input_image", "image_url": url} for url in images)
        model_input = [{"role": "user", "content": content}]
    else:
        model_input = full_prompt

    body: dict = {
        "model": model,
        "input": model_input,
        "reasoning": {"effort": effort},
        "text": {
            "verbosity": verbosity,
            "format": {
                "type": "json_schema",
                "name": schema.__name__,
                "schema": json_schema,
            },
        },
    }
    if prompt_cache_key is not None:
        body["prompt_cache_key"] = prompt_cache_key
    if prompt_cache_retention is not None:
        body["prompt_cache_retention"] = prompt_cache_retention
    if service_tier is not None:
        # "flex" = batch pricing (50% off) on the live API, with occasional 429
        # Resource Unavailable (not charged) and slower responses. Same model,
        # same output distribution — which is why the response cache does NOT
        # namespace on it: a cached answer is equally valid at any tier.
        body["service_tier"] = service_tier
    return body
