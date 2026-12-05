"""Shared Gemini structured-output helper for plugins (prefers fast free-tier model)."""

from __future__ import annotations

import logging
from typing import TypeVar

from google import genai
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def call_gemini_structured(
    api_key: str,
    prompt: str,
    schema_cls: type[T],
    preferred_model: str = "gemini-3.5-flash-lite",
    fallback_model: str = "gemini-4-hydrogen",
) -> T:
    """Invoke Gemini Interactions API with structured JSON output and automatic fallback."""
    client = genai.Client(api_key=api_key)
    models = [preferred_model]
    if fallback_model and fallback_model != preferred_model:
        models.append(fallback_model)

    last_err: Exception | None = None
    for model in models:
        try:
            interaction = client.interactions.create(
                model=model,
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema_cls.model_json_schema(),
                },
            )
            return schema_cls.model_validate_json(interaction.output_text)
        except Exception as exc:
            logger.warning("Plugin Gemini call failed on %s: %s", model, exc)
            last_err = exc
    raise RuntimeError(f"All plugin Gemini models failed: {last_err}")
