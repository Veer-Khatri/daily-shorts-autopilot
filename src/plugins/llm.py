"""Shared Gemini structured-output helper with fast timeouts and multi-model free-tier fallback."""

from __future__ import annotations

import logging
from typing import TypeVar

from google import genai
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite",
    "gemma-4-26b-a4b-it",
]


def call_gemini_structured(
    api_key: str,
    prompt: str,
    schema_cls: type[T],
    preferred_model: str = "gemini-3.5-flash-lite",
    fallback_model: str = "gemini-4-hydrogen",
) -> T:
    """Invoke Gemini Interactions API with fast retries and automatic free-tier model fallback."""
    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": 35_000,
            "retry_options": {"attempts": 2, "initial_delay": 1.0, "max_delay": 4.0},
        },
    )

    models: list[str] = []
    for m in [preferred_model, fallback_model, *DEFAULT_MODEL_CHAIN]:
        if m and m not in models:
            models.append(m)

    last_err: Exception | None = None
    for model in models:
        try:
            logger.info("Calling Gemini model: %s", model)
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
            logger.warning("Gemini model %s failed: %s", model, exc)
            last_err = exc
    raise RuntimeError(f"All Gemini models failed: {last_err}")
