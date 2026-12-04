"""AI script and scene generation using the Gemini API free tier."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from google import genai
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class Scene(BaseModel):
    """Single visual + narration segment of the short video."""

    narration: str = Field(
        description="Spoken narration for this scene (1-2 short punchy sentences, natural spoken English, no emojis or hashtags)."
    )
    pexels_query: str = Field(
        description="2-4 concrete visual keywords for searching stock B-roll video on Pexels (e.g., 'deep ocean jellyfish', 'astronaut space earth', 'brain neurons glowing')."
    )


class VideoScript(BaseModel):
    """Structured short-video script and metadata."""

    topic_key: str = Field(
        description="Short 3-6 word unique identifier for the core topic so future videos do not repeat it."
    )
    title: str = Field(
        description="Catchy YouTube Shorts title under 70 characters including #Shorts at the end."
    )
    youtube_description: str = Field(
        description="Engaging 2-3 sentence YouTube description followed by 4-6 relevant hashtags including #Shorts."
    )
    instagram_caption: str = Field(
        description="Engaging Instagram Reels caption with a question CTA and 6-10 relevant hashtags."
    )
    scenes: List[Scene] = Field(
        description="5 to 7 ordered scenes totaling ~85-115 words (~35-48 seconds spoken). Scene 1 MUST be an irresistible 1-sentence curiosity hook."
    )


def load_recent_topics(history_file: Path, limit: int = 100) -> list[str]:
    """Read previously used topic keys from history.json."""
    if not history_file.exists():
        return []
    try:
        data = json.loads(history_file.read_text(encoding="utf-8"))
        topics = data.get("topics", [])
        return [t.get("topic_key", "") for t in topics[-limit:] if t.get("topic_key")]
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read history file %s: %s", history_file, exc)
        return []


def record_topic(history_file: Path, script: VideoScript, published: dict[str, str]) -> None:
    """Append generated topic to history.json so it is never repeated."""
    data = {"topics": []}
    if history_file.exists():
        try:
            data = json.loads(history_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            data = {"topics": []}

    topics = data.setdefault("topics", [])
    topics.append(
        {
            "topic_key": script.topic_key,
            "title": script.title,
            "published": published,
        }
    )
    history_file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def generate_script(
    api_key: str,
    niche: str,
    recent_topics: list[str],
    model: str = "gemini-4-hydrogen",
    min_scenes: int = 5,
    max_scenes: int = 7,
) -> VideoScript:
    """Generate a unique, high-retention short-video script via Gemini Interactions API."""
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required.")

    avoid_block = ""
    if recent_topics:
        joined = "\n".join(f"- {t}" for t in recent_topics)
        avoid_block = f"\n\nDO NOT repeat or closely overlap with any of these previously covered topics:\n{joined}"

    prompt = f"""You are an elite viral short-form video producer for YouTube Shorts and Instagram Reels.

Create 1 complete short video script in the following niche:
"{niche}"

Requirements:
1. Total spoken word count across all scenes must be 85 to 115 words (around 35 to 48 seconds when spoken).
2. Break the script into {min_scenes} to {max_scenes} scenes.
3. Scene 1 MUST immediately open with an intriguing, scroll-stopping curiosity hook (no "Hello guys", no "In today's video", no meta-intros).
4. Every scene narration must be crisp, vivid, accurate, and easy to follow with spoken captions (avoid obscure acronyms or raw symbols like % — write "percent").
5. End the final scene with a surprising twist, memorable takeaway, or thought-provoking closing line.
6. Each scene's `pexels_query` must be 2 to 4 simple, visual English keywords that exist in stock video libraries (e.g., "lightning storm clouds", "clock gears closeup", "mountain night stars"). Avoid abstract words like "irony" or "quantum".
7. Ensure all facts are accurate and engaging.{avoid_block}
"""

    client = genai.Client(api_key=api_key)
    candidate_models = [model]
    if model != "gemini-3.5-flash-lite":
        candidate_models.append("gemini-3.5-flash-lite")

    last_err: Exception | None = None
    for candidate in candidate_models:
        try:
            logger.info("Generating script with Gemini model: %s", candidate)
            interaction = client.interactions.create(
                model=candidate,
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": VideoScript.model_json_schema(),
                },
            )
            script = VideoScript.model_validate_json(interaction.output_text)
            if not script.scenes:
                raise ValueError("Gemini returned an empty scenes list.")
            return script
        except Exception as exc:
            logger.warning("Gemini model %s failed: %s", candidate, exc)
            last_err = exc

    raise RuntimeError(f"All Gemini models failed: {last_err}")
