"""SEO & Engagement Optimizer Plugin: adds high-discovery tags and comment-driving CTAs."""

from __future__ import annotations

import logging
from typing import List

from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import call_gemini_structured
from src.script_gen import VideoScript, _validate_script_safety

logger = logging.getLogger(__name__)


class SEOPackage(BaseModel):
    """Optimized discovery tags and engagement captions."""

    tags: List[str] = Field(description="8 to 12 concise YouTube search tags (plain phrases, no # symbol).")
    youtube_description: str = Field(
        description="2-3 sentence YouTube description with a question CTA for comments + 5 hashtags including #Shorts."
    )
    instagram_caption: str = Field(
        description="Punchy Instagram Reels caption with a save/comment CTA + 8 hashtags."
    )


class SEOOptimizerPlugin:
    """Enriches tags, descriptions, and engagement CTAs for Shorts & Reels discovery."""

    name = "seo_optimizer"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key:
            return script

        prompt = f"""Generate high-discovery YouTube Shorts tags and engagement captions for this video.
Keep everything clean, accurate, and family-friendly.

Title: {script.title}
Topic: {script.topic_key}
Summary: {" ".join(s.narration for s in script.scenes)}
"""
        seo = call_gemini_structured(
            api_key=ctx.cfg.gemini_api_key,
            prompt=prompt,
            schema_cls=SEOPackage,
            preferred_model="gemini-3.5-flash-lite",
            fallback_model=ctx.cfg.gemini_model,
        )

        cleaned_tags = [t.lstrip("#").strip() for t in seo.tags if t.strip()][:12]
        updated = script.model_copy(
            update={
                "tags": cleaned_tags or script.tags,
                "youtube_description": seo.youtube_description.strip() or script.youtube_description,
                "instagram_caption": seo.instagram_caption.strip() or script.instagram_caption,
            }
        )
        _validate_script_safety(updated)
        logger.info("SEO Optimizer added %d YouTube discovery tags.", len(updated.tags))
        return updated
