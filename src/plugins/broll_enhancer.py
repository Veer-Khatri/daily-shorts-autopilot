"""Better B-Roll Plugin: upgrades visual search queries into concrete, cinematic B-roll terms."""

from __future__ import annotations

import logging
from typing import List

from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import call_gemini_structured
from src.script_gen import Scene, VideoScript

logger = logging.getLogger(__name__)


class EnhancedVisuals(BaseModel):
    """Upgraded concrete stock-footage search queries for each scene."""

    queries: List[str] = Field(
        description="One upgraded 2-4 word visual search query per scene, ordered 0..N-1. Concrete photographic nouns/scenes only."
    )


class BRollEnhancerPlugin:
    """Rewrites abstract or weak visual queries into vivid, stock-library-friendly B-roll keywords."""

    name = "broll_enhancer"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key:
            return script

        style = (ctx.cfg.broll_style or "realistic").strip()
        style_note = (
            f"Target visual style is '{style}' — pick scenic, moody, atmospheric stock-footage keywords "
            f"that pair naturally with a '{style}' aesthetic."
            if style.lower() not in {"realistic", "normal", "default"}
            else ""
        )
        scene_lines = "\n".join(
            f"{i}. Narration: {s.narration} | Current query: {s.pexels_query}"
            for i, s in enumerate(script.scenes)
        )
        prompt = f"""Upgrade these B-roll search queries so stock video libraries (Pixabay/Pexels) return stunning, atmospheric vertical visuals (never diagrams or text slides).
{style_note}

Rules:
- Return exactly {len(script.scenes)} queries, one per scene in order.
- Each query must be 2 to 4 concrete visual English words (objects, places, nature, people, space, animals, architecture, weather, close-ups).
- Good examples: "misty pine forest", "glowing lantern night", "ocean waves sunset", "tokyo neon rain", "ancient stone temple", "fire sparks dark".
- Bad examples: "human psychology", "memory concept", "economic growth", "scientific theory".

Scenes:
{scene_lines}
"""
        upgraded = call_gemini_structured(
            api_key=ctx.cfg.gemini_api_key,
            prompt=prompt,
            schema_cls=EnhancedVisuals,
            preferred_model="gemini-3.5-flash-lite",
            fallback_model=ctx.cfg.gemini_model,
        ).queries
        if len(upgraded) != len(script.scenes):
            return script

        new_scenes = [
            Scene(narration=s.narration, pexels_query=q.strip() or s.pexels_query)
            for s, q in zip(script.scenes, upgraded)
        ]
        logger.info("B-Roll Enhancer upgraded %d scene queries.", len(new_scenes))
        return script.model_copy(update={"scenes": new_scenes})
