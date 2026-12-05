"""Retention Pacer Plugin: splits long scenes into faster ~3s cuts and sharpens loop endings."""

from __future__ import annotations

import logging
from typing import List

from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import call_gemini_structured
from src.script_gen import Scene, VideoScript, _validate_script_safety

logger = logging.getLogger(__name__)


class PacedScene(BaseModel):
    narration: str = Field(description="Short spoken phrase (6 to 14 words max) for fast ~2.5-3.5s visual pacing.")
    pexels_query: str = Field(description="2-4 concrete visual keywords distinct from neighboring scenes.")


class PacedScript(BaseModel):
    scenes: List[PacedScene] = Field(
        description="6 to 10 fast-paced scenes keeping total narration concise, factual, and ending with a loop-friendly closing line."
    )


class RetentionPacerPlugin:
    """Breaks long monologues into crisp sub-4s visual cuts so viewers stay hooked."""

    name = "retention_pacer"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key or not script.scenes:
            return script

        # Only invoke if any scene is overly long (>14 words) or fewer than 6 scenes
        needs_pacing = len(script.scenes) < 6 or any(len(s.narration.split()) > 14 for s in script.scenes)
        if not needs_pacing:
            return script

        scenes_text = "\n".join(
            f"{i}. ({len(s.narration.split())} words) {s.narration} [query: {s.pexels_query}]"
            for i, s in enumerate(script.scenes)
        )
        prompt = f"""Re-pace these scenes for maximum YouTube Shorts & Reels retention without changing any verified facts.

Rules:
- Keep ALL facts, numbers, and names 100% identical to the input (never invent new claims).
- Split any long scene (>14 words) into 2 shorter scenes of 6–13 words each, giving each cut a distinct concrete visual `pexels_query`.
- Keep Scene 1's opening hook punchy.
- Keep the final scene concise and loop-friendly.
- Return 6 to 10 scenes total, clean and family-friendly.

Title: {script.title}
Scenes:
{scenes_text}
"""
        paced = call_gemini_structured(
            api_key=ctx.cfg.gemini_api_key,
            prompt=prompt,
            schema_cls=PacedScript,
            preferred_model="gemini-3.5-flash-lite",
            fallback_model=ctx.cfg.gemini_model,
        )
        if not (5 <= len(paced.scenes) <= 12):
            return script

        new_scenes = [
            Scene(narration=s.narration.strip(), pexels_query=s.pexels_query.strip())
            for s in paced.scenes
            if s.narration.strip()
        ]
        if not new_scenes:
            return script

        updated = script.model_copy(update={"scenes": new_scenes})
        _validate_script_safety(updated)
        logger.info("Retention Pacer split script into %d fast visual cuts.", len(new_scenes))
        return updated
