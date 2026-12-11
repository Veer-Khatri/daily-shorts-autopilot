"""Hook Optimizer Plugin: sharpens the opening 3-second hook and Shorts title for retention."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import call_gemini_structured
from src.script_gen import Scene, VideoScript, _validate_script_safety

logger = logging.getLogger(__name__)


class OptimizedHook(BaseModel):
    """Sharpened opening hook and title."""

    hook_narration: str = Field(
        description="Scroll-stopping opening sentence (strictly 6 to 13 words, factual, curiosity-driven, no emojis/hashtags)."
    )
    title: str = Field(
        description="Punchy YouTube Shorts title under 65 characters ending with #Shorts."
    )


class HookOptimizerPlugin:
    """Optimizes Scene 1's opening 3 seconds and video title for higher retention."""

    name = "hook_optimizer"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key or not script.scenes:
            return script

        first_scene = script.scenes[0]
        rest_summary = " ".join(s.narration for s in script.scenes[1:3])
        prompt = f"""Sharpen the 3-second opening hook and title for this short video.

Rules:
- Keep Scene 1 strictly factual/consistent, clean, and family-friendly (no exaggeration or fake claims).
- Opening hook must be 6 to 13 words long, punchy, spoken naturally, and create an immediate curiosity gap.
- If this is a riddle or puzzle, NEVER spoil or reveal the answer in Scene 1 or in the Title.
- Never start with "Did you know", "Have you ever", "In this video", or "Hello".
- Title must be under 65 characters and end with #Shorts.

Current Title: {script.title}
Current Hook (Scene 1): {first_scene.narration}
Next Context: {rest_summary}
"""
        opt = call_gemini_structured(
            api_key=ctx.cfg.gemini_api_key,
            prompt=prompt,
            schema_cls=OptimizedHook,
            preferred_model="gemini-3.5-flash-lite",
            fallback_model=ctx.cfg.gemini_model,
        )

        new_scenes = list(script.scenes)
        if opt.hook_narration.strip():
            new_scenes[0] = Scene(
                narration=opt.hook_narration.strip(),
                pexels_query=first_scene.pexels_query,
            )
        new_title = opt.title.strip() or script.title
        if "#shorts" not in new_title.lower():
            new_title = f"{new_title[:58].rstrip()} #Shorts"

        updated = script.model_copy(update={"title": new_title, "scenes": new_scenes})
        _validate_script_safety(updated)
        logger.info("Hook Optimizer refined Scene 1 & title: %s", updated.title)
        return updated
