"""2D Storyboard Plugin: directs themes, 2D vector characters/props, motion, and callout badges."""

from __future__ import annotations

import logging
from typing import List

from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import call_gemini_structured
from src.script_gen import Scene, VideoScript

logger = logging.getLogger(__name__)

ALLOWED_THEMES = {"space", "ocean", "nature", "science", "history", "body", "tech", "mystery"}
ALLOWED_MOTIONS = {"float", "pulse", "bounce", "glide", "orbit"}


class Scene2DSpec(BaseModel):
    visual_theme: str = Field(
        description="One of: space, ocean, nature, science, history, body, tech, mystery."
    )
    primary_icon: str = Field(
        description="1-2 simple concrete English nouns for the hero 2D vector illustration (e.g., 'cow', 'brain', 'earth', 'microscope', 'octopus', 'rocket', 'castle')."
    )
    secondary_icons: List[str] = Field(
        description="Exactly 2 or 3 simple concrete 1-word 2D prop icons to animate around the hero (e.g., ['grass', 'leaf', 'sparkles'])."
    )
    motion_style: str = Field(
        description="One of: float, pulse, bounce, glide, orbit."
    )
    callout_badge: str = Field(
        description="Short punchy 1-3 word uppercase visual label summarizing this scene (e.g., '4 COMPARTMENTS', '3 HEARTS', '80% UNEXPLORED')."
    )


class Storyboard2DPlan(BaseModel):
    scenes: List[Scene2DSpec]


class Storyboard2DPlugin:
    """Plans cohesive Kurzgesagt/explainer-style 2D vector animations for every scene."""

    name = "storyboard_2d"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key or not script.scenes:
            return script

        scenes_text = "\n".join(
            f"{i}. Narration: {s.narration}" for i, s in enumerate(script.scenes)
        )
        prompt = f"""Design a clean, colorful 2D vector animation storyboard for each of these {len(script.scenes)} scenes.

Rules:
- Return exactly {len(script.scenes)} scene specs in order.
- `visual_theme` MUST be one of: space, ocean, nature, science, history, body, tech, mystery.
- `primary_icon` MUST be a simple, recognizable real-world object/animal/symbol (1-2 words, like "cow", "stomach", "brain", "planet earth", "telescope", "volcano", "hourglass", "crown", "dna", "lightning"). Never use abstract words.
- `secondary_icons` MUST be 2-3 simple concrete props (e.g., ["leaf", "sparkles", "sun"] or ["star", "rocket", "comet"]).
- `motion_style` MUST be one of: float, pulse, bounce, glide, orbit.
- `callout_badge` MUST be a short 1-3 word uppercase key fact label (e.g., "4 CHAMBERS", "2000 YEARS", "NO SLEEP").

Title: {script.title}
Scenes:
{scenes_text}
"""
        plan = call_gemini_structured(
            api_key=ctx.cfg.gemini_api_key,
            prompt=prompt,
            schema_cls=Storyboard2DPlan,
            preferred_model="gemini-3.5-flash-lite",
            fallback_model=ctx.cfg.gemini_model,
        )
        if len(plan.scenes) != len(script.scenes):
            return script

        new_scenes: list[Scene] = []
        for s, spec in zip(script.scenes, plan.scenes):
            theme = spec.visual_theme.strip().lower()
            if theme not in ALLOWED_THEMES:
                theme = "science"
            motion = spec.motion_style.strip().lower()
            if motion not in ALLOWED_MOTIONS:
                motion = "float"
            sec = [x.strip() for x in spec.secondary_icons if x.strip()][:3]
            badge = spec.callout_badge.strip().upper()[:24]
            new_scenes.append(
                s.model_copy(
                    update={
                        "visual_theme": theme,
                        "primary_icon": spec.primary_icon.strip() or s.pexels_query,
                        "secondary_icons": sec or ["sparkles", "star"],
                        "motion_style": motion,
                        "callout_badge": badge,
                    }
                )
            )

        logger.info("Storyboard 2D planned animated vector scenes for %d cuts.", len(new_scenes))
        return script.model_copy(update={"scenes": new_scenes})
