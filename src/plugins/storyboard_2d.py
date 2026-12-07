"""2D Storyboard Plugin: directs themes, motions, and custom Gemini-drawn 2D vector SVGs per scene."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List

import resvg_py
from google import genai
from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import DEFAULT_MODEL_CHAIN, call_gemini_structured
from src.script_gen import Scene, VideoScript

logger = logging.getLogger(__name__)

ALLOWED_THEMES = {"space", "ocean", "nature", "science", "history", "body", "tech", "mystery"}
ALLOWED_MOTIONS = {"float", "pulse", "bounce", "glide", "orbit"}


class Scene2DSpec(BaseModel):
    visual_theme: str = Field(
        description="One of: space, ocean, nature, science, history, body, tech, mystery."
    )
    primary_icon: str = Field(
        description="1-2 simple concrete English nouns as fallback icon (e.g., 'cow', 'brain', 'earth', 'rocket')."
    )
    secondary_icons: List[str] = Field(
        description="2 concrete 1-word fallback props (e.g., ['leaf', 'sparkles'])."
    )
    motion_style: str = Field(
        description="One of: float, pulse, bounce, glide, orbit."
    )
    callout_badge: str = Field(
        description="Short punchy 1-3 word uppercase visual label summarizing this scene (e.g., '4 COMPARTMENTS', '3 HEARTS')."
    )


class Storyboard2DPlan(BaseModel):
    scenes: List[Scene2DSpec]


def _extract_valid_svg(raw_text: str) -> str:
    start = raw_text.find("<svg")
    end = raw_text.rfind("</svg>")
    if start == -1 or end == -1:
        raise ValueError("No <svg>...</svg> block found in model output.")
    svg = raw_text[start : end + 6].strip()
    # Validate renderability with resvg_py
    png_bytes = resvg_py.svg_to_bytes(svg, width=256, height=256)
    if len(png_bytes) < 500:
        raise ValueError("Rendered SVG produced empty image.")
    return svg


def _generate_scene_svg(
    api_key: str,
    preferred_model: str,
    title: str,
    scene_idx: int,
    scene: Scene,
    theme: str,
    badge: str,
) -> str:
    """Generate a custom Kurzgesagt-style 2D vector SVG illustration for a single scene."""
    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": 35_000,
            "retry_options": {"attempts": 2, "initial_delay": 1.0, "max_delay": 4.0},
        },
    )
    prompt = f"""Draw a vibrant, clean, Kurzgesagt / TED-Ed style 2D flat-vector SVG illustration that visually depicts this exact scene.

Video Title: {title}
Scene {scene_idx + 1} Narration: "{scene.narration}"
Visual Theme: {theme}

STRICT SVG RULES:
1. Output ONLY valid <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 900">...</svg> XML (no markdown backticks, no explanation).
2. TRANSPARENT BACKGROUND ONLY: Do NOT draw a full 900x900 background rectangle (the animated backdrop renders behind it).
3. Center the main characters/objects/diagram cleanly inside x=80..820, y=80..820 with bold outlines, soft gradients/glows, and rich flat colors.
4. Illustrate the ACTUAL subject of the narration (e.g., cartoon cow eating grass, cutaway of 4 labeled stomach chambers, glowing microbes breaking down fibers, animated arrows showing food flow, etc.).
5. Keep any text labels inside the diagram ultra-short (1-2 words max, crisp sans-serif, high contrast). NEVER draw header title pills, duplicate badges, or bottom subtitle boxes inside the SVG.
6. Ensure clean valid XML (close all tags, escape '&' as '&amp;')."""

    models: list[str] = []
    for m in ["gemini-3.5-flash-lite", preferred_model, *DEFAULT_MODEL_CHAIN]:
        if m and m not in models:
            models.append(m)

    for model in models:
        try:
            resp = client.interactions.create(model=model, input=prompt)
            return _extract_valid_svg(resp.output_text or "")
        except Exception as exc:
            logger.debug("SVG generation failed for scene %d on %s: %s", scene_idx + 1, model, exc)
    return ""


class Storyboard2DPlugin:
    """Plans cohesive 2D themes/motions and generates custom 2D vector SVG scenes."""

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
- `primary_icon` MUST be a simple concrete real-world object/animal/symbol (1-2 words).
- `secondary_icons` MUST be 2 simple concrete props.
- `motion_style` MUST be one of: float, pulse, bounce, glide, orbit.
- `callout_badge` MUST be a short 1-3 word uppercase key fact label.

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

        specs: list[tuple[int, Scene, str, str, list[str], str, str]] = []
        for idx, (s, spec) in enumerate(zip(script.scenes, plan.scenes)):
            theme = spec.visual_theme.strip().lower()
            if theme not in ALLOWED_THEMES:
                theme = "science"
            motion = spec.motion_style.strip().lower()
            if motion not in ALLOWED_MOTIONS:
                motion = "float"
            sec = [x.strip() for x in spec.secondary_icons if x.strip()][:2]
            badge = spec.callout_badge.strip().upper()[:24]
            specs.append(
                (idx, s, theme, spec.primary_icon.strip() or s.pexels_query, sec or ["sparkles", "star"], motion, badge)
            )

        # Generate custom 2D SVG illustration per scene concurrently
        svgs: dict[int, str] = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(
                    _generate_scene_svg,
                    ctx.cfg.gemini_api_key,
                    ctx.cfg.gemini_model,
                    script.title,
                    idx,
                    s,
                    theme,
                    badge,
                ): idx
                for idx, s, theme, _, _, _, badge in specs
            }
            for fut, idx in futures.items():
                try:
                    svgs[idx] = fut.result(timeout=45)
                except Exception as exc:
                    logger.warning("Custom SVG generation failed for scene %d: %s", idx + 1, exc)
                    svgs[idx] = ""

        new_scenes: list[Scene] = []
        custom_count = 0
        for idx, s, theme, p_icon, sec, motion, badge in specs:
            svg_code = svgs.get(idx, "")
            if svg_code:
                custom_count += 1
            new_scenes.append(
                s.model_copy(
                    update={
                        "visual_theme": theme,
                        "primary_icon": p_icon,
                        "secondary_icons": sec,
                        "motion_style": motion,
                        "callout_badge": badge,
                        "foreground_svg": svg_code,
                    }
                )
            )

        logger.info(
            "Storyboard 2D generated custom vector SVGs for %d/%d scenes.",
            custom_count,
            len(new_scenes),
        )
        return script.model_copy(update={"scenes": new_scenes})
