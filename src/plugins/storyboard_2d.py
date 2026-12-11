"""2D Storyboard Plugin: directs themes, motions, and custom 2D vector/ink-wash SVGs per scene."""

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

VECTOR_THEMES = {"space", "ocean", "nature", "science", "history", "body", "tech", "mystery"}
INK_THEMES = {"ink_parchment", "ink_mist", "ink_bamboo", "ink_midnight", "ink_sunset"}
ALLOWED_MOTIONS = {"float", "pulse", "bounce", "glide", "orbit"}


class Scene2DSpec(BaseModel):
    visual_theme: str = Field(
        description="Theme name from the allowed list in the prompt."
    )
    primary_icon: str = Field(
        description="1-2 simple concrete English nouns as fallback icon (e.g., 'lantern', 'key', 'owl', 'door')."
    )
    secondary_icons: List[str] = Field(
        description="2 concrete 1-word fallback props (e.g., ['leaf', 'sparkles'])."
    )
    motion_style: str = Field(
        description="One of: float, pulse, bounce, glide, orbit."
    )
    callout_badge: str = Field(
        description="Short punchy 1-3 word uppercase visual label summarizing this scene (e.g., 'THE RIDDLE', 'THINK FAST', 'THE ANSWER')."
    )


class Storyboard2DPlan(BaseModel):
    scenes: List[Scene2DSpec]


def _extract_valid_svg(raw_text: str) -> str:
    start = raw_text.find("<svg")
    end = raw_text.rfind("</svg>")
    if start == -1 or end == -1:
        raise ValueError("No <svg>...</svg> block found in model output.")
    svg = raw_text[start : end + 6].strip()
    png_bytes = resvg_py.svg_to_bytes(svg, width=256, height=256)
    if len(png_bytes) < 500:
        raise ValueError("Rendered SVG produced empty image.")
    return svg


def _generate_scene_svg(
    api_key: str,
    preferred_model: str,
    title: str,
    scene_idx: int,
    total_scenes: int,
    scene: Scene,
    theme: str,
    visual_style: str,
) -> str:
    """Generate a custom 2D SVG illustration (Ink Wash Sumi-e or Flat Vector) for a single scene."""
    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": 35_000,
            "retry_options": {"attempts": 2, "initial_delay": 1.0, "max_delay": 4.0},
        },
    )

    if visual_style == "ink_wash":
        style_block = """Draw a traditional East Asian Sumi-e ink wash and watercolor brush painting as an SVG illustration.
ART STYLE RULES:
- Use expressive tapered black/charcoal calligraphy brush strokes (#1C1B19, #292524) with varying stroke widths and round caps.
- Layer soft translucent grey, slate, indigo, or warm sepia ink-wash clouds/shadows using <defs><filter id="wash"><feGaussianBlur stdDeviation="8"/></filter></defs> and opacity 0.2 to 0.55.
- Add subtle ink-splatter dots and 1 restrained focal pigment accent (e.g., vermilion crimson #B91C1C, warm amber glow #D97706, or muted jade #3F6212) — NO neon or harsh plastic colors.
- If this is an early riddle clue scene (before the final reveal), depict the mystery/clues atmospherically WITHOUT spoiling the answer."""
    else:
        style_block = """Draw a vibrant, clean, Kurzgesagt / TED-Ed style 2D flat-vector SVG illustration.
ART STYLE RULES:
- Bold outlines, soft gradients/glows, and rich flat colors."""

    prompt = f"""{style_block}

Video Title: {title}
Scene {scene_idx + 1} of {total_scenes} Narration: "{scene.narration}"
Backdrop Theme: {theme}

STRICT SVG RULES:
1. Output ONLY valid <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 900">...</svg> XML (no markdown backticks, no explanation).
2. TRANSPARENT BACKGROUND ONLY: Do NOT draw a full 900x900 background rectangle (the animated paper/sky backdrop renders behind it).
3. Center the main scene/characters/objects cleanly inside x=80..820, y=80..820.
4. Keep any text labels inside the art ultra-short (1-2 words max) or omit text entirely. NEVER draw header title pills, duplicate badges, or bottom subtitle boxes inside the SVG.
5. Ensure valid XML (close all tags, escape '&' as '&amp;', unique filter/gradient IDs)."""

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
    """Plans cohesive 2D themes/motions and generates custom 2D Ink Wash or Vector SVG scenes."""

    name = "storyboard_2d"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key or not script.scenes:
            return script

        visual_style = str(ctx.cfg.raw.get("video", {}).get("visual_style", "ink_wash")).strip().lower()
        allowed_themes = INK_THEMES if visual_style == "ink_wash" else VECTOR_THEMES
        default_theme = "ink_parchment" if visual_style == "ink_wash" else "science"
        themes_csv = ", ".join(sorted(allowed_themes))

        scenes_text = "\n".join(
            f"{i}. Narration: {s.narration}" for i, s in enumerate(script.scenes)
        )
        prompt = f"""Design a cohesive 2D animation storyboard ({visual_style} style) for each of these {len(script.scenes)} scenes.

Rules:
- Return exactly {len(script.scenes)} scene specs in order.
- `visual_theme` MUST be one of: {themes_csv}.
- `primary_icon` MUST be a simple concrete real-world object/animal/symbol (1-2 words).
- `secondary_icons` MUST be 2 simple concrete props.
- `motion_style` MUST be one of: float, pulse, bounce, glide, orbit.
- `callout_badge` MUST be a short 1-3 word uppercase visual label (e.g., "THE RIDDLE", "CLUE #1", "THINK FAST", "THE ANSWER"). For riddles, NEVER spoil the answer in early badges.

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
            if theme not in allowed_themes:
                theme = default_theme
            motion = spec.motion_style.strip().lower()
            if motion not in ALLOWED_MOTIONS:
                motion = "float"
            sec = [x.strip() for x in spec.secondary_icons if x.strip()][:2]
            badge = spec.callout_badge.strip().upper()[:24]
            specs.append(
                (idx, s, theme, spec.primary_icon.strip() or s.pexels_query, sec or ["sparkles", "star"], motion, badge)
            )

        svgs: dict[int, str] = {}
        total_scenes = len(specs)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(
                    _generate_scene_svg,
                    ctx.cfg.gemini_api_key,
                    ctx.cfg.gemini_model,
                    script.title,
                    idx,
                    total_scenes,
                    s,
                    theme,
                    visual_style,
                ): idx
                for idx, s, theme, _, _, _, _ in specs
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
            "Storyboard 2D (%s) generated custom SVGs for %d/%d scenes.",
            visual_style,
            custom_count,
            len(new_scenes),
        )
        return script.model_copy(update={"scenes": new_scenes})
