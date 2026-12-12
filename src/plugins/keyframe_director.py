"""Keyframe Director Plugin: maps scenes to reusable character & background keyframes."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import call_gemini_structured
from src.script_gen import Scene, VideoScript

logger = logging.getLogger(__name__)

VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".svg"}
ALLOWED_MOTIONS = {"push_in", "pull_out", "pan_left", "pan_right"}


class KeyframeChoice(BaseModel):
    character_keyframe: str = Field(description="Exact character keyframe ID from the provided list.")
    background_keyframe: str = Field(description="Exact background keyframe ID from the provided list.")
    camera_motion: str = Field(description="One of: push_in, pull_out, pan_left, pan_right.")
    callout_badge: str = Field(description="Short 1-3 word uppercase visual label (never spoil riddle answers early).")


class KeyframePlan(BaseModel):
    scenes: List[KeyframeChoice]


def discover_keyframes(keyframes_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Scan assets/keyframes/characters and backgrounds plus manifest.json descriptions."""
    manifest_path = keyframes_dir / "manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    char_desc = manifest.get("characters", {})
    bg_desc = manifest.get("backgrounds", {})

    chars: dict[str, str] = {}
    char_dir = keyframes_dir / "characters"
    if char_dir.exists():
        for p in sorted(char_dir.iterdir()):
            if p.suffix.lower() in VALID_EXTS:
                chars[p.stem] = str(char_desc.get(p.stem, f"Custom character keyframe '{p.stem}'"))

    bgs: dict[str, str] = {}
    bg_dir = keyframes_dir / "backgrounds"
    if bg_dir.exists():
        for p in sorted(bg_dir.iterdir()):
            if p.suffix.lower() in VALID_EXTS:
                bgs[p.stem] = str(bg_desc.get(p.stem, f"Custom background keyframe '{p.stem}'"))

    return chars, bgs


class KeyframeDirectorPlugin:
    """Assigns recurring character poses and background keyframes to every scene."""

    name = "keyframe_director"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key or not script.scenes:
            return script

        keyframes_dir = ctx.cfg.project_root / "assets" / "keyframes"
        chars, bgs = discover_keyframes(keyframes_dir)
        if not chars or not bgs:
            logger.warning("No character/background keyframes found in %s; skipping KeyframeDirector.", keyframes_dir)
            return script

        char_lines = "\n".join(f"- {k}: {v}" for k, v in chars.items())
        bg_lines = "\n".join(f"- {k}: {v}" for k, v in bgs.items())
        scenes_text = "\n".join(f"{i}. {s.narration}" for i, s in enumerate(script.scenes))

        prompt = f"""Direct each scene of this short video using ONLY the registered character and background keyframes below.

AVAILABLE CHARACTER KEYFRAMES:
{char_lines}

AVAILABLE BACKGROUND KEYFRAMES:
{bg_lines}

Rules:
- Return exactly {len(script.scenes)} scene choices in order.
- Choose `character_keyframe` from the exact character IDs above (e.g., curious on hook, thinking on clues/pause, shocked on twist, aha on reveal).
- Choose `background_keyframe` from the exact background IDs above (keep environment consistent across scenes of the same setting).
- Choose `camera_motion` from: push_in, pull_out, pan_left, pan_right.
- `callout_badge` must be 1-3 uppercase words (never spoil riddle answers before the final reveal).

Title: {script.title}
Scenes:
{scenes_text}
"""
        plan = call_gemini_structured(
            api_key=ctx.cfg.gemini_api_key,
            prompt=prompt,
            schema_cls=KeyframePlan,
            preferred_model="gemini-3.5-flash-lite",
            fallback_model=ctx.cfg.gemini_model,
        )
        if len(plan.scenes) != len(script.scenes):
            return script

        default_char = next(iter(chars))
        default_bg = next(iter(bgs))
        new_scenes: list[Scene] = []
        for s, ch in zip(script.scenes, plan.scenes):
            c_key = ch.character_keyframe.strip()
            b_key = ch.background_keyframe.strip()
            motion = ch.camera_motion.strip().lower()
            new_scenes.append(
                s.model_copy(
                    update={
                        "character_keyframe": c_key if c_key in chars else default_char,
                        "background_keyframe": b_key if b_key in bgs else default_bg,
                        "motion_style": motion if motion in ALLOWED_MOTIONS else "push_in",
                        "callout_badge": ch.callout_badge.strip().upper()[:24],
                    }
                )
            )

        logger.info("Keyframe Director mapped %d scenes to reference keyframes.", len(new_scenes))
        return script.model_copy(update={"scenes": new_scenes})
