"""Base classes and runner for Daily Shorts Autopilot plugins."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.config import AppConfig
from src.script_gen import VideoScript

logger = logging.getLogger(__name__)


@dataclass
class PluginContext:
    """Shared context passed through the plugin pipeline."""

    cfg: AppConfig
    notes: list[str] = field(default_factory=list)


class ShortPlugin(Protocol):
    """Interface implemented by all script/media enrichment plugins."""

    name: str

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        """Transform, verify, or enrich the generated script before TTS/media fetching."""
        ...


def run_script_plugins(
    script: VideoScript,
    ctx: PluginContext,
    plugin_registry: dict[str, type[ShortPlugin]],
) -> VideoScript:
    """Execute all enabled plugins in order, failing gracefully if an optional plugin errors."""
    plugins_cfg: dict[str, Any] = ctx.cfg.raw.get("plugins", {})
    default_order = [
        "fact_checker",
        "hook_optimizer",
        "retention_pacer",
        "broll_enhancer",
        "storyboard_2d",
        "keyframe_director",
        "seo_optimizer",
    ]

    mode_plugin_map = {
        "broll_enhancer": {"stock_broll"},
        "storyboard_2d": {"2d_animation"},
        "keyframe_director": {"keyframes", "word_roll"},
    }

    for name in default_order:
        plugin_cls = plugin_registry.get(name)
        if not plugin_cls:
            continue
        if name in mode_plugin_map:
            if ctx.cfg.visual_mode not in mode_plugin_map[name]:
                continue
        else:
            p_cfg = plugins_cfg.get(name, {})
            if isinstance(p_cfg, dict) and p_cfg.get("enabled", True) is False:
                logger.info("Plugin '%s' is disabled in config.yaml.", name)
                continue
        try:
            plugin = plugin_cls()
            logger.info("Running plugin: %s", name)
            script = plugin.process_script(script, ctx)
        except Exception as exc:
            logger.warning("Plugin '%s' failed (%s); continuing with previous script state.", name, exc)

    return script
