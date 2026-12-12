"""Modular plugin architecture for Daily Shorts Autopilot."""

from src.plugins.base import PluginContext, ShortPlugin, run_script_plugins
from src.plugins.broll_enhancer import BRollEnhancerPlugin
from src.plugins.fact_checker import FactCheckerPlugin
from src.plugins.hook_optimizer import HookOptimizerPlugin
from src.plugins.keyframe_director import KeyframeDirectorPlugin
from src.plugins.retention_pacer import RetentionPacerPlugin
from src.plugins.seo_optimizer import SEOOptimizerPlugin
from src.plugins.sound_designer import ensure_background_music
from src.plugins.storyboard_2d import Storyboard2DPlugin
from src.plugins.trend_scout import fetch_trending_topics

BUILTIN_PLUGINS = {
    "fact_checker": FactCheckerPlugin,
    "hook_optimizer": HookOptimizerPlugin,
    "retention_pacer": RetentionPacerPlugin,
    "broll_enhancer": BRollEnhancerPlugin,
    "storyboard_2d": Storyboard2DPlugin,
    "keyframe_director": KeyframeDirectorPlugin,
    "seo_optimizer": SEOOptimizerPlugin,
}

__all__ = [
    "BUILTIN_PLUGINS",
    "PluginContext",
    "ShortPlugin",
    "run_script_plugins",
    "FactCheckerPlugin",
    "HookOptimizerPlugin",
    "RetentionPacerPlugin",
    "BRollEnhancerPlugin",
    "Storyboard2DPlugin",
    "KeyframeDirectorPlugin",
    "SEOOptimizerPlugin",
    "fetch_trending_topics",
    "ensure_background_music",
]
