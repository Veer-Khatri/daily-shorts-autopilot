"""Modular plugin architecture for Daily Shorts Autopilot."""

from src.plugins.base import PluginContext, ShortPlugin, run_script_plugins
from src.plugins.broll_enhancer import BRollEnhancerPlugin
from src.plugins.fact_checker import FactCheckerPlugin
from src.plugins.hook_optimizer import HookOptimizerPlugin
from src.plugins.seo_optimizer import SEOOptimizerPlugin

BUILTIN_PLUGINS = {
    "fact_checker": FactCheckerPlugin,
    "hook_optimizer": HookOptimizerPlugin,
    "broll_enhancer": BRollEnhancerPlugin,
    "seo_optimizer": SEOOptimizerPlugin,
}

__all__ = [
    "BUILTIN_PLUGINS",
    "PluginContext",
    "ShortPlugin",
    "run_script_plugins",
    "FactCheckerPlugin",
    "HookOptimizerPlugin",
    "BRollEnhancerPlugin",
    "SEOOptimizerPlugin",
]
