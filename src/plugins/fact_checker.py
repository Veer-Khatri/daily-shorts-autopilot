"""Fact-Checker Plugin: verifies script claims against live Wikipedia sources + Gemini."""

from __future__ import annotations

import logging
from typing import List

import requests
from pydantic import BaseModel, Field

from src.plugins.base import PluginContext
from src.plugins.llm import call_gemini_structured
from src.script_gen import Scene, VideoScript, _validate_script_safety

logger = logging.getLogger(__name__)

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
HTTP_HEADERS = {"User-Agent": "DailyShortsAutopilot/1.0 (fact-checker plugin)"}


class ClaimQueries(BaseModel):
    """Search queries extracted from the script to look up reference articles."""

    queries: List[str] = Field(description="2 to 4 concise Wikipedia search queries for the core facts in the script.")


class SceneVerdict(BaseModel):
    """Fact-check verdict for a single scene."""

    scene_index: int = Field(description="0-based index of the scene.")
    is_accurate: bool = Field(description="True if all facts/numbers in the scene are accurate and supported.")
    issue: str = Field(default="", description="Brief note of any factual error or exaggeration found, or empty.")
    corrected_narration: str = Field(
        description="Accurate narration for this scene. Keep original if accurate; rewrite cleanly if inaccurate."
    )


class FactCheckReport(BaseModel):
    """Structured verification report for all scenes."""

    verdicts: List[SceneVerdict]


def fetch_wikipedia_evidence(queries: list[str], max_articles: int = 4) -> str:
    """Fetch intro extracts from Wikipedia for the given search queries (free, keyless)."""
    seen_titles: set[str] = set()
    excerpts: list[str] = []

    for q in queries[:4]:
        if len(excerpts) >= max_articles:
            break
        try:
            search_resp = requests.get(
                WIKIPEDIA_API_URL,
                headers=HTTP_HEADERS,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srlimit": 2,
                    "format": "json",
                },
                timeout=10,
            )
            search_resp.raise_for_status()
            hits = search_resp.json().get("query", {}).get("search", [])
            for hit in hits:
                title = hit.get("title", "")
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)

                ext_resp = requests.get(
                    WIKIPEDIA_API_URL,
                    headers=HTTP_HEADERS,
                    params={
                        "action": "query",
                        "prop": "extracts",
                        "exintro": "1",
                        "explaintext": "1",
                        "exchars": "1500",
                        "titles": title,
                        "format": "json",
                    },
                    timeout=10,
                )
                ext_resp.raise_for_status()
                pages = (ext_resp.json().get("query", {}).get("pages") or {}).values()
                for page in pages:
                    text = (page.get("extract") or "").strip()
                    if text:
                        excerpts.append(f"[{title}]\n{text}")
                if len(excerpts) >= max_articles:
                    break
        except requests.RequestException as exc:
            logger.warning("Wikipedia lookup failed for '%s': %s", q, exc)

    return "\n\n".join(excerpts)


class FactCheckerPlugin:
    """Verifies every factual claim against live Wikipedia articles and corrects inaccuracies."""

    name = "fact_checker"

    def process_script(self, script: VideoScript, ctx: PluginContext) -> VideoScript:
        if not ctx.cfg.gemini_api_key:
            return script

        script_dump = "\n".join(f"Scene {i}: {s.narration}" for i, s in enumerate(script.scenes))
        is_riddle = any(kw in f"{ctx.cfg.niche} {script.topic_key} {script.title}".lower() for kw in ("riddle", "puzzle", "mystery"))

        if is_riddle:
            verify_prompt = f"""You are a strict logic & consistency editor for riddle and puzzle Shorts.
Review every scene below to make sure the riddle is 100% logically consistent, fair, and solvable, and that any real-world facts mentioned are true.

Rules:
- Fictional riddle setups are expected — do NOT flag fictional scenarios as "false".
- DO flag and fix any logical contradiction where the final answer fails to match a clue in an earlier scene, or where a real-world scientific/math fact is wrong.
- Keep everything clean, family-friendly, and non-vulgar.
- Never spoil the final answer in Scene 1.
- If a scene is already consistent, set `is_accurate=true` and return the original narration unchanged.

Title: {script.title}
Scenes:
{script_dump}
"""
        else:
            # 1. Extract Wikipedia search queries for claims
            queries = call_gemini_structured(
                api_key=ctx.cfg.gemini_api_key,
                prompt=f"Extract 2 to 4 concise Wikipedia search queries to verify the facts in this script:\n\nTitle: {script.title}\n{script_dump}",
                schema_cls=ClaimQueries,
                preferred_model="gemini-3.5-flash-lite",
                fallback_model=ctx.cfg.gemini_model,
            ).queries

            # 2. Fetch live Wikipedia evidence
            evidence = fetch_wikipedia_evidence(queries)
            logger.info("Fact-checker fetched %d chars of Wikipedia reference data.", len(evidence))

            # 3. Verify and fix any inaccurate/exaggerated scenes
            verify_prompt = f"""You are a strict fact-checker for educational short-form videos.
Review every scene below against the Wikipedia reference excerpts AND established scientific/historical consensus.

Rules:
- If a number, date, name, or cause-effect claim is false, misleading, or unproven myth, mark `is_accurate=false` and rewrite `corrected_narration` to be 100% accurate while keeping the same punchy short-form length and tone.
- Keep everything clean, family-friendly, and non-vulgar.
- If a scene is already accurate, set `is_accurate=true` and return the original narration unchanged.

Script Title: {script.title}
Scenes:
{script_dump}

Reference Evidence:
{evidence or '(No Wikipedia excerpt retrieved; verify strictly against established facts.)'}
"""
        report = call_gemini_structured(
            api_key=ctx.cfg.gemini_api_key,
            prompt=verify_prompt,
            schema_cls=FactCheckReport,
            preferred_model="gemini-3.5-flash-lite",
            fallback_model=ctx.cfg.gemini_model,
        )

        verdict_map = {v.scene_index: v for v in report.verdicts}
        new_scenes: list[Scene] = []
        corrections = 0
        for idx, scene in enumerate(script.scenes):
            v = verdict_map.get(idx)
            if v and not v.is_accurate and v.corrected_narration.strip():
                corrections += 1
                logger.info("Fact-checker corrected Scene %d: %s", idx + 1, v.issue)
                ctx.notes.append(f"Fact-check fix (Scene {idx + 1}): {v.issue}")
                new_scenes.append(Scene(narration=v.corrected_narration.strip(), pexels_query=scene.pexels_query))
            else:
                new_scenes.append(scene)

        updated = script.model_copy(update={"scenes": new_scenes})
        _validate_script_safety(updated)
        logger.info("Fact-checker complete: %d scene(s) corrected.", corrections)
        return updated
