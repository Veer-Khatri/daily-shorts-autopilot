"""AI script and scene generation with custom topic queue, view-based optimization, and safety filters."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import requests
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Strict family-friendly / non-vulgar guardrail list (whole-word matched, lowercase)
DISALLOWED_PATTERNS = [
    r"\bnude\b",
    r"\bnudity\b",
    r"\bnaked\b",
    r"\bporn\w*\b",
    r"\bnsfw\b",
    r"\berotic\w*\b",
    r"\bfetish\w*\b",
    r"\bexplicit\b",
    r"\bstripper\b",
    r"\bboudoir\b",
    r"\bvulgar\w*\b",
    r"\bprofanit\w*\b",
    r"\bfuck\w*\b",
    r"\bshit\w*\b",
    r"\bbitch\w*\b",
    r"\bbastard\w*\b",
    r"\bslut\w*\b",
    r"\bwhore\w*\b",
]
_DISALLOWED_RE = re.compile("|".join(DISALLOWED_PATTERNS), re.IGNORECASE)


class Scene(BaseModel):
    """Single visual + narration segment of the short video."""

    narration: str = Field(
        description="Spoken narration for this scene (1-2 short punchy sentences, natural spoken English, no emojis or hashtags)."
    )
    pexels_query: str = Field(
        description="2-4 concrete visual keywords for searching stock media (e.g., 'deep ocean jellyfish', 'astronaut space earth', 'brain neurons glowing')."
    )
    visual_theme: str = Field(
        default="science",
        description="2D animation backdrop theme: space, ocean, nature, science, history, body, tech, or mystery.",
    )
    primary_icon: str = Field(
        default="",
        description="Single concrete 2D vector subject keyword (e.g., 'cow', 'brain', 'rocket', 'octopus', 'clock').",
    )
    secondary_icons: List[str] = Field(
        default_factory=list,
        description="2 to 3 supporting 2D vector prop keywords (e.g., ['herb', 'leaf', 'sparkles']).",
    )
    motion_style: str = Field(
        default="float",
        description="2D hero animation style: float, pulse, bounce, glide, or orbit.",
    )
    callout_badge: str = Field(
        default="",
        description="Short 1-3 word uppercase visual label for the scene (e.g., '4 CHAMBERS', '3 HEARTS'), or empty.",
    )
    foreground_svg: str = Field(
        default="",
        description="Optional custom transparent-background 2D vector SVG illustration (viewBox='0 0 900 900').",
    )
    character_keyframe: str = Field(
        default="host_curious",
        description="Character keyframe ID from assets/keyframes/characters/.",
    )
    background_keyframe: str = Field(
        default="midnight_study",
        description="Background keyframe ID from assets/keyframes/backgrounds/.",
    )


class VideoScript(BaseModel):
    """Structured short-video script and metadata."""

    topic_key: str = Field(
        description="Short 3-6 word unique identifier for the core topic so future videos do not repeat it."
    )
    title: str = Field(
        description="Catchy YouTube Shorts title under 70 characters including #Shorts at the end."
    )
    youtube_description: str = Field(
        description="Engaging 2-3 sentence YouTube description followed by 4-6 relevant hashtags including #Shorts."
    )
    instagram_caption: str = Field(
        description="Engaging Instagram Reels caption with a question CTA and 6-10 relevant hashtags."
    )
    tags: List[str] = Field(
        default_factory=list,
        description="5 to 10 concise YouTube discovery tags (no # symbol).",
    )
    scenes: List[Scene] = Field(
        description="5 to 7 ordered scenes totaling ~85-115 words (~35-48 seconds spoken). Scene 1 MUST be an irresistible 1-sentence curiosity hook."
    )


def _contains_disallowed_content(text: str) -> bool:
    return bool(_DISALLOWED_RE.search(text or ""))


def _validate_script_safety(script: VideoScript) -> None:
    parts = [
        script.topic_key,
        script.title,
        script.youtube_description,
        script.instagram_caption,
        *(s.narration for s in script.scenes),
        *(s.pexels_query for s in script.scenes),
    ]
    joined = " ".join(parts)
    if _contains_disallowed_content(joined):
        raise ValueError("Generated script tripped family-friendly safety filter (nudity/vulgarity disallowed).")


def pop_next_queued_topic(queue_file: Path) -> str | None:
    """Pop and return the first active topic line from data/topic_queue.txt, preserving comments."""
    if not queue_file.exists():
        return None
    lines = queue_file.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            remaining = lines[:idx] + lines[idx + 1 :]
            queue_file.write_text("\n".join(remaining).rstrip() + "\n", encoding="utf-8")
            return stripped
    return None


def _extract_youtube_video_id(url: str) -> str | None:
    if not url:
        return None
    m = re.search(r"(?:shorts/|v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def _fetch_public_youtube_views(video_id: str) -> int | None:
    """Best-effort public view count fetch without requiring extra OAuth scopes."""
    try:
        resp = requests.get(
            f"https://www.youtube.com/watch?v={video_id}",
            headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.9"},
            timeout=10,
        )
        if not resp.ok:
            return None
        match = re.search(r'"viewCount"\s*:\s*"(\d+)"', resp.text)
        if match:
            return int(match.group(1))
    except Exception:
        return None
    return None


def _load_history_data(history_file: Path) -> dict[str, Any]:
    if not history_file.exists():
        return {"topics": []}
    try:
        data = json.loads(history_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("topics"), list):
            return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read history file %s: %s", history_file, exc)
    return {"topics": []}


def refresh_history_views(history_file: Path, max_check: int = 15) -> dict[str, Any]:
    """Update view counts for recently published YouTube videos in history.json."""
    data = _load_history_data(history_file)
    topics = data["topics"]
    updated = False
    checked = 0

    for entry in reversed(topics):
        if checked >= max_check:
            break
        yt_url = (entry.get("published") or {}).get("youtube", "")
        vid_id = _extract_youtube_video_id(yt_url)
        if not vid_id:
            continue
        checked += 1
        views = _fetch_public_youtube_views(vid_id)
        if views is not None and views != entry.get("views"):
            entry["views"] = views
            updated = True

    if updated:
        history_file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


def load_topic_context(history_file: Path, limit: int = 100) -> tuple[list[str], list[str], list[str]]:
    """Return (all_recent_topic_keys, most_watched_summaries, latest_summaries)."""
    data = refresh_history_views(history_file)
    topics = data.get("topics", [])

    recent_keys = [t.get("topic_key", "") for t in topics[-limit:] if t.get("topic_key")]

    with_views = [t for t in topics if isinstance(t.get("views"), int) and t.get("views", 0) > 0]
    with_views.sort(key=lambda t: int(t.get("views", 0)), reverse=True)
    most_watched = [
        f"{t.get('title', t.get('topic_key'))} ({t.get('views')} views)"
        for t in with_views[:5]
    ]

    latest = [
        f"{t.get('title', t.get('topic_key'))}"
        for t in topics[-3:]
        if t.get("title") or t.get("topic_key")
    ]
    return recent_keys, most_watched, latest


def has_posted_today(history_file: Path) -> bool:
    """Return True if a scheduled video already succeeded today (UTC)."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    data = _load_history_data(history_file)
    for entry in reversed(data.get("topics", [])):
        if entry.get("date_utc") == today and entry.get("published"):
            return True
    return False


def record_topic(history_file: Path, script: VideoScript, published: dict[str, str]) -> None:
    """Append generated topic to history.json so it is never repeated."""
    data = _load_history_data(history_file)
    topics = data.setdefault("topics", [])
    topics.append(
        {
            "topic_key": script.topic_key,
            "title": script.title,
            "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "published": published,
            "views": 0,
        }
    )
    history_file.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def generate_script(
    api_key: str,
    niche: str,
    recent_topics: list[str],
    model: str = "gemini-4-hydrogen",
    min_scenes: int = 5,
    max_scenes: int = 7,
    custom_topic: str | None = None,
    most_watched: list[str] | None = None,
    latest_topics: list[str] | None = None,
    trending_topics: list[str] | None = None,
) -> VideoScript:
    """Generate a high-retention, family-friendly short-video script via Gemini."""
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required.")

    if custom_topic and _contains_disallowed_content(custom_topic):
        raise ValueError("Requested topic violates the clean-content policy (no nudity or vulgarity).")

    avoid_block = ""
    if recent_topics:
        joined = "\n".join(f"- {t}" for t in recent_topics)
        avoid_block = f"\n\nDO NOT repeat any of these previously covered topics:\n{joined}"

    if custom_topic:
        topic_directive = (
            f'USER-REQUESTED TOPIC (MUST USE THIS EXACT TOPIC):\n"{custom_topic}"\n'
            f'Keep it aligned with the channel style ({niche}).'
        )
    else:
        audience_signals = []
        if most_watched:
            audience_signals.append("MOST-WATCHED VIDEOS ON THIS CHANNEL:\n" + "\n".join(f"- {x}" for x in most_watched))
        if latest_topics:
            audience_signals.append("MOST RECENT VIDEOS:\n" + "\n".join(f"- {x}" for x in latest_topics))
        if trending_topics:
            audience_signals.append(
                "LIVE TRENDING TOPICS ON WIKIPEDIA TODAY (optional inspiration if relevant to niche):\n"
                + "\n".join(f"- {x}" for x in trending_topics)
            )

        if audience_signals:
            signals_text = "\n\n".join(audience_signals)
            topic_directive = f"""AUDIENCE-DRIVEN TOPIC SELECTION:
{signals_text}

Choose 1 brand-new, high-retention follow-up or closely related topic inspired by what the audience watched most (or the recent topic momentum) within the channel niche "{niche}".
Pick an angle with strong broad curiosity and viral binge-watch potential so viewers who liked those videos will watch all the way to the end."""
        else:
            topic_directive = f"""TOPIC SELECTION:
Pick 1 viral, curiosity-driven topic inside this niche: "{niche}"."""

    is_riddle = any(kw in f"{niche} {custom_topic or ''}".lower() for kw in ("riddle", "puzzle", "brain teaser", "mystery"))
    if is_riddle:
        riddle_block = """
RIDDLE & PUZZLE STRUCTURE (MANDATORY):
- Scene 1: Open with a bold challenge hook (e.g., "Most people miss this ancient riddle on the first try."). NEVER reveal or hint at the answer in Scene 1 or in the Title.
- Scenes 2 to 3: Present the riddle clues clearly and poetically so every detail matters.
- Scene 4: Give the viewer a brief suspenseful thinking cue (e.g., "Pause right here if you need a few more seconds to solve it.").
- Final 1-2 scenes: Reveal the clever answer cleanly and explain why every clue points directly to it.
- Pick a genuinely clever, fair, logical riddle (lateral thinking, detective mystery, wordplay, or classic logic puzzle)."""
    else:
        riddle_block = ""

    prompt = f"""You are an elite viral short-form video producer for YouTube Shorts and Instagram Reels.

{topic_directive}
{riddle_block}

STRICT CONTENT SAFETY POLICY (MANDATORY):
- Keep everything 100% clean, respectful, family-friendly, and advertiser-safe.
- NEVER include nudity, sexual or suggestive content, vulgarity, profanity, slurs, or graphic violence/gore.

Production Requirements:
1. Total spoken word count across all scenes must be 70 to 95 words (around 28 to 38 seconds when spoken — tight, high-completion pacing).
2. Break the script into {min_scenes} to {max_scenes} scenes.
3. Scene 1 MUST immediately open with an intriguing, scroll-stopping curiosity hook (no "Hello guys", no "In today's video", no meta-intros).
4. Every scene narration must be crisp, vivid, accurate, and easy to follow with spoken captions (avoid obscure acronyms or raw symbols like % — write "percent").
5. End the final scene with a surprising twist, memorable takeaway, or satisfying reveal.
6. Each scene's `pexels_query` must be 2 to 4 simple, visual English keywords that exist in stock media libraries (e.g., "lightning storm clouds", "clock gears closeup", "mountain night stars"). Avoid abstract words like "irony" or "quantum".
7. Ensure all facts/logic are accurate and engaging.{avoid_block}
"""

    from src.plugins.llm import call_gemini_structured

    script = call_gemini_structured(
        api_key=api_key,
        prompt=prompt,
        schema_cls=VideoScript,
        preferred_model=model,
        fallback_model="gemini-3.5-flash-lite",
    )
    if not script.scenes:
        raise ValueError("Gemini returned an empty scenes list.")
    _validate_script_safety(script)
    return script
