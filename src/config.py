"""Configuration loader for Daily Shorts Autopilot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration combining config.yaml and environment variables."""

    project_root: Path
    raw: dict[str, Any]

    # API Keys & Runtime Settings
    gemini_api_key: str
    gemini_model: str
    pexels_api_key: str
    pixabay_api_key: str
    niche: str
    custom_topic: str
    visual_mode: str
    broll_style: str
    gemini_tts_voice: str
    tts_voice: str
    tts_rate: str

    # Publishing flags
    enable_youtube: bool
    youtube_client_id: str
    youtube_client_secret: str
    youtube_refresh_token: str
    youtube_privacy_status: str

    enable_instagram: bool
    ig_user_id: str
    ig_access_token: str
    temp_upload_provider: str

    # Resolved paths
    output_dir: Path
    temp_dir: Path
    history_file: Path
    topic_queue_file: Path
    music_dir: Path


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load configuration from .env, environment variables, and config.yaml."""
    load_dotenv(PROJECT_ROOT / ".env")
    cfg_file = config_path or (PROJECT_ROOT / "config.yaml")
    with cfg_file.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    paths_cfg = raw.get("paths", {})
    content_cfg = raw.get("content", {})
    video_cfg = raw.get("video", {})

    output_dir = (PROJECT_ROOT / paths_cfg.get("output_dir", "output")).resolve()
    temp_dir = (PROJECT_ROOT / paths_cfg.get("temp_dir", "tmp")).resolve()
    history_file = (PROJECT_ROOT / paths_cfg.get("history_file", "data/history.json")).resolve()
    topic_queue_file = (PROJECT_ROOT / paths_cfg.get("topic_queue_file", "data/topic_queue.txt")).resolve()
    music_dir = (PROJECT_ROOT / paths_cfg.get("music_dir", "assets/music")).resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    history_file.parent.mkdir(parents=True, exist_ok=True)
    topic_queue_file.parent.mkdir(parents=True, exist_ok=True)
    music_dir.mkdir(parents=True, exist_ok=True)

    return AppConfig(
        project_root=PROJECT_ROOT,
        raw=raw,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        pexels_api_key=os.getenv("PEXELS_API_KEY", "").strip(),
        pixabay_api_key=os.getenv("PIXABAY_API_KEY", "").strip(),
        niche=os.getenv(
            "NICHE",
            content_cfg.get(
                "default_niche",
                "Clever, brain-teasing riddles and lateral thinking puzzles with suspenseful reveals",
            ),
        ).strip(),
        custom_topic=os.getenv("CUSTOM_TOPIC", "").strip(),
        visual_mode=(os.getenv("VISUAL_MODE", "") or str(video_cfg.get("visual_mode", "word_roll"))).strip().lower() or "word_roll",
        broll_style=(os.getenv("BROLL_STYLE", "") or str(video_cfg.get("broll_style", "realistic"))).strip() or "realistic",
        gemini_tts_voice=(os.getenv("GEMINI_TTS_VOICE", "") or str(content_cfg.get("gemini_tts_voice", "Charon"))).strip() or "Charon",
        tts_voice=os.getenv("TTS_VOICE", content_cfg.get("voice", "en-US-AndrewMultilingualNeural")).strip(),
        tts_rate=os.getenv("TTS_RATE", content_cfg.get("voice_rate", "+5%")).strip(),
        enable_youtube=_as_bool(os.getenv("ENABLE_YOUTUBE"), False),
        youtube_client_id=os.getenv("YOUTUBE_CLIENT_ID", "").strip(),
        youtube_client_secret=os.getenv("YOUTUBE_CLIENT_SECRET", "").strip(),
        youtube_refresh_token=os.getenv("YOUTUBE_REFRESH_TOKEN", "").strip(),
        youtube_privacy_status=os.getenv("YOUTUBE_PRIVACY_STATUS", "private").strip() or "private",
        enable_instagram=_as_bool(os.getenv("ENABLE_INSTAGRAM"), False),
        ig_user_id=os.getenv("IG_USER_ID", "").strip(),
        ig_access_token=os.getenv("IG_ACCESS_TOKEN", "").strip(),
        temp_upload_provider=os.getenv("TEMP_UPLOAD_PROVIDER", "github_release").strip() or "github_release",
        output_dir=output_dir,
        temp_dir=temp_dir,
        history_file=history_file,
        topic_queue_file=topic_queue_file,
        music_dir=music_dir,
    )
