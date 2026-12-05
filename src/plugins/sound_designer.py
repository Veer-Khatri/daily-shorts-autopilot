"""Sound Designer Plugin: auto-fetches clean CC0/free ambient instrumental BGM if none is provided."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
HTTP_HEADERS = {
    "User-Agent": "DailyShortsAutopilot/1.0 (https://github.com/Veer-Khatri/daily-shorts-autopilot)"
}

AUDIO_QUERIES = [
    "ambient instrumental",
    "MusicLFiles ambient",
    "Kevin Hartnell ambient",
    "instrumental background music",
]
BAD_AUDIO_KEYWORDS = ("speech", "interview", "podcast", "lecture", "sermon", "news", "vocal", "singing")


def ensure_background_music(music_dir: Path, temp_dir: Path) -> Path | None:
    """Return a local track from assets/music/ or fetch a free ambient instrumental track into temp_dir."""
    if music_dir.exists():
        existing = [p for p in music_dir.iterdir() if p.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg"}]
        if existing:
            return random.choice(existing)

    bgm_dir = temp_dir / "bgm"
    bgm_dir.mkdir(parents=True, exist_ok=True)
    cached = [p for p in bgm_dir.iterdir() if p.suffix.lower() in {".mp3", ".ogg", ".wav", ".m4a"}]
    if cached:
        return random.choice(cached)

    for q in AUDIO_QUERIES:
        try:
            resp = requests.get(
                WIKIMEDIA_API_URL,
                headers=HTTP_HEADERS,
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": f"{q} filetype:audio",
                    "gsrlimit": 12,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size",
                },
                timeout=15,
            )
            resp.raise_for_status()
            pages = list((resp.json().get("query", {}).get("pages") or {}).values())
            random.shuffle(pages)
            for page in pages:
                title = str(page.get("title", ""))
                title_l = title.lower()
                if any(bad in title_l for bad in BAD_AUDIO_KEYWORDS):
                    continue
                if not any(good in title_l for good in ("instrumental", "ambient", "piano", "musiclfiles", "lofi")):
                    continue
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                size = int(info.get("size") or 0)
                url = str(info.get("url") or "")
                mime = str(info.get("mime") or "").lower()
                if not url or size < 100_000 or size > 25 * 1024 * 1024:
                    continue
                if not any(ext in mime or title_l.endswith(ext) for ext in ("ogg", "mp3", "mpeg", "vorbis", "opus")):
                    continue
                ext = ".mp3" if title_l.endswith(".mp3") else ".ogg"
                dest = bgm_dir / f"bgm_{page.get('pageid', 'track')}{ext}"
                with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=45) as r:
                    r.raise_for_status()
                    with dest.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 64):
                            if chunk:
                                f.write(chunk)
                logger.info("Sound Designer fetched free ambient BGM: %s", title)
                return dest
        except Exception as exc:
            logger.warning("Sound Designer query '%s' failed: %s", q, exc)

    return None
