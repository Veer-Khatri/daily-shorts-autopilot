"""Free vertical HD stock media fetcher (Pixabay, Pexels, plus keyless Wikimedia/NASA fallback)."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import requests

from src.script_gen import Scene

logger = logging.getLogger(__name__)

PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
PIXABAY_SEARCH_URL = "https://pixabay.com/api/videos/"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
NASA_SEARCH_URL = "https://images-api.nasa.gov/search"

HTTP_HEADERS = {
    "User-Agent": "DailyShortsAutopilot/1.0 (https://github.com/daily-shorts-autopilot; educational automation)"
}

FALLBACK_QUERIES = [
    "abstract dark motion",
    "galaxy stars nebula",
    "city lights night",
    "ocean waves",
]


def _download_file(url: str, dest: Path) -> Path:
    with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
    return dest


# ---------------------------------------------------------------------------
# Pexels Video API (optional)
# ---------------------------------------------------------------------------
def _pick_best_pexels_file(video_files: list[dict]) -> Optional[dict]:
    mp4s = [vf for vf in video_files if vf.get("file_type") == "video/mp4" and vf.get("link")]
    if not mp4s:
        return None

    def score(vf: dict) -> tuple[int, int, int]:
        w = int(vf.get("width") or 0)
        h = int(vf.get("height") or 0)
        is_portrait = 1 if h > w else 0
        in_hd_sweet_spot = 1 if (700 <= max(w, h) <= 2160) else 0
        res_score = -abs(h - 1920)
        return (is_portrait, in_hd_sweet_spot, res_score)

    return max(mp4s, key=score)


def _search_pexels(api_key: str, query: str, used_keys: set[str]) -> Optional[tuple[str, str, str]]:
    headers = {**HTTP_HEADERS, "Authorization": api_key}
    for orient in ("portrait", "landscape"):
        resp = requests.get(
            PEXELS_SEARCH_URL,
            headers=headers,
            params={"query": query, "orientation": orient, "size": "medium", "per_page": 15},
            timeout=20,
        )
        resp.raise_for_status()
        videos = resp.json().get("videos", [])
        random.shuffle(videos)
        for v in videos:
            uid = f"pexels:{v.get('id')}"
            if uid in used_keys:
                continue
            best = _pick_best_pexels_file(v.get("video_files", []))
            if best:
                return uid, str(best["link"]), ".mp4"
    return None


# ---------------------------------------------------------------------------
# Pixabay Video API (instant free key at https://pixabay.com/api/docs/)
# ---------------------------------------------------------------------------
def _pick_best_pixabay_file(videos_dict: dict) -> Optional[str]:
    for tier in ("medium", "large", "small"):
        entry = videos_dict.get(tier) or {}
        url = entry.get("url")
        if url:
            return str(url)
    return None


def _search_pixabay(api_key: str, query: str, used_keys: set[str]) -> Optional[tuple[str, str, str]]:
    resp = requests.get(
        PIXABAY_SEARCH_URL,
        headers=HTTP_HEADERS,
        params={"key": api_key, "q": query, "per_page": 15, "safesearch": "true"},
        timeout=20,
    )
    resp.raise_for_status()
    hits = resp.json().get("hits", [])
    random.shuffle(hits)
    for hit in hits:
        uid = f"pixabay:{hit.get('id')}"
        if uid in used_keys:
            continue
        url = _pick_best_pixabay_file(hit.get("videos", {}))
        if url:
            return uid, url, ".mp4"
    return None


# ---------------------------------------------------------------------------
# Keyless Fallback: Wikimedia Commons (videos + high-res photos) & NASA API
# ---------------------------------------------------------------------------
def _search_wikimedia(query: str, used_keys: set[str]) -> Optional[tuple[str, str, str]]:
    """Search Wikimedia Commons for free videos (.webm/.mp4) or high-res photos (.jpg/.png)."""
    for suffix_filter, allowed_exts in (
        ("filetype:video", (".mp4", ".webm")),
        ("filetype:bitmap", (".jpg", ".jpeg", ".png")),
    ):
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f"{query} {suffix_filter}",
            "gsrlimit": 12,
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": 1440,
        }
        resp = requests.get(WIKIMEDIA_API_URL, headers=HTTP_HEADERS, params=params, timeout=20)
        resp.raise_for_status()
        pages = list((resp.json().get("query", {}).get("pages") or {}).values())
        random.shuffle(pages)
        for page in pages:
            title = str(page.get("title", ""))
            uid = f"wiki:{page.get('pageid', title)}"
            if uid in used_keys:
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime", "")).lower()
            size = int(info.get("size") or 0)
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)

            if suffix_filter == "filetype:video":
                if not any(ext in mime or title.lower().endswith(ext) for ext in ("mp4", "webm")):
                    continue
                if size == 0 or size > 45 * 1024 * 1024:
                    continue
                ext = ".mp4" if "mp4" in mime or title.lower().endswith(".mp4") else ".webm"
                return uid, str(info["url"]), ext
            else:
                if width < 700 or height < 500:
                    continue
                if "jpeg" in mime or "jpg" in mime:
                    ext = ".jpg"
                elif "png" in mime:
                    ext = ".png"
                else:
                    continue
                url = info.get("thumburl") or info.get("url")
                if url:
                    return uid, str(url), ext
    return None


def _search_nasa(query: str, used_keys: set[str]) -> Optional[tuple[str, str, str]]:
    """Keyless NASA Image & Video Library fallback."""
    resp = requests.get(
        NASA_SEARCH_URL,
        headers=HTTP_HEADERS,
        params={"q": query, "media_type": "image"},
        timeout=20,
    )
    resp.raise_for_status()
    items = resp.json().get("collection", {}).get("items", [])[:15]
    random.shuffle(items)
    for item in items:
        data = (item.get("data") or [{}])[0]
        nasa_id = data.get("nasa_id")
        uid = f"nasa:{nasa_id}"
        if not nasa_id or uid in used_keys:
            continue
        for link in item.get("links", []):
            href = str(link.get("href", ""))
            if href.lower().endswith((".jpg", ".jpeg", ".png")):
                return uid, href, ".jpg"
    return None


def fetch_scene_clips(
    scenes: list[Scene],
    temp_dir: Path,
    pexels_api_key: str = "",
    pixabay_api_key: str = "",
) -> list[Path]:
    """Download one unique HD visual asset (video clip or high-res image) per scene."""
    clips_dir = temp_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    used_keys: set[str] = set()
    asset_paths: list[Path] = []

    for idx, scene in enumerate(scenes):
        query = scene.pexels_query.strip()
        words = query.split()
        probe_queries = [
            query,
            " ".join(words[:2]) if len(words) > 2 else "",
            words[-1] if words else "",
            random.choice(FALLBACK_QUERIES),
        ]
        probe_queries = [q for q in probe_queries if q]

        found: Optional[tuple[str, str, str]] = None

        # 1. Try Pixabay (if configured)
        if pixabay_api_key and not found:
            for q in probe_queries:
                try:
                    found = _search_pixabay(pixabay_api_key, q, used_keys)
                    if found:
                        logger.info("Scene %d matched Pixabay %s ('%s')", idx + 1, found[0], q)
                        break
                except requests.RequestException as exc:
                    logger.warning("Pixabay query '%s' failed: %s", q, exc)

        # 2. Try Pexels (if configured)
        if pexels_api_key and not found:
            for q in probe_queries:
                try:
                    found = _search_pexels(pexels_api_key, q, used_keys)
                    if found:
                        logger.info("Scene %d matched Pexels %s ('%s')", idx + 1, found[0], q)
                        break
                except requests.RequestException as exc:
                    logger.warning("Pexels query '%s' failed: %s", q, exc)

        # 3. Keyless fallback: Wikimedia Commons + NASA
        if not found:
            for q in probe_queries:
                try:
                    found = _search_wikimedia(q, used_keys)
                    if found:
                        logger.info("Scene %d matched Wikimedia %s ('%s')", idx + 1, found[0], q)
                        break
                except requests.RequestException as exc:
                    logger.warning("Wikimedia query '%s' failed: %s", q, exc)

        if not found:
            for q in probe_queries:
                try:
                    found = _search_nasa(q, used_keys)
                    if found:
                        logger.info("Scene %d matched NASA %s ('%s')", idx + 1, found[0], q)
                        break
                except requests.RequestException as exc:
                    logger.warning("NASA query '%s' failed: %s", q, exc)

        if not found:
            raise RuntimeError(f"Could not find any stock media for scene {idx + 1} ('{query}').")

        uid, url, ext = found
        used_keys.add(uid)
        dest = clips_dir / f"scene_{idx:02d}{ext}"
        _download_file(url, dest)
        asset_paths.append(dest)

    return asset_paths
