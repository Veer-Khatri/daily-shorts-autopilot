"""Free vertical HD stock B-roll fetcher using the Pexels Video API."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import requests

from src.script_gen import Scene

logger = logging.getLogger(__name__)

PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
FALLBACK_QUERIES = [
    "abstract dark motion",
    "galaxy stars nebula",
    "city lights timelapse night",
    "ocean waves aerial",
]


def _pick_best_video_file(video_files: list[dict]) -> Optional[dict]:
    """Select an HD MP4 file, preferring portrait 720p-1080p under reasonable size."""
    mp4s = [vf for vf in video_files if vf.get("file_type") == "video/mp4" and vf.get("link")]
    if not mp4s:
        return None

    def score(vf: dict) -> tuple[int, int, int]:
        w = int(vf.get("width") or 0)
        h = int(vf.get("height") or 0)
        is_portrait = 1 if h > w else 0
        # Prefer 720-1080 width / 1280-1920 height without huge 4K downloads
        in_hd_sweet_spot = 1 if (700 <= max(w, h) <= 2160) else 0
        res_score = -abs(h - 1920)
        return (is_portrait, in_hd_sweet_spot, res_score)

    return max(mp4s, key=score)


def _search_pexels_video(
    api_key: str,
    query: str,
    used_ids: set[int],
    orientation: str = "portrait",
) -> Optional[tuple[int, str]]:
    headers = {"Authorization": api_key}
    params = {
        "query": query,
        "orientation": orientation,
        "size": "medium",
        "per_page": 15,
    }
    resp = requests.get(PEXELS_SEARCH_URL, headers=headers, params=params, timeout=20)
    resp.raise_for_status()
    videos = resp.json().get("videos", [])

    candidates = [v for v in videos if v.get("id") not in used_ids]
    random.shuffle(candidates)
    for video in candidates:
        best_file = _pick_best_video_file(video.get("video_files", []))
        if best_file:
            return int(video["id"]), str(best_file["link"])
    return None


def _download_file(url: str, dest: Path) -> Path:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
    return dest


def fetch_scene_clips(
    api_key: str,
    scenes: list[Scene],
    temp_dir: Path,
) -> list[Path]:
    """Download one unique HD stock video clip per scene."""
    if not api_key:
        raise ValueError("PEXELS_API_KEY is required.")

    clips_dir = temp_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    used_ids: set[int] = set()
    clip_paths: list[Path] = []

    for idx, scene in enumerate(scenes):
        query = scene.pexels_query.strip()
        words = query.split()
        probe_queries = [
            (query, "portrait"),
            (" ".join(words[:2]), "portrait") if len(words) > 2 else (query, "landscape"),
            (words[-1], "portrait") if words else ("nature", "portrait"),
            (query, "landscape"),
            (random.choice(FALLBACK_QUERIES), "portrait"),
        ]

        found: Optional[tuple[int, str]] = None
        for q, orient in probe_queries:
            if not q:
                continue
            try:
                found = _search_pexels_video(api_key, q, used_ids, orientation=orient)
                if found:
                    logger.info("Scene %d matched Pexels video %d (%s, %s)", idx + 1, found[0], q, orient)
                    break
            except requests.RequestException as exc:
                logger.warning("Pexels query '%s' failed: %s", q, exc)

        if not found:
            raise RuntimeError(f"Could not find any Pexels clip for scene {idx + 1} ('{query}').")

        vid_id, url = found
        used_ids.add(vid_id)
        dest = clips_dir / f"scene_{idx:02d}_{vid_id}.mp4"
        _download_file(url, dest)
        clip_paths.append(dest)

    return clip_paths
