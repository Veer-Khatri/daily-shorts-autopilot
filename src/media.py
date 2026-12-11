"""Free vertical HD stock media fetcher (Pixabay, Pexels, NASA Video, Internet Archive, Wikimedia)."""

from __future__ import annotations

import logging
import random
import time
from pathlib import Path
from typing import Optional

import requests

from src.script_gen import Scene

logger = logging.getLogger(__name__)

PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
PIXABAY_SEARCH_URL = "https://pixabay.com/api/videos/"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
NASA_SEARCH_URL = "https://images-api.nasa.gov/search"
ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"

HTTP_HEADERS = {
    "User-Agent": "DailyShortsAutopilot/1.0 (https://github.com/Veer-Khatri/daily-shorts-autopilot)"
}

FALLBACK_QUERIES = [
    "earth space stars",
    "ocean waves sunset",
    "city lights night",
    "forest sunlight mist",
]

# Skip ugly diagrams, scanned documents, logos, and non-photographic files in Wikimedia
BAD_WIKI_KEYWORDS = (
    "diagram",
    "chart",
    "graph",
    "map",
    "logo",
    "icon",
    "flag",
    "signature",
    "manuscript",
    "scan",
    "page",
    "coat_of_arms",
    "schema",
    "equation",
    "table",
)


def _download_file(url: str, dest: Path, max_bytes: int = 40 * 1024 * 1024, max_seconds: float = 45.0) -> Path:
    deadline = time.monotonic() + max_seconds
    total = 0
    with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=20) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 64):
                if chunk:
                    total += len(chunk)
                    if total > max_bytes:
                        raise RuntimeError(f"Download exceeded {max_bytes} bytes limit: {url}")
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Download exceeded {max_seconds}s wall-clock limit: {url}")
                    f.write(chunk)
    if total < 5_000:
        raise RuntimeError(f"Downloaded file too small ({total} bytes): {url}")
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
    for tier in ("large", "medium", "small"):
        entry = videos_dict.get(tier) or {}
        url = entry.get("url")
        size = int(entry.get("size") or 0)
        if url and (size == 0 or size <= 40 * 1024 * 1024):
            return str(url)
    return None


def _search_pixabay(
    api_key: str,
    query: str,
    used_keys: set[str],
    video_type: str = "all",
) -> Optional[tuple[str, str, str]]:
    resp = requests.get(
        PIXABAY_SEARCH_URL,
        headers=HTTP_HEADERS,
        params={
            "key": api_key,
            "q": query,
            "video_type": video_type,
            "per_page": 15,
            "order": "popular",
            "safesearch": "true",
        },
        timeout=20,
    )
    resp.raise_for_status()
    hits = resp.json().get("hits", [])
    # Prefer top-relevant hits, prioritizing portrait clips and HD resolution
    def rank_hit(h: dict) -> tuple[int, int]:
        vids = h.get("videos", {})
        sample = vids.get("large") or vids.get("medium") or {}
        w = int(sample.get("width") or 0)
        ht = int(sample.get("height") or 0)
        is_portrait = 1 if ht >= w and ht > 0 else 0
        is_hd = 1 if max(w, ht) >= 1080 else 0
        return (is_portrait, is_hd)

    top_hits = hits[:6]
    top_hits.sort(key=rank_hit, reverse=True)
    for hit in top_hits + hits[6:]:
        uid = f"pixabay:{hit.get('id')}"
        if uid in used_keys:
            continue
        url = _pick_best_pixabay_file(hit.get("videos", {}))
        if url:
            return uid, url, ".mp4"
    return None


# ---------------------------------------------------------------------------
# Keyless Video Sources: NASA Video Library + Wikimedia Video + Internet Archive
# ---------------------------------------------------------------------------
def _search_nasa_video(query: str, used_keys: set[str]) -> Optional[tuple[str, str, str]]:
    """Fetch real MP4 clips from NASA's keyless video library."""
    resp = requests.get(
        NASA_SEARCH_URL,
        headers=HTTP_HEADERS,
        params={"q": query, "media_type": "video"},
        timeout=15,
    )
    resp.raise_for_status()
    items = resp.json().get("collection", {}).get("items", [])[:8]
    random.shuffle(items)
    for item in items:
        data = (item.get("data") or [{}])[0]
        nasa_id = data.get("nasa_id")
        href = item.get("href")
        uid = f"nasa-vid:{nasa_id}"
        if not (nasa_id and href) or uid in used_keys:
            continue
        try:
            assets = requests.get(href, headers=HTTP_HEADERS, timeout=12).json()
            mp4s = [u for u in assets if isinstance(u, str) and u.lower().endswith(".mp4")]
            # Prefer ~medium/mobile/preview MP4s so downloads stay fast
            mp4s.sort(key=lambda u: ("~medium" not in u, "~mobile" not in u, len(u)))
            if mp4s:
                return uid, mp4s[0], ".mp4"
        except Exception:
            continue
    return None


def _search_archive_video(query: str, used_keys: set[str]) -> Optional[tuple[str, str, str]]:
    """Fetch public-domain / CC MP4 clips from Internet Archive (keyless)."""
    resp = requests.get(
        ARCHIVE_SEARCH_URL,
        headers=HTTP_HEADERS,
        params={
            "q": f"({query}) AND mediatype:movies",
            "fl[]": "identifier",
            "rows": 8,
            "page": 1,
            "output": "json",
        },
        timeout=15,
    )
    resp.raise_for_status()
    docs = resp.json().get("response", {}).get("docs", [])
    random.shuffle(docs)
    for doc in docs:
        ident = doc.get("identifier")
        uid = f"archive:{ident}"
        if not ident or uid in used_keys:
            continue
        try:
            meta = requests.get(f"https://archive.org/metadata/{ident}/files", headers=HTTP_HEADERS, timeout=12).json()
            files = meta.get("result", [])
            for f in files:
                name = str(f.get("name", ""))
                size = int(f.get("size") or 0)
                if name.lower().endswith(".mp4") and 100_000 <= size <= 35 * 1024 * 1024:
                    return uid, f"https://archive.org/download/{ident}/{name}", ".mp4"
        except Exception:
            continue
    return None


def _search_wikimedia(query: str, used_keys: set[str], allow_images: bool = True) -> Optional[tuple[str, str, str]]:
    """Search Wikimedia Commons for real videos (.mp4/.webm) or filtered high-res photos."""
    modes = [("filetype:video", (".mp4", ".webm"))]
    if allow_images:
        modes.append(("filetype:bitmap", (".jpg", ".jpeg", ".png")))

    for suffix_filter, _ in modes:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f"{query} {suffix_filter}",
            "gsrlimit": 15,
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": 1280,
        }
        resp = requests.get(WIKIMEDIA_API_URL, headers=HTTP_HEADERS, params=params, timeout=20)
        resp.raise_for_status()
        pages = list((resp.json().get("query", {}).get("pages") or {}).values())
        random.shuffle(pages)
        for page in pages:
            title = str(page.get("title", ""))
            title_l = title.lower()
            if any(bad in title_l for bad in BAD_WIKI_KEYWORDS):
                continue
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
                if not any(ext in mime or title_l.endswith(ext) for ext in ("mp4", "webm")):
                    continue
                if size == 0 or size > 45 * 1024 * 1024:
                    continue
                ext = ".mp4" if "mp4" in mime or title_l.endswith(".mp4") else ".webm"
                return uid, str(info["url"]), ext
            else:
                if width < 900 or height < 600:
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


def _search_nasa_image(query: str, used_keys: set[str]) -> Optional[tuple[str, str, str]]:
    resp = requests.get(
        NASA_SEARCH_URL,
        headers=HTTP_HEADERS,
        params={"q": query, "media_type": "image"},
        timeout=15,
    )
    resp.raise_for_status()
    items = resp.json().get("collection", {}).get("items", [])[:12]
    random.shuffle(items)
    for item in items:
        data = (item.get("data") or [{}])[0]
        nasa_id = data.get("nasa_id")
        uid = f"nasa-img:{nasa_id}"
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
    broll_style: str = "realistic",
) -> list[Path]:
    """Download one unique HD visual asset per scene, preferring real video clips before motion-animated photos."""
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

        style_l = (broll_style or "").lower()
        prefer_anim = any(k in style_l for k in ("anime", "ghibli", "cartoon", "2d", "animation"))

        search_pipeline = []
        if pixabay_api_key:
            if prefer_anim:
                search_pipeline.append(
                    ("PixabayAnim", lambda q: _search_pixabay(pixabay_api_key, q, used_keys, video_type="animation"))
                )
            search_pipeline.append(("Pixabay", lambda q: _search_pixabay(pixabay_api_key, q, used_keys, video_type="all")))
        if pexels_api_key:
            search_pipeline.append(("Pexels", lambda q: _search_pexels(pexels_api_key, q, used_keys)))

        # Prefer real keyless video footage first, then filtered HD photography
        search_pipeline.extend(
            [
                ("WikimediaVideo", lambda q: _search_wikimedia(q, used_keys, allow_images=False)),
                ("NASAVideo", lambda q: _search_nasa_video(q, used_keys)),
                ("ArchiveVideo", lambda q: _search_archive_video(q, used_keys)),
                ("WikimediaPhoto", lambda q: _search_wikimedia(q, used_keys, allow_images=True)),
                ("NASAPhoto", lambda q: _search_nasa_image(q, used_keys)),
            ]
        )

        dest: Optional[Path] = None
        # Try each provider across all probe queries in priority order so Pixabay/Pexels aren't bypassed by fallback sources
        for source_name, fn in search_pipeline:
            if dest:
                break
            for q in probe_queries:
                try:
                    found = fn(q)
                    if not found:
                        continue
                    uid, url, ext = found
                    candidate_dest = clips_dir / f"scene_{idx:02d}{ext}"
                    _download_file(url, candidate_dest)
                    used_keys.add(uid)
                    dest = candidate_dest
                    logger.info("Scene %d matched %s %s ('%s')", idx + 1, source_name, uid, q)
                    break
                except Exception as exc:
                    logger.warning("%s query '%s' failed: %s", source_name, q, exc)

        if not dest:
            raise RuntimeError(f"Could not find/download any B-roll media for scene {idx + 1} ('{query}').")

        asset_paths.append(dest)

    return asset_paths
