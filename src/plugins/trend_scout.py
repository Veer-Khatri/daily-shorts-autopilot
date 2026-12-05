"""Trend Scout Plugin: pulls live Wikipedia Most-Read trending curiosity topics."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import requests

from src.script_gen import _contains_disallowed_content

logger = logging.getLogger(__name__)

WIKI_FEATURED_URL = "https://en.wikipedia.org/api/rest_v1/feed/featured"
HTTP_HEADERS = {"User-Agent": "DailyShortsAutopilot/1.0 (trend-scout plugin)"}


def fetch_trending_topics(max_items: int = 8) -> list[str]:
    """Fetch clean, intriguing trending article titles from Wikipedia's daily Most-Read feed."""
    # Yesterday UTC always has complete daily view stats
    day = datetime.now(timezone.utc) - timedelta(days=1)
    url = f"{WIKI_FEATURED_URL}/{day:%Y/%m/%d}"
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=12)
        if not resp.ok:
            return []
        data = resp.json()
        articles = data.get("mostread", {}).get("articles", [])
        picks: list[str] = []
        for art in articles:
            title = str(art.get("normalizedtitle") or art.get("title") or "").replace("_", " ").strip()
            views = int(art.get("views") or 0)
            desc = str(art.get("description") or "").strip()
            if not title or title.lower().startswith(("main page", "special:", "wikipedia:")):
                continue
            if _contains_disallowed_content(f"{title} {desc}"):
                continue
            label = f"{title} ({desc}, {views:,} daily reads)" if desc else f"{title} ({views:,} daily reads)"
            picks.append(label)
            if len(picks) >= max_items:
                break
        return picks
    except Exception as exc:
        logger.debug("Trend Scout failed to fetch Wikipedia feed: %s", exc)
        return []
