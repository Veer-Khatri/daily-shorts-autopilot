"""Headless Instagram Reels publisher via Instagram Graph API."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

import requests

logger = logging.getLogger(__name__)

FACEBOOK_GRAPH_BASE = "https://graph.facebook.com/v22.0"
INSTAGRAM_GRAPH_BASE = "https://graph.instagram.com/v22.0"


def _resolve_graph_base(access_token: str) -> str:
    """Use graph.instagram.com for Instagram-login tokens (IG...) and graph.facebook.com for Facebook tokens (EAA...)."""
    override = os.getenv("IG_GRAPH_BASE", "").strip()
    if override:
        return override.rstrip("/")
    if access_token.startswith("IG"):
        return INSTAGRAM_GRAPH_BASE
    return FACEBOOK_GRAPH_BASE


def _upload_via_github_release(video_path: Path) -> tuple[str, Callable[[], None]]:
    """Temporarily publish video as a GitHub Release asset (requires a public repo) and return (url, cleanup)."""
    token = os.getenv("GITHUB_TOKEN", "").strip()
    repo = os.getenv("GITHUB_REPOSITORY", "").strip()
    if not (token and repo):
        raise ValueError(
            "GITHUB_TOKEN and GITHUB_REPOSITORY are required for github_release temp hosting "
            "(provided automatically inside GitHub Actions)."
        )

    tag = f"ig-temp-{int(time.time())}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    # 1. Create temporary release
    rel_resp = requests.post(
        f"https://api.github.com/repos/{repo}/releases",
        headers=headers,
        json={
            "tag_name": tag,
            "name": tag,
            "body": "Temporary asset for Instagram Reels ingestion (auto-deleted).",
            "draft": False,
            "prerelease": True,
        },
        timeout=30,
    )
    rel_resp.raise_for_status()
    rel_data = rel_resp.json()
    release_id = rel_data["id"]
    upload_url_template = rel_data["upload_url"].split("{")[0]

    def cleanup() -> None:
        try:
            requests.delete(f"https://api.github.com/repos/{repo}/releases/{release_id}", headers=headers, timeout=20)
            requests.delete(f"https://api.github.com/repos/{repo}/git/refs/tags/{tag}", headers=headers, timeout=20)
            logger.info("Cleaned up temporary GitHub release %s", tag)
        except Exception as exc:
            logger.warning("Failed to clean up temporary GitHub release %s: %s", tag, exc)

    try:
        # 2. Upload MP4 asset
        with video_path.open("rb") as f:
            asset_resp = requests.post(
                f"{upload_url_template}?name={video_path.name}",
                headers={**headers, "Content-Type": "video/mp4"},
                data=f,
                timeout=180,
            )
        asset_resp.raise_for_status()
        download_url = asset_resp.json()["browser_download_url"]
        return download_url, cleanup
    except Exception:
        cleanup()
        raise


def _upload_via_catbox(video_path: Path) -> tuple[str, Callable[[], None]]:
    """Upload MP4 to catbox.moe (free, useful if GitHub repository is private)."""
    with video_path.open("rb") as f:
        resp = requests.post(
            "https://catbox.moe/user/api.php",
            data={"reqtype": "fileupload"},
            files={"fileToUpload": (video_path.name, f, "video/mp4")},
            timeout=180,
        )
    resp.raise_for_status()
    url = resp.text.strip()
    if not url.startswith("https://"):
        raise RuntimeError(f"Unexpected catbox response: {url}")
    return url, (lambda: None)


def _stage_public_video(video_path: Path, provider: str) -> tuple[str, Callable[[], None]]:
    if provider == "github_release":
        return _upload_via_github_release(video_path)
    if provider == "catbox":
        return _upload_via_catbox(video_path)
    raise ValueError(f"Unsupported TEMP_UPLOAD_PROVIDER: {provider}")


def publish_instagram_reel(
    video_path: Path,
    caption: str,
    ig_user_id: str,
    access_token: str,
    temp_upload_provider: str = "github_release",
) -> str:
    """Publish a vertical MP4 as an Instagram Reel via Meta Graph API."""
    if not (ig_user_id and access_token):
        raise ValueError("Missing Instagram credentials (IG_USER_ID, IG_ACCESS_TOKEN).")

    graph_base = _resolve_graph_base(access_token)
    video_url, cleanup = _stage_public_video(video_path, temp_upload_provider)
    logger.info("Staged public video URL for Instagram ingestion (%s): %s", graph_base, video_url)

    try:
        # 1. Create Reel media container
        create_resp = requests.post(
            f"{graph_base}/{ig_user_id}/media",
            data={
                "media_type": "REELS",
                "video_url": video_url,
                "caption": caption[:2200],
                "share_to_feed": "true",
                "access_token": access_token,
            },
            timeout=30,
        )
        create_resp.raise_for_status()
        container_id = create_resp.json()["id"]
        logger.info("Created Instagram Reel container: %s", container_id)

        # 2. Poll container status until FINISHED
        deadline = time.time() + 240
        status_code: Optional[str] = None
        while time.time() < deadline:
            poll_resp = requests.get(
                f"{graph_base}/{container_id}",
                params={"fields": "status_code,status", "access_token": access_token},
                timeout=20,
            )
            poll_resp.raise_for_status()
            payload = poll_resp.json()
            status_code = payload.get("status_code")
            logger.info("Instagram container %s status: %s", container_id, status_code)
            if status_code == "FINISHED":
                break
            if status_code in {"ERROR", "EXPIRED"}:
                raise RuntimeError(f"Instagram video processing failed: {payload}")
            time.sleep(8)
        else:
            raise TimeoutError(f"Instagram container {container_id} did not finish processing (last={status_code}).")

        # 3. Publish Reel
        pub_resp = requests.post(
            f"{graph_base}/{ig_user_id}/media_publish",
            data={
                "creation_id": container_id,
                "access_token": access_token,
            },
            timeout=30,
        )
        pub_resp.raise_for_status()
        media_id = pub_resp.json()["id"]
        logger.info("Published Instagram Reel media_id=%s", media_id)
        return str(media_id)
    finally:
        cleanup()
