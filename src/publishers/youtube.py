"""Headless YouTube Shorts uploader using YouTube Data API v3."""

from __future__ import annotations

import logging
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

logger = logging.getLogger(__name__)

YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"


def upload_youtube_short(
    video_path: Path,
    title: str,
    description: str,
    client_id: str,
    client_secret: str,
    refresh_token: str,
    privacy_status: str = "private",
    tags: list[str] | None = None,
) -> str:
    """Upload a vertical MP4 video to YouTube Shorts and return the video URL."""
    if not (client_id and client_secret and refresh_token):
        raise ValueError(
            "Missing YouTube OAuth credentials (YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, YOUTUBE_REFRESH_TOKEN)."
        )

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=[YOUTUBE_UPLOAD_SCOPE],
    )
    creds.refresh(Request())

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    safe_title = title[:100]
    if "#shorts" not in safe_title.lower() and "#shorts" not in description.lower():
        description = f"{description}\n\n#Shorts"

    body = {
        "snippet": {
            "title": safe_title,
            "description": description[:5000],
            "tags": tags or ["Shorts", "Facts", "DailyShorts"],
            "categoryId": "27",  # Education
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            logger.info("YouTube upload progress: %d%%", int(status.progress() * 100))

    video_id = response["id"]
    url = f"https://youtube.com/shorts/{video_id}"
    logger.info("Uploaded YouTube Short (%s): %s", privacy_status, url)
    return url
