"""One-time local helper to generate a YouTube OAuth refresh token for GitHub Actions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/setup_youtube_oauth.py path/to/client_secret.json")
        sys.exit(1)

    secret_path = Path(sys.argv[1]).expanduser().resolve()
    if not secret_path.exists():
        print(f"File not found: {secret_path}")
        sys.exit(1)

    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")

    raw = json.loads(secret_path.read_text(encoding="utf-8"))
    client_info = raw.get("installed") or raw.get("web") or {}

    print("\n=== Add these 3 secrets to your GitHub Repository ===")
    print(f"YOUTUBE_CLIENT_ID={client_info.get('client_id', creds.client_id)}")
    print(f"YOUTUBE_CLIENT_SECRET={client_info.get('client_secret', creds.client_secret)}")
    print(f"YOUTUBE_REFRESH_TOKEN={creds.refresh_token}")


if __name__ == "__main__":
    main()
