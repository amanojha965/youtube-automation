"""One-time local helper to generate a YouTube Data API v3 OAuth2 refresh token."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Obtain a permanent YouTube OAuth2 refresh token for GitHub Actions."
    )
    parser.add_argument(
        "--client-secrets",
        type=Path,
        default=None,
        help="Optional path to Google Cloud OAuth client_secrets.json file.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Local redirect port for OAuth callback (default: 8080; 0 for random).",
    )
    return parser.parse_args()


def _find_client_secrets_file(project_root: Path) -> Path | None:
    """Auto-discover downloaded Google OAuth client secret JSON in the repo root."""
    explicit_names = (
        "client_secrets.json",
        "client_secret.json",
        "client_secret.json.json",
    )
    for name in explicit_names:
        candidate = project_root / name
        if candidate.is_file():
            return candidate
    matches = sorted(project_root.glob("client_secret*.json"))
    return matches[0] if matches else None


def _load_validated_flow(secrets_path: Path) -> InstalledAppFlow:
    """Validate OAuth secrets file structure safely without leaking raw contents."""
    try:
        parsed = json.loads(secrets_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"OAuth secrets file '{secrets_path.name}' is not valid JSON ({type(exc).__name__})."
        ) from exc

    if not isinstance(parsed, dict) or not (
        "installed" in parsed or "web" in parsed
    ):
        raise ValueError(
            f"OAuth secrets file '{secrets_path.name}' must be a Google Cloud OAuth "
            "Desktop/Installed JSON downloaded from Google Cloud Console."
        )
    return InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")
    args = parse_args()

    secrets_path: Path | None = args.client_secrets
    if secrets_path:
        if not secrets_path.is_file():
            print(
                f"Error: OAuth client secrets file not found: {secrets_path}\n"
                "Download Desktop OAuth JSON from Google Cloud Console and pass "
                "--client-secrets path/to/client_secret.json.",
                file=sys.stderr,
            )
            return 1
        try:
            flow = _load_validated_flow(secrets_path)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        client_id = os.getenv("YOUTUBE_CLIENT_ID", "").strip()
        client_secret = os.getenv("YOUTUBE_CLIENT_SECRET", "").strip()
        if (
            client_id
            and client_secret
            and not client_id.startswith("your_")
            and not client_secret.startswith("your_")
        ):
            client_config = {
                "installed": {
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": ["http://localhost"],
                }
            }
            flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
        else:
            detected = _find_client_secrets_file(project_root)
            if not detected:
                print(
                    "Error: No OAuth client secrets found.\n"
                    "Either:\n"
                    "  1. Place your downloaded client_secret.json in the project root, OR\n"
                    "  2. Pass --client-secrets path/to/client_secret.json, OR\n"
                    "  3. Set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in .env.",
                    file=sys.stderr,
                )
                return 1
            print(f"Detected OAuth client secrets file: {detected.name}")
            try:
                flow = _load_validated_flow(detected)
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1

    print("Opening browser for Google OAuth consent (select your YouTube channel account)...")
    creds = flow.run_local_server(
        port=args.port,
        access_type="offline",
        prompt="consent",
    )

    if not creds.refresh_token:
        print(
            "Error: Google did not return a refresh_token. Revoke previous app access at "
            "https://myaccount.google.com/permissions and run again.",
            file=sys.stderr,
        )
        return 1

    print("\n=== OAuth2 Authorization Successful ===")
    print("Add these values to .env and GitHub Repository Secrets:\n")
    if creds.client_id:
        print(f"YOUTUBE_CLIENT_ID={creds.client_id}")
    if creds.client_secret:
        print(f"YOUTUBE_CLIENT_SECRET={creds.client_secret}")
    print(f"YOUTUBE_REFRESH_TOKEN={creds.refresh_token}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
