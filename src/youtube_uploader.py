"""YouTube Data API v3 non-interactive OAuth2 uploader, thumbnail setter, and quota guard."""

from __future__ import annotations

import logging
import os
import random
import time
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from src.security import redact_secrets
from src.story_generator import EpisodeScript

logger = logging.getLogger(__name__)

YOUTUBE_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube",
]

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
QUOTA_ERROR_MARKERS = (
    "quotaexceeded",
    "uploadlimitexceeded",
    "dailylimitexceeded",
    "ratelimitexceeded",
    "userratelimitexceeded",
)


class YouTubeRecoverableUploadError(RuntimeError):
    """Raised on YouTube quota exhaustion or transient failures so the episode retries next run."""


def _require_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val or val.startswith("your_"):
        raise ValueError(f"Missing required environment variable: {name}")
    return val


def _is_quota_error(exc: HttpError) -> bool:
    if exc.resp.status == 429:
        return True
    detail = str(exc).lower()
    return exc.resp.status == 403 and any(marker in detail for marker in QUOTA_ERROR_MARKERS)


def _jittered_backoff(attempt: int) -> float:
    return min((2 ** attempt) + random.uniform(0.25, 1.5), 45.0)


def _build_youtube_client(max_retries: int = 3):
    """Authenticate non-interactively with jittered refresh retries."""
    client_id = _require_env("YOUTUBE_CLIENT_ID")
    client_secret = _require_env("YOUTUBE_CLIENT_SECRET")
    refresh_token = _require_env("YOUTUBE_REFRESH_TOKEN")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=YOUTUBE_SCOPES,
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            creds.refresh(Request())
            return build("youtube", "v3", credentials=creds, cache_discovery=False)
        except Exception as exc:
            last_error = exc
            logger.warning(
                "YouTube OAuth refresh attempt %d/%d failed: %s",
                attempt,
                max_retries,
                redact_secrets(exc),
            )
            if attempt < max_retries:
                time.sleep(_jittered_backoff(attempt))

    raise YouTubeRecoverableUploadError(
        f"YouTube OAuth token refresh failed transiently: {redact_secrets(last_error)}"
    ) from last_error


def _sanitize_tags(tags: list[str], max_total_chars: int = 480) -> list[str]:
    """Trim tags cleanly to stay comfortably within YouTube's 500-character total tag limit."""
    cleaned: list[str] = []
    running = 0
    for tag in tags:
        t = tag.strip().replace("#", "")
        if not t or t in cleaned:
            continue
        cost = len(t) + (1 if cleaned else 0)
        if running + cost > max_total_chars:
            break
        cleaned.append(t)
        running += cost
    return cleaned


def _wait_for_video_processing(youtube: Any, video_id: str, timeout_sec: int = 45) -> None:
    """Poll processingDetails briefly so YouTube Shorts is ready to accept custom thumbnails."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            resp = youtube.videos().list(part="processingDetails", id=video_id).execute()
            items = resp.get("items") or []
            if items:
                status = (
                    items[0]
                    .get("processingDetails", {})
                    .get("processingStatus", "")
                    .lower()
                )
                if status == "succeeded":
                    logger.info("YouTube video %s processing succeeded.", video_id)
                    return
                if status in {"failed", "terminated"}:
                    logger.warning("YouTube video %s processing status=%s.", video_id, status)
                    return
        except Exception as exc:
            logger.debug("Processing status poll warning for %s: %s", video_id, exc)
        time.sleep(5)
    logger.info("Proceeding to thumbnail upload after processing wait window for %s.", video_id)


def _set_custom_thumbnail(
    youtube: Any,
    video_id: str,
    thumbnail_path: Path,
    max_retries: int = 3,
) -> bool:
    """Attach custom JPEG thumbnail to the uploaded YouTube video."""
    if not thumbnail_path.is_file():
        logger.warning("Thumbnail file not found; skipping thumbnails().set(): %s", thumbnail_path)
        return False

    _wait_for_video_processing(youtube, video_id)
    logger.info("Uploading custom thumbnail %s for video %s...", thumbnail_path, video_id)

    for attempt in range(1, max_retries + 1):
        try:
            media = MediaFileUpload(
                str(thumbnail_path),
                mimetype="image/jpeg",
                resumable=False,
            )
            youtube.thumbnails().set(videoId=video_id, media_body=media).execute()
            logger.info("Custom thumbnail attached to video %s.", video_id)
            return True
        except HttpError as exc:
            safe_exc = redact_secrets(exc)
            if exc.resp.status == 403 and not _is_quota_error(exc):
                logger.warning(
                    "YouTube returned 403 on thumbnails().set() for %s "
                    "(verify YouTube channel phone verification for custom thumbnails): %s",
                    video_id,
                    safe_exc,
                )
                return False
            if (exc.resp.status in RETRYABLE_STATUS_CODES or _is_quota_error(exc)) and attempt < max_retries:
                sleep_s = _jittered_backoff(attempt)
                logger.warning(
                    "Thumbnail upload HTTP %s; retrying in %.1fs (%d/%d)...",
                    exc.resp.status,
                    sleep_s,
                    attempt,
                    max_retries,
                )
                time.sleep(sleep_s)
                continue
            logger.error("Thumbnail upload failed for %s: %s", video_id, safe_exc)
            return False
        except Exception as exc:
            if attempt < max_retries:
                time.sleep(_jittered_backoff(attempt))
                continue
            logger.error("Thumbnail upload failed for %s: %s", video_id, redact_secrets(exc))
            return False
    return False


def _add_video_to_playlist(youtube: Any, video_id: str, playlist_id: str) -> None:
    """Insert uploaded video into the configured YouTube playlist."""
    logger.info("Adding video %s to playlist %s...", video_id, playlist_id)
    youtube.playlistItems().insert(
        part="snippet",
        body={
            "snippet": {
                "playlistId": playlist_id,
                "resourceId": {
                    "kind": "youtube#video",
                    "videoId": video_id,
                },
            }
        },
    ).execute()
    logger.info("Video %s successfully added to playlist %s.", video_id, playlist_id)


def upload_video(
    video_path: Path,
    script: EpisodeScript,
    thumbnail_path: Path | None = None,
    max_retries: int = 5,
) -> tuple[str, str]:
    """Upload rendered MP4 with viral SEO metadata and custom thumbnail to YouTube."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found for upload: {video_path}")

    raw_privacy = os.getenv("PRIVACY_STATUS", "").strip().lower()
    privacy_status = raw_privacy or "public"
    if privacy_status not in {"private", "unlisted", "public"}:
        logger.warning("Invalid PRIVACY_STATUS '%s'; defaulting to 'public'.", privacy_status)
        privacy_status = "public"

    category_id = os.getenv("YOUTUBE_CATEGORY_ID", "24").strip() or "24"
    language = os.getenv("LANGUAGE", "hi").strip().lower()
    audio_lang = "hi" if language in ("hi", "hindi") else "en"

    title = script.viral_title.strip()[:100]
    description = script.seo_description.strip()[:5000]
    tags = _sanitize_tags(script.tags)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": category_id,
            "defaultLanguage": audio_lang,
            "defaultAudioLanguage": audio_lang,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    youtube = _build_youtube_client()
    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=4 * 1024 * 1024,
        resumable=True,
    )

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    logger.info(
        "Starting resumable YouTube upload: '%s' (privacy=%s, category=%s, tags=%d)...",
        title,
        privacy_status,
        category_id,
        len(tags),
    )

    response = None
    retry = 0
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                logger.info("Upload progress: %.1f%%", status.progress() * 100.0)
        except HttpError as exc:
            safe_exc = redact_secrets(exc)
            if _is_quota_error(exc):
                raise YouTubeRecoverableUploadError(
                    f"YouTube API quota or rate limit reached (HTTP {exc.resp.status}): {safe_exc}"
                ) from exc
            if exc.resp.status in RETRYABLE_STATUS_CODES and retry < max_retries:
                retry += 1
                sleep_s = _jittered_backoff(retry)
                logger.warning(
                    "YouTube upload HTTP %s; retrying chunk in %.1fs (%d/%d)...",
                    exc.resp.status,
                    sleep_s,
                    retry,
                    max_retries,
                )
                time.sleep(sleep_s)
                continue
            if exc.resp.status in RETRYABLE_STATUS_CODES:
                raise YouTubeRecoverableUploadError(
                    f"YouTube upload failed after {max_retries} retries: {safe_exc}"
                ) from exc
            raise
        except Exception as exc:
            safe_exc = redact_secrets(exc)
            if retry < max_retries:
                retry += 1
                sleep_s = _jittered_backoff(retry)
                logger.warning(
                    "Transient upload error (%s); retrying in %.1fs (%d/%d)...",
                    safe_exc,
                    sleep_s,
                    retry,
                    max_retries,
                )
                time.sleep(sleep_s)
                continue
            raise YouTubeRecoverableUploadError(
                f"YouTube upload failed after {max_retries} transient retries: {safe_exc}"
            ) from exc

    video_id = response["id"]
    video_url = f"https://www.youtube.com/shorts/{video_id}"
    logger.info("YouTube upload complete! Video ID=%s | URL=%s", video_id, video_url)

    thumb_target = thumbnail_path or (video_path.parent / "thumbnail.jpg")
    _set_custom_thumbnail(youtube, video_id, thumb_target)

    playlist_id = os.getenv("YOUTUBE_PLAYLIST_ID", "").strip()
    if playlist_id:
        try:
            _add_video_to_playlist(youtube, video_id, playlist_id)
        except Exception as exc:
            logger.error(
                "Video %s uploaded, but adding to playlist %s failed: %s",
                video_id,
                playlist_id,
                exc,
            )

    return video_id, video_url


upload_episode_video = upload_video
