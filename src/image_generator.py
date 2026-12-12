"""Bulletproof image generator: authenticated Pollinations -> paced keyless -> HF -> AI Horde -> visual fallback."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from src.security import redact_secrets
from src.story_generator import EpisodeScript

logger = logging.getLogger(__name__)

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
MIN_VALID_IMAGE_BYTES = 50 * 1024  # 50 KB minimum integrity threshold
UNAUTH_POLLINATIONS_INTERVAL_SEC = 47.0

HF_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-xl-base-1.0",
]

DEFAULT_ART_STYLE_ANCHOR = (
    "3D stylized cinematic animation, Pixar-meets-Indian-classical-art, "
    "warm volumetric lighting, rich textures, 8k render, consistent character design"
)

_PACING_LOCK = threading.Lock()
_LAST_UNAUTH_POLLINATIONS_TS = 0.0


class ImageGenerationError(RuntimeError):
    """Raised when a remote image provider fails."""


MAX_POLLINATIONS_SEED = 2_147_483_647


def _clamp_seed(seed: int) -> int:
    """Normalize any integer seed into Pollinations' signed 32-bit range [1, 2147483647]."""
    return (abs(int(seed)) % (MAX_POLLINATIONS_SEED - 1)) + 1


def compute_scene_seed(episode_number: int, scene_id: int) -> int:
    """Derive a deterministic positive integer seed per episode & scene."""
    offset = int(os.getenv("IMAGE_SEED_OFFSET", "0"))
    digest = hashlib.sha256(f"ep-{episode_number}-scene-{scene_id}-{offset}".encode()).hexdigest()
    return _clamp_seed(int(digest[:8], 16))


def _load_art_style_anchor() -> str:
    """Read global art_style_anchor from config/character_bible.json if available."""
    bible_path = Path(__file__).resolve().parent.parent / "config" / "character_bible.json"
    if bible_path.is_file():
        try:
            with bible_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            anchor = str(data.get("art_style_anchor", "")).strip()
            if anchor:
                return anchor
        except Exception:
            pass
    return DEFAULT_ART_STYLE_ANCHOR


def _ensure_style_anchor(prompt: str, art_style_anchor: str | None = None) -> str:
    """Guarantee every image prompt begins with the locked global art_style_anchor."""
    anchor = (art_style_anchor or _load_art_style_anchor()).strip()
    clean = prompt.strip()
    if clean.lower().startswith(anchor[:40].lower()):
        return clean
    return f"{anchor}. {clean}"


def _sanitize_pollinations_prompt(prompt: str, max_len: int = 200) -> str:
    """Keep only alphanumeric words and single spaces (zero punctuation) <= max_len chars."""
    compact = prompt
    if len(compact) > max_len:
        anchor_head = "3D stylized cinematic animation"
        if compact.lower().startswith(anchor_head.lower()) and "." in compact:
            _, rest = compact.split(".", 1)
            compact = f"3D stylized Pixar Indian epic animation warm volumetric lighting {rest}"
    cleaned = " ".join(re.sub(r"[^A-Za-z0-9\s]", " ", compact).split())
    if len(cleaned) <= max_len:
        return cleaned
    truncated = cleaned[:max_len].rsplit(" ", 1)[0].strip()
    return truncated if truncated else cleaned[:max_len]


def _validate_and_save_image(
    raw_bytes: bytes,
    output_path: Path,
    target_width: int = TARGET_WIDTH,
    target_height: int = TARGET_HEIGHT,
) -> Path:
    """Validate image integrity, normalize to target RGB PNG dimensions, and verify > 50KB."""
    if not raw_bytes or len(raw_bytes) < 2048:
        raise ValueError(f"Response payload too small ({len(raw_bytes)} bytes) to be valid artwork.")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.verify()

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        fitted = ImageOps.fit(
            rgb,
            (target_width, target_height),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fitted.save(output_path, format="PNG", optimize=False)

    size_bytes = output_path.stat().st_size
    if size_bytes <= MIN_VALID_IMAGE_BYTES:
        output_path.unlink(missing_ok=True)
        raise ValueError(
            f"Normalized image is only {size_bytes} bytes (must exceed {MIN_VALID_IMAGE_BYTES} bytes)."
        )
    return output_path


def _extract_retry_delay(resp: requests.Response, attempt: int) -> float:
    """Honor Retry-After header or Pollinations JSON retry hint, else exponential backoff."""
    retry_after = resp.headers.get("Retry-After", "").strip()
    if retry_after.isdigit():
        return min(max(float(retry_after), 2.0), 50.0)
    match_text = resp.text.lower()
    if "retry after" in match_text:
        for token in match_text.split():
            stripped = token.strip("s.,\"'}:")
            if stripped.isdigit():
                return min(max(float(stripped) + 1.5, 5.0), 50.0)
        return 12.0
    return min(4.0 * attempt, 20.0)


def _is_dns_or_offline_error(exc: Exception) -> bool:
    """Detect completely offline / DNS resolution errors."""
    msg = str(exc).lower()
    return (
        "nameresolutionerror" in msg
        or "getaddrinfo failed" in msg
        or "temporary failure in name resolution" in msg
    )


def _wait_for_unauth_pollinations_slot() -> None:
    """Enforce >= 47.0 seconds between unauthenticated image.pollinations.ai requests."""
    global _LAST_UNAUTH_POLLINATIONS_TS
    with _PACING_LOCK:
        if _LAST_UNAUTH_POLLINATIONS_TS > 0.0:
            elapsed = time.monotonic() - _LAST_UNAUTH_POLLINATIONS_TS
            remaining = UNAUTH_POLLINATIONS_INTERVAL_SEC - elapsed
            if remaining > 0.0:
                logger.info(
                    "Pacing unauthenticated Pollinations request: waiting %.1fs to honor 45s limit...",
                    remaining,
                )
                time.sleep(remaining)


def _mark_unauth_pollinations_used() -> None:
    global _LAST_UNAUTH_POLLINATIONS_TS
    with _PACING_LOCK:
        _LAST_UNAUTH_POLLINATIONS_TS = time.monotonic()


def _fetch_pollinations_authenticated(
    raw_prompt: str,
    seed: int,
    output_path: Path,
    api_key: str,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    max_retries: int = 3,
) -> tuple[Path, bool]:
    """Call gen.pollinations.ai with Bearer token. Returns (path, key_still_usable)."""
    model = os.getenv("POLLINATIONS_MODEL", "flux").strip() or "flux"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "MythologyAutoStudio/1.0 (+https://github.com/mythology-auto-studio)",
    }
    clean_prompt = _sanitize_pollinations_prompt(raw_prompt, max_len=200)
    encoded_prompt = quote(clean_prompt, safe="")
    safe_seed = _clamp_seed(seed)
    url = (
        f"https://gen.pollinations.ai/image/{encoded_prompt}"
        f"?width={width}&height={height}&seed={safe_seed}&model={model}&nologo=true"
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "Requesting authenticated Pollinations (attempt %d/%d, %dx%d, model=%s, seed=%d)...",
                attempt,
                max_retries,
                width,
                height,
                model,
                safe_seed,
            )
            resp = requests.get(url, headers=headers, timeout=75)
            if 400 <= resp.status_code < 500:
                logger.warning(
                    "Authenticated Pollinations HTTP %d response: %s",
                    resp.status_code,
                    redact_secrets(resp.text[:300]),
                )
            if resp.status_code in (401, 402, 403):
                logger.warning(
                    "Authenticated Pollinations rejected request (HTTP %d); switching to fallback.",
                    resp.status_code,
                )
                return Path(), False
            if resp.status_code == 400:
                minimal_prompt = _sanitize_pollinations_prompt(raw_prompt, max_len=120)
                minimal_url = (
                    f"https://gen.pollinations.ai/image/{quote(minimal_prompt, safe='')}"
                    "?width=768&height=1344&model=flux&nologo=true"
                )
                logger.info("Retrying authenticated Pollinations once with minimal 768x1344 prompt...")
                min_resp = requests.get(minimal_url, headers=headers, timeout=75)
                if min_resp.status_code == 200:
                    return _validate_and_save_image(min_resp.content, output_path, width, height), True
                logger.warning(
                    "Authenticated Pollinations minimal fallback HTTP %d: %s",
                    min_resp.status_code,
                    redact_secrets(min_resp.text[:300]),
                )
                raise ImageGenerationError(
                    f"Authenticated Pollinations HTTP 400: {redact_secrets(resp.text[:300])}"
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_s = _extract_retry_delay(resp, attempt)
                last_error = requests.HTTPError(
                    f"HTTP {resp.status_code}: {redact_secrets(resp.text[:300])}"
                )
                if attempt < max_retries:
                    time.sleep(wait_s + random.uniform(0.2, 1.2))
                continue
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "").lower()
            if content_type and "image" not in content_type and "octet-stream" not in content_type:
                raise ValueError(f"Unexpected Content-Type from Pollinations: {content_type}")

            return _validate_and_save_image(resp.content, output_path, width, height), True
        except ImageGenerationError:
            raise
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Authenticated Pollinations attempt %d failed: %s",
                attempt,
                redact_secrets(exc),
            )
            if _is_dns_or_offline_error(exc):
                raise ImageGenerationError(f"Offline DNS error: {redact_secrets(exc)}") from exc
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 16) + random.uniform(0.2, 1.2))

    raise ImageGenerationError(
        f"Authenticated Pollinations failed after {max_retries} attempts: {redact_secrets(last_error)}"
    )


def _fetch_pollinations_unauthenticated(
    raw_prompt: str,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    max_retries: int = 3,
    skip_pacing: bool = False,
) -> Path:
    """Call keyless image.pollinations.ai enforcing >= 47.0s spacing between requests."""
    model = os.getenv("POLLINATIONS_MODEL", "flux").strip() or "flux"
    headers = {
        "User-Agent": "MythologyAutoStudio/1.0 (+https://github.com/mythology-auto-studio)"
    }
    clean_prompt = _sanitize_pollinations_prompt(raw_prompt, max_len=200)
    encoded_prompt = quote(clean_prompt, safe="")
    safe_seed = _clamp_seed(seed)
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        chosen_model = model if attempt == 1 else ""
        model_qs = f"&model={chosen_model}" if chosen_model else ""
        url = (
            f"https://image.pollinations.ai/prompt/{encoded_prompt}"
            f"?width={width}&height={height}&seed={safe_seed}{model_qs}&nologo=true"
        )
        if not skip_pacing:
            _wait_for_unauth_pollinations_slot()

        try:
            logger.info(
                "Requesting unauthenticated Pollinations (attempt %d/%d, %dx%d, model=%s, seed=%d)...",
                attempt,
                max_retries,
                width,
                height,
                chosen_model or "default",
                safe_seed,
            )
            resp = requests.get(url, headers=headers, timeout=75)

            if 400 <= resp.status_code < 500:
                logger.warning(
                    "Unauthenticated Pollinations HTTP %d response: %s",
                    resp.status_code,
                    redact_secrets(resp.text[:300]),
                )

            if resp.status_code == 400:
                minimal_prompt = _sanitize_pollinations_prompt(raw_prompt, max_len=120)
                minimal_url = (
                    f"https://image.pollinations.ai/prompt/{quote(minimal_prompt, safe='')}"
                    "?width=768&height=1344&model=flux&nologo=true"
                )
                logger.info("Retrying unauthenticated Pollinations once with minimal 768x1344 prompt...")
                min_resp = requests.get(minimal_url, headers=headers, timeout=75)
                if min_resp.status_code == 200:
                    _mark_unauth_pollinations_used()
                    return _validate_and_save_image(min_resp.content, output_path, width, height)
                logger.warning(
                    "Unauthenticated Pollinations minimal fallback HTTP %d: %s",
                    min_resp.status_code,
                    redact_secrets(min_resp.text[:300]),
                )
                raise ImageGenerationError(
                    f"Unauthenticated Pollinations HTTP 400: {redact_secrets(resp.text[:300])}"
                )

            _mark_unauth_pollinations_used()

            if resp.status_code in (402, 429, 500, 502, 503, 504):
                wait_s = max(_extract_retry_delay(resp, attempt), 12.0)
                last_error = requests.HTTPError(
                    f"HTTP {resp.status_code}: {redact_secrets(resp.text[:300])}"
                )
                logger.warning(
                    "Unauthenticated Pollinations attempt %d returned HTTP %d.",
                    attempt,
                    resp.status_code,
                )
                if resp.status_code != 402 and attempt < max_retries:
                    time.sleep(wait_s + random.uniform(0.2, 1.2))
                continue

            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "").lower()
            if content_type and "image" not in content_type and "octet-stream" not in content_type:
                raise ValueError(f"Unexpected Content-Type from Pollinations: {content_type}")

            return _validate_and_save_image(resp.content, output_path, width, height)
        except ImageGenerationError:
            raise
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Unauthenticated Pollinations attempt %d failed: %s",
                attempt,
                redact_secrets(exc),
            )
            if _is_dns_or_offline_error(exc):
                break
            _mark_unauth_pollinations_used()
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 16) + random.uniform(0.2, 1.2))

    raise ImageGenerationError(
        f"Unauthenticated Pollinations failed after {max_retries} attempts: {redact_secrets(last_error)}"
    )


def _fetch_ai_horde(
    prompt: str,
    negative_prompt: str,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    timeout_sec: int = 180,
) -> Path:
    """Secondary keyless distributed fallback via AI Horde (180s timeout)."""
    api_key = os.getenv("AI_HORDE_API_KEY", "0000000000").strip() or "0000000000"
    headers = {
        "apikey": api_key,
        "Client-Agent": "MythologyAutoStudio:1.0:github",
        "Content-Type": "application/json",
    }
    horde_w, horde_h = (640, 384) if width > height else (384, 640)
    full_prompt = f"{prompt[:900]} ### {negative_prompt[:300]}"
    payload = {
        "prompt": full_prompt,
        "params": {
            "width": horde_w,
            "height": horde_h,
            "steps": 22,
            "cfg_scale": 7.5,
            "seed": str(seed),
            "n": 1,
        },
        "nsfw": False,
        "censor_nsfw": True,
        "r2": True,
    }

    logger.info(
        "Requesting AI Horde fallback (%dx%d -> %dx%d, timeout=%ds, seed=%d)...",
        horde_w,
        horde_h,
        width,
        height,
        timeout_sec,
        seed,
    )
    submit_resp = requests.post(
        "https://aihorde.net/api/v2/generate/async",
        headers=headers,
        json=payload,
        timeout=25,
    )
    if submit_resp.status_code >= 400:
        raise ImageGenerationError(
            f"AI Horde submit failed HTTP {submit_resp.status_code}: {redact_secrets(submit_resp.text[:220])}"
        )

    job_id = submit_resp.json()["id"]
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        time.sleep(6.0)
        status_resp = requests.get(
            f"https://aihorde.net/api/v2/generate/status/{job_id}",
            headers={"Client-Agent": "MythologyAutoStudio:1.0:github"},
            timeout=20,
        )
        if status_resp.status_code == 429:
            logger.debug("AI Horde status poll rate-limited (429); backing off 10s.")
            time.sleep(10.0)
            continue
        status_resp.raise_for_status()
        status_data = status_resp.json()

        if status_data.get("faulted") or not status_data.get("is_possible", True):
            raise ImageGenerationError(f"AI Horde job {job_id} faulted or impossible.")

        if status_data.get("done"):
            generations = status_data.get("generations") or []
            if not generations:
                raise ImageGenerationError(f"AI Horde job {job_id} returned no generations.")
            img_ref = generations[0].get("img", "")
            if img_ref.startswith("http"):
                img_resp = requests.get(img_ref, timeout=45)
                img_resp.raise_for_status()
                raw_bytes = img_resp.content
            else:
                import base64

                raw_bytes = base64.b64decode(img_ref)
            return _validate_and_save_image(raw_bytes, output_path, width, height)

    raise ImageGenerationError(f"AI Horde job {job_id} timed out after {timeout_sec}s.")


def _fetch_huggingface(
    prompt: str,
    negative_prompt: str,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    max_retries: int = 3,
) -> Path:
    """Fallback to Hugging Face Inference Router API when HF_TOKEN is configured."""
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        raise ImageGenerationError("HF_TOKEN is not configured.")

    headers = {
        "Accept": "image/png",
        "Authorization": f"Bearer {hf_token}",
    }
    hf_w, hf_h = (1344, 768) if width > height else (768, 1344)

    last_error: Exception | None = None
    for model_id in HF_MODELS:
        url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
        payload: dict[str, object] = {
            "inputs": prompt,
            "parameters": {
                "width": hf_w,
                "height": hf_h,
                "seed": seed,
                **({"negative_prompt": negative_prompt} if "xl" in model_id.lower() else {}),
            },
        }

        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    "Requesting Hugging Face %s (attempt %d/%d)...",
                    model_id,
                    attempt,
                    max_retries,
                )
                resp = requests.post(url, headers=headers, json=payload, timeout=75)
                if resp.status_code == 503:
                    try:
                        wait_s = float(resp.json().get("estimated_time", 8))
                    except Exception:
                        wait_s = 8.0
                    wait_s = min(max(wait_s, 3.0), 20.0)
                    logger.info("HF model %s cold-starting, sleeping %.1fs...", model_id, wait_s)
                    time.sleep(wait_s)
                    continue
                if resp.status_code in (401, 403, 404, 410):
                    raise requests.HTTPError(
                        f"HTTP {resp.status_code}: {redact_secrets(resp.text[:200])}"
                    )
                if resp.status_code in (429, 500, 502, 504):
                    raise requests.HTTPError(
                        f"HTTP {resp.status_code}: {redact_secrets(resp.text[:200])}"
                    )
                resp.raise_for_status()
                return _validate_and_save_image(resp.content, output_path, width, height)
            except requests.HTTPError as exc:
                last_error = exc
                logger.warning("HF %s attempt %d HTTP error: %s", model_id, attempt, redact_secrets(exc))
                if any(code in str(exc) for code in ("401", "403", "404", "410")):
                    break
                if attempt < max_retries:
                    time.sleep((2 ** attempt) + random.uniform(0.2, 1.2))
            except Exception as exc:
                last_error = exc
                logger.warning("HF %s attempt %d failed: %s", model_id, attempt, redact_secrets(exc))
                if attempt < max_retries:
                    time.sleep((2 ** attempt) + random.uniform(0.2, 1.2))

    raise ImageGenerationError(f"Hugging Face fallback failed: {redact_secrets(last_error)}")


def _duplicate_previous_scene_variant(
    previous_image_path: Path,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
) -> Path:
    """Create a subtly mirrored and cropped 1080x1920 variant from the previous valid image."""
    with Image.open(previous_image_path) as src:
        rgb = src.convert("RGB")
        mirrored = ImageOps.mirror(rgb)
        # Subtle 8% zoom crop so consecutive fallback frames feel distinct
        cw = int(mirrored.width * 0.92)
        ch = int(mirrored.height * 0.92)
        left = (mirrored.width - cw) // 2
        top = (mirrored.height - ch) // 2
        cropped = mirrored.crop((left, top, left + cw, top + ch))
        final = ImageOps.fit(
            cropped,
            (width, height),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        final.save(output_path, format="PNG", optimize=False)
    return output_path


def _generate_branded_fallback_card(
    palette_index: int,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
) -> Path:
    """Create a high-res branded gradient/artistic devotional backdrop via Pillow."""
    palettes = [
        ((32, 16, 48), (195, 118, 36), (255, 224, 130)),
        ((18, 28, 62), (176, 94, 44), (255, 212, 112)),
        ((46, 18, 28), (188, 128, 38), (255, 230, 148)),
        ((14, 42, 48), (192, 136, 52), (255, 222, 128)),
    ]
    top_rgb, mid_rgb, glow_rgb = palettes[palette_index % len(palettes)]

    img = Image.new("RGB", (width, height), top_rgb)
    draw = ImageDraw.Draw(img)

    for y in range(height):
        t = y / height
        if t < 0.55:
            ratio = t / 0.55
            c = tuple(int(top_rgb[i] + (mid_rgb[i] - top_rgb[i]) * ratio) for i in range(3))
        else:
            ratio = (t - 0.55) / 0.45
            c = tuple(int(mid_rgb[i] + (top_rgb[i] - mid_rgb[i]) * ratio) for i in range(3))
        draw.line([(0, y), (width, y)], fill=c)

    rng_state = seed or 1
    for i in range(600):
        rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
        px = rng_state % width
        rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
        py = rng_state % height
        r = 1 + (i % 4)
        draw.ellipse([px - r, py - r, px + r, py + r], fill=glow_rgb)

    halo = Image.new("RGB", (width, height), (0, 0, 0))
    hdraw = ImageDraw.Draw(halo)
    cx, cy = width // 2, int(height * 0.42)
    base_dim = min(width, height)
    for frac in (0.33, 0.27, 0.20, 0.14):
        radius = int(base_dim * frac)
        hdraw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            outline=glow_rgb,
            width=6,
        )
    halo = halo.filter(ImageFilter.GaussianBlur(radius=14))
    img = Image.blend(img, halo, alpha=0.35)

    draw = ImageDraw.Draw(img)
    margin = max(int(base_dim * 0.04), 24)
    draw.rounded_rectangle(
        [margin, margin, width - margin, height - margin],
        radius=max(int(base_dim * 0.04), 24),
        outline=glow_rgb,
        width=4,
    )
    pillar_w = max(int(width * 0.12), 70)
    pillar_h = max(int(height * 0.18), 120)
    draw.rectangle([0, height - pillar_h, pillar_w, height], fill=(22, 12, 26))
    draw.rectangle([width - pillar_w, height - pillar_h, width, height], fill=(22, 12, 26))
    draw.polygon(
        [
            (0, height - int(pillar_h * 0.6)),
            (width // 2, height - int(pillar_h * 0.85)),
            (width, height - int(pillar_h * 0.6)),
            (width, height),
            (0, height),
        ],
        fill=(24, 14, 30),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return output_path


def _apply_local_safety_net(
    previous_valid_path: Path | None,
    palette_index: int,
    seed: int,
    output_path: Path,
    width: int,
    height: int,
    label: str,
) -> Path:
    """Guarantee a valid 1080x1920 PNG without ever crashing the pipeline."""
    if previous_valid_path and previous_valid_path.is_file():
        logger.warning(
            "%s using mirrored/cropped fallback from previous valid scene (%s).",
            label,
            previous_valid_path.name,
        )
        return _duplicate_previous_scene_variant(previous_valid_path, output_path, width, height)

    logger.warning("%s generating branded Pillow artistic fallback card.", label)
    return _generate_branded_fallback_card(palette_index, seed, output_path, width, height)


def generate_single_image(
    prompt: str,
    negative_prompt: str,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    dry_run: bool = False,
    label: str = "image",
    palette_index: int = 0,
    offline_hint: bool = False,
    art_style_anchor: str | None = None,
    previous_valid_path: Path | None = None,
    allow_auth_pollinations: bool = True,
) -> tuple[Path, bool, bool]:
    """Generate a validated image with zero-crash fallback chain.

    Returns (output_path, offline_detected, auth_pollinations_still_enabled).
    """
    anchored_prompt = _ensure_style_anchor(prompt, art_style_anchor)

    if dry_run and offline_hint:
        return (
            _apply_local_safety_net(
                previous_valid_path, palette_index, seed, output_path, width, height, label
            ),
            True,
            allow_auth_pollinations,
        )

    pollinations_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    auth_usable = allow_auth_pollinations and bool(pollinations_key)

    # 1. Primary Authenticated Pollinations endpoint (gen.pollinations.ai)
    if auth_usable:
        try:
            saved, key_ok = _fetch_pollinations_authenticated(
                raw_prompt=anchored_prompt,
                seed=seed,
                output_path=output_path,
                api_key=pollinations_key,
                width=width,
                height=height,
                max_retries=2 if dry_run else 3,
            )
            if key_ok and saved.is_file():
                return saved, False, True
            auth_usable = False
        except Exception as auth_err:
            logger.warning("%s authenticated Pollinations failed: %s", label, redact_secrets(auth_err))
            if _is_dns_or_offline_error(auth_err):
                return (
                    _apply_local_safety_net(
                        previous_valid_path, palette_index, seed, output_path, width, height, label
                    ),
                    True,
                    auth_usable,
                )

    # 2. Unauthenticated Paced Pollinations fallback (image.pollinations.ai >= 47s spacing)
    try:
        saved = _fetch_pollinations_unauthenticated(
            raw_prompt=anchored_prompt,
            seed=seed,
            output_path=output_path,
            width=width,
            height=height,
            max_retries=2 if dry_run else 3,
            skip_pacing=dry_run and _LAST_UNAUTH_POLLINATIONS_TS == 0.0,
        )
        return saved, False, auth_usable
    except Exception as unauth_err:
        logger.warning(
            "%s unauthenticated Pollinations unavailable (%s); trying secondary fallbacks.",
            label,
            redact_secrets(unauth_err),
        )
        if _is_dns_or_offline_error(unauth_err):
            return (
                _apply_local_safety_net(
                    previous_valid_path, palette_index, seed, output_path, width, height, label
                ),
                True,
                auth_usable,
            )

    # 3. Hugging Face Router fallback (if HF_TOKEN is set)
    if os.getenv("HF_TOKEN", "").strip():
        try:
            saved = _fetch_huggingface(
                anchored_prompt,
                negative_prompt,
                seed,
                output_path,
                width=width,
                height=height,
                max_retries=2 if dry_run else 3,
            )
            return saved, False, auth_usable
        except Exception as hf_err:
            logger.warning("%s Hugging Face fallback failed: %s", label, redact_secrets(hf_err))

    # 4. AI Horde distributed fallback (180s timeout)
    try:
        saved = _fetch_ai_horde(
            anchored_prompt,
            negative_prompt,
            seed,
            output_path,
            width=width,
            height=height,
            timeout_sec=180,
        )
        return saved, False, auth_usable
    except Exception as horde_err:
        logger.warning("%s AI Horde fallback failed: %s", label, redact_secrets(horde_err))

    # 5. Zero-crash safety net (never raise unhandled crash)
    return (
        _apply_local_safety_net(
            previous_valid_path, palette_index, seed, output_path, width, height, label
        ),
        False,
        auth_usable,
    )


def generate_scene_images(
    script: EpisodeScript,
    negative_prompt_rules: Iterable[str],
    output_dir: Path,
    dry_run: bool = False,
    art_style_anchor: str | None = None,
) -> list[Path]:
    """Generate and validate 1080x1920 vertical images for every scene without crashing."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    negative_prompt = ", ".join(negative_prompt_rules)
    anchor = art_style_anchor or _load_art_style_anchor()

    image_paths: list[Path] = []
    offline_detected = False
    auth_pollinations_enabled = bool(os.getenv("POLLINATIONS_API_KEY", "").strip())
    last_valid_path: Path | None = None

    for scene in script.scenes:
        out_path = images_dir / f"scene_{scene.scene_id:02d}.png"
        seed = compute_scene_seed(script.episode_number, scene.scene_id)
        saved, is_offline, auth_pollinations_enabled = generate_single_image(
            prompt=scene.image_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            output_path=out_path,
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            dry_run=dry_run,
            label=f"Scene {scene.scene_id}",
            palette_index=scene.scene_id - 1,
            offline_hint=offline_detected,
            art_style_anchor=anchor,
            previous_valid_path=last_valid_path,
            allow_auth_pollinations=auth_pollinations_enabled,
        )
        offline_detected = offline_detected or is_offline
        last_valid_path = saved
        image_paths.append(saved)

    logger.info("All %d scene images generated and validated.", len(image_paths))
    return image_paths
