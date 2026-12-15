"""Bulletproof HD image generator: Cloudflare FLUX-1-schnell -> HF InferenceClient -> Pollinations -> AI Horde -> local safety net."""

from __future__ import annotations

import base64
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from src.security import redact_secrets
from src.story_generator import EpisodeScript

logger = logging.getLogger(__name__)

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
MIN_VALID_IMAGE_BYTES = 50 * 1024  # 50 KB minimum integrity threshold
UNAUTH_POLLINATIONS_INTERVAL_SEC = 47.0
CLOUDFLARE_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"

HF_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
    "ByteDance/SDXL-Lightning",
]

DEFAULT_ART_STYLE_ANCHOR = (
    "3D stylized cinematic animation, Pixar-meets-Indian-classical-art, "
    "warm volumetric lighting, rich textures, 8k render, consistent character design"
)
UNIFIED_ART_STYLE_SUFFIX = (
    "3D Pixar-meets-Indian-epic cinematic render, Unreal Engine 5 lighting, "
    "volumetric golden rays, ultra-detailed faces, 8k, no text, no watermark"
)
CLOUDFLARE_STYLE_SUFFIX = (
    "vertical 9:16 portrait composition, centered subject, cinematic 3D Indian epic "
    "animation, Unreal Engine 5 lighting, ultra-detailed faces, 8k, no text, no watermark"
)

_PACING_LOCK = threading.Lock()
_LAST_UNAUTH_POLLINATIONS_TS = 0.0
_AUTH_POLLINATIONS_EXHAUSTED = False
_HF_AUTH_EXHAUSTED = False
_CF_AUTH_EXHAUSTED = False


class ImageGenerationError(RuntimeError):
    """Raised when a remote image provider fails."""


MAX_POLLINATIONS_SEED = 2_147_483_647


def _clamp_seed(seed: int) -> int:
    """Normalize any integer seed into Pollinations' signed 32-bit range [1, 2147483647]."""
    val = abs(int(seed))
    if 1 <= val <= MAX_POLLINATIONS_SEED:
        return val
    return (val % (MAX_POLLINATIONS_SEED - 1)) + 1


def compute_scene_seed(episode_number: int, scene_id: int = 0) -> int:
    """Derive a deterministic positive integer seed per episode (or episode + scene)."""
    offset = int(os.getenv("IMAGE_SEED_OFFSET", "0"))
    digest = hashlib.sha256(f"ep-{episode_number}-scene-{scene_id}-{offset}".encode()).hexdigest()
    return _clamp_seed(int(digest[:8], 16))


def compute_episode_base_seed(episode_number: int) -> int:
    """Derive one locked episode-level base_seed reused across every scene in the episode."""
    return compute_scene_seed(episode_number, 0)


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


def _build_consistent_scene_prompt(
    prompt: str,
    character_bible: str = "",
    art_style_anchor: str | None = None,
    style_suffix: str = UNIFIED_ART_STYLE_SUFFIX,
) -> str:
    """Prepend episode character_bible and append unified Pixar/UE5 style suffix."""
    _ = art_style_anchor
    clean_scene = " ".join(prompt.strip().rstrip(".").split())
    clean_bible = " ".join((character_bible or "").split()).strip().rstrip(".")

    parts: list[str] = []
    if clean_bible and clean_bible[:40].lower() not in clean_scene.lower():
        parts.append(f"{clean_bible}")
    if clean_scene:
        parts.append(clean_scene)
    if style_suffix and style_suffix[:28].lower() not in clean_scene.lower():
        parts.append(style_suffix)
    return ". ".join(parts)


def _build_pollinations_prompt(prompt: str, character_bible: str = "", max_len: int = 230) -> str:
    """Build a crisp Pixar-style Pollinations prompt prioritizing framing, style, and characters."""
    clean_scene = " ".join(re.sub(r"[^A-Za-z0-9\s]", " ", prompt).split())
    char_summary = ""
    if character_bible:
        clean_bible = " ".join(re.sub(r"[^A-Za-z0-9\s]", " ", character_bible).split())
        char_summary = " ".join(clean_bible.split()[:10])
    head = "3D Pixar animated Indian mythology medium portrait"
    combined = f"{head} {char_summary} {clean_scene} golden lighting 8k".strip()
    return _sanitize_pollinations_prompt(combined, max_len=max_len)


def _sanitize_pollinations_prompt(prompt: str, max_len: int = 230) -> str:
    """Keep only alphanumeric words and single spaces (zero punctuation) <= max_len chars."""
    cleaned = " ".join(re.sub(r"[^A-Za-z0-9\s]", " ", prompt).split())
    if len(cleaned) <= max_len:
        return cleaned
    truncated = cleaned[:max_len].rsplit(" ", 1)[0].strip()
    return truncated if truncated else cleaned[:max_len]


def _validate_and_save_image(
    raw_bytes: bytes,
    output_path: Path,
    target_width: int = TARGET_WIDTH,
    target_height: int = TARGET_HEIGHT,
    apply_unsharp: bool = False,
    crop_bottom_pct: float = 0.0,
) -> Path:
    """Validate image integrity, normalize to target RGB PNG dimensions, and verify > 50KB."""
    if not raw_bytes or len(raw_bytes) < 2048:
        raise ValueError(f"Response payload too small ({len(raw_bytes)} bytes) to be valid artwork.")

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.verify()

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        if 0.0 < crop_bottom_pct < 0.25 and rgb.height > 100:
            keep_h = max(int(rgb.height * (1.0 - crop_bottom_pct)), 64)
            rgb = rgb.crop((0, 0, rgb.width, keep_h))

        # Center-crop strictly to target aspect ratio (e.g. 1024x1024 -> 576x1024) without stretching
        target_ratio = target_width / float(target_height)
        src_ratio = rgb.width / float(rgb.height)
        if abs(src_ratio - target_ratio) > 1e-3:
            if src_ratio > target_ratio:
                crop_w = max(int(round(rgb.height * target_ratio)), 1)
                left = max((rgb.width - crop_w) // 2, 0)
                rgb = rgb.crop((left, 0, left + crop_w, rgb.height))
            else:
                crop_h = max(int(round(rgb.width / target_ratio)), 1)
                top = max((rgb.height - crop_h) // 2, 0)
                rgb = rgb.crop((0, top, rgb.width, top + crop_h))

        upscaled = rgb.width < target_width or rgb.height < target_height
        fitted = rgb.resize((target_width, target_height), Image.Resampling.LANCZOS)
        if apply_unsharp:
            fitted = ImageEnhance.Sharpness(fitted).enhance(1.15)
        elif upscaled:
            fitted = fitted.filter(ImageFilter.UnsharpMask(radius=1.4, percent=125, threshold=3))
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

            return _validate_and_save_image(
                resp.content,
                output_path,
                width,
                height,
                crop_bottom_pct=0.055,
            ), True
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
            f"?width={width}&height={height}&seed={safe_seed}{model_qs}&enhance=true&nologo=true"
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
                    "?width=768&height=1344&model=flux&enhance=true&nologo=true"
                )
                logger.info("Retrying unauthenticated Pollinations once with minimal 768x1344 prompt...")
                min_resp = requests.get(minimal_url, headers=headers, timeout=75)
                if min_resp.status_code == 200:
                    _mark_unauth_pollinations_used()
                    return _validate_and_save_image(
                        min_resp.content,
                        output_path,
                        width,
                        height,
                        crop_bottom_pct=0.055,
                    )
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

            return _validate_and_save_image(
                resp.content,
                output_path,
                width,
                height,
                crop_bottom_pct=0.055,
            )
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
    dim_candidates = (
        [(896, 512), (640, 384)] if width > height else [(512, 896), (384, 640)]
    )
    full_prompt = f"{prompt[:900]} ### {negative_prompt[:300]}"
    submit_resp = None
    for horde_w, horde_h in dim_candidates:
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
        if submit_resp.status_code == 403 and (horde_w, horde_h) != dim_candidates[-1]:
            logger.warning(
                "AI Horde rejected %dx%d (HTTP 403 kudos limit); retrying %dx%d...",
                horde_w,
                horde_h,
                dim_candidates[-1][0],
                dim_candidates[-1][1],
            )
            continue
        break

    if submit_resp is None or submit_resp.status_code >= 400:
        status_code = submit_resp.status_code if submit_resp is not None else 0
        body_snippet = submit_resp.text[:220] if submit_resp is not None else "no response"
        raise ImageGenerationError(
            f"AI Horde submit failed HTTP {status_code}: {redact_secrets(body_snippet)}"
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
            return _validate_and_save_image(
                raw_bytes,
                output_path,
                width,
                height,
                apply_unsharp=True,
            )

    raise ImageGenerationError(f"AI Horde job {job_id} timed out after {timeout_sec}s.")


def _extract_http_status(exc: Exception) -> int | None:
    """Extract numeric HTTP status code from huggingface_hub / requests exceptions."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if isinstance(status, int):
        return status
    match = re.search(r"\b(400|401|402|403|404|410|422|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _fetch_huggingface(
    prompt: str,
    negative_prompt: str,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    max_retries: int = 2,
) -> Path:
    """Generate 1080x1920 image via Hugging Face InferenceClient (FLUX.1-schnell/dev & SDXL-Lightning)."""
    global _HF_AUTH_EXHAUSTED
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        raise ImageGenerationError("HF_TOKEN is not configured.")
    if _HF_AUTH_EXHAUSTED:
        raise ImageGenerationError("HF_TOKEN disabled for rest of run due to prior 401/402/403.")

    try:
        from huggingface_hub import InferenceClient
    except ImportError as exc:
        raise ImageGenerationError(f"huggingface_hub not installed: {exc}") from exc

    safe_seed = _clamp_seed(seed)
    dim_candidates = [(width, height)]
    fallback_dim = (1344, 768) if width > height else (768, 1344)
    if fallback_dim != (width, height):
        dim_candidates.append(fallback_dim)

    provider_plan: list[tuple[str, list[str]]] = [
        ("hf-inference", list(HF_MODELS)),
        ("auto", ["black-forest-labs/FLUX.1-schnell", "black-forest-labs/FLUX.1-dev"]),
    ]

    last_error: Exception | None = None
    saw_transient_error = False

    for provider_name, models in provider_plan:
        client = InferenceClient(provider=provider_name, api_key=hf_token, timeout=75)
        for model_id in models:
            is_flux = "flux" in model_id.lower()
            is_schnell = "schnell" in model_id.lower()
            for req_w, req_h in dim_candidates:
                dim_rejected = False
                for attempt in range(1, max_retries + 1):
                    try:
                        logger.info(
                            "Requesting HF InferenceClient [%s] %s (%dx%d, attempt %d/%d, seed=%d)...",
                            provider_name,
                            model_id,
                            req_w,
                            req_h,
                            attempt,
                            max_retries,
                            safe_seed,
                        )
                        kwargs: dict[str, object] = {
                            "prompt": prompt,
                            "width": req_w,
                            "height": req_h,
                            "seed": safe_seed,
                            "model": model_id,
                        }
                        if not is_flux and negative_prompt:
                            kwargs["negative_prompt"] = negative_prompt
                        if is_schnell:
                            kwargs["num_inference_steps"] = 4

                        pil_image = client.text_to_image(**kwargs)
                        buf = io.BytesIO()
                        pil_image.convert("RGB").save(buf, format="PNG")
                        return _validate_and_save_image(
                            buf.getvalue(),
                            output_path,
                            width,
                            height,
                            apply_unsharp=(req_w < width or req_h < height),
                        )
                    except Exception as exc:
                        last_error = exc
                        safe_msg = redact_secrets(exc)
                        status = _extract_http_status(exc)
                        logger.warning(
                            "HF InferenceClient [%s] %s (%dx%d) attempt %d failed%s: %s",
                            provider_name,
                            model_id,
                            req_w,
                            req_h,
                            attempt,
                            f" (HTTP {status})" if status else "",
                            safe_msg,
                        )
                        if _is_dns_or_offline_error(exc):
                            raise ImageGenerationError(f"Offline DNS error: {safe_msg}") from exc
                        if status in (401, 402, 403):
                            _HF_AUTH_EXHAUSTED = True
                            raise ImageGenerationError(
                                f"HF token rejected HTTP {status}: {safe_msg}"
                            ) from exc
                        if status in (404, 410):
                            break
                        if status in (400, 422):
                            msg_l = safe_msg.lower()
                            if any(tok in msg_l for tok in ("width", "height", "dimension", "multiple", "size")):
                                dim_rejected = True
                            break
                        saw_transient_error = True
                        if attempt < max_retries:
                            wait_s = (
                                6.0 if status == 503 else min((2 ** attempt) + random.uniform(0.2, 1.0), 12.0)
                            )
                            time.sleep(wait_s)
                if not dim_rejected:
                    break

    if not saw_transient_error:
        _HF_AUTH_EXHAUSTED = True
    raise ImageGenerationError(f"HF InferenceClient failed: {redact_secrets(last_error)}")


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


def _fetch_cloudflare(
    full_prompt: str,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    max_retries: int = 2,
) -> Path:
    """Generate image via Cloudflare Workers AI FLUX-1-schnell using strictly {prompt, steps}."""
    global _CF_AUTH_EXHAUSTED
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        raise ImageGenerationError("CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN is not configured.")
    if _CF_AUTH_EXHAUSTED:
        raise ImageGenerationError("Cloudflare disabled for rest of run due to prior auth/quota error.")

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CLOUDFLARE_FLUX_MODEL}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    # Cloudflare Workers AI @cf/black-forest-labs/flux-1-schnell rejects extra properties (e.g. width/height)
    payload = {
        "prompt": full_prompt[:1400],
        "steps": 6,
    }

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "Requesting Cloudflare Workers AI %s (attempt %d/%d, steps=6)...",
                CLOUDFLARE_FLUX_MODEL,
                attempt,
                max_retries,
            )
            resp = requests.post(url, headers=headers, json=payload, timeout=75)
            if resp.status_code in (401, 402, 403):
                _CF_AUTH_EXHAUSTED = True
                raise ImageGenerationError(
                    f"Cloudflare rejected request HTTP {resp.status_code}: {redact_secrets(resp.text[:300])}"
                )
            if resp.status_code == 400:
                raise ImageGenerationError(
                    f"Cloudflare HTTP 400 Bad Request: {redact_secrets(resp.text[:300])}"
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = requests.HTTPError(
                    f"HTTP {resp.status_code}: {redact_secrets(resp.text[:300])}"
                )
                logger.warning("Cloudflare attempt %d returned HTTP %d.", attempt, resp.status_code)
                if attempt < max_retries:
                    time.sleep(min(2 ** attempt, 10) + random.uniform(0.2, 1.0))
                continue
            resp.raise_for_status()

            data = resp.json()
            b64_img = (data.get("result") or {}).get("image")
            if not b64_img or not isinstance(b64_img, str):
                raise ValueError(
                    f"Cloudflare response missing result['image']: {redact_secrets(resp.text[:250])}"
                )
            if "," in b64_img and b64_img.strip().startswith("data:"):
                b64_img = b64_img.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_img)

            return _validate_and_save_image(
                raw_bytes,
                output_path,
                target_width=width,
                target_height=height,
                apply_unsharp=True,
            )
        except ImageGenerationError:
            raise
        except Exception as exc:
            last_error = exc
            safe_msg = redact_secrets(exc)
            logger.warning("Cloudflare attempt %d failed: %s", attempt, safe_msg)
            if _is_dns_or_offline_error(exc):
                raise ImageGenerationError(f"Offline DNS error: {safe_msg}") from exc
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 10) + random.uniform(0.2, 1.0))

    raise ImageGenerationError(f"Cloudflare Workers AI failed: {redact_secrets(last_error)}")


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
    character_bible: str = "",
) -> tuple[Path, bool, bool]:
    """Generate a validated 1080x1920 image with Cloudflare/HF primary and zero-crash fallbacks.

    Returns (output_path, offline_detected, auth_pollinations_still_enabled).
    """
    global _AUTH_POLLINATIONS_EXHAUSTED
    cf_prompt = _build_consistent_scene_prompt(
        prompt=prompt,
        character_bible=character_bible,
        art_style_anchor=art_style_anchor,
        style_suffix=CLOUDFLARE_STYLE_SUFFIX,
    )
    full_prompt = _build_consistent_scene_prompt(
        prompt=prompt,
        character_bible=character_bible,
        art_style_anchor=art_style_anchor,
        style_suffix=UNIFIED_ART_STYLE_SUFFIX,
    )
    pollinations_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    auth_usable = allow_auth_pollinations and bool(pollinations_key) and not _AUTH_POLLINATIONS_EXHAUSTED

    if dry_run and offline_hint:
        return (
            _apply_local_safety_net(
                previous_valid_path, palette_index, seed, output_path, width, height, label
            ),
            True,
            auth_usable,
        )

    # 1. Primary (when configured): Cloudflare Workers AI @cf/black-forest-labs/flux-1-schnell
    if os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip() and os.getenv("CLOUDFLARE_API_TOKEN", "").strip() and not _CF_AUTH_EXHAUSTED:
        try:
            saved = _fetch_cloudflare(
                full_prompt=cf_prompt,
                output_path=output_path,
                width=width,
                height=height,
                max_retries=2,
            )
            return saved, False, auth_usable
        except Exception as cf_err:
            logger.warning("%s Cloudflare generation failed: %s", label, redact_secrets(cf_err))
            if _is_dns_or_offline_error(cf_err):
                return (
                    _apply_local_safety_net(
                        previous_valid_path, palette_index, seed, output_path, width, height, label
                    ),
                    True,
                    auth_usable,
                )

    # 2. Hugging Face InferenceClient (FLUX.1-schnell -> FLUX.1-dev -> SDXL-Lightning)
    if os.getenv("HF_TOKEN", "").strip() and not _HF_AUTH_EXHAUSTED:
        try:
            saved = _fetch_huggingface(
                full_prompt,
                negative_prompt,
                seed,
                output_path,
                width=width,
                height=height,
                max_retries=2,
            )
            return saved, False, auth_usable
        except Exception as hf_err:
            logger.warning("%s HF primary generation failed: %s", label, redact_secrets(hf_err))
            if _is_dns_or_offline_error(hf_err):
                return (
                    _apply_local_safety_net(
                        previous_valid_path, palette_index, seed, output_path, width, height, label
                    ),
                    True,
                    auth_usable,
                )

    pollinations_prompt = _build_pollinations_prompt(prompt, character_bible=character_bible)

    # 2. Optional Authenticated Pollinations (skipped permanently if empty or HTTP 402)
    if auth_usable:
        try:
            saved, key_ok = _fetch_pollinations_authenticated(
                raw_prompt=pollinations_prompt,
                seed=seed,
                output_path=output_path,
                api_key=pollinations_key,
                width=width,
                height=height,
                max_retries=1 if dry_run else 2,
            )
            if key_ok and saved.is_file():
                return saved, False, True
            _AUTH_POLLINATIONS_EXHAUSTED = True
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

    # 3. Secondary Backup: Unauthenticated Pollinations (model=flux, enhance=true, nologo=true)
    try:
        saved = _fetch_pollinations_unauthenticated(
            raw_prompt=pollinations_prompt,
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
            "%s unauthenticated Pollinations unavailable (%s); trying AI Horde fallback.",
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

    # 4. Secondary Backup: AI Horde (512x896 upscaled with Lanczos + unsharp mask)
    try:
        saved = _fetch_ai_horde(
            full_prompt,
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
    """Generate and validate 1080x1920 vertical images using locked episode base_seed & character_bible."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    negative_prompt = ", ".join(negative_prompt_rules)
    anchor = art_style_anchor or _load_art_style_anchor()
    episode_char_bible = getattr(script, "character_bible", "") or ""
    base_seed = compute_episode_base_seed(script.episode_number)

    logger.info(
        "Generating %d scene visuals with locked base_seed=%d and episode character_bible (%d chars).",
        len(script.scenes),
        base_seed,
        len(episode_char_bible),
    )

    image_paths: list[Path] = []
    offline_detected = False
    auth_pollinations_enabled = bool(os.getenv("POLLINATIONS_API_KEY", "").strip()) and not _AUTH_POLLINATIONS_EXHAUSTED
    last_valid_path: Path | None = None

    for scene in script.scenes:
        out_path = images_dir / f"scene_{scene.scene_id:02d}.png"
        saved, is_offline, auth_pollinations_enabled = generate_single_image(
            prompt=scene.image_prompt,
            negative_prompt=negative_prompt,
            seed=base_seed,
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
            character_bible=episode_char_bible,
        )
        offline_detected = offline_detected or is_offline
        last_valid_path = saved
        image_paths.append(saved)

    logger.info("All %d scene images generated and validated.", len(image_paths))
    return image_paths
