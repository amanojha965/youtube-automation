"""Free-tier image generator using Pollinations.ai, Hugging Face Router, and AI Horde."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import random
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

HF_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-xl-base-1.0",
]

DEFAULT_ART_STYLE_ANCHOR = (
    "3D stylized cinematic animation, Pixar-meets-Indian-classical-art, "
    "warm volumetric lighting, rich textures, 8k render, consistent character design"
)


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


class ImageGenerationError(RuntimeError):
    """Raised when all remote image generation providers fail."""


def compute_scene_seed(episode_number: int, scene_id: int) -> int:
    """Derive a deterministic positive integer seed per episode & scene."""
    offset = int(os.getenv("IMAGE_SEED_OFFSET", "0"))
    digest = hashlib.sha256(f"ep-{episode_number}-scene-{scene_id}-{offset}".encode()).hexdigest()
    return int(digest[:8], 16)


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


def _fetch_pollinations(
    prompt: str,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    max_retries: int = 3,
    allow_long_cooldown: bool = True,
) -> Path:
    """Fetch artwork from Pollinations.ai with Retry-After aware backoff."""
    configured_model = os.getenv("POLLINATIONS_MODEL", "flux").strip()
    api_key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    clean_prompt = prompt.replace(";", ",")
    if len(clean_prompt) > 420:
        clean_prompt = clean_prompt[:420].rsplit(" ", 1)[0]
    encoded = quote(clean_prompt, safe="")

    headers = {
        "User-Agent": "MythologyAutoStudio/1.0 (+https://github.com/mythology-auto-studio)"
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        chosen_model = configured_model if attempt == 1 else ("turbo" if attempt == max_retries else "")
        model_qs = f"&model={chosen_model}" if chosen_model else ""
        if api_key:
            url = (
                f"https://gen.pollinations.ai/image/{encoded}"
                f"?width={width}&height={height}&nologo=true&seed={seed}{model_qs}"
            )
        else:
            url = (
                f"https://image.pollinations.ai/prompt/{encoded}"
                f"?width={width}&height={height}&nologo=true&seed={seed}{model_qs}"
            )

        try:
            logger.info(
                "Requesting Pollinations.ai (attempt %d/%d, %dx%d, model=%s, seed=%d)...",
                attempt,
                max_retries,
                width,
                height,
                chosen_model or "default",
                seed,
            )
            resp = requests.get(url, headers=headers, timeout=75)
            if resp.status_code in (402, 429, 500, 502, 503, 504):
                wait_s = _extract_retry_delay(resp, attempt)
                last_error = requests.HTTPError(
                    f"HTTP {resp.status_code}: {redact_secrets(resp.text[:220])}"
                )
                logger.warning(
                    "Pollinations attempt %d returned HTTP %d (cooldown ~%.1fs).",
                    attempt,
                    resp.status_code,
                    wait_s,
                )
                if resp.status_code == 402 and wait_s > 15.0 and not allow_long_cooldown:
                    break
                if attempt < max_retries:
                    time.sleep(wait_s + random.uniform(0.2, 1.4))
                continue
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "").lower()
            if content_type and "image" not in content_type and "octet-stream" not in content_type:
                raise ValueError(f"Unexpected Content-Type from Pollinations: {content_type}")

            return _validate_and_save_image(resp.content, output_path, width, height)
        except Exception as exc:
            last_error = exc
            logger.warning("Pollinations attempt %d failed: %s", attempt, redact_secrets(exc))
            if _is_dns_or_offline_error(exc):
                break
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 16) + random.uniform(0.2, 1.2))

    raise ImageGenerationError(
        f"Pollinations.ai failed after {max_retries} attempts: {redact_secrets(last_error)}"
    )


def _fetch_ai_horde(
    prompt: str,
    negative_prompt: str,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
    timeout_sec: int = 90,
) -> Path:
    """Free keyless crowdsourced fallback via AI Horde (anonymous key '0000000000')."""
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
        "Requesting AI Horde fallback (%dx%d -> %dx%d, seed=%d)...",
        horde_w,
        horde_h,
        width,
        height,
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
            f"AI Horde submit failed HTTP {submit_resp.status_code}: {submit_resp.text[:220]}"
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
    """Fallback to Hugging Face Inference Router API (FLUX.1-schnell / SDXL)."""
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        raise ImageGenerationError(
            "HF_TOKEN is not configured; cannot call authenticated Hugging Face Router fallback."
        )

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
                    raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code in (429, 500, 502, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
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


def _generate_stylized_dry_run_artwork(
    palette_index: int,
    seed: int,
    output_path: Path,
    width: int = TARGET_WIDTH,
    height: int = TARGET_HEIGHT,
) -> Path:
    """Create a stylized devotional scene backdrop if offline during --dry-run."""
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
) -> tuple[Path, bool]:
    """Generate a single validated image across Pollinations, HF Router, and AI Horde."""
    anchored_prompt = _ensure_style_anchor(prompt, art_style_anchor)
    if dry_run and offline_hint:
        return (
            _generate_stylized_dry_run_artwork(palette_index, seed, output_path, width, height),
            True,
        )

    retries = 2 if dry_run else 3
    try:
        saved = _fetch_pollinations(
            anchored_prompt,
            seed,
            output_path,
            width=width,
            height=height,
            max_retries=retries,
            allow_long_cooldown=False,
        )
        time.sleep(1.5)
        return saved, False
    except Exception as poll_err:
        logger.warning("%s Pollinations unavailable (%s); trying fallback providers.", label, poll_err)
        if dry_run and _is_dns_or_offline_error(poll_err):
            logger.warning(
                "Offline environment detected during --dry-run; using stylized local artwork."
            )
            return (
                _generate_stylized_dry_run_artwork(palette_index, seed, output_path, width, height),
                True,
            )

    if os.getenv("HF_TOKEN", "").strip():
        try:
            saved = _fetch_huggingface(
                anchored_prompt,
                negative_prompt,
                seed,
                output_path,
                width=width,
                height=height,
                max_retries=retries,
            )
            return saved, False
        except Exception as hf_err:
            logger.warning("%s Hugging Face fallback failed: %s", label, hf_err)

    try:
        saved = _fetch_ai_horde(
            anchored_prompt,
            negative_prompt,
            seed,
            output_path,
            width=width,
            height=height,
            timeout_sec=75 if dry_run else 120,
        )
        return saved, False
    except Exception as horde_err:
        logger.warning("%s AI Horde fallback failed: %s", label, horde_err)

    if not dry_run:
        try:
            saved = _fetch_pollinations(
                anchored_prompt,
                seed,
                output_path,
                width=width,
                height=height,
                max_retries=3,
                allow_long_cooldown=True,
            )
            return saved, False
        except Exception as final_err:
            raise ImageGenerationError(
                f"Failed to generate {label} from all providers."
            ) from final_err

    logger.warning(
        "%s using offline stylized dry-run artwork after all remote providers failed.",
        label,
    )
    return (
        _generate_stylized_dry_run_artwork(palette_index, seed, output_path, width, height),
        True,
    )


def generate_scene_images(
    script: EpisodeScript,
    negative_prompt_rules: Iterable[str],
    output_dir: Path,
    dry_run: bool = False,
    art_style_anchor: str | None = None,
) -> list[Path]:
    """Generate and validate 1080x1920 vertical images for every scene."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    negative_prompt = ", ".join(negative_prompt_rules)
    anchor = art_style_anchor or _load_art_style_anchor()

    image_paths: list[Path] = []
    offline_detected = False

    for scene in script.scenes:
        out_path = images_dir / f"scene_{scene.scene_id:02d}.png"
        seed = compute_scene_seed(script.episode_number, scene.scene_id)
        saved, is_offline = generate_single_image(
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
        )
        offline_detected = offline_detected or is_offline
        image_paths.append(saved)

    logger.info("All %d scene images generated and validated.", len(image_paths))
    return image_paths
