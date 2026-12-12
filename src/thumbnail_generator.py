"""Automated high-CTR YouTube thumbnail generator using Pillow and AI image providers."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, features

from src.image_generator import compute_scene_seed, generate_single_image
from src.story_generator import EpisodeScript
from src.voice_generator import resolve_ffmpeg_binary

logger = logging.getLogger(__name__)

MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024  # 2 MB YouTube thumbnail limit
BUNDLED_FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"


def _resolve_thumbnail_dimensions() -> tuple[int, int]:
    """Return exact YouTube thumbnail dimensions based on THUMBNAIL_ASPECT (9:16 or 16:9)."""
    aspect = os.getenv("THUMBNAIL_ASPECT", "9:16").strip()
    if aspect == "16:9":
        return 1280, 720
    return 1080, 1920


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def _find_bold_font_path(needs_devanagari: bool) -> tuple[str | None, int]:
    """Locate a crisp bold OFL font from assets/fonts first, falling back to system fonts."""
    candidates: list[tuple[str, int]] = []
    if needs_devanagari:
        candidates.append((str(BUNDLED_FONTS_DIR / "NotoSansDevanagari-Bold.ttf"), 0))
    candidates.extend(
        [
            (str(BUNDLED_FONTS_DIR / "NotoSans-Bold.ttf"), 0),
            (str(BUNDLED_FONTS_DIR / "NotoSansDevanagari-Bold.ttf"), 0),
        ]
    )

    is_windows = platform.system().lower() == "windows"
    if is_windows:
        if needs_devanagari:
            candidates.extend(
                [
                    ("C:/Windows/Fonts/Nirmala.ttc", 1),
                    ("C:/Windows/Fonts/Nirmala.ttc", 0),
                ]
            )
        candidates.append(("C:/Windows/Fonts/arialbd.ttf", 0))
    else:
        if needs_devanagari:
            candidates.append(("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf", 0))
        candidates.extend(
            [
                ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
            ]
        )

    for path_str, index in candidates:
        if Path(path_str).is_file():
            return path_str, index
    return None, 0


def _apply_vignette_gradient(img: Image.Image) -> Image.Image:
    """Add smooth dark top & bottom gradient vignettes so overlay text pops on mobile."""
    width, height = img.size
    rgba = img.convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    top_band = int(height * 0.22)
    for y in range(top_band):
        alpha = int(145 * ((1.0 - (y / max(top_band, 1))) ** 1.6))
        draw.line([(0, y), (width, y)], fill=(8, 4, 12, alpha))

    bottom_band = int(height * 0.42)
    start_y = height - bottom_band
    for i in range(bottom_band):
        alpha = int(225 * ((i / max(bottom_band, 1)) ** 1.35))
        draw.line([(0, start_y + i), (width, start_y + i)], fill=(8, 4, 12, alpha))

    return Image.alpha_composite(rgba, overlay).convert("RGB")


def _burn_text_with_pillow(img: Image.Image, text: str) -> Image.Image:
    """Burn bold high-contrast yellow typography with drop-shadow & thick black outline."""
    width, height = img.size
    rgba = img.convert("RGBA")
    draw = ImageDraw.Draw(rgba)

    needs_deva = _has_devanagari(text)
    font_path, font_index = _find_bold_font_path(needs_deva)

    max_text_width = int(width * 0.88)
    font_size = int(min(width, height) * (0.115 if width < height else 0.145))
    min_size = 36

    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.load_default()
    while font_size >= min_size:
        if font_path:
            font = ImageFont.truetype(font_path, size=font_size, index=font_index)
        else:
            font = ImageFont.load_default()
            break
        bbox = draw.textbbox((0, 0), text, font=font, stroke_width=8)
        if (bbox[2] - bbox[0]) <= max_text_width:
            break
        font_size -= 4

    stroke_w = max(int(font_size * 0.09), 6)
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    x = (width - text_w) // 2 - bbox[0]
    # Place safely above YouTube Shorts bottom overlay (at ~75% height for 9:16, ~80% for 16:9)
    anchor_y = int(height * (0.74 if height > width else 0.78))
    y = anchor_y - text_h // 2 - bbox[1]

    # Soft black drop-shadow for extra depth on small phone screens
    shadow_offset = max(stroke_w // 2, 5)
    draw.text(
        (x + shadow_offset, y + shadow_offset + 3),
        text,
        font=font,
        fill=(0, 0, 0, 220),
        stroke_width=stroke_w,
        stroke_fill=(0, 0, 0, 220),
    )

    # High-contrast golden-yellow text with heavy black outline
    draw.text(
        (x, y),
        text,
        font=font,
        fill=(255, 225, 45, 255),
        stroke_width=stroke_w,
        stroke_fill=(0, 0, 0, 255),
    )
    return rgba.convert("RGB")


def _burn_devanagari_text_via_ass(
    img: Image.Image,
    text: str,
    work_dir: Path,
) -> Image.Image:
    """Shape Devanagari overlay accurately via FFmpeg libass/HarfBuzz when Pillow lacks libraqm."""
    width, height = img.size
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_in = work_dir / "_thumb_base.png"
    tmp_out = work_dir / "_thumb_text.png"
    ass_path = work_dir / "_thumb_overlay.ass"
    img.save(tmp_in, format="PNG")

    font_name = os.getenv("SUBTITLE_FONT", "").strip() or (
        "Noto Sans Devanagari" if (BUNDLED_FONTS_DIR / "NotoSansDevanagari-Bold.ttf").is_file()
        else ("Nirmala UI" if platform.system().lower() == "windows" else "Noto Sans Devanagari")
    )
    font_size = int(min(width, height) * (0.105 if width < height else 0.135))
    margin_v = int(height * (0.22 if height > width else 0.12))
    outline_px = max(int(font_size * 0.085), 6)
    shadow_px = max(outline_px // 2, 4)

    safe_text = " ".join(
        text.replace("\\", " ").replace("{", "(").replace("}", ")").splitlines()
    ).strip()
    ass_content = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: ThumbText,{font_name},{font_size},&H002DE1FF,&H00FFFFFF,&H00000000,"
        f"&HC8000000,-1,0,0,0,100,100,0,0,1,{outline_px},{shadow_px},2,40,40,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,0:00:00.00,0:00:05.00,ThumbText,,0,0,0,,{safe_text}\n"
    )
    ass_path.write_text(ass_content, encoding="utf-8")

    if BUNDLED_FONTS_DIR.is_dir():
        try:
            fonts_rel = os.path.relpath(BUNDLED_FONTS_DIR, work_dir).replace("\\", "/")
        except ValueError:
            fonts_rel = BUNDLED_FONTS_DIR.resolve().as_posix().replace(":", "\\:")
        ass_filter = f"ass='{ass_path.name}':fontsdir='{fonts_rel}'"
    else:
        ass_filter = f"ass='{ass_path.name}'"

    ffmpeg_bin = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(tmp_in.resolve()),
            "-vf",
            ass_filter,
            "-frames:v",
            "1",
            "-update",
            "1",
            str(tmp_out.resolve()),
        ],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
    )
    if proc.returncode != 0 or not tmp_out.is_file():
        logger.warning(
            "FFmpeg ASS thumbnail shaping fallback failed (%s); falling back to Pillow draw.",
            (proc.stderr or "")[-200:],
        )
        return _burn_text_with_pillow(img, text)

    with Image.open(tmp_out) as rendered:
        result = rendered.convert("RGB")
    for p in (tmp_in, tmp_out, ass_path):
        p.unlink(missing_ok=True)
    return result


def _save_jpeg_under_limit(img: Image.Image, output_path: Path) -> Path:
    """Save JPEG under YouTube's 2MB ceiling while maximizing sharpness."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for quality in (94, 90, 85, 80, 72, 65):
        img.save(output_path, format="JPEG", quality=quality, optimize=True, progressive=True)
        size = output_path.stat().st_size
        if size <= MAX_THUMBNAIL_BYTES:
            logger.info(
                "Saved thumbnail %s (%dx%d, %.1f KB, quality=%d).",
                output_path,
                img.width,
                img.height,
                size / 1024.0,
                quality,
            )
            return output_path

    raise RuntimeError(
        f"Unable to compress thumbnail below {MAX_THUMBNAIL_BYTES} bytes: {output_path}"
    )


def generate_thumbnail(
    script: EpisodeScript,
    negative_prompt_rules: Iterable[str],
    work_dir: Path,
    final_output_path: Path,
    dry_run: bool = False,
) -> Path:
    """Generate, Pillow-enhance, caption, and save high-CTR YouTube thumbnail JPEG."""
    width, height = _resolve_thumbnail_dimensions()
    raw_thumb_path = work_dir / "thumbnail_raw.png"
    seed = compute_scene_seed(script.episode_number, 999)
    negative_prompt = ", ".join(negative_prompt_rules)

    logger.info(
        "Generating high-CTR thumbnail (%dx%d) with overlay '%s'...",
        width,
        height,
        script.thumbnail_overlay_text,
    )

    fallback_scene = work_dir / "images" / "scene_01.png"
    saved_raw, _, _ = generate_single_image(
        prompt=script.thumbnail_prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        output_path=raw_thumb_path,
        width=width,
        height=height,
        dry_run=dry_run,
        label="Thumbnail",
        palette_index=(script.episode_number % 4),
        previous_valid_path=fallback_scene if fallback_scene.is_file() else None,
    )

    with Image.open(saved_raw) as base:
        enhanced = base.convert("RGB")

    # +15% contrast and +15% color saturation boost for mobile feed visibility
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.15)
    enhanced = ImageEnhance.Color(enhanced).enhance(1.15)
    enhanced = _apply_vignette_gradient(enhanced)

    overlay_text = script.thumbnail_overlay_text.strip()
    if overlay_text:
        if _has_devanagari(overlay_text) and not features.check("raqm"):
            enhanced = _burn_devanagari_text_via_ass(enhanced, overlay_text, work_dir)
        else:
            enhanced = _burn_text_with_pillow(enhanced, overlay_text)

    # Save primary output/thumbnail.jpg and episode archive copy
    final_path = _save_jpeg_under_limit(enhanced, final_output_path)
    episode_copy = work_dir / "thumbnail.jpg"
    if episode_copy.resolve() != final_path.resolve():
        episode_copy.write_bytes(final_path.read_bytes())
    return final_path
