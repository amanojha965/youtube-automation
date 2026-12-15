"""Automated high-CTR curiosity-hook YouTube thumbnail generator (Pillow + HarfBuzz)."""

from __future__ import annotations

import logging
import math
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Iterable

import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, features

from src.image_generator import _generate_branded_fallback_card
from src.security import redact_secrets
from src.story_generator import EpisodeScript
from src.voice_generator import resolve_ffmpeg_binary

logger = logging.getLogger(__name__)

MAX_THUMBNAIL_BYTES = 2 * 1024 * 1024  # 2 MB YouTube thumbnail limit
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"
DEFAULT_LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"

NOTO_DEVANAGARI_URLS = (
    "https://github.com/notofonts/devanagari/raw/main/fonts/NotoSansDevanagari/googlefonts/ttf/NotoSansDevanagari-Bold.ttf",
    "https://raw.githubusercontent.com/openmaptiles/fonts/master/noto-sans/NotoSansDevanagari-Bold.ttf",
    "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf",
)

DEFAULT_SUBHOOK = "अगर नहीं, तो मैं बताता हूँ!"

# High-CTR palette
COLOR_GOLD_RGB = (255, 215, 0)       # #FFD700
COLOR_WHITE_RGB = (255, 255, 255)    # #FFFFFF
COLOR_CRIMSON_RGB = (200, 29, 37)    # #C81D25
COLOR_GOLD_ASS = "&H0000D7FF&"       # BGR for #FFD700
COLOR_WHITE_ASS = "&H00FFFFFF&"      # BGR for #FFFFFF

STOPWORDS = {
    "क्या", "आप", "जानते", "हैं", "है", "हूँ", "हो", "का", "की", "के", "को",
    "में", "से", "पर", "ने", "और", "या", "तो", "कैसे", "क्यों", "कब", "कहाँ",
    "किसने", "किया", "हुआ", "हुई", "हुए", "था", "थी", "थे", "अगर", "नहीं",
    "मैं", "यह", "वह", "इस", "उस", "एक", "भी", "ही", "जी",
    "do", "you", "know", "how", "why", "what", "when", "where", "was", "were",
    "is", "are", "the", "a", "an", "in", "on", "of", "to", "for", "and", "or",
    "kya", "aap", "jaante", "hain", "kaise", "kyon", "hua", "hui", "tha",
}
JOINER_PARTICLES = {"जी", "का", "की", "के"}
MYTHOLOGY_KEYWORDS = {
    "राम", "श्रीराम", "सीता", "लक्ष्मण", "हनुमान", "रावण", "कृष्ण", "अर्जुन",
    "शिव", "विष्णु", "ब्रह्मा", "दशरथ", "अयोध्या", "लंका", "महाभारत",
    "रामायण", "धनुष", "अग्नि", "यज्ञ", "चमत्कार", "रहस्य", "सच", "अंत",
    "जन्म", "अवतार", "भगवान", "देव", "युद्ध", "श्राप", "वरदान", "पाप", "भूल",
    "असली", "ताकत", "क्रोध", "गुस्सा", "वध", "खीर", "ram", "shri", "ravana",
    "hanuman", "krishna", "shiva", "arjun", "vishnu", "ayodhya", "lanka",
    "born", "birth", "secret", "truth", "curse", "wrath",
}


def _resolve_thumbnail_dimensions() -> tuple[int, int]:
    """Return exact YouTube thumbnail dimensions based on THUMBNAIL_ASPECT (9:16 or 16:9)."""
    aspect = os.getenv("THUMBNAIL_ASPECT", "9:16").strip()
    if aspect == "16:9":
        return 1280, 720
    return 1080, 1920


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def _is_valid_font_bytes(data: bytes) -> bool:
    return len(data) > 20_000 and data[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"ttcf", b"true")


def _ensure_devanagari_font() -> Path | None:
    """Locate custom/Noto Devanagari bold TTF in assets/fonts, auto-downloading if missing."""
    custom_env = os.getenv("THUMBNAIL_FONT_PATH", "").strip()
    if custom_env and Path(custom_env).is_file():
        return Path(custom_env)

    BUNDLED_FONTS_DIR.mkdir(parents=True, exist_ok=True)
    noto_path = BUNDLED_FONTS_DIR / "NotoSansDevanagari-Bold.ttf"
    if noto_path.is_file() and noto_path.stat().st_size > 20_000:
        return noto_path

    # Accept any custom Devanagari TTF dropped in assets/fonts/
    for candidate in sorted(BUNDLED_FONTS_DIR.glob("*.ttf")):
        if "devanagari" in candidate.name.lower() and candidate.stat().st_size > 20_000:
            return candidate

    logger.info("NotoSansDevanagari-Bold.ttf missing; auto-downloading Google/Noto SIL OFL font...")
    for url in NOTO_DEVANAGARI_URLS:
        try:
            resp = requests.get(url, timeout=25)
            if resp.status_code == 200 and _is_valid_font_bytes(resp.content):
                tmp_path = noto_path.with_suffix(".ttf.tmp")
                tmp_path.write_bytes(resp.content)
                tmp_path.replace(noto_path)
                logger.info("Downloaded NotoSansDevanagari-Bold.ttf (%.1f KB).", len(resp.content) / 1024.0)
                return noto_path
        except Exception as exc:
            logger.debug("Font download attempt failed (%s): %s", url, redact_secrets(exc))

    return noto_path if noto_path.is_file() else None


def _find_bold_font_path(needs_devanagari: bool) -> tuple[str | None, int]:
    """Locate a crisp bold font from assets/fonts (with auto-download) or OS fallback."""
    candidates: list[tuple[str, int]] = []
    if needs_devanagari:
        ensured = _ensure_devanagari_font()
        if ensured is not None:
            candidates.append((str(ensured), 0))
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


def _apply_cinematic_scrims(img: Image.Image) -> Image.Image:
    """Apply subtle radial vignette plus smooth rgba(0,0,0,0.82) top/bottom dark scrims."""
    width, height = img.size
    rgba = img.convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    max_scrim_alpha = int(round(255 * 0.82))  # 209 (~rgba(0,0,0,0.82))

    # Top dark gradient scrim across upper hook safe zone
    top_band = int(height * (0.31 if height > width else 0.38))
    hold_top = int(top_band * 0.25)
    for y in range(top_band):
        if y <= hold_top:
            alpha = max_scrim_alpha
        else:
            progress = (y - hold_top) / max(top_band - hold_top, 1)
            alpha = int(max_scrim_alpha * ((1.0 - progress) ** 1.45))
        draw.line([(0, y), (width, y)], fill=(0, 0, 0, alpha))

    # Bottom dark gradient scrim fading smoothly up behind lower CTA safe zone
    bottom_band = int(height * (0.40 if height > width else 0.44))
    start_y = height - bottom_band
    for i in range(bottom_band):
        progress = i / max(bottom_band, 1)
        alpha = int(max_scrim_alpha * (min(progress / 0.72, 1.0) ** 1.35))
        draw.line([(0, start_y + i), (width, start_y + i)], fill=(0, 0, 0, alpha))

    # Subtle side perimeter vignette on separate layer so top/bottom alpha gradients stay seamless
    side_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    side_draw = ImageDraw.Draw(side_overlay)
    side_band = int(width * 0.14)
    for x in range(side_band):
        alpha = int(64 * ((1.0 - (x / max(side_band, 1))) ** 1.6))
        side_draw.line([(x, 0), (x, height)], fill=(0, 0, 0, alpha))
        side_draw.line([(width - 1 - x, 0), (width - 1 - x, height)], fill=(0, 0, 0, alpha))

    composed = Image.alpha_composite(rgba, overlay)
    return Image.alpha_composite(composed, side_overlay).convert("RGB")


def _draw_badges_and_logo(img: Image.Image, episode_number: int) -> Image.Image:
    """Draw top-left golden 'EP <N>' badge and optional top-right assets/logo.png watermark."""
    width, height = img.size
    rgba = img.convert("RGBA")
    draw = ImageDraw.Draw(rgba)

    # Top-left "EP <N>" badge
    badge_text = f"EP {episode_number}"
    font_path, font_idx = _find_bold_font_path(needs_devanagari=False)
    badge_font_size = max(int(min(width, height) * 0.030), 22)
    badge_font = (
        ImageFont.truetype(font_path, size=badge_font_size, index=font_idx)
        if font_path
        else ImageFont.load_default()
    )
    tb = draw.textbbox((0, 0), badge_text, font=badge_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]

    margin_x = int(width * 0.045)
    margin_y = int(height * (0.025 if height > width else 0.045))
    pad_x, pad_y = 22, 12
    x0, y0 = margin_x, margin_y
    x1, y1 = x0 + tw + pad_x * 2, y0 + th + pad_y * 2

    # Soft shadow + dark pill + #FFD700 border
    draw.rounded_rectangle(
        [x0 + 3, y0 + 4, x1 + 3, y1 + 4],
        radius=16,
        fill=(0, 0, 0, 175),
    )
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=16,
        fill=(14, 10, 22, 220),
        outline=(*COLOR_GOLD_RGB, 255),
        width=3,
    )
    draw.text(
        (x0 + pad_x - tb[0], y0 + pad_y - tb[1]),
        badge_text,
        font=badge_font,
        fill=(*COLOR_GOLD_RGB, 255),
    )

    # Optional top-right assets/logo.png watermark
    logo_env = os.getenv("WATERMARK_LOGO_PATH", "").strip()
    logo_path = Path(logo_env) if logo_env else DEFAULT_LOGO_PATH
    if logo_path.is_file() and logo_path.stat().st_size > 100:
        try:
            with Image.open(logo_path) as logo_raw:
                logo = logo_raw.convert("RGBA")
            max_dim = max(int(min(width, height) * 0.095), 64)
            logo.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            alpha_band = logo.getchannel("A").point(lambda a: int(a * 0.90))
            logo.putalpha(alpha_band)
            lx = width - margin_x - logo.width
            ly = max(margin_y - 4, 16)
            rgba.alpha_composite(logo, dest=(lx, ly))
        except Exception as exc:
            logger.warning("Skipping optional logo watermark %s: %s", logo_path, exc)

    return rgba.convert("RGB")


def _compute_subhook_banner_box(width: int, height: int, subhook_text: str) -> tuple[int, int, int, int]:
    """Compute pill banner box inside safe zone (y=1380..1510 on 1080x1920)."""
    if height > width:
        y_center = int(height * (1446.0 / 1920.0))  # center 1446 -> [1388..1504] inside 1380..1510
        pill_h = int(height * (116.0 / 1920.0))     # ~116 px tall
        min_w = int(width * 0.58)
        max_w = int(width * 0.88)
        est_w = int(max(len(subhook_text), 8) * 34 + 120)
    else:
        y_center = int(height * 0.80)
        pill_h = int(height * 0.13)
        min_w = int(width * 0.45)
        max_w = int(width * 0.82)
        est_w = int(max(len(subhook_text), 8) * 28 + 110)

    pill_w = min(max(est_w, min_w), max_w)
    x0 = (width - pill_w) // 2
    y0 = y_center - pill_h // 2
    return x0, y0, x0 + pill_w, y0 + pill_h


def _draw_cta_banner_box(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Render bold crimson-red (#C81D25) rounded CTA banner with #FFD700 gold border."""
    x0, y0, x1, y1 = box
    radius = min(38, (y1 - y0) // 2)

    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow_layer)
    s_draw.rounded_rectangle(
        [x0 + 4, y0 + 10, x1 + 4, y1 + 10],
        radius=radius,
        fill=(0, 0, 0, 195),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=8))

    rgba = Image.alpha_composite(img.convert("RGBA"), shadow_layer)
    draw = ImageDraw.Draw(rgba)
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius,
        fill=(*COLOR_CRIMSON_RGB, 245),
        outline=(*COLOR_GOLD_RGB, 255),
        width=5,
    )
    return rgba.convert("RGB")


def _tokenize_highlight_spans(
    question: str,
    subject_hints: Iterable[str] = (),
) -> list[tuple[str, bool]]:
    """Split question into tokens and tag key subject words for golden (#FFD700) highlight."""
    words = [w for w in question.strip().split() if w]
    if not words:
        return []

    hint_tokens: set[str] = set()
    for hint in subject_hints:
        for tok in hint.strip().split():
            norm = re.sub(r"[\"'।,!?.:;()]+", "", tok).lower()
            if len(norm) >= 2 and norm not in STOPWORDS:
                hint_tokens.add(norm)

    flags: list[bool] = []
    cleaned_words: list[str] = []
    for w in words:
        clean = re.sub(r"[\"'।,!?.:;()]+", "", w).lower()
        cleaned_words.append(clean)
        is_hit = False
        if clean in MYTHOLOGY_KEYWORDS or clean in hint_tokens:
            is_hit = True
        elif any(sub in clean for sub in ("राम", "कृष्ण", "शिव", "हनुम", "रावण", "अयोध", "जन्म", "रहस्य", "अंत", "वरदान")):
            is_hit = True
        flags.append(is_hit)

    # Guarantee visual contrast even on abstract hooks without explicit epic names
    if not any(flags):
        content_indices = [
            i for i, c in enumerate(cleaned_words)
            if c and c not in STOPWORDS and len(c) >= 2
        ]
        for idx in content_indices[:3]:
            flags[idx] = True
        if not any(flags):
            mid = len(words) // 2
            flags[mid] = True

    # Connect isolated honorific immediately after a highlighted deity/person name (e.g. 'राम जी')
    for i in range(1, len(words)):
        if not flags[i] and cleaned_words[i] == "जी" and flags[i - 1]:
            flags[i] = True

    # Keep short honorifics/genitives ('जी', 'का', 'की', 'के') glowing between two highlighted words
    for i in range(1, len(words) - 1):
        if not flags[i] and cleaned_words[i] in JOINER_PARTICLES and flags[i - 1] and flags[i + 1]:
            flags[i] = True

    return list(zip(words, flags))


def _wrap_tokens_balanced(
    tokens: list[tuple[str, bool]],
    max_lines: int = 3,
) -> list[list[tuple[str, bool]]]:
    """Wrap 6-10 word curiosity question cleanly into 2-3 balanced lines."""
    if not tokens:
        return []
    n = len(tokens)
    if n <= 3:
        return [tokens]

    target_lines = 2 if n <= 5 else min(max_lines, 3)
    char_lengths = [len(w) + 1 for w, _ in tokens]
    total_chars = sum(char_lengths)
    target_per_line = math.ceil(total_chars / target_lines)

    lines: list[list[tuple[str, bool]]] = []
    current: list[tuple[str, bool]] = []
    cur_chars = 0

    for idx, item in enumerate(tokens):
        w_len = len(item[0]) + (1 if current else 0)
        remaining_words = n - idx
        remaining_slots = target_lines - len(lines) - 1

        if (
            current
            and len(lines) < target_lines - 1
            and cur_chars + w_len > target_per_line + 3
            and remaining_words >= remaining_slots
        ):
            lines.append(current)
            current = [item]
            cur_chars = len(item[0])
        else:
            current.append(item)
            cur_chars += w_len

    if current:
        lines.append(current)

    # Avoid an awkward single orphan punctuation/short word on the last line if possible
    if len(lines) >= 2 and len(lines[-1]) == 1 and len(lines[-2]) >= 4 and len(lines[-1][0][0]) <= 5:
        lines[-1].insert(0, lines[-2].pop())

    return lines


def _format_ass_hook_dialogue(lines: list[list[tuple[str, bool]]]) -> str:
    """Format wrapped token lines with ASS #FFD700 / #FFFFFF inline color overrides."""
    ass_lines: list[str] = []
    for line in lines:
        parts: list[str] = []
        current_color: str | None = None
        for word, is_gold in line:
            safe_word = word.replace("\\", " ").replace("{", "(").replace("}", ")")
            target_color = COLOR_GOLD_ASS if is_gold else COLOR_WHITE_ASS
            if target_color != current_color:
                parts.append(f"{{\\c{target_color}}}{safe_word}")
                current_color = target_color
            else:
                parts.append(safe_word)
        ass_lines.append(" ".join(parts))
    return "\\N".join(ass_lines)


def _burn_curiosity_text_with_pillow(
    img: Image.Image,
    question_lines: list[list[tuple[str, bool]]],
    subhook_text: str,
    banner_box: tuple[int, int, int, int],
) -> Image.Image:
    """Render colored multi-line question (top safe zone) + subhook CTA text cleanly in Pillow."""
    width, height = img.size
    rgba = img.convert("RGBA")

    needs_deva = _has_devanagari(" ".join(w for ln in question_lines for w, _ in ln) + subhook_text)
    font_path, font_idx = _find_bold_font_path(needs_deva)

    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if font_path:
            return ImageFont.truetype(font_path, size=size, index=font_idx)
        return ImageFont.load_default()

    # 1. Fit top question inside y ~ 140-460 (upper safe zone)
    probe_draw = ImageDraw.Draw(rgba)
    max_line_w = int(width * 0.88)
    q_font_size = int(min(width, height) * (0.078 if width < height else 0.095))
    min_q_size = 34
    stroke_w = 10 if width >= 1000 else 7

    q_font = _load_font(q_font_size)
    while q_font_size >= min_q_size:
        q_font = _load_font(q_font_size)
        widest = 0
        for ln in question_lines:
            plain = " ".join(w for w, _ in ln)
            bb = probe_draw.textbbox((0, 0), plain, font=q_font, stroke_width=stroke_w)
            widest = max(widest, bb[2] - bb[0])
        line_step = int(q_font_size * 1.24)
        total_h = line_step * len(question_lines)
        max_band_h = int(height * (320.0 / 1920.0)) if height > width else int(height * 0.34)
        if widest <= max_line_w and total_h <= max_band_h:
            break
        q_font_size -= 4

    line_step = int(q_font_size * 1.24)
    start_y = int(height * (155.0 / 1920.0)) if height > width else int(height * 0.08)

    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow_layer)

    for row_idx, ln in enumerate(question_lines):
        plain_line = " ".join(w for w, _ in ln)
        full_bb = probe_draw.textbbox((0, 0), plain_line, font=q_font, stroke_width=stroke_w)
        line_w = full_bb[2] - full_bb[0]
        cursor_x = (width - line_w) // 2 - full_bb[0]
        y = start_y + row_idx * line_step - full_bb[1]

        space_bb = probe_draw.textbbox((0, 0), " ", font=q_font)
        space_adv = max(space_bb[2] - space_bb[0], int(q_font_size * 0.28))

        for word, _ in ln:
            sh_draw.text(
                (cursor_x + 5, y + 6),
                word,
                font=q_font,
                fill=(0, 0, 0, 225),
                stroke_width=stroke_w,
                stroke_fill=(0, 0, 0, 225),
            )
            word_adv = int(probe_draw.textlength(word, font=q_font)) if hasattr(probe_draw, "textlength") else (
                probe_draw.textbbox((0, 0), word, font=q_font)[2] - probe_draw.textbbox((0, 0), word, font=q_font)[0]
            )
            cursor_x += word_adv + space_adv

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=3))
    rgba = Image.alpha_composite(rgba, shadow_layer)
    text_draw = ImageDraw.Draw(rgba)
    for row_idx, ln in enumerate(question_lines):
        plain_line = " ".join(w for w, _ in ln)
        full_bb = probe_draw.textbbox((0, 0), plain_line, font=q_font, stroke_width=stroke_w)
        line_w = full_bb[2] - full_bb[0]
        cursor_x = (width - line_w) // 2 - full_bb[0]
        y = start_y + row_idx * line_step - full_bb[1]
        space_bb = probe_draw.textbbox((0, 0), " ", font=q_font)
        space_adv = max(space_bb[2] - space_bb[0], int(q_font_size * 0.28))
        for word, is_gold in ln:
            fill_col = (*COLOR_GOLD_RGB, 255) if is_gold else (*COLOR_WHITE_RGB, 255)
            text_draw.text(
                (cursor_x, y),
                word,
                font=q_font,
                fill=fill_col,
                stroke_width=stroke_w,
                stroke_fill=(0, 0, 0, 255),
            )
            word_adv = int(probe_draw.textlength(word, font=q_font)) if hasattr(probe_draw, "textlength") else (
                probe_draw.textbbox((0, 0), word, font=q_font)[2] - probe_draw.textbbox((0, 0), word, font=q_font)[0]
            )
            cursor_x += word_adv + space_adv

    # 2. Fit bottom subhook CTA cleanly inside crimson rounded banner
    bx0, by0, bx1, by1 = banner_box
    avail_w = int((bx1 - bx0) * 0.88)
    avail_h = int((by1 - by0) * 0.78)
    cta_size = int(min(width, height) * (0.062 if width < height else 0.068))
    cta_font = _load_font(cta_size)
    while cta_size >= 22:
        cta_font = _load_font(cta_size)
        bb = text_draw.textbbox((0, 0), subhook_text, font=cta_font, stroke_width=3)
        if (bb[2] - bb[0]) <= avail_w and (bb[3] - bb[1]) <= avail_h:
            break
        cta_size -= 2

    bb = text_draw.textbbox((0, 0), subhook_text, font=cta_font, stroke_width=3)
    cx = (bx0 + bx1) // 2 - (bb[2] - bb[0]) // 2 - bb[0]
    cy = (by0 + by1) // 2 - (bb[3] - bb[1]) // 2 - bb[1]
    text_draw.text(
        (cx, cy),
        subhook_text,
        font=cta_font,
        fill=(*COLOR_WHITE_RGB, 255),
        stroke_width=3,
        stroke_fill=(40, 0, 0, 230),
    )
    return rgba.convert("RGB")


def _burn_curiosity_text_via_ass(
    img: Image.Image,
    question_lines: list[list[tuple[str, bool]]],
    subhook_text: str,
    banner_box: tuple[int, int, int, int],
    work_dir: Path,
) -> Image.Image:
    """Shape Devanagari hook + subhook via FFmpeg libass/HarfBuzz when Pillow lacks libraqm."""
    _ensure_devanagari_font()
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

    # Top question layout inside upper safe zone (y ~ 140-460 on 1080x1920)
    longest_line_chars = max((len(" ".join(w for w, _ in ln)) for ln in question_lines), default=12)
    base_q_size = int(min(width, height) * (0.092 if width < height else 0.105))
    if longest_line_chars > 18:
        base_q_size = int(base_q_size * (18.0 / longest_line_chars))
    q_font_size = max(base_q_size, 52)
    q_top_y = int(height * (148.0 / 1920.0)) if height > width else int(height * 0.08)

    # Bottom subhook CTA centered cleanly inside crimson rounded banner
    bx0, by0, bx1, by1 = banner_box
    banner_cx = (bx0 + bx1) // 2
    banner_cy = (by0 + by1) // 2
    cta_chars = max(len(subhook_text), 10)
    base_cta_size = int(min(width, height) * (0.058 if width < height else 0.064))
    if cta_chars > 24:
        base_cta_size = int(base_cta_size * (24.0 / cta_chars))
    cta_font_size = max(base_cta_size, 34)

    formatted_q = _format_ass_hook_dialogue(question_lines)
    safe_subhook = " ".join(
        subhook_text.replace("\\", " ").replace("{", "(").replace("}", ")").splitlines()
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
        f"Style: ThumbQuestion,{font_name},{q_font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,"
        "&HDC000000,-1,0,0,0,100,100,0,0,1,10,5,8,48,48,20,1\n"
        f"Style: ThumbSubhook,{font_name},{cta_font_size},&H00FFFFFF,&H00FFFFFF,&H00000028,"
        "&HB4000000,-1,0,0,0,100,100,0,0,1,3,2,5,40,40,20,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 1,0:00:00.00,0:00:05.00,ThumbQuestion,,0,0,0,,{{\\an8\\pos({width // 2},{q_top_y})}}{formatted_q}\n"
        f"Dialogue: 2,0:00:00.00,0:00:05.00,ThumbSubhook,,0,0,0,,{{\\an5\\pos({banner_cx},{banner_cy})}}{safe_subhook}\n"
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
    try:
        if proc.returncode != 0 or not tmp_out.is_file():
            logger.warning(
                "FFmpeg ASS thumbnail shaping fallback failed (%s); falling back to Pillow draw.",
                (proc.stderr or "")[-200:],
            )
            return _burn_curiosity_text_with_pillow(img, question_lines, subhook_text, banner_box)

        with Image.open(tmp_out) as rendered:
            return rendered.convert("RGB")
    finally:
        for p in (tmp_in, tmp_out, ass_path):
            p.unlink(missing_ok=True)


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


def _select_best_hero_scene(
    script: EpisodeScript,
    scene_images: list[Path] | None,
    work_dir: Path,
    hero_image_path: Path | None = None,
) -> Path | None:
    """Pick the strongest HD scene (scene_01 or peak climax) directly from episode visuals."""
    if hero_image_path and hero_image_path.is_file() and hero_image_path.stat().st_size > 10_000:
        return hero_image_path

    candidates = [p for p in (scene_images or []) if p.is_file() and p.stat().st_size > 10_000]
    if not candidates:
        candidates = [
            p for p in sorted((work_dir / "images").glob("scene_*.png"))
            if p.is_file() and p.stat().st_size > 10_000
        ]
    if not candidates:
        return None

    # Prefer genuine >50KB generated hero frames; favor scene_01 or peak climax with characters
    high_res = [p for p in candidates if p.stat().st_size > 50 * 1024] or candidates
    climax_scene_id = max(len(script.scenes) - 1, 1)
    max_bytes = max(p.stat().st_size for p in high_res) or 1

    best_path = high_res[0]
    best_score = -1.0
    for idx, img_path in enumerate(candidates):
        if img_path not in high_res:
            continue
        scene = script.scenes[idx] if idx < len(script.scenes) else None
        score = (img_path.stat().st_size / max_bytes) * 1.5
        if scene is not None:
            prompt_l = scene.image_prompt.lower()
            if scene.scene_id == 1:
                score += 2.6
            if scene.scene_id == climax_scene_id:
                score += 1.6
            if scene.characters_present:
                score += 2.5
            if any(k in prompt_l for k in ("portrait", "close-up", "closeup", "standing", "glowing", "bow")):
                score += 1.4
            if any(k in prompt_l for k in ("aerial", "palace", "temple", "clouds", "sky", "landscape", "feet")):
                score -= 1.5
            if scene.mood == "intense":
                score += 1.6
            elif scene.mood == "devotional":
                score += 0.6
            if scene.transition_sfx:
                score += 0.6
        if score > best_score:
            best_score = score
            best_path = img_path
    return best_path


def generate_thumbnail(
    script: EpisodeScript,
    negative_prompt_rules: Iterable[str] | None = None,
    work_dir: Path | None = None,
    final_output_path: Path | None = None,
    dry_run: bool = False,
    thumbnail_question: str | None = None,
    thumbnail_subhook: str | None = None,
    scene_images: list[Path] | None = None,
    hero_image_path: Path | None = None,
) -> Path:
    """Build HD hero thumbnail directly from existing episode visuals without external API calls."""
    _ = negative_prompt_rules, dry_run  # retained for call-site compatibility
    active_work_dir = work_dir or (PROJECT_ROOT / "output" / f"episode_{script.episode_number:03d}")
    output_target = final_output_path or (PROJECT_ROOT / "output" / "thumbnail.jpg")
    width, height = _resolve_thumbnail_dimensions()

    question_text = (
        thumbnail_question
        or getattr(script, "thumbnail_question", "")
        or script.thumbnail_overlay_text
    ).strip()
    subhook_text = (
        thumbnail_subhook
        or getattr(script, "thumbnail_subhook", "")
        or DEFAULT_SUBHOOK
    ).strip()

    chosen_hero = _select_best_hero_scene(
        script=script,
        scene_images=scene_images,
        work_dir=active_work_dir,
        hero_image_path=hero_image_path,
    )
    if chosen_hero is None:
        chosen_hero = _generate_branded_fallback_card(
            palette_index=(script.episode_number % 4),
            seed=script.episode_number,
            output_path=active_work_dir / "thumbnail_raw.png",
            width=width,
            height=height,
        )

    logger.info(
        "Generating HD hero thumbnail (%dx%d) from %s | hook='%s' | cta='%s'...",
        width,
        height,
        chosen_hero.name,
        question_text,
        subhook_text,
    )

    with Image.open(chosen_hero) as base:
        hero = ImageOps.fit(
            base.convert("RGB"),
            (width, height),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.45),
        )

    # Subtle contrast, color pop, sharpness boost + vignette & rgba(0,0,0,0.82) scrims
    hero = ImageEnhance.Contrast(hero).enhance(1.14)
    hero = ImageEnhance.Color(hero).enhance(1.14)
    hero = ImageEnhance.Sharpness(hero).enhance(1.15)
    hero = _apply_cinematic_scrims(hero)
    hero = _draw_badges_and_logo(hero, episode_number=script.episode_number)

    # Prepare wrapped subject-highlighted question + crimson/gold CTA banner box
    subject_hints: list[str] = [script.series_name, script.arc_name]
    for scene in script.scenes:
        subject_hints.extend(scene.characters_present)

    tokens = _tokenize_highlight_spans(question_text, subject_hints=subject_hints)
    question_lines = _wrap_tokens_balanced(tokens, max_lines=3)
    banner_box = _compute_subhook_banner_box(width, height, subhook_text)
    hero = _draw_cta_banner_box(hero, banner_box)

    combined_text = f"{question_text} {subhook_text}".strip()
    if combined_text:
        if _has_devanagari(combined_text) and not features.check("raqm"):
            hero = _burn_curiosity_text_via_ass(
                hero,
                question_lines=question_lines,
                subhook_text=subhook_text,
                banner_box=banner_box,
                work_dir=active_work_dir,
            )
        else:
            hero = _burn_curiosity_text_with_pillow(
                hero,
                question_lines=question_lines,
                subhook_text=subhook_text,
                banner_box=banner_box,
            )

    final_path = _save_jpeg_under_limit(hero, output_target)
    episode_copy = active_work_dir / "thumbnail.jpg"
    if episode_copy.resolve() != final_path.resolve():
        episode_copy.write_bytes(final_path.read_bytes())
    return final_path
