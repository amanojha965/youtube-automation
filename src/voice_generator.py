"""AI4Bharat (Indic-Parler-TTS / IndicF5) & Edge-TTS voiceover engine with studio mastering."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import logging
import math
import os
import random
import re
import shutil
import struct
import subprocess
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import edge_tts
import requests

from src.security import redact_secrets
from src.story_generator import EpisodeScript

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NARRATOR_REF_WAV = PROJECT_ROOT / "assets" / "narrator_ref.wav"
DEFAULT_NARRATOR_REF_TXT = PROJECT_ROOT / "assets" / "narrator_ref.txt"

SCENE_PADDING_SECONDS = 0.035
TARGET_MIN_DURATION_SEC = 42.0
TARGET_IDEAL_DURATION_SEC = 45.0
TARGET_MAX_DURATION_SEC = 47.0

TARGET_SAMPLE_RATE = 24000
TARGET_CHANNELS = 1

HF_PARLER_TTS_URL = "https://router.huggingface.co/hf-inference/models/ai4bharat/indic-parler-tts"
HF_PARLER_TTS_MODEL_ID = "ai4bharat/indic-parler-tts"
HF_INDICF5_MODEL_ID = "ai4bharat/IndicF5"
HF_INDICF5_SPACE_BASE = "https://ai4bharat-indicf5.hf.space"

DEFAULT_PARLER_MALE_DESC = (
    "Rohit speaks in a deep, heavy baritone Indian male storyteller voice "
    "with slow, deliberate Katha pacing, long dramatic pauses, and rich chest resonance."
)
DEFAULT_PARLER_FEMALE_DESC = (
    "Divya speaks in a gentle, expressive Indian female storyteller voice "
    "with clear Hindi pronunciation and studio-grade clarity."
)

DEFAULT_HINDI_TTS_RATE = "+0%"
DEFAULT_ENGLISH_TTS_RATE = "+0%"
DEFAULT_TTS_PITCH = "-2Hz"

MOOD_PROSODY_OFFSETS: dict[str, tuple[int, int]] = {
    "dramatic": (-2, -1),
    "devotional": (0, 0),
    "calm": (-1, 0),
    "intense": (2, 1),
}

KATHA_PAUSE_MS: dict[str, int] = {
    "...": 360,
    "…": 360,
    "।": 220,
    "!": 220,
    "?": 220,
    ",": 110,
}

SWARA_WARM_EQ_FILTER = (
    "highpass=f=85,"
    "equalizer=f=180:width_type=o:width=1.2:g=3.0,"
    "equalizer=f=3000:width_type=o:width=1.4:g=1.8,"
    "acompressor=threshold=-20dB:ratio=2.5:attack=12:release=120,"
    "loudnorm=I=-16:TP=-1.5:LRA=9"
)
STUDIO_VOCAL_POLISH_FILTER = SWARA_WARM_EQ_FILTER
SILENCE_LEAD_FILTER = "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-42dB"
SILENCE_TRAIL_FILTER = "silenceremove=stop_periods=-1:stop_duration=0.04:stop_threshold=-42dB"
SILENCE_TIGHT_FILTER = (
    "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-42dB:"
    "stop_periods=-1:stop_duration=0.04:stop_threshold=-42dB"
)

DEFAULT_VOICE_MAP = {
    "hi": "hi-IN-SwaraNeural",
    "hindi": "hi-IN-SwaraNeural",
    "en": "en-IN-NeerjaNeural",
    "english": "en-IN-NeerjaNeural",
    "hinglish": "en-IN-NeerjaNeural",
}

_PARLER_LOCAL_CACHE: dict[str, Any] = {}
_INDICF5_LOCAL_CACHE: dict[str, Any] = {}


@dataclass
class SubtitleCue:
    """Single timed caption segment relative to a scene's start (0.0)."""

    start_sec: float
    end_sec: float
    text: str


@dataclass
class SceneAudioResult:
    """Generated audio clip metadata and relative subtitle cues for one scene."""

    scene_id: int
    audio_path: Path
    audio_duration: float
    scene_duration: float
    narration_text: str
    cues: list[SubtitleCue] = field(default_factory=list)


@dataclass
class _ProviderSessionState:
    """Per-run remote provider circuit breakers to avoid repeated dead requests."""

    indicf5_remote_usable: bool = True
    indicf5_uploaded_ref_path: str | None = None
    parler_remote_usable: bool = True
    edge_offline_detected: bool = False


def resolve_tts_provider() -> str:
    """Resolve active TTS provider ('edge' default with Swara warm preset, or 'ai4bharat')."""
    raw = os.getenv("TTS_PROVIDER", "edge").strip().lower()
    if raw in ("ai4bharat", "edge"):
        return raw
    if raw:
        logger.warning("Unknown TTS_PROVIDER='%s'; defaulting to 'edge'.", raw)
    return "edge"


def resolve_tts_voice() -> str:
    """Resolve Edge-TTS voice from TTS_VOICE or LANGUAGE environment variables."""
    explicit = os.getenv("TTS_VOICE", "").strip()
    if explicit:
        return explicit
    lang = os.getenv("LANGUAGE", "hi").strip().lower()
    return DEFAULT_VOICE_MAP.get(lang, "hi-IN-SwaraNeural")


def resolve_voice_gender() -> str:
    """Infer narrator gender from TTS_GENDER or configured TTS_VOICE hints."""
    explicit_gender = os.getenv("TTS_GENDER", "").strip().lower()
    if explicit_gender in ("female", "f", "woman"):
        return "female"
    if explicit_gender in ("male", "m", "man"):
        return "male"
    voice_hint = os.getenv("TTS_VOICE", "").strip().lower()
    if any(token in voice_hint for token in ("madhur", "prabhat", "male", "rohit")):
        return "male"
    return "female"


def resolve_aibharat_voice_description() -> str:
    """Build Indic-Parler-TTS description prompt from AIBHARAT_VOICE_DESC or narrator gender."""
    explicit = os.getenv("AIBHARAT_VOICE_DESC", "").strip()
    if explicit:
        return explicit
    return DEFAULT_PARLER_FEMALE_DESC if resolve_voice_gender() == "female" else DEFAULT_PARLER_MALE_DESC


def _parse_signed_int(raw_val: str, suffix: str, fallback: int) -> int:
    """Parse signed numeric offset like '-14Hz' or '-11%' safely."""
    cleaned = raw_val.strip()
    if not cleaned:
        return fallback
    if suffix and cleaned.lower().endswith(suffix.lower()):
        cleaned = cleaned[: -len(suffix)].strip()
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return fallback


def resolve_tts_prosody(
    mood: str = "devotional",
    voice: str | None = None,
    is_hook: bool = False,
) -> tuple[str, str]:
    """Resolve mood-adjusted Edge-TTS (rate, pitch) centered on Swara +0%/-2Hz preset."""
    active_voice = (voice or resolve_tts_voice()).strip()
    lang = os.getenv("LANGUAGE", "hi").strip().lower()
    is_hindi = active_voice.lower().startswith("hi-") or lang in ("hi", "hindi")
    default_rate = DEFAULT_HINDI_TTS_RATE if is_hindi else DEFAULT_ENGLISH_TTS_RATE

    base_rate = _parse_signed_int(
        os.getenv("TTS_RATE", default_rate), "%", 0
    )
    base_pitch = _parse_signed_int(os.getenv("TTS_PITCH", DEFAULT_TTS_PITCH), "Hz", -2)

    if is_hook:
        hook_rate = _parse_signed_int(os.getenv("HOOK_TTS_RATE", f"{base_rate:+d}%"), "%", base_rate)
        hook_pitch = _parse_signed_int(os.getenv("HOOK_TTS_PITCH", f"{base_pitch:+d}Hz"), "Hz", base_pitch)
        final_rate = max(-50, min(50, hook_rate))
        final_pitch = max(-40, min(40, hook_pitch))
        return f"{final_rate:+d}%", f"{final_pitch:+d}Hz"

    rate_delta, pitch_delta = MOOD_PROSODY_OFFSETS.get(mood.strip().lower(), (0, 0))
    final_rate = max(-50, min(50, base_rate + rate_delta))
    final_pitch = max(-40, min(40, base_pitch + pitch_delta))
    return f"{final_rate:+d}%", f"{final_pitch:+d}Hz"


def _is_speakable_chunk(text: str) -> bool:
    """Return True if chunk contains at least one Unicode letter or numeral."""
    return any(unicodedata.category(ch)[0] in ("L", "N") for ch in text)


def split_katha_phrases(text: str) -> list[tuple[str, int]]:
    """Split narration into natural Katha chunks with breathing pause durations in ms."""
    normalized = " ".join(text.strip().split())
    if not normalized:
        return []

    tokens = re.split(r"(\.{3}|…|[।!?]+|,)", normalized)
    raw_pairs: list[tuple[str, int]] = []
    idx = 0
    while idx < len(tokens):
        phrase = tokens[idx].strip()
        delim = ""
        if idx + 1 < len(tokens) and tokens[idx + 1] and re.fullmatch(
            r"\.{3}|…|[।!?]+|,", tokens[idx + 1]
        ):
            delim = tokens[idx + 1]
            idx += 2
        else:
            idx += 1

        pause_ms = 0
        if delim in ("...", "…"):
            pause_ms = KATHA_PAUSE_MS["..."]
        elif delim == ",":
            pause_ms = KATHA_PAUSE_MS[","]
        elif delim:
            pause_ms = KATHA_PAUSE_MS["।"]

        combined = f"{phrase}{delim}".strip()
        if combined and _is_speakable_chunk(combined):
            raw_pairs.append((combined, pause_ms))
        elif raw_pairs and pause_ms > 0:
            prev_text, prev_pause = raw_pairs[-1]
            raw_pairs[-1] = (prev_text, max(prev_pause, pause_ms))

    if not raw_pairs:
        return [(normalized, 0)] if _is_speakable_chunk(normalized) else []

    # Final chunk stops cleanly so scene padding controls inter-scene gap
    raw_pairs[-1] = (raw_pairs[-1][0], 0)
    return raw_pairs


def resolve_narrator_reference() -> tuple[Path, str] | None:
    """Locate optional narrator_ref.wav + narrator_ref.txt pair for IndicF5 voice cloning."""
    wav_env = os.getenv("NARRATOR_REF_WAV", "").strip()
    txt_env = os.getenv("NARRATOR_REF_TXT", "").strip()
    ref_wav = Path(wav_env) if wav_env else DEFAULT_NARRATOR_REF_WAV
    ref_txt = Path(txt_env) if txt_env else DEFAULT_NARRATOR_REF_TXT

    if not (ref_wav.is_file() and ref_txt.is_file()):
        return None
    if ref_wav.stat().st_size <= 512:
        logger.warning("Reference WAV %s is too small; skipping IndicF5 cloning.", ref_wav)
        return None
    transcript = ref_txt.read_text(encoding="utf-8").strip()
    if not transcript:
        logger.warning("Reference transcript %s is empty; skipping IndicF5 cloning.", ref_txt)
        return None
    return ref_wav, transcript


def resolve_ffmpeg_binary() -> str:
    """Locate FFmpeg binary from env, PATH, or bundled imageio-ffmpeg."""
    env_bin = os.getenv("FFMPEG_BINARY", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    system_bin = shutil.which("ffmpeg")
    if system_bin:
        return system_bin
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise FileNotFoundError(
            "FFmpeg binary not found. Install ffmpeg or `pip install imageio-ffmpeg`."
        ) from exc


def probe_audio_duration(audio_path: Path, ffmpeg_bin: str | None = None) -> float:
    """Measure exact audio duration in seconds using ffprobe or ffmpeg."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                check=True,
                shell=False,
            )
            dur = float(proc.stdout.strip())
            if dur > 0:
                return dur
        except Exception:
            pass

    ffmpeg = ffmpeg_bin or resolve_ffmpeg_binary()
    proc = subprocess.run(
        [ffmpeg, "-i", str(audio_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
    )
    stderr = proc.stderr or ""
    # Prefer decoded progress timestamp (accurate across VBR MP3 and WAV)
    time_matches = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if time_matches:
        h, m, s = time_matches[-1]
        dur = int(h) * 3600 + int(m) * 60 + float(s)
        if dur > 0:
            return dur

    dur_matches = re.findall(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if dur_matches:
        h, m, s = dur_matches[-1]
        dur = int(h) * 3600 + int(m) * 60 + float(s)
        if dur > 0:
            return dur

    raise RuntimeError(f"Could not determine audio duration for {audio_path}: {stderr[-300:]}")


def _run_ffmpeg_audio(args: list[str], ffmpeg_bin: str) -> subprocess.CompletedProcess[str]:
    """Execute an FFmpeg audio transformation with shell=False and UTF-8 logging capture."""
    return subprocess.run(
        [ffmpeg_bin, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
    )


def _trim_chunk_for_stitching(
    raw_path: Path,
    chunk_wav_path: Path,
    ffmpeg_bin: str,
    preserve_word_sync: bool = False,
) -> tuple[Path, float, float]:
    """Decode and lightly trim a single phrase chunk to 24 kHz mono PCM_16 WAV."""
    if not raw_path.is_file() or raw_path.stat().st_size <= 100:
        raise FileNotFoundError(f"Missing or empty raw audio chunk: {raw_path}")

    chunk_wav_path.parent.mkdir(parents=True, exist_ok=True)
    orig_dur = probe_audio_duration(raw_path, ffmpeg_bin=ffmpeg_bin)
    min_ok_dur = max(orig_dur * 0.25, 0.18)
    leading_trim_sec = 0.0
    source_path = raw_path
    lead_tmp = chunk_wav_path.with_name(f"{chunk_wav_path.stem}_lead.wav")
    trimmed_tmp = chunk_wav_path.with_name(f"{chunk_wav_path.stem}_norm.wav")

    try:
        if preserve_word_sync:
            lead_proc = _run_ffmpeg_audio(
                [
                    "-y",
                    "-i",
                    str(raw_path),
                    "-af",
                    SILENCE_LEAD_FILTER,
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    str(TARGET_CHANNELS),
                    "-c:a",
                    "pcm_s16le",
                    str(lead_tmp),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
            if lead_proc.returncode == 0 and lead_tmp.is_file() and lead_tmp.stat().st_size > 1024:
                mid_dur = probe_audio_duration(lead_tmp, ffmpeg_bin=ffmpeg_bin)
                if mid_dur >= min_ok_dur:
                    leading_trim_sec = max(orig_dur - mid_dur, 0.0)
                    source_path = lead_tmp
            af_chain = SILENCE_TRAIL_FILTER
        else:
            af_chain = SILENCE_TIGHT_FILTER

        trim_proc = _run_ffmpeg_audio(
            [
                "-y",
                "-i",
                str(source_path),
                "-af",
                af_chain,
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-c:a",
                "pcm_s16le",
                str(trimmed_tmp),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        ok = False
        if trim_proc.returncode == 0 and trimmed_tmp.is_file() and trimmed_tmp.stat().st_size > 512:
            if probe_audio_duration(trimmed_tmp, ffmpeg_bin=ffmpeg_bin) >= min_ok_dur:
                ok = True

        if not ok:
            leading_trim_sec = 0.0
            plain_proc = _run_ffmpeg_audio(
                [
                    "-y",
                    "-i",
                    str(raw_path),
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    str(TARGET_CHANNELS),
                    "-c:a",
                    "pcm_s16le",
                    str(trimmed_tmp),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
            if plain_proc.returncode != 0 or not trimmed_tmp.is_file():
                tail = "\n".join((plain_proc.stderr or "").splitlines()[-12:])
                raise RuntimeError(f"Chunk WAV normalization failed on {raw_path}: {tail}")

        trimmed_tmp.replace(chunk_wav_path)
        if raw_path.resolve() != chunk_wav_path.resolve():
            raw_path.unlink(missing_ok=True)
        final_dur = probe_audio_duration(chunk_wav_path, ffmpeg_bin=ffmpeg_bin)
        return chunk_wav_path, final_dur, leading_trim_sec
    finally:
        lead_tmp.unlink(missing_ok=True)
        trimmed_tmp.unlink(missing_ok=True)


def master_scene_audio(
    raw_path: Path,
    final_wav_path: Path,
    ffmpeg_bin: str,
    preserve_word_sync: bool = False,
    trim_silence: bool = True,
) -> tuple[Path, float, float]:
    """Apply baritone EQ, ambience, compression, loudness normalization, and optional trim.

    Returns (final_wav_path, final_duration_sec, leading_trim_sec).
    """
    if not raw_path.is_file() or raw_path.stat().st_size <= 100:
        raise FileNotFoundError(f"Missing or empty raw audio clip: {raw_path}")

    final_wav_path.parent.mkdir(parents=True, exist_ok=True)
    orig_dur = probe_audio_duration(raw_path, ffmpeg_bin=ffmpeg_bin)
    min_acceptable_dur = max(orig_dur * 0.35, 0.35)

    leading_trim_sec = 0.0
    source_for_master = raw_path
    lead_tmp = final_wav_path.with_name(f"{final_wav_path.stem}_lead.wav")
    master_tmp = final_wav_path.with_name(f"{final_wav_path.stem}_master.wav")

    try:
        if trim_silence and preserve_word_sync:
            # Trim leading silence first so Edge-TTS WordBoundary timestamps stay synced
            lead_proc = _run_ffmpeg_audio(
                [
                    "-y",
                    "-i",
                    str(raw_path),
                    "-af",
                    SILENCE_LEAD_FILTER,
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    str(TARGET_CHANNELS),
                    "-c:a",
                    "pcm_s16le",
                    str(lead_tmp),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
            if lead_proc.returncode == 0 and lead_tmp.is_file() and lead_tmp.stat().st_size > 1024:
                mid_dur = probe_audio_duration(lead_tmp, ffmpeg_bin=ffmpeg_bin)
                if mid_dur >= min_acceptable_dur:
                    leading_trim_sec = max(orig_dur - mid_dur, 0.0)
                    source_for_master = lead_tmp
            af_chain = f"{SILENCE_TRAIL_FILTER},{STUDIO_VOCAL_POLISH_FILTER}"
        elif trim_silence:
            af_chain = f"{SILENCE_TIGHT_FILTER},{STUDIO_VOCAL_POLISH_FILTER}"
        else:
            # Chunk-stitched Katha narration keeps intentional internal breathing pauses intact
            af_chain = STUDIO_VOCAL_POLISH_FILTER

        master_proc = _run_ffmpeg_audio(
            [
                "-y",
                "-i",
                str(source_for_master),
                "-af",
                af_chain,
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-c:a",
                "pcm_s16le",
                str(master_tmp),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )

        mastered_ok = False
        if master_proc.returncode == 0 and master_tmp.is_file() and master_tmp.stat().st_size > 1024:
            candidate_dur = probe_audio_duration(master_tmp, ffmpeg_bin=ffmpeg_bin)
            if candidate_dur >= min_acceptable_dur:
                mastered_ok = True

        if not mastered_ok:
            # Retry studio polish without silence trimming if clip was unusually soft
            logger.debug(
                "Silence trim over-shortened %s (orig=%.2fs); normalizing without silenceremove.",
                raw_path.name,
                orig_dur,
            )
            leading_trim_sec = 0.0
            polish_proc = _run_ffmpeg_audio(
                [
                    "-y",
                    "-i",
                    str(raw_path),
                    "-af",
                    STUDIO_VOCAL_POLISH_FILTER,
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    str(TARGET_CHANNELS),
                    "-c:a",
                    "pcm_s16le",
                    str(master_tmp),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
            if polish_proc.returncode != 0 or not master_tmp.is_file() or master_tmp.stat().st_size <= 1024:
                plain_proc = _run_ffmpeg_audio(
                    [
                        "-y",
                        "-i",
                        str(raw_path),
                        "-ar",
                        str(TARGET_SAMPLE_RATE),
                        "-ac",
                        str(TARGET_CHANNELS),
                        "-c:a",
                        "pcm_s16le",
                        str(master_tmp),
                    ],
                    ffmpeg_bin=ffmpeg_bin,
                )
                if plain_proc.returncode != 0 or not master_tmp.is_file():
                    tail = "\n".join((plain_proc.stderr or "").splitlines()[-12:])
                    raise RuntimeError(f"FFmpeg WAV normalization failed on {raw_path}: {tail}")

        master_tmp.replace(final_wav_path)
        if raw_path.resolve() != final_wav_path.resolve():
            raw_path.unlink(missing_ok=True)
        final_dur = probe_audio_duration(final_wav_path, ffmpeg_bin=ffmpeg_bin)
        return final_wav_path, final_dur, leading_trim_sec
    finally:
        lead_tmp.unlink(missing_ok=True)
        master_tmp.unlink(missing_ok=True)


def _save_waveform_array(audio_data: Any, sample_rate: int, out_wav: Path) -> Path:
    """Persist generated numeric audio samples to WAV cleanly via soundfile + numpy."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy as np
        import soundfile as sf

        arr = np.asarray(audio_data)
        if arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        else:
            arr = arr.astype(np.float32)
        arr = np.squeeze(arr)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1 if arr.shape[-1] <= 8 else 0)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            arr = arr / peak
        if arr.size < 800:
            raise RuntimeError("Generated waveform array is empty or too short.")
        sf.write(str(out_wav), arr, int(sample_rate or TARGET_SAMPLE_RATE), subtype="PCM_16")
        return out_wav
    except ImportError as exc:
        raise RuntimeError(
            "Waveform array decoding requires 'numpy' and 'soundfile' packages."
        ) from exc


def _detect_audio_extension(raw_bytes: bytes, content_type: str = "") -> str:
    """Identify audio container extension from magic bytes or Content-Type header."""
    if raw_bytes.startswith(b"RIFF") and b"WAVE" in raw_bytes[:16]:
        return ".wav"
    if raw_bytes.startswith(b"fLaC"):
        return ".flac"
    if raw_bytes.startswith(b"OggS"):
        return ".ogg"
    if raw_bytes.startswith(b"ID3") or (len(raw_bytes) > 2 and raw_bytes[0] == 0xFF and (raw_bytes[1] & 0xE0) == 0xE0):
        return ".mp3"
    ct = content_type.lower()
    if "flac" in ct:
        return ".flac"
    if "ogg" in ct:
        return ".ogg"
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    return ".wav"


def _decode_hf_audio_response(resp: requests.Response, raw_out_base: Path) -> Path:
    """Decode HF audio response supporting raw audio bytes or JSON payloads."""
    content_type = resp.headers.get("Content-Type", "").lower()
    raw_bytes = resp.content
    stripped = raw_bytes.lstrip()

    if "json" in content_type or stripped.startswith((b"{", b"[")):
        payload = resp.json()
        if isinstance(payload, dict) and payload.get("error"):
            raise RuntimeError(f"HF inference JSON error: {redact_secrets(payload['error'])}")
        item = payload[0] if isinstance(payload, list) and payload else payload
        if not isinstance(item, dict):
            raise RuntimeError("Unexpected JSON audio response format from Hugging Face.")
        sr = int(item.get("sampling_rate") or item.get("sample_rate") or TARGET_SAMPLE_RATE)
        audio_val = item.get("audio") or item.get("audio_base64") or item.get("data")
        if isinstance(audio_val, str):
            decoded = base64.b64decode(audio_val)
            ext = _detect_audio_extension(decoded)
            out_path = raw_out_base.with_suffix(ext)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(decoded)
            return out_path
        if isinstance(audio_val, list):
            return _save_waveform_array(audio_val, sr, raw_out_base.with_suffix(".wav"))
        raise RuntimeError("JSON payload contained no recognizable audio data.")

    if len(raw_bytes) < 512:
        raise RuntimeError(f"HF returned unexpectedly small audio payload ({len(raw_bytes)} bytes).")

    ext = _detect_audio_extension(raw_bytes, content_type)
    out_path = raw_out_base.with_suffix(ext)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes)
    return out_path


def _is_dns_or_offline_error(exc: Exception) -> bool:
    """Detect DNS or host connection unavailability cleanly."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "getaddrinfo failed",
            "nameresolutionerror",
            "failed to resolve",
            "cannot connect to host",
            "connection refused",
        )
    )


def _upload_indicf5_ref_audio(ref_wav: Path, space_base: str, hf_token: str) -> str:
    """Upload local reference WAV to IndicF5 Gradio Space and return server file path."""
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    with ref_wav.open("rb") as fh:
        resp = requests.post(
            f"{space_base.rstrip('/')}/gradio_api/upload",
            headers=headers,
            files={"files": (ref_wav.name, fh, "audio/wav")},
            timeout=30,
        )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"IndicF5 ref upload HTTP {resp.status_code}: {redact_secrets(resp.text[:200])}"
        )
    uploaded = resp.json()
    if not uploaded or not isinstance(uploaded, list) or not isinstance(uploaded[0], str):
        raise RuntimeError(f"Unexpected IndicF5 upload response: {uploaded}")
    return uploaded[0]


def _poll_gradio_sse_audio_url(
    call_url: str,
    event_id: str,
    space_base: str,
    hf_token: str,
    timeout_sec: int = 90,
) -> str:
    """Stream Gradio 4/5 /call/<api>/<event_id> SSE output until completion audio URL arrives."""
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    stream_url = f"{call_url}/{event_id}"
    with requests.get(stream_url, headers=headers, stream=True, timeout=timeout_sec) as sse_resp:
        if sse_resp.status_code >= 400:
            raise RuntimeError(
                f"IndicF5 SSE stream HTTP {sse_resp.status_code}: {redact_secrets(sse_resp.text[:200])}"
            )
        current_event = ""
        for raw_line in sse_resp.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_str = line.split(":", 1)[1].strip()
                if current_event == "error":
                    raise RuntimeError(f"IndicF5 Space error: {redact_secrets(data_str[:220])}")
                if current_event == "complete":
                    parsed = json.loads(data_str)
                    if not parsed or not isinstance(parsed, list):
                        raise RuntimeError("IndicF5 Space returned empty completion payload.")
                    first = parsed[0]
                    if isinstance(first, dict):
                        url = first.get("url")
                        if url:
                            return str(url)
                        path = first.get("path")
                        if path:
                            return f"{space_base.rstrip('/')}/gradio_api/file={path}"
                    raise RuntimeError(f"IndicF5 unexpected audio output object: {first}")
    raise RuntimeError("IndicF5 Space SSE stream closed before returning audio.")


def _synthesize_indicf5_remote(
    text: str,
    ref_wav: Path,
    ref_text: str,
    out_base: Path,
    hf_token: str,
    session_state: _ProviderSessionState,
) -> tuple[Path, bool]:
    """Synthesize speech via AI4Bharat/IndicF5 Space (or HF_INDICF5_URL override)."""
    custom_url = os.getenv("HF_INDICF5_URL", "").strip()
    if custom_url:
        headers = {"Content-Type": "application/json"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        payload = {
            "inputs": {
                "text": text,
                "ref_text": ref_text,
                "ref_audio_base64": base64.b64encode(ref_wav.read_bytes()).decode("ascii"),
            }
        }
        resp = requests.post(custom_url, headers=headers, json=payload, timeout=90)
        if resp.status_code == 200:
            return _decode_hf_audio_response(resp, out_base), True
        logger.warning(
            "Custom HF_INDICF5_URL HTTP %d: %s",
            resp.status_code,
            redact_secrets(resp.text[:200]),
        )

    space_base = os.getenv("HF_INDICF5_SPACE_URL", HF_INDICF5_SPACE_BASE).strip() or HF_INDICF5_SPACE_BASE
    headers = {"Content-Type": "application/json"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    for attempt in range(1, 3):
        try:
            if not session_state.indicf5_uploaded_ref_path:
                session_state.indicf5_uploaded_ref_path = _upload_indicf5_ref_audio(
                    ref_wav=ref_wav,
                    space_base=space_base,
                    hf_token=hf_token,
                )

            call_url = f"{space_base.rstrip('/')}/gradio_api/call/synthesize_speech"
            payload = {
                "data": [
                    text,
                    {
                        "path": session_state.indicf5_uploaded_ref_path,
                        "meta": {"_type": "gradio.FileData"},
                    },
                    ref_text,
                ]
            }
            submit_resp = requests.post(call_url, headers=headers, json=payload, timeout=45)
            if submit_resp.status_code in (401, 403, 404):
                logger.warning(
                    "IndicF5 Space rejected call (HTTP %d): %s",
                    submit_resp.status_code,
                    redact_secrets(submit_resp.text[:200]),
                )
                return Path(), False
            if submit_resp.status_code == 503 and attempt < 2:
                logger.info("IndicF5 Space sleeping/loading (503); retrying shortly...")
                import time

                time.sleep(5.0)
                continue
            submit_resp.raise_for_status()
            event_id = submit_resp.json()["event_id"]

            audio_url = _poll_gradio_sse_audio_url(
                call_url=call_url,
                event_id=event_id,
                space_base=space_base,
                hf_token=hf_token,
                timeout_sec=90,
            )
            dl_headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
            dl_resp = requests.get(audio_url, headers=dl_headers, timeout=60)
            dl_resp.raise_for_status()
            return _decode_hf_audio_response(dl_resp, out_base), True
        except Exception as exc:
            session_state.indicf5_uploaded_ref_path = None
            logger.warning("IndicF5 remote attempt %d failed: %s", attempt, redact_secrets(exc))
            if _is_dns_or_offline_error(exc):
                return Path(), False
            if attempt < 2:
                import time

                time.sleep(2.5)

    return Path(), False


def _synthesize_indicf5_local(text: str, ref_wav: Path, ref_text: str, out_wav: Path) -> Path:
    """Optional local IndicF5 inference when indicf5/transformers+torch are installed."""
    has_indicf5_pkg = importlib.util.find_spec("indicf5") is not None
    has_transformers = (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )
    if not (has_indicf5_pkg or has_transformers):
        raise RuntimeError("Local IndicF5 dependencies (indicf5 / transformers+torch) not installed.")

    import torch

    if "model" not in _INDICF5_LOCAL_CACHE:
        from transformers import AutoModel

        hf_token = os.getenv("HF_TOKEN", "").strip() or None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading local %s on %s for voice cloning...", HF_INDICF5_MODEL_ID, device)
        model = AutoModel.from_pretrained(
            HF_INDICF5_MODEL_ID,
            trust_remote_code=True,
            token=hf_token,
        ).to(device)
        _INDICF5_LOCAL_CACHE["model"] = model

    model = _INDICF5_LOCAL_CACHE["model"]
    audio = model(text, ref_audio_path=str(ref_wav), ref_text=ref_text)
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    return _save_waveform_array(audio, TARGET_SAMPLE_RATE, out_wav)


def _synthesize_parler_hf_api(
    text: str,
    voice_desc: str,
    out_base: Path,
    hf_token: str,
) -> tuple[Path, bool]:
    """Call Hugging Face Inference API for ai4bharat/indic-parler-tts with 503 retries."""
    if not hf_token:
        return Path(), False

    endpoint = os.getenv("HF_PARLER_TTS_URL", HF_PARLER_TTS_URL).strip() or HF_PARLER_TTS_URL
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": {
            "text": text,
            "description": voice_desc,
        }
    }

    max_attempts = 3  # Initial request + up to 2 retries on 503 model loading
    for attempt in range(1, max_attempts + 1):
        try:
            logger.info(
                "Requesting AI4Bharat Indic-Parler-TTS HF API (attempt %d/%d)...",
                attempt,
                max_attempts,
            )
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=75)

            if resp.status_code == 503:
                try:
                    est = float(resp.json().get("estimated_time", 4.0))
                except Exception:
                    est = 4.0
                wait_s = min(max(est, 2.0), 8.0)
                if attempt < max_attempts:
                    logger.info("Indic-Parler-TTS loading (503); backing off %.1fs...", wait_s)
                    import time

                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"HTTP 503 persistent: {redact_secrets(resp.text[:200])}")

            if resp.status_code in (400, 401, 403, 404, 410):
                logger.warning(
                    "Indic-Parler-TTS HF Inference unavailable (HTTP %d): %s",
                    resp.status_code,
                    redact_secrets(resp.text[:240]),
                )
                return Path(), False

            if resp.status_code in (429, 500, 502, 504):
                logger.warning(
                    "Indic-Parler-TTS HF transient HTTP %d: %s",
                    resp.status_code,
                    redact_secrets(resp.text[:200]),
                )
                if attempt < max_attempts:
                    import time

                    time.sleep(2.0 * attempt)
                    continue
                return Path(), False

            resp.raise_for_status()
            return _decode_hf_audio_response(resp, out_base), True
        except Exception as exc:
            logger.warning(
                "Indic-Parler-TTS HF API attempt %d failed: %s",
                attempt,
                redact_secrets(exc),
            )
            if _is_dns_or_offline_error(exc):
                return Path(), False
            if attempt < max_attempts:
                import time

                time.sleep(2.0 * attempt)

    return Path(), False


def _synthesize_parler_local(text: str, voice_desc: str, out_wav: Path) -> Path:
    """Optional local CPU/CUDA inference via parler_tts if installed."""
    has_parler = (
        importlib.util.find_spec("parler_tts") is not None
        and importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )
    if not has_parler:
        raise RuntimeError("Local parler_tts package is not installed.")

    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    if "model" not in _PARLER_LOCAL_CACHE:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        logger.info("Loading local %s on %s...", HF_PARLER_TTS_MODEL_ID, device)
        model = ParlerTTSForConditionalGeneration.from_pretrained(HF_PARLER_TTS_MODEL_ID).to(device)
        tokenizer = AutoTokenizer.from_pretrained(HF_PARLER_TTS_MODEL_ID)
        desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
        _PARLER_LOCAL_CACHE["model"] = model
        _PARLER_LOCAL_CACHE["tokenizer"] = tokenizer
        _PARLER_LOCAL_CACHE["desc_tokenizer"] = desc_tokenizer
        _PARLER_LOCAL_CACHE["device"] = device

    model = _PARLER_LOCAL_CACHE["model"]
    tokenizer = _PARLER_LOCAL_CACHE["tokenizer"]
    desc_tokenizer = _PARLER_LOCAL_CACHE["desc_tokenizer"]
    device = _PARLER_LOCAL_CACHE["device"]

    desc_inputs = desc_tokenizer(voice_desc, return_tensors="pt").to(device)
    prompt_inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        generation = model.generate(
            input_ids=desc_inputs.input_ids,
            prompt_input_ids=prompt_inputs.input_ids,
        )
    audio_arr = generation.cpu().numpy().squeeze()
    sr = int(getattr(model.config, "sampling_rate", TARGET_SAMPLE_RATE))
    return _save_waveform_array(audio_arr, sr, out_wav)


def _chunk_words_for_shorts(
    words: list[tuple[float, float, str]],
    max_words: int = 4,
    max_chars: int = 34,
) -> list[SubtitleCue]:
    """Group word-level timestamps into readable 3-4 word YouTube Shorts cues."""
    if not words:
        return []

    cues: list[SubtitleCue] = []
    bucket: list[tuple[float, float, str]] = []
    char_count = 0

    for w_start, w_end, token in words:
        projected_chars = char_count + (1 if bucket else 0) + len(token)
        if bucket and (len(bucket) >= max_words or projected_chars > max_chars):
            cues.append(
                SubtitleCue(
                    start_sec=bucket[0][0],
                    end_sec=max(bucket[-1][1], bucket[0][0] + 0.15),
                    text=" ".join(item[2] for item in bucket),
                )
            )
            bucket = []
            char_count = 0

        bucket.append((w_start, w_end, token))
        char_count += (1 if len(bucket) > 1 else 0) + len(token)

    if bucket:
        cues.append(
            SubtitleCue(
                start_sec=bucket[0][0],
                end_sec=max(bucket[-1][1], bucket[0][0] + 0.15),
                text=" ".join(item[2] for item in bucket),
            )
        )
    return cues


def _proportional_cues(
    narration_text: str,
    audio_duration: float,
    max_words: int = 5,
    max_chars: int = 36,
) -> list[SubtitleCue]:
    """Split narration into balanced caption chunks proportioned across audio_duration."""
    tokens = [t for t in narration_text.strip().split() if t]
    if not tokens:
        return []

    groups: list[str] = []
    current: list[str] = []
    char_len = 0
    for tok in tokens:
        projected = char_len + (1 if current else 0) + len(tok)
        if current and (len(current) >= max_words or projected > max_chars):
            groups.append(" ".join(current))
            current = []
            char_len = 0
        current.append(tok)
        char_len += (1 if len(current) > 1 else 0) + len(tok)
    if current:
        groups.append(" ".join(current))

    weights = [max(len(g.replace(" ", "")), 1) for g in groups]
    total_weight = sum(weights)

    cues: list[SubtitleCue] = []
    cursor = 0.0
    for idx, (group_text, weight) in enumerate(zip(groups, weights)):
        span = (audio_duration - cursor) if idx == len(groups) - 1 else audio_duration * (weight / total_weight)
        end = min(audio_duration, cursor + max(span, 0.20))
        cues.append(SubtitleCue(start_sec=cursor, end_sec=end, text=group_text))
        cursor = end

    if cues:
        cues[-1].end_sec = audio_duration
    return cues


async def _synthesize_scene_edge_tts(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    out_path: Path,
) -> list[tuple[float, float, str]]:
    """Synthesize speech with Edge-TTS and capture WordBoundary events when emitted."""
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        boundary="WordBoundary",
    )
    word_events: list[tuple[float, float, str]] = []
    audio_chunks: list[bytes] = []

    async for chunk in communicate.stream():
        chunk_type = chunk.get("type")
        if chunk_type == "audio":
            data = chunk.get("data")
            if data:
                audio_chunks.append(data)
        elif chunk_type == "WordBoundary":
            # Edge-TTS offset and duration are in 100-nanosecond ticks
            start_s = float(chunk["offset"]) / 10_000_000.0
            dur_s = max(float(chunk.get("duration", 0)) / 10_000_000.0, 0.08)
            word_text = str(chunk.get("text", "")).strip()
            if word_text:
                word_events.append((start_s, start_s + dur_s, word_text))

    if not audio_chunks:
        raise RuntimeError("Edge-TTS produced zero audio bytes.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"".join(audio_chunks))
    return word_events


def _generate_offline_dry_run_audio(
    narration_text: str,
    out_wav_path: Path,
    is_hook: bool = False,
) -> Path:
    """Create a deep warm tanpura harmonic audio chunk when remote TTS providers are offline."""
    word_count = max(len(narration_text.split()), 2)
    per_word = 0.36 if is_hook else 0.44
    duration = min(max(word_count * per_word, 0.8), 6.2)
    total_samples = int(duration * TARGET_SAMPLE_RATE)

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav_path), "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)

        frames = bytearray()
        for i in range(total_samples):
            t = i / TARGET_SAMPLE_RATE
            env = min(t / 0.12, 1.0, (duration - t) / 0.15)
            env = max(env, 0.0)
            val = 0.14 * env * (
                0.70 * math.sin(2.0 * math.pi * 146.83 * t)
                + 0.30 * math.sin(2.0 * math.pi * 220.0 * t)
            )
            frames.extend(struct.pack("<h", int(val * 32767)))
        wf.writeframes(bytes(frames))
    return out_wav_path


async def _synthesize_with_edge_cascade(
    text: str,
    raw_mp3_path: Path,
    voice: str,
    rate: str,
    pitch: str,
    max_retries: int,
    dry_run: bool,
    session_state: _ProviderSessionState,
) -> tuple[Path | None, list[tuple[float, float, str]], Exception | None]:
    """Try primary and alternate Edge-TTS neural voices with backoff retries."""
    if dry_run and session_state.edge_offline_detected:
        return None, [], RuntimeError("Offline network detected earlier in dry-run.")

    fallback_voice = (
        "hi-IN-SwaraNeural"
        if voice.startswith("hi-")
        else ("en-IN-NeerjaNeural" if voice.startswith("en-") else voice)
    )
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        active_voice = fallback_voice if (attempt == max_retries and fallback_voice != voice) else voice
        try:
            word_events = await _synthesize_scene_edge_tts(
                text=text,
                voice=active_voice,
                rate=rate,
                pitch=pitch,
                out_path=raw_mp3_path,
            )
            return raw_mp3_path, word_events, None
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Edge-TTS (%s) attempt %d/%d failed: %s",
                active_voice,
                attempt,
                max_retries,
                redact_secrets(exc),
            )
            if dry_run and _is_dns_or_offline_error(exc):
                session_state.edge_offline_detected = True
                break
            if attempt < max_retries:
                await asyncio.sleep((2 ** attempt) + random.uniform(0.2, 1.3))

    return None, [], last_error


async def _synthesize_single_phrase_async(
    chunk_text: str,
    chunk_wav_path: Path,
    provider: str,
    voice: str,
    rate: str,
    pitch: str,
    voice_desc: str,
    narrator_ref: tuple[Path, str] | None,
    hf_token: str,
    ffmpeg_bin: str,
    dry_run: bool,
    max_retries: int,
    session_state: _ProviderSessionState,
    label: str,
    is_hook: bool = False,
) -> tuple[Path, float, list[tuple[float, float, str]], str]:
    """Synthesize and silence-trim a single natural Katha phrase chunk to 24 kHz mono WAV."""
    raw_base = chunk_wav_path.with_name(f"{chunk_wav_path.stem}_raw")
    raw_path: Path | None = None
    word_events: list[tuple[float, float, str]] = []
    provider_used = ""

    if provider == "ai4bharat":
        if narrator_ref is not None:
            ref_wav, ref_text = narrator_ref
            if session_state.indicf5_remote_usable:
                logger.info("%s synthesizing via AI4Bharat/IndicF5 voice cloning (Space)...", label)
                cloned_path, usable = await asyncio.to_thread(
                    _synthesize_indicf5_remote,
                    chunk_text,
                    ref_wav,
                    ref_text,
                    raw_base,
                    hf_token,
                    session_state,
                )
                session_state.indicf5_remote_usable = usable
                if usable and cloned_path.is_file():
                    raw_path = cloned_path
                    provider_used = "ai4bharat-indicf5-space"

            if raw_path is None:
                try:
                    raw_path = await asyncio.to_thread(
                        _synthesize_indicf5_local,
                        chunk_text,
                        ref_wav,
                        ref_text,
                        raw_base.with_suffix(".wav"),
                    )
                    provider_used = "ai4bharat-indicf5-local"
                except Exception as exc:
                    logger.info("%s local IndicF5 skipped: %s", label, redact_secrets(exc))

        if raw_path is None:
            if hf_token and session_state.parler_remote_usable:
                parler_path, usable = await asyncio.to_thread(
                    _synthesize_parler_hf_api,
                    chunk_text,
                    voice_desc,
                    raw_base,
                    hf_token,
                )
                session_state.parler_remote_usable = usable
                if usable and parler_path.is_file():
                    raw_path = parler_path
                    provider_used = "ai4bharat-parler-hf"
            elif not hf_token:
                logger.debug("%s HF_TOKEN not set; skipping remote Indic-Parler-TTS HF API.", label)

            if raw_path is None:
                try:
                    raw_path = await asyncio.to_thread(
                        _synthesize_parler_local,
                        chunk_text,
                        voice_desc,
                        raw_base.with_suffix(".wav"),
                    )
                    provider_used = "ai4bharat-parler-local"
                except Exception as exc:
                    logger.debug("%s local Indic-Parler-TTS skipped: %s", label, redact_secrets(exc))

    edge_error: Exception | None = None
    if raw_path is None:
        edge_raw, edge_words, edge_error = await _synthesize_with_edge_cascade(
            text=chunk_text,
            raw_mp3_path=raw_base.with_suffix(".mp3"),
            voice=voice,
            rate=rate,
            pitch=pitch,
            max_retries=max_retries,
            dry_run=dry_run,
            session_state=session_state,
        )
        if edge_raw is not None:
            raw_path = edge_raw
            word_events = edge_words
            provider_used = f"edge-tts ({voice})"

    if raw_path is None:
        allow_fallback = dry_run or os.getenv("TTS_OFFLINE_FALLBACK", "true").strip().lower() == "true"
        if not allow_fallback:
            raise RuntimeError(f"{label} synthesis failed across all TTS providers: {redact_secrets(edge_error)}")
        raw_path = _generate_offline_dry_run_audio(
            chunk_text,
            raw_base.with_suffix(".wav"),
            is_hook=is_hook,
        )
        word_events = []
        provider_used = "offline-synthetic"

    norm_path, chunk_dur, lead_trim = await asyncio.to_thread(
        _trim_chunk_for_stitching,
        raw_path,
        chunk_wav_path,
        ffmpeg_bin,
        bool(word_events),
    )

    if word_events:
        shifted: list[tuple[float, float, str]] = []
        for s, e, w in word_events:
            ns = max(s - lead_trim, 0.0)
            ne = max(e - lead_trim, ns + 0.02)
            shifted.append((ns, ne, w))
        max_end = max((e for _, e, _ in shifted), default=0.0)
        if chunk_dur > 0.0 and max_end > chunk_dur:
            scale = chunk_dur / max_end
            shifted = [(s * scale, e * scale, w) for s, e, w in shifted]
        word_events = [
            (min(s, chunk_dur), min(e, chunk_dur), w)
            for s, e, w in shifted
            if s < chunk_dur
        ]

    return norm_path, chunk_dur, word_events, provider_used


def _stitch_katha_chunks(
    chunk_items: list[tuple[Path, float, list[tuple[float, float, str]], int, str]],
    stitched_wav_path: Path,
) -> tuple[Path, list[tuple[float, float, str]]]:
    """Concatenate trimmed 24 kHz mono chunks with natural silence pauses via wave."""
    stitched_wav_path.parent.mkdir(parents=True, exist_ok=True)
    aligned_words: list[tuple[float, float, str]] = []
    pcm_parts: list[bytes] = []
    cursor_sec = 0.0

    for chunk_wav, chunk_dur, chunk_words, pause_ms, chunk_text in chunk_items:
        with wave.open(str(chunk_wav), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            exact_dur = wf.getnframes() / float(wf.getframerate() or TARGET_SAMPLE_RATE)
        pcm_parts.append(frames)
        effective_dur = exact_dur if exact_dur > 0 else chunk_dur

        if chunk_words:
            for w_start, w_end, tok in chunk_words:
                aligned_words.append((cursor_sec + w_start, cursor_sec + w_end, tok))
        else:
            # Preserve continuous timing across chunks when provider omits WordBoundary
            tokens = [t for t in chunk_text.strip().split() if t]
            if tokens:
                step = effective_dur / len(tokens)
                for tidx, tok in enumerate(tokens):
                    aligned_words.append(
                        (cursor_sec + tidx * step, cursor_sec + (tidx + 1) * step, tok)
                    )

        cursor_sec += effective_dur
        if pause_ms > 0:
            silence_samples = int(round(TARGET_SAMPLE_RATE * (pause_ms / 1000.0)))
            if silence_samples > 0:
                pcm_parts.append(b"\x00\x00" * silence_samples)
                cursor_sec += silence_samples / float(TARGET_SAMPLE_RATE)

    with wave.open(str(stitched_wav_path), "wb") as out_wf:
        out_wf.setnchannels(TARGET_CHANNELS)
        out_wf.setsampwidth(2)
        out_wf.setframerate(TARGET_SAMPLE_RATE)
        out_wf.writeframes(b"".join(pcm_parts))

    return stitched_wav_path, aligned_words


async def _synthesize_clip_async(
    text: str,
    final_wav_path: Path,
    provider: str,
    voice: str,
    mood: str,
    voice_desc: str,
    narrator_ref: tuple[Path, str] | None,
    hf_token: str,
    ffmpeg_bin: str,
    dry_run: bool,
    max_retries: int,
    session_state: _ProviderSessionState,
    label: str = "clip",
    is_hook: bool = False,
) -> tuple[Path, float, list[tuple[float, float, str]], str]:
    """Synthesize phrase chunks with Katha pauses, then apply studio baritone mastering."""
    rate, pitch = resolve_tts_prosody(mood=mood, voice=voice, is_hook=is_hook)
    use_chunking = os.getenv("ENABLE_PHRASE_CHUNKING", "false").strip().lower() == "true"
    phrases = split_katha_phrases(text) if use_chunking else []
    if not phrases:
        phrases = [(text.strip(), 0)]

    chunk_files_to_clean: list[Path] = []
    stitched_raw = final_wav_path.with_name(f"{final_wav_path.stem}_stitched.wav")
    chunk_files_to_clean.append(stitched_raw)

    try:
        synthesized_chunks: list[tuple[Path, float, list[tuple[float, float, str]], int, str]] = []
        used_providers: list[str] = []

        for idx, (phrase_text, pause_ms) in enumerate(phrases, start=1):
            chunk_wav = final_wav_path.with_name(f"{final_wav_path.stem}_c{idx:02d}.wav")
            chunk_files_to_clean.append(chunk_wav)
            c_path, c_dur, c_words, c_prov = await _synthesize_single_phrase_async(
                chunk_text=phrase_text,
                chunk_wav_path=chunk_wav,
                provider=provider,
                voice=voice,
                rate=rate,
                pitch=pitch,
                voice_desc=voice_desc,
                narrator_ref=narrator_ref,
                hf_token=hf_token,
                ffmpeg_bin=ffmpeg_bin,
                dry_run=dry_run,
                max_retries=max_retries,
                session_state=session_state,
                label=f"{label}[p{idx}/{len(phrases)}]",
                is_hook=is_hook,
            )
            synthesized_chunks.append((c_path, c_dur, c_words, pause_ms, phrase_text))
            if c_prov and c_prov not in used_providers:
                used_providers.append(c_prov)

        stitched_path, word_events = await asyncio.to_thread(
            _stitch_katha_chunks,
            synthesized_chunks,
            stitched_raw,
        )

        # Apply warm broadcast EQ + compression + -16 LUFS loudnorm over complete scene
        mastered_path, final_dur, _ = await asyncio.to_thread(
            master_scene_audio,
            stitched_path,
            final_wav_path,
            ffmpeg_bin,
            False,
            False,
        )
        return mastered_path, final_dur, word_events, "+".join(used_providers) or "unknown"
    finally:
        for tmp in chunk_files_to_clean:
            tmp.unlink(missing_ok=True)


def synthesize_speech_clip(
    text: str,
    output_wav_path: Path,
    provider: str | None = None,
    mood: str = "devotional",
    dry_run: bool = False,
) -> tuple[Path, float, str]:
    """Synthesize and studio-master a single speech clip for standalone verification or tooling."""
    selected_provider = provider.strip().lower() if provider else resolve_tts_provider()
    ffmpeg_bin = resolve_ffmpeg_binary()
    voice = resolve_tts_voice()
    voice_desc = resolve_aibharat_voice_description()
    narrator_ref = resolve_narrator_reference()
    hf_token = os.getenv("HF_TOKEN", "").strip()
    session_state = _ProviderSessionState()

    path, duration, _, provider_used = asyncio.run(
        _synthesize_clip_async(
            text=text,
            final_wav_path=output_wav_path,
            provider=selected_provider,
            voice=voice,
            mood=mood,
            voice_desc=voice_desc,
            narrator_ref=narrator_ref,
            hf_token=hf_token,
            ffmpeg_bin=ffmpeg_bin,
            dry_run=dry_run,
            max_retries=3,
            session_state=session_state,
            label="Sample",
        )
    )
    return path, duration, provider_used


def _format_srt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as SRT timestamp HH:MM:SS,mmm."""
    ms_total = max(int(round(seconds * 1000)), 0)
    total_secs, millis = divmod(ms_total, 1000)
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_synchronized_srt(
    scene_audios: list[SceneAudioResult],
    scene_start_offsets: list[float],
    srt_path: Path,
) -> Path:
    """Write a complete timeline-synchronized .srt file using exact scene start offsets."""
    if len(scene_audios) != len(scene_start_offsets):
        raise ValueError("scene_audios and scene_start_offsets lengths must match.")

    lines: list[str] = []
    cue_index = 1
    for scene_audio, offset in zip(scene_audios, scene_start_offsets):
        for cue in scene_audio.cues:
            start_ts = _format_srt_timestamp(offset + cue.start_sec)
            end_ts = _format_srt_timestamp(offset + cue.end_sec)
            lines.append(f"{cue_index}\n{start_ts} --> {end_ts}\n{cue.text}\n")
            cue_index += 1

    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %d synchronized subtitle cues to %s", cue_index - 1, srt_path)
    return srt_path


async def _generate_episode_audio_async(
    script: EpisodeScript,
    output_dir: Path,
    dry_run: bool = False,
    max_retries: int = 3,
) -> list[SceneAudioResult]:
    """Generate mastered 24 kHz audio clips and relative subtitle cues for every scene."""
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    provider = resolve_tts_provider()
    voice = resolve_tts_voice()
    base_rate, base_pitch = resolve_tts_prosody(mood=script.bgm_mood, voice=voice)
    voice_desc = resolve_aibharat_voice_description()
    narrator_ref = resolve_narrator_reference()
    hf_token = os.getenv("HF_TOKEN", "").strip()
    ffmpeg_bin = resolve_ffmpeg_binary()
    session_state = _ProviderSessionState()

    logger.info(
        "Synthesizing scene audio (TTS_PROVIDER=%s, ref_clone=%s, fallback_voice=%s, rate=%s, pitch=%s)",
        provider,
        bool(narrator_ref),
        voice,
        base_rate,
        base_pitch,
    )

    results: list[SceneAudioResult] = []
    for scene in script.scenes:
        wav_path = audio_dir / f"scene_{scene.scene_id:02d}.wav"
        scene_mood = scene.mood or script.bgm_mood
        is_hook_scene = scene.scene_id == 1
        hook_rate, hook_pitch = resolve_tts_prosody(
            mood=scene_mood,
            voice=voice,
            is_hook=is_hook_scene,
        )
        audio_path, audio_dur, word_events, used_provider = await _synthesize_clip_async(
            text=scene.narration_text,
            final_wav_path=wav_path,
            provider=provider,
            voice=voice,
            mood=scene_mood,
            voice_desc=voice_desc,
            narrator_ref=narrator_ref,
            hf_token=hf_token,
            ffmpeg_bin=ffmpeg_bin,
            dry_run=dry_run,
            max_retries=max_retries,
            session_state=session_state,
            label=f"Scene {scene.scene_id:02d}",
            is_hook=is_hook_scene,
        )
        scene_dur = audio_dur + SCENE_PADDING_SECONDS

        if word_events:
            clamped = [
                (min(s, audio_dur), min(e, audio_dur), w)
                for s, e, w in word_events
                if s < audio_dur
            ]
            cues = _chunk_words_for_shorts(clamped)
            if not cues:
                cues = _proportional_cues(scene.narration_text, audio_dur)
        else:
            cues = _proportional_cues(scene.narration_text, audio_dur)

        results.append(
            SceneAudioResult(
                scene_id=scene.scene_id,
                audio_path=audio_path,
                audio_duration=audio_dur,
                scene_duration=scene_dur,
                narration_text=scene.narration_text,
                cues=cues,
            )
        )
        logger.info(
            "Scene %02d audio [%s, rate=%s, pitch=%s]: %.2fs (+%.2fs pad = %.2fs, %d cues, 24kHz mono WAV)",
            scene.scene_id,
            used_provider,
            hook_rate,
            hook_pitch,
            audio_dur,
            SCENE_PADDING_SECONDS,
            scene_dur,
            len(cues),
        )

    return results


def compute_scene_frame_count(
    scene_duration: float,
    fade_dur: float,
    has_next: bool,
    fps: int = 30,
) -> tuple[int, float]:
    """Compute ceiling-aligned frame count so visual crossfades never overlap scene audio."""
    fade_frames = int(round(fade_dur * fps)) if fade_dur > 0 else 0
    target_dur = scene_duration + (fade_dur if has_next else 0.0)
    min_dur = max(target_dur, fade_dur + 0.5)
    n_frames = max(int(math.ceil(min_dur * fps)), fade_frames + 15)
    return n_frames, n_frames / fps


def _estimate_scene_offsets(
    scene_audios: list[SceneAudioResult],
    fps: int = 30,
) -> tuple[list[float], float]:
    """Estimate frame-aligned scene start offsets and total timeline duration."""
    if not scene_audios:
        return [], 0.0
    raw_fade = max(float(os.getenv("SCENE_CROSSFADE_SEC", "0.15")), 0.0)
    fade_dur = raw_fade if (raw_fade > 0 and len(scene_audios) > 1) else 0.0

    offsets: list[float] = []
    cursor = 0.0
    for idx, item in enumerate(scene_audios):
        offsets.append(cursor)
        has_next = idx < len(scene_audios) - 1
        _, actual_dur = compute_scene_frame_count(
            scene_duration=item.scene_duration,
            fade_dur=fade_dur,
            has_next=has_next,
            fps=fps,
        )
        cursor += actual_dur - (fade_dur if has_next else 0.0)
    return offsets, cursor


def _estimate_timeline_duration(
    scene_audios: list[SceneAudioResult],
    fps: int = 30,
) -> float:
    """Estimate exact frame-aligned video timeline duration matching video_composer."""
    _, total = _estimate_scene_offsets(scene_audios, fps=fps)
    return total


def _apply_atempo_to_clip(
    audio_path: Path,
    tempo_factor: float,
    ffmpeg_bin: str,
) -> float:
    """Adjust clip playback speed cleanly using FFmpeg atempo and return new duration."""
    tmp_path = audio_path.with_name(f"{audio_path.stem}_tempo{audio_path.suffix}")
    codec_args = (
        ["-ar", str(TARGET_SAMPLE_RATE), "-ac", str(TARGET_CHANNELS), "-c:a", "pcm_s16le"]
        if audio_path.suffix.lower() == ".wav"
        else ["-c:a", "libmp3lame", "-b:a", "128k"]
    )
    proc = _run_ffmpeg_audio(
        [
            "-y",
            "-i",
            str(audio_path),
            "-af",
            f"atempo={tempo_factor:.5f}",
            *codec_args,
            str(tmp_path),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    if proc.returncode != 0 or not tmp_path.is_file():
        tail = "\n".join((proc.stderr or "").splitlines()[-15:])
        raise RuntimeError(f"FFmpeg atempo failed on {audio_path}: {tail}")
    tmp_path.replace(audio_path)
    return probe_audio_duration(audio_path, ffmpeg_bin=ffmpeg_bin)


def _trim_trailing_silence(audio_path: Path, ffmpeg_bin: str) -> float:
    """Trim dead trailing silence below -45dB without cutting spoken words."""
    tmp_path = audio_path.with_name(f"{audio_path.stem}_trim{audio_path.suffix}")
    codec_args = (
        ["-ar", str(TARGET_SAMPLE_RATE), "-ac", str(TARGET_CHANNELS), "-c:a", "pcm_s16le"]
        if audio_path.suffix.lower() == ".wav"
        else ["-c:a", "libmp3lame", "-b:a", "128k"]
    )
    proc = _run_ffmpeg_audio(
        [
            "-y",
            "-i",
            str(audio_path),
            "-af",
            SILENCE_TRAIL_FILTER,
            *codec_args,
            str(tmp_path),
        ],
        ffmpeg_bin=ffmpeg_bin,
    )
    if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 1024:
        tmp_path.replace(audio_path)
    else:
        tmp_path.unlink(missing_ok=True)
    return probe_audio_duration(audio_path, ffmpeg_bin=ffmpeg_bin)


def _enforce_duration_guardrail(
    scene_audios: list[SceneAudioResult],
    ffmpeg_bin: str,
) -> list[SceneAudioResult]:
    """Ensure cumulative duration sits cleanly within 42-47s (targeting ~44-46s)."""
    if not scene_audios:
        return scene_audios

    est_total = _estimate_timeline_duration(scene_audios)
    logger.info(
        "Measured cumulative episode duration before guardrail: %.2fs (%d scenes)",
        est_total,
        len(scene_audios),
    )

    if est_total > TARGET_MAX_DURATION_SEC:
        for item in scene_audios:
            old_dur = item.audio_duration
            new_dur = _trim_trailing_silence(item.audio_path, ffmpeg_bin)
            if new_dur < old_dur and new_dur > 0.5:
                for cue in item.cues:
                    cue.start_sec = min(cue.start_sec, new_dur)
                    cue.end_sec = min(cue.end_sec, new_dur)
                item.audio_duration = new_dur
                item.scene_duration = new_dur + SCENE_PADDING_SECONDS

        est_total = _estimate_timeline_duration(scene_audios)

    if est_total > TARGET_MAX_DURATION_SEC:
        speed_factor = min(max(est_total / TARGET_IDEAL_DURATION_SEC, 1.04), 1.45)
        logger.info(
            "Estimated duration %.2fs exceeds %.1fs ceiling; applying FFmpeg atempo=%.3fx.",
            est_total,
            TARGET_MAX_DURATION_SEC,
            speed_factor,
        )
        for item in scene_audios:
            old_dur = item.audio_duration
            new_dur = _apply_atempo_to_clip(item.audio_path, speed_factor, ffmpeg_bin)
            scale = new_dur / max(old_dur, 0.01)
            for cue in item.cues:
                cue.start_sec = min(cue.start_sec * scale, new_dur)
                cue.end_sec = min(cue.end_sec * scale, new_dur)
            item.audio_duration = new_dur
            item.scene_duration = new_dur + SCENE_PADDING_SECONDS

        est_total = _estimate_timeline_duration(scene_audios)
        logger.info("Duration after atempo guardrail: %.2fs", est_total)

    if est_total < TARGET_MIN_DURATION_SEC:
        # Keep Scene 1 3-second hook punchy; gently deepen Katha pacing & breaths on scenes 2+
        story_scenes = scene_audios[1:] if len(scene_audios) > 1 else scene_audios
        story_raw_sum = sum(item.audio_duration for item in story_scenes)
        deficit = (TARGET_IDEAL_DURATION_SEC - 1.0) - est_total

        # If deficit exceeds comfortable 0.90s/scene breath, gently slow story delivery (0.80x..1.0x)
        max_breath_total = len(story_scenes) * 0.90
        if deficit > max_breath_total and story_raw_sum > 5.0:
            needed_story_gain = deficit - max_breath_total
            desired_ratio = story_raw_sum / (story_raw_sum + needed_story_gain)
            slow_factor = min(max(desired_ratio, 0.80), 0.98)
            logger.info(
                "Estimated duration %.2fs < %.1fs floor; applying deep Katha atempo=%.3fx to scenes 2-%d.",
                est_total,
                TARGET_MIN_DURATION_SEC,
                slow_factor,
                len(scene_audios),
            )
            for item in story_scenes:
                old_dur = item.audio_duration
                new_dur = _apply_atempo_to_clip(item.audio_path, slow_factor, ffmpeg_bin)
                scale = new_dur / max(old_dur, 0.01)
                for cue in item.cues:
                    cue.start_sec = min(cue.start_sec * scale, new_dur)
                    cue.end_sec = min(cue.end_sec * scale, new_dur)
                item.audio_duration = new_dur
                item.scene_duration = new_dur + SCENE_PADDING_SECONDS
            est_total = _estimate_timeline_duration(scene_audios)

        if est_total < TARGET_IDEAL_DURATION_SEC - 1.0:
            rem_deficit = (TARGET_IDEAL_DURATION_SEC - 1.0) - est_total
            extra_per_scene = min(max(rem_deficit / len(story_scenes), 0.0), 1.35)
            if extra_per_scene > 0:
                for item in story_scenes:
                    item.scene_duration += extra_per_scene
                est_total = _estimate_timeline_duration(scene_audios)
                logger.info(
                    "Added %.2fs gentle pause across scenes 2-%d (keeping hook crisp); adjusted duration: %.2fs",
                    extra_per_scene,
                    len(scene_audios),
                    est_total,
                )

    return scene_audios


def generate_episode_audio(
    script: EpisodeScript,
    output_dir: Path,
    dry_run: bool = False,
) -> tuple[list[SceneAudioResult], Path]:
    """Synchronous entrypoint: synthesize audio, enforce 42-47s guardrail, and write SRT."""
    ffmpeg_bin = resolve_ffmpeg_binary()
    scene_audios = asyncio.run(
        _generate_episode_audio_async(script, output_dir, dry_run=dry_run)
    )
    scene_audios = _enforce_duration_guardrail(scene_audios, ffmpeg_bin=ffmpeg_bin)

    offsets, _ = _estimate_scene_offsets(scene_audios)

    srt_path = output_dir / "subtitles.srt"
    write_synchronized_srt(scene_audios, offsets, srt_path)
    return scene_audios, srt_path


AUDITION_SCENE_GAP_MS = 35
AUDITION_LEAD_FILTER = SILENCE_LEAD_FILTER
AUDITION_TRAIL_FILTER = SILENCE_TRAIL_FILTER


@dataclass(frozen=True)
class AuditionPreset:
    """Configuration for a single voice audition variation."""

    filename: str
    tts_provider: str
    voice: str
    rate: str
    pitch: str
    eq_filter: str
    parler_desc: str = ""


@dataclass
class AuditionResult:
    """Rendered voice audition artifact metadata for side-by-side comparison."""

    filename: str
    output_path: Path
    tts_provider: str
    voice: str
    rate: str
    pitch: str
    duration_sec: float
    engine_used: str


AUDITION_PRESETS: tuple[AuditionPreset, ...] = (
    AuditionPreset(
        filename="01_madhur_natural_warm.mp3",
        tts_provider="edge",
        voice="hi-IN-MadhurNeural",
        rate="-2%",
        pitch="-6Hz",
        eq_filter=(
            "highpass=f=70,"
            "equalizer=f=150:width_type=o:width=1.2:g=3.0,"
            "equalizer=f=2800:width_type=o:width=1.4:g=1.8,"
            "acompressor=threshold=-20dB:ratio=2.3:attack=15:release=130,"
            "loudnorm=I=-16:TP=-1.5:LRA=9"
        ),
    ),
    AuditionPreset(
        filename="02_madhur_deep_katha.mp3",
        tts_provider="edge",
        voice="hi-IN-MadhurNeural",
        rate="-5%",
        pitch="-11Hz",
        eq_filter=(
            "highpass=f=65,"
            "equalizer=f=140:width_type=o:width=1.2:g=4.2,"
            "equalizer=f=2800:width_type=o:width=1.4:g=1.8,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=140,"
            "loudnorm=I=-16:TP=-1.5:LRA=9"
        ),
    ),
    AuditionPreset(
        filename="03_madhur_temple_reverb.mp3",
        tts_provider="edge",
        voice="hi-IN-MadhurNeural",
        rate="-7%",
        pitch="-13Hz",
        eq_filter=(
            "highpass=f=65,"
            "equalizer=f=150:width_type=o:width=1.2:g=4.0,"
            "equalizer=f=2800:width_type=o:width=1.4:g=1.6,"
            "aecho=0.8:0.88:24:0.14,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=140,"
            "loudnorm=I=-16:TP=-1.5:LRA=9"
        ),
    ),
    AuditionPreset(
        filename="04_madhur_crisp_energetic.mp3",
        tts_provider="edge",
        voice="hi-IN-MadhurNeural",
        rate="+1%",
        pitch="-3Hz",
        eq_filter=(
            "highpass=f=75,"
            "equalizer=f=180:width_type=o:width=1.2:g=2.5,"
            "equalizer=f=3200:width_type=o:width=1.4:g=2.2,"
            "acompressor=threshold=-19dB:ratio=2.4:attack=12:release=120,"
            "loudnorm=I=-16:TP=-1.5:LRA=9"
        ),
    ),
    AuditionPreset(
        filename="05_swara_warm_storyteller.mp3",
        tts_provider="edge",
        voice="hi-IN-SwaraNeural",
        rate="+0%",
        pitch="-2Hz",
        eq_filter=SWARA_WARM_EQ_FILTER,
    ),
    AuditionPreset(
        filename="06_ai4bharat_parler_natural.mp3",
        tts_provider="ai4bharat",
        voice="hi-IN-MadhurNeural",
        rate="-4%",
        pitch="-8Hz",
        parler_desc=(
            "Rohit speaks in a deep, warm, expressive Indian male storyteller voice "
            "with smooth conversational pacing and studio clarity."
        ),
        eq_filter=(
            "highpass=f=68,"
            "equalizer=f=150:width_type=o:width=1.2:g=3.5,"
            "equalizer=f=2800:width_type=o:width=1.4:g=1.8,"
            "acompressor=threshold=-20dB:ratio=2.4:attack=15:release=135,"
            "loudnorm=I=-16:TP=-1.5:LRA=9"
        ),
    ),
)


def _trim_audition_scene_wav(
    raw_path: Path,
    trimmed_wav_path: Path,
    ffmpeg_bin: str,
) -> Path:
    """Aggressively trim leading/trailing dead air to 24 kHz mono WAV for seamless flow."""
    trimmed_wav_path.parent.mkdir(parents=True, exist_ok=True)
    orig_dur = probe_audio_duration(raw_path, ffmpeg_bin=ffmpeg_bin)
    min_ok_dur = max(orig_dur * 0.25, 0.20)
    tmp_path = trimmed_wav_path.with_name(f"{trimmed_wav_path.stem}_aggr.wav")

    try:
        proc = _run_ffmpeg_audio(
            [
                "-y",
                "-i",
                str(raw_path),
                "-af",
                SILENCE_TIGHT_FILTER,
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-c:a",
                "pcm_s16le",
                str(tmp_path),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        ok = False
        if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 512:
            if probe_audio_duration(tmp_path, ffmpeg_bin=ffmpeg_bin) >= min_ok_dur:
                ok = True

        if ok:
            tmp_path.replace(trimmed_wav_path)
            if raw_path.resolve() != trimmed_wav_path.resolve():
                raw_path.unlink(missing_ok=True)
            return trimmed_wav_path

        # Fall back cleanly to softer dead-air trimming if aggressive gate over-trimmed
        tmp_path.unlink(missing_ok=True)
        out_path, _, _ = _trim_chunk_for_stitching(
            raw_path=raw_path,
            chunk_wav_path=trimmed_wav_path,
            ffmpeg_bin=ffmpeg_bin,
            preserve_word_sync=False,
        )
        return out_path
    finally:
        tmp_path.unlink(missing_ok=True)


async def _render_single_audition_preset_async(
    preset: AuditionPreset,
    script: EpisodeScript,
    out_dir: Path,
    hf_token: str,
    ffmpeg_bin: str,
    session_state: _ProviderSessionState,
    dry_run: bool = False,
) -> AuditionResult:
    """Synthesize all scenes for one vocal preset, join with 90ms gaps, and master to MP3."""
    work_dir = out_dir / "_tmp" / Path(preset.filename).stem
    work_dir.mkdir(parents=True, exist_ok=True)
    cleanup_paths: list[Path] = []
    scene_wavs: list[Path] = []
    used_engines: list[str] = []

    try:
        for scene in script.scenes:
            raw_base = work_dir / f"s{scene.scene_id:02d}_raw"
            trimmed_wav = work_dir / f"s{scene.scene_id:02d}_trim.wav"
            cleanup_paths.append(trimmed_wav)
            raw_path: Path | None = None
            engine_tag = ""

            if preset.tts_provider == "ai4bharat":
                if hf_token and session_state.parler_remote_usable:
                    parler_path, usable = await asyncio.to_thread(
                        _synthesize_parler_hf_api,
                        scene.narration_text,
                        preset.parler_desc,
                        raw_base,
                        hf_token,
                    )
                    session_state.parler_remote_usable = usable
                    if usable and parler_path.is_file():
                        raw_path = parler_path
                        engine_tag = "ai4bharat/indic-parler-tts (HF API)"
                if raw_path is None:
                    try:
                        raw_path = await asyncio.to_thread(
                            _synthesize_parler_local,
                            scene.narration_text,
                            preset.parler_desc,
                            raw_base.with_suffix(".wav"),
                        )
                        engine_tag = "ai4bharat/indic-parler-tts (local)"
                    except Exception:
                        raw_path = None

            if raw_path is None:
                if preset.tts_provider == "ai4bharat" and scene.scene_id == 1:
                    logger.info(
                        "[%s] ai4bharat/indic-parler-tts unavailable (%s); falling back cleanly to Edge-TTS (%s rate=%s pitch=%s).",
                        preset.filename,
                        "HF_TOKEN missing" if not hf_token else "HF API unsupported/rate-limited",
                        preset.voice,
                        preset.rate,
                        preset.pitch,
                    )
                edge_raw, _, edge_err = await _synthesize_with_edge_cascade(
                    text=scene.narration_text,
                    raw_mp3_path=raw_base.with_suffix(".mp3"),
                    voice=preset.voice,
                    rate=preset.rate,
                    pitch=preset.pitch,
                    max_retries=3,
                    dry_run=dry_run,
                    session_state=session_state,
                )
                if edge_raw is not None:
                    raw_path = edge_raw
                    engine_tag = (
                        f"edge-tts fallback ({preset.voice})"
                        if preset.tts_provider == "ai4bharat"
                        else f"edge-tts ({preset.voice})"
                    )
                else:
                    if os.getenv("TTS_OFFLINE_FALLBACK", "true").strip().lower() != "true" and not dry_run:
                        raise RuntimeError(
                            f"Audition synthesis failed for {preset.filename} scene {scene.scene_id}: "
                            f"{redact_secrets(edge_err)}"
                        )
                    raw_path = _generate_offline_dry_run_audio(
                        scene.narration_text,
                        raw_base.with_suffix(".wav"),
                    )
                    engine_tag = "offline-synthetic fallback"

            cleanup_paths.append(raw_path)
            trimmed = await asyncio.to_thread(
                _trim_audition_scene_wav,
                raw_path,
                trimmed_wav,
                ffmpeg_bin,
            )
            scene_wavs.append(trimmed)
            if engine_tag and engine_tag not in used_engines:
                used_engines.append(engine_tag)

        # Stitch scenes smoothly with tight 90ms inter-scene transitions
        stitched_wav = work_dir / "stitched.wav"
        cleanup_paths.append(stitched_wav)
        gap_frames = b"\x00\x00" * int(round(TARGET_SAMPLE_RATE * (AUDITION_SCENE_GAP_MS / 1000.0)))
        pcm_blocks: list[bytes] = []
        for idx, wav_file in enumerate(scene_wavs):
            with wave.open(str(wav_file), "rb") as wf:
                pcm_blocks.append(wf.readframes(wf.getnframes()))
            if idx < len(scene_wavs) - 1:
                pcm_blocks.append(gap_frames)

        with wave.open(str(stitched_wav), "wb") as out_wf:
            out_wf.setnchannels(TARGET_CHANNELS)
            out_wf.setsampwidth(2)
            out_wf.setframerate(TARGET_SAMPLE_RATE)
            out_wf.writeframes(b"".join(pcm_blocks))

        out_mp3 = out_dir / preset.filename
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        proc = await asyncio.to_thread(
            _run_ffmpeg_audio,
            [
                "-y",
                "-i",
                str(stitched_wav),
                "-af",
                preset.eq_filter,
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(out_mp3),
            ],
            ffmpeg_bin,
        )
        if proc.returncode != 0 or not out_mp3.is_file() or out_mp3.stat().st_size <= 2048:
            tail = "\n".join((proc.stderr or "").splitlines()[-15:])
            raise RuntimeError(f"FFmpeg MP3 mastering failed for {preset.filename}: {tail}")

        duration_sec = probe_audio_duration(out_mp3, ffmpeg_bin=ffmpeg_bin)
        engine_desc = " + ".join(used_engines) if used_engines else "unknown"
        resolved_provider = (
            "ai4bharat"
            if any("ai4bharat/indic-parler-tts" in e for e in used_engines)
            else ("offline-synthetic" if "offline-synthetic" in engine_desc else "edge")
        )
        logger.info(
            "Audition rendered: %s | engine=%s | rate=%s pitch=%s | dur=%.2fs",
            preset.filename,
            engine_desc,
            preset.rate,
            preset.pitch,
            duration_sec,
        )
        return AuditionResult(
            filename=preset.filename,
            output_path=out_mp3,
            tts_provider=resolved_provider,
            voice=preset.voice,
            rate=preset.rate,
            pitch=preset.pitch,
            duration_sec=duration_sec,
            engine_used=engine_desc,
        )
    finally:
        for p in cleanup_paths:
            p.unlink(missing_ok=True)
        shutil.rmtree(work_dir, ignore_errors=True)


async def _generate_audio_auditions_async(
    script: EpisodeScript,
    out_dir: Path,
    dry_run: bool = False,
) -> list[AuditionResult]:
    """Generate all 6 vocal audition MP3 variations cleanly into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_ffmpeg_binary()
    hf_token = os.getenv("HF_TOKEN", "").strip()
    session_state = _ProviderSessionState()
    results: list[AuditionResult] = []

    try:
        for preset in AUDITION_PRESETS:
            res = await _render_single_audition_preset_async(
                preset=preset,
                script=script,
                out_dir=out_dir,
                hf_token=hf_token,
                ffmpeg_bin=ffmpeg_bin,
                session_state=session_state,
                dry_run=dry_run,
            )
            results.append(res)
    finally:
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)

    return results


def generate_audio_auditions(
    script: EpisodeScript,
    out_dir: Path,
    dry_run: bool = False,
) -> list[AuditionResult]:
    """Synchronously generate 6 full-episode vocal audition MP3 presets into out_dir."""
    return asyncio.run(
        _generate_audio_auditions_async(script=script, out_dir=out_dir, dry_run=dry_run)
    )
