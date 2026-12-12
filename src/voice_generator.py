"""Edge-TTS voiceover generator and synchronized SRT subtitle builder."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import re
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import edge_tts

from src.security import redact_secrets
from src.story_generator import EpisodeScript

logger = logging.getLogger(__name__)

SCENE_PADDING_SECONDS = 0.15
TARGET_MIN_DURATION_SEC = 42.0
TARGET_IDEAL_DURATION_SEC = 45.0
TARGET_MAX_DURATION_SEC = 47.0

DEFAULT_VOICE_MAP = {
    "hi": "hi-IN-MadhurNeural",
    "hindi": "hi-IN-MadhurNeural",
    "en": "en-IN-PrabhatNeural",
    "english": "en-IN-PrabhatNeural",
    "hinglish": "en-IN-PrabhatNeural",
}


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


def resolve_tts_voice() -> str:
    """Resolve Edge-TTS voice from TTS_VOICE or LANGUAGE environment variables."""
    explicit = os.getenv("TTS_VOICE", "").strip()
    if explicit:
        return explicit
    lang = os.getenv("LANGUAGE", "hi").strip().lower()
    return DEFAULT_VOICE_MAP.get(lang, "hi-IN-MadhurNeural")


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
    # Prefer decoded progress timestamp (most accurate for VBR MP3)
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
    out_path: Path,
) -> list[tuple[float, float, str]]:
    """Synthesize speech with Edge-TTS and capture WordBoundary events when emitted."""
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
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
) -> Path:
    """Create a calm tanpura-like harmonic audio clip when Edge-TTS is offline in --dry-run."""
    word_count = max(len(narration_text.split()), 6)
    duration = min(max(word_count * 0.46, 3.8), 5.6)
    sample_rate = 24000
    total_samples = int(duration * sample_rate)

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)

        frames = bytearray()
        for i in range(total_samples):
            t = i / sample_rate
            # Gentle fade in/out envelope
            env = min(t / 0.15, 1.0, (duration - t) / 0.20)
            env = max(env, 0.0)
            # Soft sacred drone chord (Sa-Pa 196Hz + 294Hz) at subtle amplitude
            val = 0.14 * env * (
                0.65 * math.sin(2.0 * math.pi * 196.0 * t)
                + 0.35 * math.sin(2.0 * math.pi * 293.66 * t)
            )
            frames.extend(struct.pack("<h", int(val * 32767)))
        wf.writeframes(bytes(frames))
    return out_wav_path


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
    """Generate audio clips and relative subtitle cues for every scene."""
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    voice = resolve_tts_voice()
    rate = os.getenv("TTS_RATE", "+5%").strip() or "+5%"
    ffmpeg_bin = resolve_ffmpeg_binary()

    results: list[SceneAudioResult] = []
    offline_detected = False
    logger.info("Synthesizing scene audio with Edge-TTS voice=%s rate=%s", voice, rate)

    for scene in script.scenes:
        mp3_path = audio_dir / f"scene_{scene.scene_id:02d}.mp3"
        word_events: list[tuple[float, float, str]] = []
        audio_path = mp3_path

        if dry_run and offline_detected:
            wav_path = audio_dir / f"scene_{scene.scene_id:02d}.wav"
            audio_path = _generate_offline_dry_run_audio(scene.narration_text, wav_path)
            last_error = None
        else:
            last_error = None
            attempts = max_retries
            fallback_voice = (
                "hi-IN-SwaraNeural"
                if voice.startswith("hi-")
                else ("en-IN-NeerjaNeural" if voice.startswith("en-") else voice)
            )
            for attempt in range(1, attempts + 1):
                active_voice = fallback_voice if (attempt == attempts and fallback_voice != voice) else voice
                try:
                    word_events = await _synthesize_scene_edge_tts(
                        text=scene.narration_text,
                        voice=active_voice,
                        rate=rate,
                        out_path=mp3_path,
                    )
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "Scene %d Edge-TTS (%s) attempt %d/%d failed: %s",
                        scene.scene_id,
                        active_voice,
                        attempt,
                        attempts,
                        redact_secrets(exc),
                    )
                    msg = str(exc).lower()
                    if dry_run and ("getaddrinfo" in msg or "cannot connect to host" in msg):
                        offline_detected = True
                        break
                    if attempt < attempts:
                        await asyncio.sleep((2 ** attempt) + random.uniform(0.2, 1.3))

        if last_error is not None:
            allow_fallback = dry_run or os.getenv("TTS_OFFLINE_FALLBACK", "true").strip().lower() == "true"
            if allow_fallback:
                logger.warning(
                    "Scene %d falling back to synthesized local audio after Edge-TTS failure (%s).",
                    scene.scene_id,
                    redact_secrets(last_error),
                )
                wav_path = audio_dir / f"scene_{scene.scene_id:02d}.wav"
                audio_path = _generate_offline_dry_run_audio(scene.narration_text, wav_path)
                word_events = []
            else:
                raise RuntimeError(
                    f"Edge-TTS failed for scene {scene.scene_id}: {redact_secrets(last_error)}"
                ) from last_error

        audio_dur = probe_audio_duration(audio_path, ffmpeg_bin=ffmpeg_bin)
        scene_dur = audio_dur + SCENE_PADDING_SECONDS

        if word_events:
            # Clamp word timestamps strictly inside actual audio_dur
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
            "Scene %02d audio: %.2fs (+%.2fs pad = %.2fs, %d cues)",
            scene.scene_id,
            audio_dur,
            SCENE_PADDING_SECONDS,
            scene_dur,
            len(cues),
        )

    return results


def _estimate_timeline_duration(
    scene_audios: list[SceneAudioResult],
    fps: int = 30,
) -> float:
    """Estimate exact frame-aligned video timeline duration matching video_composer."""
    if not scene_audios:
        return 0.0
    raw_fade = max(float(os.getenv("SCENE_CROSSFADE_SEC", "0.13")), 0.0)
    effective_fade = min(raw_fade, 0.1333) if len(scene_audios) > 1 else 0.0
    fade_frames = int(round(effective_fade * fps)) if effective_fade > 0 else 0
    fade_dur = fade_frames / fps

    total = 0.0
    for idx, item in enumerate(scene_audios):
        min_dur = max(item.scene_duration, fade_dur + 0.5)
        n_frames = max(int(round(min_dur * fps)), fade_frames + 15)
        actual_dur = n_frames / fps
        total += actual_dur - (fade_dur if idx < len(scene_audios) - 1 else 0.0)
    return total


def _apply_atempo_to_clip(
    audio_path: Path,
    tempo_factor: float,
    ffmpeg_bin: str,
) -> float:
    """Adjust clip playback speed cleanly using FFmpeg atempo and return new duration."""
    tmp_path = audio_path.with_name(f"{audio_path.stem}_tempo{audio_path.suffix}")
    codec_args = (
        ["-c:a", "pcm_s16le"]
        if audio_path.suffix.lower() == ".wav"
        else ["-c:a", "libmp3lame", "-b:a", "128k"]
    )
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(audio_path),
            "-af",
            f"atempo={tempo_factor:.5f}",
            *codec_args,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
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
        ["-c:a", "pcm_s16le"]
        if audio_path.suffix.lower() == ".wav"
        else ["-c:a", "libmp3lame", "-b:a", "128k"]
    )
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(audio_path),
            "-af",
            "areverse,silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,areverse",
            *codec_args,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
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
        # Step 1: Trim silent audio tails first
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
        # Step 2: Apply gentle uniform FFmpeg atempo targeting ~45.0s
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
        # Gently widen scene breathing pauses so short scripts remain in 42-47s Shorts range
        deficit = (TARGET_IDEAL_DURATION_SEC - 1.0) - est_total
        extra_per_scene = min(max(deficit / len(scene_audios), 0.0), 0.65)
        if extra_per_scene > 0:
            for item in scene_audios:
                item.scene_duration += extra_per_scene
            est_total = _estimate_timeline_duration(scene_audios)
            logger.info(
                "Added %.2fs gentle pause per scene; adjusted duration: %.2fs",
                extra_per_scene,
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

    offsets: list[float] = []
    cursor = 0.0
    for item in scene_audios:
        offsets.append(cursor)
        cursor += item.scene_duration

    srt_path = output_dir / "subtitles.srt"
    write_synchronized_srt(scene_audios, offsets, srt_path)
    return scene_audios, srt_path
