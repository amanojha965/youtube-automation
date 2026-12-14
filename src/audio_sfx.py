"""100% copyright-free mood-matched BGM selector & FFmpeg procedural Tanpura/SFX synthesizer."""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.story_generator import EpisodeScript
from src.voice_generator import resolve_ffmpeg_binary

logger = logging.getLogger(__name__)

AUDIO_SAMPLE_RATE = 44100
SUPPORTED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}


@dataclass
class SfxCue:
    """Single placed audio transition cue on the episode timeline."""

    sfx_path: Path
    start_sec: float
    kind: str


def select_mood_bgm(bgm_dir: Path, mood: str) -> Path | None:
    """Select mood-matched royalty-free BGM from assets/bgm/ or return None."""
    explicit = os.getenv("BGM_FILE", "").strip()
    if explicit:
        candidate = Path(explicit)
        if candidate.is_file():
            return candidate
        logger.warning("Configured BGM_FILE does not exist: %s", explicit)

    if not bgm_dir.exists():
        return None

    normalized_mood = mood.strip().lower()
    mood_subdir = bgm_dir / normalized_mood
    if mood_subdir.is_dir():
        sub_tracks = sorted(
            p for p in mood_subdir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
        )
        if sub_tracks:
            return sub_tracks[0]

    all_tracks = sorted(
        p for p in bgm_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
    )
    if not all_tracks:
        return None

    for track in all_tracks:
        if normalized_mood in track.stem.lower():
            return track
    return all_tracks[0]


def _run_ffmpeg_audio(cmd: list[str], label: str) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").splitlines()[-20:])
        raise RuntimeError(f"FFmpeg audio synthesis failed ({label}):\n{tail}")


def synthesize_procedural_bgm(
    mood: str,
    duration_sec: float,
    out_path: Path,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Synthesize a clean copyright-free ambient Tanpura/drone bed using FFmpeg."""
    ff = ffmpeg_bin or resolve_ffmpeg_binary()
    dur = max(float(duration_sec), 5.0)
    normalized_mood = mood.strip().lower()

    if normalized_mood == "intense":
        # Deep dramatic D2/A2/D3/F3 tension drone with subtle 1.1Hz pulse
        expr = (
            "(0.24*sin(2*PI*73.42*t)+0.16*sin(2*PI*110.00*t)+"
            "0.14*sin(2*PI*146.83*t)+0.09*sin(2*PI*174.61*t))"
            "*(0.84+0.16*sin(2*PI*1.1*t))"
        )
        cutoff = 720
        noise_vol = 0.05
    elif normalized_mood == "calm":
        # Meditative Himalayan C3/G3/C4 harmonic pad with slow breathing LFO
        expr = (
            "(0.24*sin(2*PI*130.81*t)+0.16*sin(2*PI*196.00*t)+"
            "0.10*sin(2*PI*261.63*t))"
            "*(0.88+0.12*sin(2*PI*0.18*t))"
        )
        cutoff = 900
        noise_vol = 0.03
    else:
        # Warm classical D3/A3/D4 Tanpura-inspired devotional drone
        expr = (
            "0.22*sin(2*PI*146.83*t)+0.16*sin(2*PI*220.00*t)+"
            "0.12*sin(2*PI*293.66*t)+0.06*sin(2*PI*146.83*t*1.003)"
        )
        cutoff = 1100
        noise_vol = 0.035

    stereo_expr = f"{expr}|{expr}"
    filter_graph = (
        f"aevalsrc='{stereo_expr}':s={AUDIO_SAMPLE_RATE}:d={dur:.3f}[tone];"
        f"anoisesrc=color=pink:r={AUDIO_SAMPLE_RATE}:d={dur:.3f},"
        f"lowpass=f=380,volume={noise_vol:.3f},aformat=channel_layouts=stereo[air];"
        f"[tone][air]amix=inputs=2:duration=first:normalize=0,"
        f"lowpass=f={cutoff},volume=0.58[out]"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff,
        "-y",
        "-filter_complex",
        filter_graph,
        "-map",
        "[out]",
        "-c:a",
        "pcm_s16le",
        str(out_path.resolve()),
    ]
    _run_ffmpeg_audio(cmd, label=f"procedural_bgm_{normalized_mood}")
    logger.info(
        "Synthesized procedural %s Tanpura/ambient BGM (%.2fs): %s",
        normalized_mood,
        dur,
        out_path,
    )
    return out_path


def resolve_or_generate_bgm(
    bgm_dir: Path,
    mood: str,
    duration_sec: float,
    work_dir: Path,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Return mood-matched user MP3 if present, else synthesize procedural copyright-free BGM."""
    matched = select_mood_bgm(bgm_dir, mood)
    if matched:
        logger.info("Using royalty-free %s BGM track: %s", mood, matched)
        return matched

    logger.info(
        "No user BGM tracks in %s; synthesizing copyright-free %s ambient Tanpura drone.",
        bgm_dir,
        mood,
    )
    return synthesize_procedural_bgm(
        mood=mood,
        duration_sec=duration_sec,
        out_path=work_dir / f"bgm_procedural_{mood}.wav",
        ffmpeg_bin=ffmpeg_bin,
    )


def synthesize_transition_sfx(
    work_dir: Path,
    ffmpeg_bin: str | None = None,
) -> tuple[Path, Path, Path]:
    """Synthesize subtle stereo whoosh, dramatic impact, and sacred bell transition SFX."""
    ff = ffmpeg_bin or resolve_ffmpeg_binary()
    sfx_dir = work_dir / "sfx"
    sfx_dir.mkdir(parents=True, exist_ok=True)

    whoosh_path = sfx_dir / "whoosh.wav"
    impact_path = sfx_dir / "impact.wav"
    bell_path = sfx_dir / "bell.wav"

    whoosh_graph = (
        f"anoisesrc=color=pink:r={AUDIO_SAMPLE_RATE}:d=0.45,"
        "aformat=channel_layouts=stereo,"
        "bandpass=f=540:width_type=h:w=360,"
        "afade=t=in:st=0:d=0.16,"
        "afade=t=out:st=0.20:d=0.25,"
        "volume=0.22[out]"
    )
    _run_ffmpeg_audio(
        [ff, "-y", "-filter_complex", whoosh_graph, "-map", "[out]", "-c:a", "pcm_s16le", str(whoosh_path.resolve())],
        label="sfx_whoosh",
    )

    impact_expr = "0.65*sin(2*PI*(88-42*t)*t)*exp(-7.5*t)"
    impact_graph = (
        f"aevalsrc='{impact_expr}|{impact_expr}':s={AUDIO_SAMPLE_RATE}:d=0.60,"
        "lowpass=f=280,"
        "afade=t=out:st=0.38:d=0.22,"
        "volume=0.24[out]"
    )
    _run_ffmpeg_audio(
        [ff, "-y", "-filter_complex", impact_graph, "-map", "[out]", "-c:a", "pcm_s16le", str(impact_path.resolve())],
        label="sfx_impact",
    )

    # Warm temple ghanti chime (528 Hz + harmonic partials) for devotional hook lock
    bell_expr = (
        "(0.55*sin(2*PI*528*t)*exp(-3.4*t)+0.28*sin(2*PI*1056*t)*exp(-5.0*t)"
        "+0.12*sin(2*PI*1584*t)*exp(-6.5*t))"
    )
    bell_graph = (
        f"aevalsrc='{bell_expr}|{bell_expr}':s={AUDIO_SAMPLE_RATE}:d=0.90,"
        "lowpass=f=2600,"
        "afade=t=out:st=0.55:d=0.35,"
        "volume=0.15[out]"
    )
    _run_ffmpeg_audio(
        [ff, "-y", "-filter_complex", bell_graph, "-map", "[out]", "-c:a", "pcm_s16le", str(bell_path.resolve())],
        label="sfx_bell",
    )

    return whoosh_path, impact_path, bell_path


def build_transition_sfx_cues(
    script: EpisodeScript,
    start_offsets: list[float],
    work_dir: Path,
    ffmpeg_bin: str | None = None,
    max_cues: int = 5,
) -> list[SfxCue]:
    """Generate transition SFX with opening impact + guaranteed hook-to-story accent."""
    if not script.scenes or len(script.scenes) != len(start_offsets):
        return []

    whoosh_path, impact_path, bell_path = synthesize_transition_sfx(work_dir, ffmpeg_bin=ffmpeg_bin)
    cues: list[SfxCue] = []

    # Opening 0.0s hook impact to capture immediate scroll attention
    cues.append(SfxCue(sfx_path=impact_path, start_sec=0.0, kind="impact"))

    # Subtle bell/whoosh right at the ~3.0s transition from Scene 1 hook to main Katha story
    if len(script.scenes) > 1:
        hook_end_cue = max(start_offsets[1] - 0.12, 0.25)
        hook_sfx = bell_path if script.bgm_mood == "devotional" else whoosh_path
        cues.append(
            SfxCue(
                sfx_path=hook_sfx,
                start_sec=hook_end_cue,
                kind="bell" if script.bgm_mood == "devotional" else "whoosh",
            )
        )

    prev_mood = script.scenes[1].mood if len(script.scenes) > 1 else script.scenes[0].mood
    for idx in range(2, len(script.scenes)):
        if len(cues) >= max_cues:
            break
        scene = script.scenes[idx]
        mood_changed = scene.mood != prev_mood
        is_major_shift = scene.transition_sfx or mood_changed
        prev_mood = scene.mood

        if not is_major_shift:
            continue

        cue_time = max(start_offsets[idx] - 0.15, 0.0)
        if scene.mood == "intense" and scene.transition_sfx:
            cues.append(SfxCue(sfx_path=impact_path, start_sec=cue_time, kind="impact"))
        else:
            cues.append(SfxCue(sfx_path=whoosh_path, start_sec=cue_time, kind="whoosh"))

    logger.info("Prepared %d procedural transition SFX cues.", len(cues))
    return cues
