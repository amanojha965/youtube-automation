"""FFmpeg video assembly pipeline: choreographed Ken Burns, 0.25s crossfades, BGM/SFX ducking, and OFL captions."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
from pathlib import Path

from src.audio_sfx import (
    AUDIO_SAMPLE_RATE,
    build_transition_sfx_cues,
    resolve_or_generate_bgm,
)
from src.story_generator import EpisodeScript
from src.voice_generator import (
    SceneAudioResult,
    resolve_ffmpeg_binary,
    write_synchronized_srt,
)

logger = logging.getLogger(__name__)

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 30

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"

CAMERA_CHOREOGRAPHY_CYCLE = [
    "zoom_in",
    "pan_right",
    "tilt_up",
    "zoom_out",
    "pan_left",
    "tilt_down",
]


def _resolve_subtitle_font(fonts_dir: Path) -> tuple[str, str | None]:
    """Resolve bundled OFL Noto font family or safe Linux/Windows system fallback."""
    explicit = os.getenv("SUBTITLE_FONT", "").strip()
    lang = os.getenv("LANGUAGE", "hi").strip().lower()
    is_hi = lang in ("hi", "hindi")
    is_windows = platform.system().lower() == "windows"

    bundled_deva = (fonts_dir / "NotoSansDevanagari-Bold.ttf").is_file()
    bundled_latin = (fonts_dir / "NotoSans-Bold.ttf").is_file()
    if fonts_dir.is_dir() and ((is_hi and bundled_deva) or (not is_hi and bundled_latin)):
        default_family = "Noto Sans Devanagari" if is_hi else "Noto Sans"
        return explicit or default_family, fonts_dir.resolve().as_posix()

    if is_windows:
        fallback_family = "Nirmala UI" if is_hi else "Arial"
    else:
        fallback_family = "Noto Sans Devanagari" if is_hi else "DejaVu Sans"
    return explicit or fallback_family, None


def _validate_media_inputs(
    image_paths: list[Path],
    scene_audios: list[SceneAudioResult],
) -> None:
    """Verify every scene image and audio clip exists and is non-empty before FFmpeg."""
    for idx, img_path in enumerate(image_paths, start=1):
        if not img_path.is_file() or img_path.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Missing or empty scene {idx} image file before FFmpeg: {img_path}"
            )
    for item in scene_audios:
        if not item.audio_path.is_file() or item.audio_path.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Missing or empty scene {item.scene_id} audio file before FFmpeg: {item.audio_path}"
            )


def _choreograph_motions(script: EpisodeScript) -> list[str]:
    """Ensure Scene 1 opens with energetic zoom_in and alternating subsequent motions."""
    chosen: list[str] = []
    for idx, scene in enumerate(script.scenes):
        if idx == 0:
            chosen.append("zoom_in")
            continue
        candidate = scene.camera_motion or CAMERA_CHOREOGRAPHY_CYCLE[idx % len(CAMERA_CHOREOGRAPHY_CYCLE)]
        if chosen and candidate == chosen[-1]:
            # Pick next distinct motion in choreography cycle
            start_pos = (
                CAMERA_CHOREOGRAPHY_CYCLE.index(candidate) + 1
                if candidate in CAMERA_CHOREOGRAPHY_CYCLE
                else idx
            )
            candidate = CAMERA_CHOREOGRAPHY_CYCLE[start_pos % len(CAMERA_CHOREOGRAPHY_CYCLE)]
        chosen.append(candidate)
    return chosen


def _build_zoompan_filter(motion: str, total_frames: int, is_hook: bool = False) -> str:
    """Construct smooth 2x-oversampled zoompan filter, with 1.00->1.12 hook zoom on Scene 1."""
    n = max(total_frames - 1, 1)
    pre = (
        f"scale={VIDEO_WIDTH * 2}:{VIDEO_HEIGHT * 2}:force_original_aspect_ratio=increase,"
        f"crop={VIDEO_WIDTH * 2}:{VIDEO_HEIGHT * 2},setsar=1"
    )

    if is_hook:
        zp = (
            f"zoompan=z='1.0+0.12*(on/{n})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}"
        )
    elif motion == "zoom_out":
        zp = (
            f"zoompan=z='1.14-0.14*(on/{n})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}"
        )
    elif motion == "pan_left":
        zp = (
            f"zoompan=z='1.14':"
            f"x='(iw-iw/zoom)*(1-on/{n})':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}"
        )
    elif motion == "pan_right":
        zp = (
            f"zoompan=z='1.14':"
            f"x='(iw-iw/zoom)*(on/{n})':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}"
        )
    elif motion == "tilt_up":
        zp = (
            f"zoompan=z='1.14':"
            f"x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(1-on/{n})':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}"
        )
    elif motion == "tilt_down":
        zp = (
            f"zoompan=z='1.14':"
            f"x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(on/{n})':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}"
        )
    else:  # zoom_in
        zp = (
            f"zoompan=z='1.0+0.14*(on/{n})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}"
        )

    return f"{pre},{zp},format=yuv420p"


def _run_ffmpeg(cmd: list[str], cwd: Path | None = None, step_name: str = "ffmpeg") -> None:
    """Execute an FFmpeg command and surface rich stderr on failure."""
    logger.debug("Running %s: %s", step_name, " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").splitlines()[-25:])
        raise RuntimeError(f"FFmpeg failed during '{step_name}' (exit {proc.returncode}):\n{tail}")


def _render_scene_clips(
    ffmpeg_bin: str,
    script: EpisodeScript,
    image_paths: list[Path],
    scene_audios: list[SceneAudioResult],
    clips_dir: Path,
    crossfade_sec: float,
) -> tuple[list[Path], list[float], float]:
    """Render individual choreographed Ken Burns scene clips at exact frame counts."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    fade_frames = int(round(crossfade_sec * VIDEO_FPS)) if crossfade_sec > 0 else 0
    fade_dur = fade_frames / VIDEO_FPS
    motions = _choreograph_motions(script)

    clip_paths: list[Path] = []
    clip_durations: list[float] = []

    for idx, (scene, img_path, audio_info, motion) in enumerate(
        zip(script.scenes, image_paths, scene_audios, motions)
    ):
        min_dur = max(audio_info.scene_duration, fade_dur + 0.5)
        n_frames = max(int(round(min_dur * VIDEO_FPS)), fade_frames + 15)
        actual_dur = n_frames / VIDEO_FPS

        is_hook = idx == 0 or scene.scene_id == 1
        clip_path = clips_dir / f"scene_{scene.scene_id:02d}.mp4"
        vf = _build_zoompan_filter(motion, n_frames, is_hook=is_hook)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(img_path.resolve()),
            "-vf",
            vf,
            "-t",
            f"{actual_dur:.6f}",
            "-r",
            str(VIDEO_FPS),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(clip_path),
        ]
        step_label = "scene_01_hook_zoom_in" if is_hook else f"scene_{scene.scene_id:02d}_{motion}"
        _run_ffmpeg(cmd, step_name=step_label)
        clip_paths.append(clip_path)
        clip_durations.append(actual_dur)
        logger.info(
            "Rendered scene %02d clip (%s, %d frames, %.2fs).",
            scene.scene_id,
            "hook_zoom_in" if is_hook else motion,
            n_frames,
            actual_dur,
        )

    start_offsets: list[float] = []
    cursor = 0.0
    for idx, dur in enumerate(clip_durations):
        start_offsets.append(cursor)
        if idx < len(clip_durations) - 1:
            cursor += dur - fade_dur
        else:
            cursor += dur

    total_duration = cursor
    return clip_paths, start_offsets, total_duration


def _format_fontsdir_option(fonts_dir: Path, work_dir: Path) -> str:
    """Format fontsdir filter option safely across same-drive and cross-drive Windows paths."""
    if not fonts_dir.is_dir():
        return ""
    try:
        rel = os.path.relpath(fonts_dir, work_dir).replace("\\", "/")
        return f":fontsdir='{rel}'"
    except ValueError:
        escaped = fonts_dir.resolve().as_posix().replace(":", "\\:")
        return f":fontsdir='{escaped}'"


def compose_episode_video(
    script: EpisodeScript,
    image_paths: list[Path],
    scene_audios: list[SceneAudioResult],
    work_dir: Path,
    final_output_path: Path,
    bgm_dir: Path | None = None,
) -> Path:
    """Assemble scene clips, 0.25s crossfades, mood BGM/SFX ducking, and OFL captions."""
    if not (len(script.scenes) == len(image_paths) == len(scene_audios)):
        raise ValueError(
            "Mismatch between scenes, images, and audio clips: "
            f"{len(script.scenes)} / {len(image_paths)} / {len(scene_audios)}"
        )

    _validate_media_inputs(image_paths, scene_audios)
    ffmpeg_bin = resolve_ffmpeg_binary()
    raw_fade = max(float(os.getenv("SCENE_CROSSFADE_SEC", "0.13")), 0.0)
    # Cap crossfade <= 0.133s (4 frames) so 0.15s inter-scene padding never overlaps speech
    crossfade_sec = min(raw_fade, 0.1333) if len(script.scenes) > 1 else 0.0

    clips_dir = work_dir / "clips"
    clip_paths, start_offsets, total_duration = _render_scene_clips(
        ffmpeg_bin=ffmpeg_bin,
        script=script,
        image_paths=image_paths,
        scene_audios=scene_audios,
        clips_dir=clips_dir,
        crossfade_sec=crossfade_sec,
    )
    if total_duration > 47.0:
        logger.warning(
            "Clamping final timeline duration %.2fs -> 47.00s hard Shorts ceiling.",
            total_duration,
        )
        total_duration = 47.0

    srt_path = work_dir / "subtitles.srt"
    write_synchronized_srt(scene_audios, start_offsets, srt_path)

    fade_frames = int(round(crossfade_sec * VIDEO_FPS)) if crossfade_sec > 0 else 0
    fade_dur = fade_frames / VIDEO_FPS

    bgm_folder = bgm_dir or (PROJECT_ROOT / "assets" / "bgm")
    bgm_path = resolve_or_generate_bgm(
        bgm_dir=bgm_folder,
        mood=script.bgm_mood,
        duration_sec=total_duration,
        work_dir=work_dir,
        ffmpeg_bin=ffmpeg_bin,
    )
    sfx_cues = build_transition_sfx_cues(
        script=script,
        start_offsets=start_offsets,
        work_dir=work_dir,
        ffmpeg_bin=ffmpeg_bin,
    )

    # Inputs: N video clips, N speech tracks, 1 BGM track, M SFX cues
    cmd: list[str] = [ffmpeg_bin, "-y"]
    n_scenes = len(clip_paths)

    for clip in clip_paths:
        cmd.extend(["-i", str(clip.resolve())])
    for audio in scene_audios:
        cmd.extend(["-i", str(audio.audio_path.resolve())])
    cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path.resolve())])
    for cue in sfx_cues:
        cmd.extend(["-i", str(cue.sfx_path.resolve())])

    filter_parts: list[str] = []

    # 1. Video concatenation / crossfades
    if n_scenes == 1:
        v_chain_label = "0:v"
    elif fade_dur > 0:
        prev_label = "0:v"
        for idx in range(1, n_scenes):
            out_label = f"vx{idx}"
            offset = start_offsets[idx]
            filter_parts.append(
                f"[{prev_label}][{idx}:v]xfade=transition=fade:"
                f"duration={fade_dur:.6f}:offset={offset:.6f}[{out_label}]"
            )
            prev_label = out_label
        v_chain_label = prev_label
    else:
        concat_inputs = "".join(f"[{i}:v]" for i in range(n_scenes))
        filter_parts.append(f"{concat_inputs}concat=n={n_scenes}:v=1:a=0[vconcat]")
        v_chain_label = "vconcat"

    # 2. Burn centered lower-third subtitles using bundled SIL OFL fonts
    font_name, fonts_dir_str = _resolve_subtitle_font(BUNDLED_FONTS_DIR)
    srt_rel = srt_path.name
    fonts_opt = _format_fontsdir_option(Path(fonts_dir_str), work_dir) if fonts_dir_str else ""

    force_style = (
        f"FontName={font_name},"
        "FontSize=15,"
        "Bold=1,"
        "PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,"
        "BackColour=&H96000000,"
        "BorderStyle=4,"
        "Outline=2,"
        "Shadow=0,"
        "Alignment=2,"
        "MarginL=24,"
        "MarginR=24,"
        "MarginV=52"
    )
    filter_parts.append(
        f"[{v_chain_label}]subtitles='{srt_rel}':charenc=UTF-8{fonts_opt}:"
        f"force_style='{force_style}'[vout]"
    )

    # 3. Speech timeline alignment
    delayed_speech: list[str] = []
    for idx, start_sec in enumerate(start_offsets):
        in_idx = n_scenes + idx
        delay_ms = max(int(round(start_sec * 1000)), 0)
        lbl = f"a{idx}"
        filter_parts.append(
            f"[{in_idx}:a]aformat=sample_fmts=fltp:sample_rates={AUDIO_SAMPLE_RATE}:"
            f"channel_layouts=stereo,adelay={delay_ms}|{delay_ms}[{lbl}]"
        )
        delayed_speech.append(f"[{lbl}]")

    if len(delayed_speech) == 1:
        filter_parts.append(
            f"{delayed_speech[0]}apad=whole_dur={total_duration:.6f},"
            f"atrim=0:{total_duration:.6f}[narr_bus]"
        )
    else:
        filter_parts.append(
            f"{''.join(delayed_speech)}amix=inputs={len(delayed_speech)}:"
            f"duration=longest:normalize=0,"
            f"apad=whole_dur={total_duration:.6f},"
            f"atrim=0:{total_duration:.6f}[narr_bus]"
        )

    # 4. Mood-matched / procedural BGM ducking underneath narration
    bgm_input_idx = 2 * n_scenes
    fade_out_start = max(total_duration - 1.5, 0.0)
    filter_parts.append("[narr_bus]asplit=2[narr_main][narr_sc]")
    filter_parts.append(
        f"[{bgm_input_idx}:a]aformat=sample_fmts=fltp:sample_rates={AUDIO_SAMPLE_RATE}:"
        f"channel_layouts=stereo,atrim=0:{total_duration:.6f},"
        f"volume=0.14,"
        f"afade=t=in:st=0:d=0.8,"
        f"afade=t=out:st={fade_out_start:.6f}:d=1.5[bgm_base]"
    )
    filter_parts.append(
        "[bgm_base][narr_sc]sidechaincompress="
        "threshold=0.02:ratio=4:attack=40:release=350[bgm_ducked]"
    )

    # 5. Subtle procedural whoosh / impact transition SFX
    mix_inputs = ["[narr_main]", "[bgm_ducked]"]
    sfx_start_idx = bgm_input_idx + 1
    for s_idx, cue in enumerate(sfx_cues):
        in_idx = sfx_start_idx + s_idx
        delay_ms = max(int(round(cue.start_sec * 1000)), 0)
        lbl = f"sfx{s_idx}"
        filter_parts.append(
            f"[{in_idx}:a]aformat=sample_fmts=fltp:sample_rates={AUDIO_SAMPLE_RATE}:"
            f"channel_layouts=stereo,adelay={delay_ms}|{delay_ms}[{lbl}]"
        )
        mix_inputs.append(f"[{lbl}]")

    filter_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0,"
        "alimiter=limit=0.95[aout]"
    )

    filter_complex = ";".join(filter_parts)
    final_output_path.parent.mkdir(parents=True, exist_ok=True)
    abs_output = final_output_path.resolve()

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-movflags",
            "+faststart",
            "-t",
            f"{total_duration:.6f}",
            str(abs_output),
        ]
    )

    logger.info(
        "Assembling final 1080x1920 video (%.2fs, %d scenes, mood=%s, font=%s)...",
        total_duration,
        n_scenes,
        script.bgm_mood,
        font_name,
    )
    _run_ffmpeg(cmd, cwd=work_dir, step_name="final_composition")

    if not abs_output.exists() or abs_output.stat().st_size < 10_000:
        raise RuntimeError(f"Final MP4 output missing or invalid: {abs_output}")

    logger.info(
        "Final video rendered: %s (%.2f MB)",
        abs_output,
        abs_output.stat().st_size / (1024 * 1024),
    )
    return abs_output
