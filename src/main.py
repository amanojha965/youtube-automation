"""Master orchestrator for 365-day automated Hindu Mythology 3D Cartoon Shorts pipeline."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from src.image_generator import generate_scene_images
from src.security import SecretMaskingFilter, redact_secrets
from src.story_generator import (
    EpisodeScript,
    advance_episodes_state,
    generate_episode_script,
    save_json,
)
from src.thumbnail_generator import generate_thumbnail
from src.video_composer import compose_episode_video
from src.voice_generator import generate_audio_auditions, generate_episode_audio
from src.youtube_uploader import YouTubeRecoverableUploadError, upload_video

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
OUTPUT_ROOT = PROJECT_ROOT / "output"
BGM_DIR = PROJECT_ROOT / "assets" / "bgm"


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.addFilter(SecretMaskingFilter())
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[stream_handler],
        force=True,
    )
    logging.getLogger().addFilter(SecretMaskingFilter())
    # Prevent verbose HTTP client logs from printing raw headers/query strings
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated 365-day Hindu Mythology 3D Cartoon YouTube Shorts pipeline."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run full local pipeline (script, images, voiceover, BGM/SFX, subtitles, "
            "FFmpeg MP4, thumbnail) without uploading to YouTube or advancing episodes_state.json."
        ),
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Render final video, metadata, and thumbnail locally without uploading to YouTube.",
    )
    parser.add_argument(
        "--audio-audition",
        action="store_true",
        help=(
            "Generate only one script + 6 full-episode Hindi vocal audition MP3s into "
            "output/audio_finalize/ (skips images, video, thumbnail, upload, and state updates)."
        ),
    )
    parser.add_argument(
        "--language",
        choices=["hi", "en", "hinglish"],
        default=None,
        help="Override LANGUAGE environment variable for narration and captions.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging (including full FFmpeg command lines).",
    )
    return parser.parse_args(argv)


def _write_metadata_bundle(script: EpisodeScript, out_path: Path) -> Path:
    """Persist clean upload-ready metadata.json alongside final MP4 and thumbnail."""
    metadata = {
        "episode_number": script.episode_number,
        "series_name": script.series_name,
        "arc_name": script.arc_name,
        "bgm_mood": script.bgm_mood,
        "viral_title": script.viral_title,
        "seo_description": script.seo_description,
        "tags": script.tags,
        "thumbnail_overlay_text": script.thumbnail_overlay_text,
        "thumbnail_question": script.thumbnail_question,
        "thumbnail_subhook": script.thumbnail_subhook,
        "episode_summary": script.episode_summary,
        "cliffhanger_hook": script.cliffhanger_hook,
    }
    save_json(out_path, metadata)
    return out_path


def _archive_recoverable_bundle(
    script: EpisodeScript,
    video_path: Path,
    thumbnail_path: Path,
    metadata_path: Path,
    script_path: Path,
    reason: str,
) -> Path:
    """Archive rendered episode assets so quota/transient errors preserve story continuity."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bundle_dir = OUTPUT_ROOT / "pending_retry" / f"ep_{script.episode_number:03d}_{stamp}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    allowed_names = {"final_episode.mp4", "thumbnail.jpg", "metadata.json", "script.json"}
    for src_file in (video_path, thumbnail_path, metadata_path, script_path):
        if src_file.is_file() and src_file.name in allowed_names:
            shutil.copy2(src_file, bundle_dir / src_file.name)

    safe_reason = redact_secrets(reason)
    (bundle_dir / "failure_reason.txt").write_text(f"{safe_reason}\n", encoding="utf-8")

    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if summary_file:
        with Path(summary_file).open("a", encoding="utf-8") as fh:
            fh.write(
                f"### Deferred Upload (Quota/Transient Protection)\n"
                f"- Episode: **{script.episode_number}** (`{script.series_name} - {script.arc_name}`)\n"
                f"- Reason: `{safe_reason}`\n"
                f"- Archived bundle: `{bundle_dir}` (30-day artifact retention)\n"
                f"- State unchanged: next run will automatically retry Episode {script.episode_number}.\n"
            )
    return bundle_dir


def _run_audio_audition(language_override: str | None = None) -> int:
    """Generate one episode script + 6 vocal audition MP3s in output/audio_finalize/."""
    logger = logging.getLogger("src.main")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not language_override and not os.getenv("LANGUAGE", "").strip():
        os.environ["LANGUAGE"] = "hi"

    logger.info(
        "=== Mythology Auto Studio Audio Audition Mode (language=%s) ===",
        os.getenv("LANGUAGE", "hi"),
    )

    script, _, _ = generate_episode_script(
        config_dir=CONFIG_DIR,
        dry_run=True,
    )

    audition_dir = OUTPUT_ROOT / "audio_finalize"
    audition_dir.mkdir(parents=True, exist_ok=True)
    script_txt_path = audition_dir / "script.txt"
    lines = [
        f"Episode {script.episode_number}: {script.series_name} - {script.arc_name}",
        f"Title: {script.viral_title}",
        f"Mood: {script.bgm_mood}",
        "=" * 72,
        "",
    ]
    for scene in script.scenes:
        lines.append(f"[Scene {scene.scene_id:02d}] ({scene.mood}) {scene.narration_text}")
    script_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved audition narration script to %s", script_txt_path)

    results = generate_audio_auditions(
        script=script,
        out_dir=audition_dir,
        dry_run=True,
    )

    header = (
        f"{'File':<32} | {'TTS_PROVIDER':<17} | {'TTS_VOICE':<19} | "
        f"{'TTS_RATE':<8} | {'TTS_PITCH':<9} | {'Dur':<6} | Engine Used"
    )
    divider = "-" * len(header)
    print("\n" + divider)
    print(f"Audio Audition Output Directory: {audition_dir}")
    print(f"Episode Narration Script      : {script_txt_path}")
    print(divider)
    print(header)
    print(divider)
    for res in results:
        print(
            f"{res.filename:<32} | {res.tts_provider:<17} | {res.voice:<19} | "
            f"{res.rate:<8} | {res.pitch:<9} | {res.duration_sec:>5.1f}s | {res.engine_used}"
        )
    print(divider)
    print(
        "Once you pick a favorite MP3 above, set its exact TTS_PROVIDER, TTS_VOICE, "
        "TTS_RATE, and TTS_PITCH in .env (and .github/workflows/auto_episode.yml)."
    )
    print(divider + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args(argv)
    _configure_logging(verbose=args.verbose)
    logger = logging.getLogger("src.main")

    if args.language:
        os.environ["LANGUAGE"] = args.language

    if args.audio_audition:
        return _run_audio_audition(language_override=args.language)

    logger.info(
        "=== Mythology Auto Studio Starting (dry_run=%s, language=%s) ===",
        args.dry_run,
        os.getenv("LANGUAGE", "hi"),
    )

    # 1. 365-Day Roadmap Story Generation & Character Bible Locking
    script, state, character_bible = generate_episode_script(
        config_dir=CONFIG_DIR,
        dry_run=args.dry_run,
    )

    ep_work_dir = OUTPUT_ROOT / f"episode_{script.episode_number:03d}"
    ep_work_dir.mkdir(parents=True, exist_ok=True)
    script_path = ep_work_dir / "script.json"
    save_json(script_path, script.model_dump())

    # 2. Scene Artwork Generation (1080x1920) with art_style_anchor
    negative_rules = character_bible.get("negative_prompt_rules", [])
    art_anchor = character_bible.get("art_style_anchor")
    image_paths = generate_scene_images(
        script=script,
        negative_prompt_rules=negative_rules,
        output_dir=ep_work_dir,
        dry_run=args.dry_run,
        art_style_anchor=art_anchor,
    )

    # 3. Edge-TTS Voiceover & Synchronized Subtitle Cues
    scene_audios, _ = generate_episode_audio(
        script=script,
        output_dir=ep_work_dir,
        dry_run=args.dry_run,
    )

    # 4. FFmpeg Choreographed Ken Burns, 0.25s Crossfades, Mood BGM/SFX Ducking, OFL Subtitles
    final_video_path = OUTPUT_ROOT / "final_episode.mp4"
    compose_episode_video(
        script=script,
        image_paths=image_paths,
        scene_audios=scene_audios,
        work_dir=ep_work_dir,
        final_output_path=final_video_path,
        bgm_dir=BGM_DIR,
    )

    # 5. Automated High-CTR Thumbnail (using HD hero episode image) & Metadata Bundle
    thumbnail_path = generate_thumbnail(
        script=script,
        negative_prompt_rules=negative_rules,
        work_dir=ep_work_dir,
        final_output_path=OUTPUT_ROOT / "thumbnail.jpg",
        dry_run=args.dry_run,
        thumbnail_question=script.thumbnail_question,
        thumbnail_subhook=script.thumbnail_subhook,
        scene_images=image_paths,
    )
    metadata_path = _write_metadata_bundle(script, OUTPUT_ROOT / "metadata.json")

    # 6. YouTube Upload with Quota / Transient Recovery
    if args.dry_run or args.skip_upload:
        logger.info(
            "Skipping YouTube upload and episodes_state.json mutation (%s).",
            "--dry-run" if args.dry_run else "--skip-upload",
        )
        logger.info(
            "=== Dry-Run Complete | Episode %d '%s' -> %s | Thumbnail -> %s | Metadata -> %s ===",
            script.episode_number,
            script.viral_title,
            final_video_path,
            thumbnail_path,
            metadata_path,
        )
        return 0

    try:
        video_id, video_url = upload_video(
            video_path=final_video_path,
            script=script,
            thumbnail_path=thumbnail_path,
        )
    except YouTubeRecoverableUploadError as exc:
        safe_err = redact_secrets(exc)
        bundle_dir = _archive_recoverable_bundle(
            script=script,
            video_path=final_video_path,
            thumbnail_path=thumbnail_path,
            metadata_path=metadata_path,
            script_path=script_path,
            reason=safe_err,
        )
        logger.error(
            "YouTube upload deferred due to quota/transient failure (%s). "
            "Archived assets to %s and preserved episodes_state.json so the next "
            "scheduled run automatically retries Episode %d.",
            safe_err,
            bundle_dir,
            script.episode_number,
        )
        return 0

    advance_episodes_state(
        state=state,
        script=script,
        video_id=video_id,
        config_dir=CONFIG_DIR,
    )

    logger.info(
        "=== Pipeline Complete | Episode %d Published: %s ===",
        script.episode_number,
        video_url,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
