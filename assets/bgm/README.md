# Background Music (`assets/bgm/`)

Place one or more royalty-free Indian classical / devotional instrumental tracks here (for example, calm Bansuri flute, Tabla, Tanpura, or Sitar cinematic underscore) as `.mp3`, `.wav`, or `.m4a` files.

## Mood-Based Selection & Automatic Procedural Fallback
- `src/audio_sfx.py` selects mood-matched tracks matching the episode's `bgm_mood` (`calm`, `intense`, or `devotional`) by checking:
  1. `assets/bgm/<mood>/` subfolders (`assets/bgm/calm/`, `assets/bgm/intense/`, `assets/bgm/devotional/`)
  2. Filenames containing the mood keyword (e.g., `bansuri_calm.mp3`, `war_drums_intense.mp3`)
  3. Any `.mp3` / `.wav` / `.m4a` file placed directly in `assets/bgm/`
- **Zero-Silence Copyright-Free Fallback:** If no audio files are present in `assets/bgm/`, `src/audio_sfx.py` automatically synthesizes a 100% copyright-free ambient Tanpura/cinematic harmonic drone using FFmpeg (`aevalsrc` + `anoisesrc`) tailored to the episode mood, so every episode has rich atmospheric depth with zero YouTube Content ID risk.

## Recommended Royalty-Free Sources
1. **YouTube Audio Library** (Filter by Mood: *Dramatic* / *Calm*, Instrument: *Flute* / *Ethnic*)
2. **Pixabay Music** (`pixabay.com/music/` — verify no attribution needed)
3. **Freesound.org** (Filter strictly by **CC0 / Public Domain** license)
