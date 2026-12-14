# Mythology Auto Studio

Zero-cost, fully automated **Hindu Mythology 3D Cartoon** YouTube Shorts & episodic video pipeline built with **Python 3.11**, **Google Gemini (`google-genai`)**, **Pollinations.ai / Hugging Face FLUX**, **Edge-TTS**, **FFmpeg**, **YouTube Data API v3**, and **GitHub Actions**.

---

## Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── auto_episode.yml       # 3x daily IST cron schedule + state auto-commit
├── assets/
│   ├── bgm/                       # Mood-matched BGM tracks (or procedural FFmpeg Tanpura fallback)
│   └── fonts/                     # Bundled SIL OFL NotoSansDevanagari-Bold.ttf & NotoSans-Bold.ttf
├── config/
│   ├── character_bible.json       # Global art_style_anchor & locked 3D character designs
│   ├── episodes_state.json        # Sequential state + rolling 5-episode continuity memory
│   └── story_roadmap.json         # Full 365-episode multi-saga chronological universe
├── src/
│   ├── __init__.py
│   ├── main.py                    # Master orchestrator + quota recovery archiver
│   ├── story_generator.py         # 365-day Gemini viral script & SEO engine
│   ├── image_generator.py         # Pollinations / HF / AI Horde fetcher with art_style_anchor
│   ├── voice_generator.py         # Edge-TTS narration + word/sentence SRT sync
│   ├── audio_sfx.py               # Mood-matched BGM + procedural FFmpeg Tanpura & transition SFX
│   ├── video_composer.py          # FFmpeg choreographed Ken Burns, 0.25s crossfades, BGM/SFX ducking
│   ├── thumbnail_generator.py     # Pillow high-CTR thumbnail enhancer & OFL font overlay burner
│   └── youtube_uploader.py        # Non-interactive OAuth2 YouTube uploader + quota guard
├── tools/
│   └── get_refresh_token.py       # One-time local helper for YOUTUBE_REFRESH_TOKEN
├── .env.example
├── requirements.txt
└── README.md
```

---

## Step 1: Local Installation & Dry-Run Test

1. **Clone & enter the repository**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```

2. **Install Python dependencies** (requires Python 3.11+)
   ```bash
   pip install -r requirements.txt
   ```
   > **FFmpeg note:** `requirements.txt` includes `imageio-ffmpeg` as a cross-platform fallback, and GitHub Actions installs native `ffmpeg` + `fonts-noto-core` via `apt-get`. For best local performance, install system `ffmpeg` as well.

3. **Create `.env` from template**
   ```bash
   cp .env.example .env
   ```

4. **Optional: Add royalty-free background music**
   Place a calm Bansuri flute or Tabla `.mp3` inside `assets/bgm/` (see [`assets/bgm/README.md`](assets/bgm/README.md)).

5. **Run end-to-end local dry-run**
   ```bash
   python -m src.main --dry-run
   ```
   This runs script generation, 1080x1920 scene image generation, Edge-TTS audio + SRT sync, and FFmpeg video assembly into `output/final_episode.mp4` without uploading to YouTube or modifying `config/episodes_state.json`.

---

## Step 2: Obtain Free API Keys

### A. Google Gemini API Key (Free Tier)
1. Visit [Google AI Studio](https://aistudio.google.com/apikey).
2. Click **Create API Key** and copy it into `GEMINI_API_KEY`.
3. Default model is `gemini-3.5-flash` (with automatic fallback to `gemini-3.5-flash-lite` / `gemini-2.5-flash`; override via `GEMINI_MODEL`).

### B. Image Generation Tokens (Optional — Zero-Cost Keyless Mode Included)
By default, `src/image_generator.py` uses **Pollinations.ai** (`image.pollinations.ai` Classic free tier) and automatically falls back to **AI Horde** (anonymous keyless cluster) so no image API keys are required. For faster generation without per-IP rate limits, you can optionally set:
1. **`HF_TOKEN`**: Free Hugging Face token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) with **Make calls to Serverless Inference Providers** permission (enables `black-forest-labs/FLUX.1-schnell` / SDXL fallback).
2. **`POLLINATIONS_API_KEY`**: Optional key from [enter.pollinations.ai](https://enter.pollinations.ai) for higher Pollinations rate limits via `gen.pollinations.ai`.

---

## Step 3: Set Up YouTube Data API v3 OAuth2 (One-Time)

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create/select a project.
2. Go to **APIs & Services -> Library**, search **YouTube Data API v3**, and click **Enable**.
3. Go to **APIs & Services -> OAuth consent screen**:
   - Choose **External** (for personal Google accounts).
   - Fill in App Name (e.g., `Mythology Auto Studio`) and your email.
   - Under **Test users**, add the Google account that owns your YouTube channel (while in Testing mode, you can upload immediately without Google app verification; note refresh tokens for unverified Testing apps may expire after 7 days unless published to Production in OAuth consent screen).
4. Go to **APIs & Services -> Credentials -> Create Credentials -> OAuth client ID**:
   - Application type: **Desktop app**.
   - Copy the **Client ID** and **Client Secret** into `.env` (`YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`) or download `client_secrets.json`.
5. Run the helper script locally once:
   ```bash
   python tools/get_refresh_token.py
   # or: python tools/get_refresh_token.py --client-secrets path/to/client_secrets.json
   ```
6. Authorize your YouTube channel in the browser window and copy the printed `YOUTUBE_REFRESH_TOKEN`.

---

## Step 4: Deploy Hands-Free with GitHub Actions

1. Push this repository to GitHub (private or public).
2. In your GitHub repo, open **Settings -> Secrets and variables -> Actions**.
3. Add the following **Repository Secrets**:

   | Secret Name | Required | Description |
   | --- | --- | --- |
   | `GEMINI_API_KEY` | Yes | Google AI Studio API key |
   | `YOUTUBE_CLIENT_ID` | Yes | OAuth2 Desktop Client ID |
   | `YOUTUBE_CLIENT_SECRET` | Yes | OAuth2 Desktop Client Secret |
   | `YOUTUBE_REFRESH_TOKEN` | Yes | Token generated via `tools/get_refresh_token.py` |
   | `HF_TOKEN` | Optional | Hugging Face token for FLUX/SDXL image fallback |
   | `POLLINATIONS_API_KEY` | Optional | Pollinations API key for higher image throughput |
   | `YOUTUBE_PLAYLIST_ID` | Optional | Playlist ID (e.g. `PL...`) for series auto-grouping |

4. Non-secret defaults (`GEMINI_MODEL="gemini-3.5-flash"`, `LANGUAGE="hi"`, `TTS_PROVIDER="edge"`, `TTS_VOICE="hi-IN-SwaraNeural"`, `TTS_RATE="-3%"`, `TTS_PITCH="-2Hz"`, `PRIVACY_STATUS="public"`, `YOUTUBE_CATEGORY_ID="24"`, `THUMBNAIL_ASPECT="9:16"`) and the 3x daily IST cron schedule (~9:00 AM, ~1:00 PM, and ~5:30 PM IST, triggered 5 minutes early at `25 3 * * *`, `25 7 * * *`, and `55 11 * * *` UTC) are already preconfigured directly in [`.github/workflows/auto_episode.yml`](.github/workflows/auto_episode.yml) (and you can override `language` when triggering manually via **Run workflow**).

5. Verify **Settings -> Actions -> General -> Workflow permissions** is set to **Read and write permissions** (so the workflow can commit updated `config/episodes_state.json`).
6. Open the **Actions** tab -> **Auto Generate & Upload Mythology Episode** -> **Run workflow** (try `dry_run: true` first, then run live!).

---

## Customizing Characters & Story Arcs

- **365-Episode Story Roadmap**: Customize [`config/story_roadmap.json`](config/story_roadmap.json) spanning Episodes 1–120 (Ramayana), 121–270 (Mahabharata), 271–330 (Dashavatara & Vishnu Purana), and 331–365 (Shiva Purana & Devi Mahatmyam).
- **Visual Consistency**: Edit [`config/character_bible.json`](config/character_bible.json) to adjust the global `art_style_anchor` or refine character wardrobe/lighting locks.
- **Story Continuity**: Inspect or edit [`config/episodes_state.json`](config/episodes_state.json) to jump to a specific episode or inspect the rolling 5-episode `story_memory_summary`.
- **Fonts & Licensing**: Open-source SIL OFL fonts live in `assets/fonts/` (`NotoSansDevanagari-Bold.ttf` and `NotoSans-Bold.ttf`), and procedural ambient audio/SFX is synthesized directly by FFmpeg if `assets/bgm/` is empty.
