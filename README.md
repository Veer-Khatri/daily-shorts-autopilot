# Daily Shorts Autopilot (100% Free Cloud Pipeline)

Fully automated daily short-video generator & publisher for **YouTube Shorts** and **Instagram Reels** running on **GitHub Actions** with **$0 monthly cost**.

## What It Automates Every Day
1. **Smart Topic Selection & Safety** (`src/script_gen.py`):
   - **Your Choice First:** Type a one-off `topic` when clicking **Run workflow**, or add a list of upcoming topics (one per line) to `data/topic_queue.txt`.
   - **Audience-Driven Autopilot:** When no topic is queued, it checks public YouTube view counts for your past Shorts and instructs Gemini to pick a fresh, high-retention follow-up related to your **most-watched** and **most recent** videos.
   - **Clean Content Guardrail:** Strictly filters out nudity, adult content, and vulgarity.
2. **Script & Hook** (`src/script_gen.py`): Uses **Gemini API free tier** (`gemini-4-hydrogen` / `gemini-3.5-flash-lite`) with `data/history.json` deduplication so topics never repeat.
3. **Built-in Plugins** (`src/plugins/`, configurable in `config.yaml`):
   - **Trend Scout** (`trend_scout.py`): Pulls live Wikipedia Most-Read trending topics when no custom topic is queued.
   - **Fact Checker** (`fact_checker.py`): Cross-checks every scene's claims against live Wikipedia extracts and fixes inaccuracies before narration.
   - **Hook Optimizer** (`hook_optimizer.py`): Sharpens the opening 3-second hook and Shorts title for higher retention.
   - **Retention Pacer** (`retention_pacer.py`): Splits long scenes into crisp ~3s visual cuts.
   - **B-Roll Enhancer** (`broll_enhancer.py`): Converts abstract scene concepts into vivid photographic/cinematic search queries.
   - **Storyboard 2D** (`storyboard_2d.py`): Directs custom 2D vector characters, props, themes, motion styles, and callout badges for every scene.
   - **Keyframe Director** (`keyframe_director.py`): Maps every scene to recurring character poses (`assets/keyframes/characters/`) and atmospheric background plates (`assets/keyframes/backgrounds/`).
   - **SEO Optimizer** (`seo_optimizer.py`): Generates topic-specific YouTube discovery tags and engagement CTAs.
   - **Sound Designer** (`sound_designer.py`): Auto-fetches free CC0/public-domain ambient instrumental background music (when `assets/music/` is empty) and applies studio voice EQ/compression.
4. **Expressive Human Voiceover + Word Timings** (`src/tts.py`): Uses **Gemini 3.8 Flash TTS** (`gemini-3.8-flash-tts`) + **Gemini 3.5 Transcribe** (`gemini-3.5-transcribe`) for natural storytelling voiceover and exact word-level timestamps on the Free Tier (with automatic `edge-tts` fallback).
5. **2D Word Roll & Keyframe Compositor** (`src/word_roll.py`, `src/keyframe_compositor.py`, `src/media.py`): Default `visual_mode: "word_roll"` creates a dedicated 2D visual card/image for every main spoken word (combining cohesive character/background keyframes + Pixabay/Iconify 2D vector art) and stitches them together at exact spoken timestamps with kinetic camera motion and `Montserrat ExtraBold` captions. Or switch to `keyframes`, `stock_broll` (`realistic`, `anime`, `ghibli`, `ink_wash`, `noir`, `cyberpunk`, `vintage`), or `2d_animation`.
6. **Animated Captions & Editing** (`src/captions.py`, `src/video_builder.py`): Generates Hormozi-style active-word gold highlighted `.ass` subtitles and assembles a `1080x1920` 30fps H.264 `.mp4` using **FFmpeg** (plus optional royalty-free music from `assets/music/`).
7. **Auto-Publishing**:
   - **YouTube Shorts** (`src/publishers/youtube.py`): YouTube Data API v3.
   - **Instagram Reels** (`src/publishers/instagram.py`): Instagram Graph API v22.0.

---

## Step-by-Step Free Setup

### 1. Push This Folder to GitHub
Create a GitHub repository (recommended: **Public** if using the built-in temporary GitHub Release hosting for Instagram Reels, or **Private** if only using YouTube / `catbox` temp hosting) and push this directory.

> **GitHub Actions Free Allowance:** Public repositories get unlimited free Actions minutes. Private repositories get 2,000 free minutes/month (~1–2 mins/day = ~45 mins/month, well within free limits).

### 2. Get Your Free API Keys
1. **Gemini API Key (Free):** Visit [Google AI Studio](https://aistudio.google.com/apikey) → Create API Key → save as GitHub Secret `GEMINI_API_KEY`.
2. **Pixabay API Key (Free, Instant):** Sign up at [Pixabay](https://pixabay.com/) and visit [Pixabay API Docs](https://pixabay.com/api/docs/) — your key appears instantly on the page with no approval wait → save as GitHub Secret `PIXABAY_API_KEY`. *(Optional: `PEXELS_API_KEY` is also supported, and if neither is set, the pipeline uses keyless Wikimedia Commons + NASA media automatically.)*

### 3. Optional: Connect YouTube Shorts (Free)
1. In [Google Cloud Console](https://console.cloud.google.com/), create a project and enable **YouTube Data API v3**.
2. Configure OAuth Consent Screen (External, add your Google account under Test Users) and create an **OAuth Client ID (Desktop app)**. Download the JSON file.
3. Run the one-time auth helper on your PC:
   ```bash
   pip install -r requirements.txt
   python scripts/setup_youtube_oauth.py path/to/client_secret.json
   ```
4. Add the printed `YOUTUBE_CLIENT_ID`, `YOUTUBE_CLIENT_SECRET`, and `YOUTUBE_REFRESH_TOKEN` to **GitHub Repo → Settings → Secrets and variables → Actions → Secrets**.
5. Add Repository **Variable** `ENABLE_YOUTUBE` = `true`.

> **Important YouTube Policy Note:** Google locks uploads from *unverified* API projects to `private` mode by default. You can either publish them in 1 tap from the YouTube Studio mobile app, or submit Google's free [YouTube API Compliance Audit](https://support.google.com/youtube/contact/yt_api_form) and set Variable `YOUTUBE_PRIVACY_STATUS` = `public`.

### 4. Optional: Connect Instagram Reels (Free)
1. Switch your Instagram account to a **Business** account (free in Instagram settings) and link it to a Facebook Page.
2. Create a free app in [Meta for Developers](https://developers.facebook.com/), add the Instagram API product, and generate a **Long-Lived User Access Token** (valid 60 days) with `instagram_business_basic` and `instagram_business_content_publish` permissions.
3. Add GitHub Secrets: `IG_USER_ID` and `IG_ACCESS_TOKEN`.
4. Add Repository **Variable** `ENABLE_INSTAGRAM` = `true`.
   - On a **Public** GitHub repo, `TEMP_UPLOAD_PROVIDER=github_release` (default) temporarily stages the `.mp4` as a GitHub Release asset so Meta's servers can fetch it, then deletes the release immediately after publishing.
   - On a **Private** GitHub repo, set Variable `TEMP_UPLOAD_PROVIDER` = `catbox` (or host on Cloudflare R2 free tier).

### 5. Optional: Add Background Music
Drop any royalty-free `.mp3` tracks into `assets/music/`. The pipeline automatically mixes a random track at `-22 dB` underneath the voiceover.

### 6. Test It!
Go to your GitHub repo → **Actions** tab → **Daily Shorts Autopilot** → **Run workflow** (you can set `no_publish: true` on your first test run and download the generated `.mp4` from the workflow Artifacts!).

---

## Local Testing on Windows
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env with GEMINI_API_KEY and PEXELS_API_KEY
python -m src.main --no-publish
```
