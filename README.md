# AI Video Summarizer and Quiz Generator

> **Turn recorded lectures and YouTube videos into timestamped transcripts, structured summaries, clean topic outlines, grounded Q&A, interactive quizzes, and PDF study guides.**

![Python](https://img.shields.io/badge/Python-3.11%2B-2457D6?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.x-0F9D8A?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-3-1E8E5A?style=flat-square)
![Offline Demo](https://img.shields.io/badge/Offline%20Demo-Supported-51607A?style=flat-square)

---

## Overview
**AI Video Summarizer and Quiz Generator** is a full-stack web application built to help learners study faster from recorded lectures, tutorials, and YouTube videos.

It automates speech transcription (or extracts existing YouTube captions directly), removes non-teaching filler and intro/outro chatter before AI analysis, extracts structured topics and concise key points, answers grounded questions with clickable timestamps, generates configurable MCQ quizzes, and exports clean study guide PDFs—without requiring login or external API keys in offline mode.

---

## Key Features

1. **Video Upload, Processing & YouTube Link Input**:
   - **Local Video Upload**: Supports MP4, MOV, WEBM, AVI, and MKV formats with drag-and-drop selection, client-side format/size validation (`MAX_UPLOAD_SIZE_MB=2048` / 2 GB default), and upload progress bar.
   - **YouTube Link Input**: Paste a YouTube link right next to the file dropzone on `/upload` (`youtube.com/watch?v=...`, `youtu.be/...`, `music.youtube.com/...`, `/shorts/`, `/embed/`, `/live/`, `/v/`).
   - **Real-time Pipeline Tracking**: Animated step-by-step progress (`/process/<id>`) covering caption/audio preparation, transcription, summarization, and topic extraction, with ETA and a **View transcript now** shortcut as soon as the transcript is saved.

2. **Smart Transcription (YouTube Captions-First & Faster-Whisper)**:
   - For YouTube links, checks existing manual or auto-generated subtitles first (`yt-dlp` with `skip_download=True`) before falling back to audio download.
   - Automated audio extraction using **FFmpeg** (`imageio-ffmpeg` or system `ffmpeg`) and speech-to-text transcription powered by global **Faster-Whisper** (`int8` on CPU / `float16` on CUDA GPU), decoding `.wav`, `.mp3`, `.m4a`, `.ogg`, `.opus`, `.webm`, and `.flac` directly when possible.
   - Copy-to-clipboard functionality for transcripts and summaries.

3. **AI-Powered Summarization & Key Points**:
   - Structured summary paragraphs highlighting core ideas using **Google Gemini AI** (with offline extractive fallback via `nlp_engine.py`).
   - Extracts concise, timestamped key bullet points for rapid revision.
   - Supports one-click summary regeneration, topic regeneration, and full video re-processing.

4. **Precise Topic Extraction & Quality Filtering**:
   - Automatically trims leading greetings/sponsors and trailing thank-you/sign-off segments (`find_content_range()`) without removing them from the playable transcript.
   - Extracts candidate noun phrases locally (`extract_candidate_topics()`) using a large stop-word + spoken-filler list, 6-segment TF-IDF windows, definition-pattern bonuses, and near-duplicate merging, then refines via Gemini structured JSON (`clean_topics()`) with `key_terms`, `importance` (`core`/`supporting`), and clickable `mm:ss` timestamps persisted once for UI and PDF export.

5. **Dynamic MCQ Quiz Generator**:
   - Generates multiple-choice questions with 4 distinct options based directly on the video transcript.
   - Configurable difficulty settings: **Easy** (recall), **Medium** (conceptual), and **Hard** (analytical/reasoning).
   - Selectable question count (5, 7, 10, or 15 questions).

6. **Interactive Quiz & Instant Assessment**:
   - Interactive exam interface with smooth navigation, keyboard shortcuts (`1-4` or `A-D` to answer, `Arrow` keys or `Enter` to move), question counter, and animated progress bar.
   - Comprehensive score card with animated percentage count-up and correct/incorrect breakdown bar.
   - Expandable per-question answer review displaying student answer, correct answer, explanation, and clickable timestamp link ("Watch this part").
   - Personalized study recommendations based on performance.

7. **Learning History**:
   - Persistent learning history powered by SQLite.
   - Tracks processed videos, upload timestamps, and highest quiz scores.

8. **Offline Demo Mode**:
   - Built-in Demo Mode (`/demo`) pre-loaded with educational content (*"Introduction to Artificial Intelligence"*).
   - Works 100% offline with zero API keys or external downloads required.

9. **Interactive Video Timestamps, Embedded YouTube Player & Click-to-Jump**:
   - **Local Videos**: Built-in HTML5 video player with HTTP range streaming (`GET /video/<id>/stream`).
   - **YouTube Videos**: Embedded **YouTube IFrame Player** (`https://www.youtube.com/embed/<youtube_id>?enablejsapi=1`) powered by the YouTube IFrame Player API—no full video file is stored on disk.
   - Both players sync with the floating quick controls (`-10s`, `Play/Pause`, `+10s`), live active-segment highlighting during playback, and clickable `mm:ss` timestamp links across Chapters, Key Points, Important Topics, Transcript segments, Grounded Q&A sources, and Quiz Review ("Watch this part").

10. **Global CSRF Protection**:
    - Built-in CSRF protection (`Flask-WTF` `CSRFProtect`) across all HTML forms and JavaScript `fetch` requests, backed by `SECRET_KEY` from `.env`.
    - Open-access workflow (no sign-in required) so students can jump straight into uploading, reviewing, quizzing, or launching Demo Mode (`/demo`).

11. **Ask Questions About the Video (Grounded Q&A)**:
    - "Ask a question" box on the result page backed by TF-IDF windowed segment retrieval (`POST /api/video/<id>/ask`) and clickable `mm:ss` source timestamps.

12. **PDF Study Guide Export**:
    - Exports a formatted study guide PDF (`GET /video/<id>/export.pdf`, plus `?quiz=1` to include the latest quiz and answers) using `fpdf2`.

13. **YouTube Link Input (`yt-dlp`) & Fast Captions-First Pipeline**:
    - Paste any valid `youtube.com` (`watch?v=...`, `/shorts/`, `/embed/`, `/live/`, `/v/`), `music.youtube.com`, or `youtu.be` link on `/upload` (`extract_youtube_id()` validates the 11-character ID across `www.` / `m.` subdomains and rejects playlists via `noplaylist=True`).
    - **Pre-download Validation & Friendly Errors**: Checks video metadata (`download=False`) first, rejecting live streams, upcoming premieres, private videos, age-restricted videos, unavailable/removed videos (`friendly_yt_error()`), and videos exceeding `MAX_YT_MINUTES` (default `60` minutes) before downloading anything.
    - **Captions-First Speed Optimization**: Checks manual subtitles first, then automatic captions (`en`, `en-US`, `en-GB`, `en-orig`, or `en*` prioritized, else first available track) via `fetch_youtube_captions()`, deduplicates rolling auto-caption lines, and merges cues into 5–15 second segments (`parse_caption_file_to_segments()`). When captions succeed, audio download and Whisper are skipped completely (`Transcript: YouTube captions` badge).
    - **Audio-Only Fallback & Cleanup**: When captions are unavailable, downloads the smallest audio-only stream (`worstaudio[ext=m4a]/worstaudio/bestaudio[abr<=96]/bestaudio`), passes the detected video language to global Faster-Whisper (`Transcript: Whisper` badge), and deletes the temporary downloaded audio file (and any converted `.wav`) immediately after transcription.
    - **Caching & Re-processing**: Submitting the same YouTube link again immediately reuses the cached completed result (`youtube_id` lookup). On `/result/<id>`, YouTube entries show a **Re-process** button (`force_reprocess=1` via `POST /upload`) to fetch fresh captions/audio and re-run the pipeline.
    - **Early Transcript Viewing**: Shows a **View transcript now** button on `/process/<id>` as soon as segments are saved while summary and topics finish via `GET /api/video/<id>/study-status`.
    - *Note: `yt-dlp` and the embedded YouTube player require an active internet connection and should only be used on videos you are permitted to study.*

14. **Refined Glass & Solid Surface UI + Appearance Menu**:
    - Built with Google Fonts (**Plus Jakarta Sans** & **JetBrains Mono**) using translucent glass (`backdrop-filter: blur(14px)`) selectively on the sticky navigation bar, hero sample card, modals/dropdowns, toasts, and floating video control bar—with opaque solid fallbacks (`prefers-reduced-transparency` / `@supports not`) and solid high-contrast surfaces across reading views (transcript, summary, topics, quiz, score, history).
    - Interactive **Appearance** menu supports **Light**, **Dark**, and **Auto** modes plus four accent choices (**Royal Blue** default, **Teal**, **Violet**, **Slate**) saved cleanly in `localStorage`.
    - Desktop two-column `/result/<id>` layout with synced chapters, keyboard quiz shortcuts (`1-4` / `A-D` and arrow keys/`Enter`), animated score percentage & review rows, and live search/sort on `/history`.

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | HTML5, CSS3, JavaScript (Vanilla ES6+) | Responsive UI, HTML5 & YouTube IFrame Player API timestamp sync, theme management |
| **Backend** | Python 3.11+, Flask, Flask-WTF | CSRF protection, RESTful routes, background worker threads |
| **AI / LLM** | Google Gemini API (`GEMINI_MODEL`, default `gemini-2.0-flash`) | Single-call short bundles, parallel chunked summarization, topics, quiz, Q&A |
| **Speech-to-Text** | Faster-Whisper (`WHISPER_MODEL`, default `base`) | Global model loaded once (`beam_size=1`, `vad_filter=True`) |
| **Media Engine** | FFmpeg (`imageio-ffmpeg`), `yt-dlp` | Audio extraction plus YouTube metadata, captions-first & audio-only import |
| **PDF Export** | `fpdf2` | Study guide and quiz PDF generation |
| **Database** | SQLite3 | Relational persistence for videos, jobs, segments, quizzes |

---

## Project Structure

```text
web/
├── app.py                  # Main Flask application, SQLite setup, and API routes
├── nlp_engine.py           # Local TF-IDF topic extraction, stop-word/content-range filtering, Q&A & offline fallback
├── demo_data.py            # Pre-built offline demo dataset
├── requirements.txt        # Python dependency declarations
├── .env.example            # Environment configuration template
├── .env                    # Local environment variables (API keys & limits)
├── database/
│   └── app.db              # SQLite relational database
├── uploads/                # Temporary/uploaded video storage directory
├── tests/                  # Automated verification suites
│   ├── test_topics.py      # Part A topic extraction, filtering & Demo Mode tests
│   ├── test_branding.py    # Part B project naming, PDF & mobile nav checks
│   └── test_ui_part_c.py   # Part C WCAG contrast, glass/solid UI & headless browser checks
├── templates/              # Jinja2 HTML templates
│   ├── base.html           # Master layout with sticky glass navbar and Appearance menu
│   ├── index.html          # Hero landing page and glass sample result card
│   ├── upload.html         # Drag-and-drop upload & YouTube link interface
│   ├── processing.html     # Real-time animated pipeline progress & early transcript button
│   ├── result.html         # Two-column video player, chapters, summary, topics, transcript & Q&A view
│   ├── quiz_setup.html     # Difficulty and question count configuration
│   ├── quiz.html           # Interactive keyboard-accessible quiz interface
│   ├── score.html          # Score count-up, breakdown bar & expandable answer review
│   └── history.html        # Searchable/sortable learning history table
└── static/
    ├── css/
    │   └── style.css       # Refined Glass on Solid Base design system (Light & Dark themes)
    └── js/
        └── script.js       # Pre-paint Appearance switcher (Light/Dark/Auto + 4 accents), mobile nav, toasts
```

---

## Getting Started

### 1. Prerequisites
- Python 3.11 or higher (verified on Python 3.11.9).
- Internet connectivity when importing **YouTube links** (`yt-dlp` + embedded YouTube IFrame Player) or using optional **Google Gemini AI** calls; local video uploads and Demo Mode (`/demo`) work offline.
- **FFmpeg**: Bundled automatically via `imageio-ffmpeg` in `requirements.txt` (with system PATH `ffmpeg` as fallback).

### 2. Installation

1. Navigate to the application directory:
   ```bash
   cd AI-VIDEO-SUMMARIZER-AND-QUIZ-GENERATOR/web
   ```
   *(If `./venv` already exists, running `python app.py` automatically launches inside the virtual environment.)*

2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/Mac:
   source venv/bin/activate
   ```

3. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 3. Configure Environment Variables (`.env`)

1. Copy `.env.example` to `.env` in the `web/` folder.
2. Optionally add a free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) and adjust runtime defaults:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL=gemini-2.0-flash
   WHISPER_MODEL=base
   SECRET_KEY=my-super-secret-key
   MAX_UPLOAD_SIZE_MB=2048
   MAX_YT_MINUTES=60
   ```
- `WHISPER_MODEL`: Local Faster-Whisper size (`base` is the balanced default; set `tiny` for maximum speed with slightly lower speech accuracy on accents or technical terms).
- `MAX_YT_MINUTES=60`: Maximum allowed YouTube video duration in minutes (default `60`).

> *Note: If you do not provide a Gemini API key, the application automatically falls back to the local NLP engine (`nlp_engine.py`) and offline Demo Mode without throwing runtime errors.*

### 4. Run the Application

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

### 5. Using Video Upload or YouTube Links
1. Go to **Upload** (`/upload`).
2. **Option A — Local Video**: Drag and drop (or browse for) an `MP4`, `MOV`, `WEBM`, `AVI`, or `MKV` file (up to `MAX_UPLOAD_SIZE_MB`) and click **Upload & Process Video**.
3. **Option B — YouTube Link**: Paste a YouTube URL (`youtube.com/watch?v=...`, `youtu.be/...`, `music.youtube.com`, `/shorts/`, `/embed/`, or `/live/`) into **Paste a YouTube link** and click **Process YouTube Video**.
   - If the same YouTube video was already completed earlier, the cached study results open immediately; use **Re-process** on `/result/<id>` to fetch fresh captions/audio and regenerate everything.
   - During processing on `/process/<id>`, click **View transcript now** as soon as it appears to inspect the transcript and embedded YouTube player while the summary and topics finish in the background.

### 6. Automated Verification Tests

```bash
venv\Scripts\python.exe tests\test_topics.py
venv\Scripts\python.exe tests\test_branding.py
venv\Scripts\python.exe tests\test_ui_part_c.py
```

---

## Architecture & Engineering Notes

### 1. Processing Pipeline (Local Uploads & YouTube Links)
1. On `/upload`, the user either uploads a local video file (saved with a unique UUID filename in `uploads/`) or submits a YouTube URL (`extract_youtube_id()` validates the domain and 11-character ID).
2. If the YouTube video ID already has a `completed` database record (and `force_reprocess` is not set), `/upload` immediately redirects to the cached `/result/<id>`.
3. Otherwise, a background worker checks YouTube metadata first (`download=False`, `noplaylist=True`, enforcing `MAX_YT_MINUTES` and rejecting live/upcoming/private/age-restricted videos) and attempts `fetch_youtube_captions()` (`skip_download=True`). If captions exist, they are parsed/deduplicated into 5–15 second segments (`transcript_source='captions'`) and audio download + Whisper are skipped completely.
4. If no captions are available, `download_youtube_audio()` fetches the smallest audio-only stream into `uploads/`, runs the global **Faster-Whisper** model (passing detected `yt_language` and skipping FFmpeg conversion for Whisper-readable extensions like `.m4a`/`.webm`/`.opus`), saves `transcript_segments` (`transcript_source='whisper'`), and immediately deletes the temporary downloaded audio file. (Local silent/no-speech video uploads fall back to visual OCR / Gemini frame analysis, whereas YouTube entries require spoken speech or captions.)
5. Once the transcript is saved, users can open `/result/<id>` early while `GET /api/video/<id>/study-status` fills in the summary and topics. `find_content_range()` identifies `content_start_sec` and `content_end_sec` (trimming leading greetings/sponsors and trailing sign-offs without hiding them from the playable transcript), and **Google Gemini** (or `nlp_engine.py` offline) generates the summary, cleaned key points, and candidate-grounded topics.
6. On `/result/<id>`, local uploads stream via `GET /video/<id>/stream`, while YouTube entries render an embedded **YouTube IFrame Player** (`enablejsapi=1`) synchronized with chapters, timestamps, Q&A sources, and quiz review links.

### 2. Offline Operation & Fallback Strategy
When `GEMINI_API_KEY` is omitted or external APIs are unavailable, uploaded videos fall back cleanly to local **Faster-Whisper** transcription + extractive NLP (`nlp_engine.py`), and `/demo` serves pre-indexed lecture content offline without runtime errors.

### 3. Database Schema (SQLite)
- `videos`: Stores video file/YouTube metadata (`youtube_url`, `youtube_id`, `transcript_source`, `content_start_sec`, `content_end_sec`, `is_visual`), transcript text, summary, cleaned timestamped key points JSON, and cleaned topic JSON.
- `jobs`: Persists background processing progress (`status`, `progress`, `error_message`, `timing_json`) and marks interrupted jobs on server restart.
- `transcript_segments`: Stores timestamped segments (`video_id`, `start_sec`, `end_sec`, `text`) indexed by `video_id`.
- `quizzes`: Stores quiz instances linked to a `video_id` with total questions, selected difficulty, and calculated score.
- `questions`: Stores individual MCQ questions linked to a `quiz_id` with four options, the correct answer letter, explanation, and `source_timestamp_sec`.
- `users`: Holds the default local fallback student record (`id = 1`) referenced by `videos.user_id` (no login required).

### 4. Key Routes Overview
- Upload & YouTube Import: `POST /upload` (`video` file or `youtube_url`, plus `force_reprocess=1` for YouTube **Re-process**)
- Job Tracking & Early Study Polling: `POST /api/start-processing/<video_id>`, `GET /api/job/<job_id>`, `POST /api/job/<job_id>/retry`, `GET /api/video/<video_id>/study-status`
- Video Streaming & Q&A: `GET /video/<video_id>/stream` (local uploads only; returns `404` for YouTube/Demo), `POST /api/video/<video_id>/ask`
- PDF Export & Regeneration: `GET /video/<video_id>/export.pdf` (`?quiz=1`), `POST /api/video/<video_id>/regenerate-topics`, `POST /api/regenerate/<video_id>`, `POST /api/reprocess/<video_id>` (local uploads)

### 5. Key Engineering Decisions
- **How is processing speed optimized for 30–60 minute lectures?** (1) For YouTube links, `yt-dlp` fetches existing manual/auto captions first so audio download and Whisper are skipped completely (`transcript_source='captions'`). (2) When Whisper is needed, one global model is loaded once at app startup (`compute_type='int8'` on CPU / `'float16'` on GPU, `beam_size=1`, `vad_filter=True`, multi-core CPU threads) using the smallest audio-only stream without unnecessary FFmpeg conversion. (3) Short transcripts fetch summary, key points, and topics in one Gemini call, while long transcripts run chunks in parallel with `ThreadPoolExecutor(max_workers=4)` + request timeouts/retries. (4) As soon as the transcript is saved, the user can open `/result/<id>` early while summary and topics stream in via status polling.
- **How do we make sure topics are real topics and not stop words?** First, `extract_candidate_topics()` removes standard English stop words and spoken lecture fillers (`okay`, `so`, `basically`, `actually`, `like`, `uh`, `um`, `thing`, `stuff`, etc.), builds 1–3 word noun-anchored phrases excluding numbers and speaker names inside trimmed lesson segments, and scores them using TF-IDF across 6-segment windows plus definition-pattern (`"X is"`, `"called X"`) and multi-part repetition bonuses. Next, Gemini selects and explains real concepts from those candidates and the trimmed transcript using a strict JSON schema (retrying once on bad JSON). Finally, `clean_topics()` rejects single short words (<4 letters), generic titles alone (`Introduction`, `Conclusion`, `Overview`, `Example`, `Basics` while allowing `"Introduction to X"` / `"Overview of X"`), out-of-range timestamps, weak descriptions (<25 chars), and ungrounded or duplicate titles—merging duplicates, sorting chronologically, and saving once for both the result page and PDF export.
- **How does Q&A retrieval work without a vector database?** We group `transcript_segments` into overlapping windows of ~6 segments, score each window against the question using TF-IDF / keyword overlap (ignoring stopwords), and send only the top 3–5 windows to Gemini (or our offline extractor) with strict instructions to answer only from those excerpts.
- **Why add CSRF protection (`Flask-WTF` `CSRFProtect`)?** `CSRFProtect` ensures every form submission and JavaScript `fetch()` POST request carries an unpredictable per-session token (`csrf_token` / `X-CSRFToken`), rejecting forged cross-site POST requests with HTTP `400`.

- **How is the project name managed consistently?** The application defines `APP_NAME = "AI Video Summarizer and Quiz Generator"` and `APP_SHORT_NAME = "AI Video Summarizer"` in `app.py`, injecting both via a Flask `@app.context_processor` so page titles (`<page> | AI Video Summarizer and Quiz Generator`), responsive nav wordmarks (full name on desktop, short name under 600px), footer, PDF headers/footers/metadata, and exported PDF filenames (`AI-Video-Summarizer-<video title>.pdf`) stay consistent from one single source of truth.

- **Why does the UI combine translucent glass chrome with solid reading surfaces?** Translucent `backdrop-filter: blur(14px)` glass is confined to navigation, hero preview, popovers/modals, toasts, and the floating player bar so the page gradient feels crisp and modern, while transcript text, summaries, topic cards, quizzes, score breakdowns, and history tables sit on opaque `#FFFFFF` / `#121B2D` surfaces (`>= 4.5:1` WCAG AA contrast) and degrade gracefully under `prefers-reduced-transparency`.

---

## Limitations
- **Internet required for YouTube links & Gemini AI**: Local uploaded videos and offline Demo Mode (`/demo`) work without internet access, while YouTube URLs require internet connectivity (`yt-dlp` + embedded YouTube player) and optional Gemini AI refinement uses external API calls.
- **YouTube restrictions & duration cap**: Live streams, upcoming premieres, private videos, age-restricted videos, and playlists are rejected with user-friendly error messages; YouTube audio/caption processing defaults to `MAX_YT_MINUTES=60` in `.env`, and YouTube videos without captions or spoken audio cannot fall back to visual frame OCR.
- **No-key fallback accuracy**: When `GEMINI_API_KEY` is unset, summarization and quiz generation fall back to the extractive offline NLP engine (`nlp_engine.py`), which is rule-based rather than generative.
- **CPU transcription speed**: Non-captioned lectures without an NVIDIA CUDA GPU transcribe on CPU (`int8` Faster-Whisper `base` by default, or `tiny` for faster runs), so multi-hour recordings scale with available CPU cores.

---

## Future Improvements
- Multi-language translation for international lecture materials.
- Collaborative shared study decks and classroom analytics.
