# 🎓 AI Video Summarizer and Quiz Generator
### Intelligent Video Learning & Assessment Platform — College Mini Project

---

## 📌 Project Overview
**AI Video Summarizer and Quiz Generator** is a full-stack educational web application designed to help students learn effectively from recorded lectures and video tutorials. 

By automating the extraction of speech, summarizing key educational concepts, extracting core topics, and dynamically generating interactive quizzes, the application reduces the time required to review video materials while actively testing student comprehension.

---

## ✨ Key Features

1. **Video Upload & Processing**:
   - Supports MP4, MOV, WEBM, AVI, and MKV video formats.
   - Drag-and-drop file upload with client-side format and file size validation.
   - Real-time animated pipeline showing upload, audio extraction, transcription, summarization, and topic extraction steps.

2. **Smart Transcription (Speech-to-Text & Captions)**:
   - Extracts existing manual/auto YouTube captions first (`yt-dlp`) before falling back to audio download.
   - Automated audio extraction using **FFmpeg** and speech-to-text transcription powered by global **Faster-Whisper** (`int8` on CPU / `float16` on CUDA GPU).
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

8. **Offline Demo Mode (Viva & Presentation Friendly)**:
   - Dedicated Demo Mode with pre-configured educational content (*"Introduction to Artificial Intelligence"*).
   - Works 100% offline without needing an active internet connection or API keys.

9. **Interactive Video Timestamps & Click-to-Jump**:
   - Built-in HTML5 video player with range streaming (`GET /video/<id>/stream`).
   - Clickable `mm:ss` transcript segments with live active-segment highlighting during playback.
   - Clickable `mm:ss` timestamp links on key points, topics, and quiz review ("Watch this part").

10. **Global CSRF Protection**:
    - Built-in CSRF protection (`Flask-WTF` `CSRFProtect`) across all HTML forms and JavaScript `fetch` requests, backed by `SECRET_KEY` from `.env`.
    - Open-access workflow (no sign-in required) so students can jump straight into uploading, reviewing, quizzing, or launching Demo Mode (`/demo`).

11. **Ask Questions About the Video (Grounded Q&A)**:
    - "Ask a question" box on the result page backed by TF-IDF windowed segment retrieval (`POST /api/video/<id>/ask`) and clickable `mm:ss` source timestamps.

12. **PDF Study Guide Export**:
    - Exports a formatted study guide PDF (`GET /video/<id>/export.pdf`, plus `?quiz=1` to include the latest quiz and answers) using `fpdf2`.

13. **YouTube Link Input (`yt-dlp`) & Fast Captions-First Pipeline**:
    - Paste a `youtube.com` or `youtu.be` link on `/upload` instead of uploading a file.
    - Checks existing manual/auto-generated captions via `yt-dlp` first (`skip_download=True`) and skips audio download + Whisper completely when captions exist (`Transcript: YouTube captions`), otherwise downloads the smallest audio stream (`MAX_YT_MINUTES=60`), runs global Faster-Whisper (`Transcript: Whisper`), and deletes the downloaded audio file immediately after transcription.
    - Reuses cached completed results when the same YouTube link is submitted again (with a **Re-process** button on `/result/<id>`).
    - Shows results early as soon as the transcript is saved (**View transcript now**) while summary and topics finish in parallel.
    - *Note: `yt-dlp` requires an active internet connection and should only be used on videos you are permitted to download and study.*

14. **Refined Glass & Solid Surface UI + Appearance Menu**:
    - Built with Google Fonts (**Plus Jakarta Sans** & **JetBrains Mono**) using translucent glass (`backdrop-filter: blur(14px)`) selectively on the sticky navigation bar, hero sample card, modals/dropdowns, toasts, and floating video control bar—with opaque solid fallbacks (`prefers-reduced-transparency` / `@supports not`) and solid high-contrast surfaces across reading views (transcript, summary, topics, quiz, score, history).
    - Interactive **Appearance** menu supports **Light**, **Dark**, and **Auto** modes plus four accent choices (**Royal Blue** default, **Teal**, **Violet**, **Slate**) saved cleanly in `localStorage`.
    - Desktop two-column `/result/<id>` layout with synced chapters, keyboard quiz shortcuts (`1-4` / `A-D` and arrow keys/`Enter`), animated score percentage & review rows, and live search/sort on `/history`.

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | HTML5, CSS3, JavaScript (Vanilla ES6+) | Responsive UI, video/YouTube timestamp sync, theme management |
| **Backend** | Python 3.11+, Flask, Flask-WTF | CSRF protection, RESTful routes, background worker threads |
| **AI / LLM** | Google Gemini API (`GEMINI_MODEL`, default `gemini-2.0-flash`) | Single-call short bundles, parallel chunked summarization, topics, quiz, Q&A |
| **Speech-to-Text** | Faster-Whisper (`WHISPER_MODEL`, default `base`) | Global model loaded once (`beam_size=1`, `vad_filter=True`) |
| **Media Engine** | FFmpeg (`imageio-ffmpeg`), `yt-dlp` | Audio extraction and YouTube audio-only downloading |
| **PDF Export** | `fpdf2` | Study guide and quiz PDF generation |
| **Database** | SQLite3 | Relational persistence for videos, jobs, segments, quizzes |

---

## 📂 Project Directory Structure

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

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9 or higher
- (Optional for custom video transcription) [FFmpeg](https://ffmpeg.org/download.html) installed and added to system PATH.

### 2. Installation

1. Open your terminal in the project directory:
   ```bash
   cd path\to\AI-VIDEO-SUMMARIZER-AND-QUIZ-GENERATOR\web
   ```
   *(If `./venv` is present, running `python app.py` automatically re-launches inside the virtual environment.)*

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

### 5. Run Automated Verification Tests

```bash
venv\Scripts\python.exe tests\test_topics.py
venv\Scripts\python.exe tests\test_branding.py
venv\Scripts\python.exe tests\test_ui_part_c.py
```

---

## 🎤 College Presentation & Viva Guide

### 1. How does the application process uploaded videos and YouTube links?
1. The user uploads a video via drag-and-drop (assigned a unique UUID filename) or submits a YouTube URL.
2. For YouTube links, a background worker first checks for existing captions via `yt-dlp`; if unavailable, it downloads the smallest audio-only stream and deletes it right after transcription.
3. For local uploads or non-captioned YouTube audio, FFmpeg / the global **Faster-Whisper** model generates timestamped segments saved directly to `transcript_segments` (`transcript_source` = `'captions'` or `'whisper'`), enabling immediate early viewing on `/result/<id>`.
4. `find_content_range()` identifies `content_start_sec` and `content_end_sec` (trimming leading greetings/sponsors and trailing sign-offs without hiding them from the playable transcript).
5. **Google Gemini** (or `nlp_engine.py` offline) generates the summary, cleaned key points, and candidate-grounded topics, running chunked long lectures in parallel.
6. The cleaned results are saved into SQLite relational tables for display and PDF export.

### 2. What happens if the internet or API is unavailable during a viva demonstration?
The application includes a built-in **Demo Mode** (`/demo`) and internal fallback mechanisms (`nlp_engine.py`). If an API key is missing or offline, Demo Mode serves pre-indexed educational content (*"Introduction to Artificial Intelligence"*) and uploaded local videos use offline Faster-Whisper + extractive NLP smoothly.

### 3. What are the database tables and relationships?
- `videos`: Stores video file/YouTube metadata (`youtube_url`, `youtube_id`, `transcript_source`, `content_start_sec`, `content_end_sec`, `is_visual`), transcript text, summary, cleaned timestamped key points JSON, and cleaned topic JSON.
- `jobs`: Persists background processing progress (`status`, `progress`, `error_message`, `timing_json`) and marks interrupted jobs on server restart.
- `transcript_segments`: Stores timestamped segments (`video_id`, `start_sec`, `end_sec`, `text`) indexed by `video_id`.
- `quizzes`: Stores quiz instances linked to a `video_id` with total questions, selected difficulty, and calculated score.
- `questions`: Stores individual MCQ questions linked to a `quiz_id` with four options, the correct answer letter, explanation, and `source_timestamp_sec`.
- `users`: Holds the default local fallback student record (`id = 1`) referenced by `videos.user_id` (no login required).

### 4. Key Routes Added
- Job Tracking: `GET /api/job/<job_id>`, `POST /api/job/<job_id>/retry`
- Video Streaming & Q&A: `GET /video/<video_id>/stream`, `POST /api/video/<video_id>/ask`
- PDF Export & Regeneration: `GET /video/<video_id>/export.pdf`, `POST /api/video/<video_id>/regenerate-topics`

### 5. Viva Quick Answers (Architecture & Security)
- **How is processing speed optimized for 30–60 minute lectures?** (1) For YouTube links, `yt-dlp` fetches existing manual/auto captions first so audio download and Whisper are skipped completely (`transcript_source='captions'`). (2) When Whisper is needed, one global model is loaded once at app startup (`compute_type='int8'` on CPU / `'float16'` on GPU, `beam_size=1`, `vad_filter=True`, multi-core CPU threads) using the smallest audio-only stream without unnecessary FFmpeg conversion. (3) Short transcripts fetch summary, key points, and topics in one Gemini call, while long transcripts run chunks in parallel with `ThreadPoolExecutor(max_workers=4)` + request timeouts/retries. (4) As soon as the transcript is saved, the user can open `/result/<id>` early while summary and topics stream in via status polling.
- **How do we make sure topics are real topics and not stop words?** First, `extract_candidate_topics()` removes standard English stop words and spoken lecture fillers (`okay`, `so`, `basically`, `actually`, `like`, `uh`, `um`, `thing`, `stuff`, etc.), builds 1–3 word noun-anchored phrases excluding numbers and speaker names inside trimmed lesson segments, and scores them using TF-IDF across 6-segment windows plus definition-pattern (`"X is"`, `"called X"`) and multi-part repetition bonuses. Next, Gemini selects and explains real concepts from those candidates and the trimmed transcript using a strict JSON schema (retrying once on bad JSON). Finally, `clean_topics()` rejects single short words (<4 letters), generic titles alone (`Introduction`, `Conclusion`, `Overview`, `Example`, `Basics` while allowing `"Introduction to X"` / `"Overview of X"`), out-of-range timestamps, weak descriptions (<25 chars), and ungrounded or duplicate titles—merging duplicates, sorting chronologically, and saving once for both the result page and PDF export.
- **How does Q&A retrieval work without a vector database?** We group `transcript_segments` into overlapping windows of ~6 segments, score each window against the question using TF-IDF / keyword overlap (ignoring stopwords), and send only the top 3–5 windows to Gemini (or our offline extractor) with strict instructions to answer only from those excerpts.
- **Why add CSRF protection (`Flask-WTF` `CSRFProtect`)?** `CSRFProtect` ensures every form submission and JavaScript `fetch()` POST request carries an unpredictable per-session token (`csrf_token` / `X-CSRFToken`), rejecting forged cross-site POST requests with HTTP `400`.

- **How is the project name managed consistently?** The application defines `APP_NAME = "AI Video Summarizer and Quiz Generator"` and `APP_SHORT_NAME = "AI Video Summarizer"` in `app.py`, injecting both via a Flask `@app.context_processor` so page titles (`<page> | AI Video Summarizer and Quiz Generator`), responsive nav wordmarks (full name on desktop, short name under 600px), footer, PDF headers/footers/metadata, and exported PDF filenames (`AI-Video-Summarizer-<video title>.pdf`) stay consistent from one single source of truth.

- **Why does the UI combine translucent glass chrome with solid reading surfaces?** Translucent `backdrop-filter: blur(14px)` glass is confined to navigation, hero preview, popovers/modals, toasts, and the floating player bar so the page gradient feels crisp and modern, while transcript text, summaries, topic cards, quizzes, score breakdowns, and history tables sit on opaque `#FFFFFF` / `#121B2D` surfaces (`>= 4.5:1` WCAG AA contrast) and degrade gracefully under `prefers-reduced-transparency`.

---

## ⚠️ Limitations
- **Internet required for YouTube links & Gemini AI**: Local uploaded videos and offline Demo Mode (`/demo`) work without internet access, while YouTube URLs require internet connectivity (`yt-dlp`) and optional Gemini AI refinement uses external API calls.
- **No-key fallback accuracy**: When `GEMINI_API_KEY` is unset, summarization and quiz generation fall back to the extractive offline NLP engine (`nlp_engine.py`), which is rule-based rather than generative.
- **CPU transcription speed**: Non-captioned lectures without an NVIDIA CUDA GPU transcribe on CPU (`int8` Faster-Whisper `base` by default, or `tiny` for faster runs), so multi-hour recordings scale with available CPU cores.
- **Duration cap**: YouTube processing defaults to `MAX_YT_MINUTES=60` in `.env`.

---

## 🔮 Future Enhancements
- Multi-language translation for international lecture materials.
- Collaborative shared study decks and classroom analytics.
