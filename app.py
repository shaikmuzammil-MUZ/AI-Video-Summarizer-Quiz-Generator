"""
AI Video Summarizer and Quiz Generator
A web application built with Flask, Gemini AI, Faster-Whisper, and FFmpeg.
"""

import os
import json
import uuid
import sqlite3
import threading
import subprocess
import re
import tempfile
import glob
import sys
import secrets
import math
import time
import html as html_lib
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from datetime import datetime, timezone
from urllib.parse import urlparse, parse_qs

# If launched with global python (e.g. `python app.py` in VS Code), re-launch inside ./venv
if __name__ == "__main__":
    _venv_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Scripts", "python.exe")
    _venv_root = os.path.dirname(os.path.dirname(_venv_py))
    if (
        os.path.isfile(_venv_py)
        and os.path.normcase(os.path.abspath(sys.prefix)) != os.path.normcase(os.path.abspath(_venv_root))
    ):
        print(f"[*] Switching to project virtual environment: {_venv_py}")
        try:
            _rc = subprocess.call([_venv_py, os.path.abspath(__file__), *sys.argv[1:]])
        except KeyboardInterrupt:
            _rc = 0
        raise SystemExit(_rc)

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, jsonify, send_file, abort
)
from flask_wtf.csrf import CSRFProtect
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

import nlp_engine
from demo_data import (
    DEMO_TRANSCRIPT, DEMO_SUMMARY, DEMO_KEY_POINTS,
    DEMO_TOPICS, DEMO_VIDEO_TITLE, DEMO_SEGMENTS, get_demo_questions
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

APP_NAME = "AI Video Summarizer and Quiz Generator"
APP_SHORT_NAME = "AI Video Summarizer"

app = Flask(__name__)
_env_secret = os.getenv("SECRET_KEY", "").strip()
if not _env_secret:
    print("[!] Warning: SECRET_KEY not set in .env; using an ephemeral random key for this session.")
    _env_secret = secrets.token_hex(32)
app.secret_key = _env_secret
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

csrf = CSRFProtect(app)

def get_max_upload_info():
    """Return max upload size in MB, human-readable display string, and bytes."""
    max_mb = int(os.getenv("MAX_UPLOAD_SIZE_MB", 2048))
    if max_mb >= 1024 and max_mb % 1024 == 0:
        display = f"{max_mb // 1024} GB"
    elif max_mb >= 1024:
        display = f"{max_mb / 1024:.1f} GB"
    else:
        display = f"{max_mb} MB"
    bytes_val = max_mb * 1024 * 1024
    return max_mb, display, bytes_val

MAX_UPLOAD_SIZE_MB, MAX_UPLOAD_SIZE_DISPLAY, MAX_UPLOAD_SIZE_BYTES = get_max_upload_info()
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_BYTES

@app.context_processor
def inject_upload_limits():
    max_mb, max_display, max_bytes = get_max_upload_info()
    return {
        "app_name": APP_NAME,
        "app_short_name": APP_SHORT_NAME,
        "max_size_mb": max_mb,
        "max_size_display": max_display,
        "max_size_bytes": max_bytes,
        "max_yt_minutes": MAX_YT_MINUTES,
    }

@app.errorhandler(413)
def request_entity_too_large(error):
    _, max_display, _ = get_max_upload_info()
    if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"error": f"File is too large. Maximum allowable size is {max_display}."}), 413
    flash(f"File exceeds the maximum upload limit of {max_display}.", "error")
    return redirect(url_for("upload")), 413

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DATABASE_DIR = os.path.join(BASE_DIR, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "app.db")
ALLOWED_EXTENSIONS = {"mp4", "mov", "webm", "avi", "mkv"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATABASE_DIR, exist_ok=True)

# Chunked summarization settings (approx. words per chunk and overlap)
SUMMARY_CHUNK_WORDS = 3000
SUMMARY_CHUNK_OVERLAP = 200

# Gemini parallelism & timeout settings
GEMINI_MAX_WORKERS = 4
GEMINI_TIMEOUT_SEC = int(os.getenv("GEMINI_TIMEOUT_SEC", 45))

# YouTube audio import settings (Task 3.6 default: 60 minutes)
MAX_YT_MINUTES = int(os.getenv("MAX_YT_MINUTES", 60))
WHISPER_READABLE_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".webm", ".flac"}

# Global Whisper singleton cache (loaded once at app start)
_WHISPER_MODEL = None
_WHISPER_MODEL_NAME = None
_WHISPER_MODEL_LOCK = threading.Lock()

# In-memory processing status tracker (kept for compatibility alongside DB jobs table)
processing_status = {}

# Simple per-user rate limit tracker for /api/video/<id>/ask (1 request per 2 seconds)
ask_rate_limit = {}

# ---------------------------------------------------------------------------
# Database Helpers
# ---------------------------------------------------------------------------

def get_db():
    """Get a database connection with WAL mode and timeout."""
    conn = sqlite3.connect(DATABASE_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Initialize database tables."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER DEFAULT 1,
            filename TEXT NOT NULL,
            original_name TEXT NOT NULL,
            upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            transcript TEXT,
            summary TEXT,
            key_points TEXT,
            topics TEXT,
            status TEXT DEFAULT 'uploaded',
            is_demo INTEGER DEFAULT 0,
            is_visual INTEGER DEFAULT 0,
            youtube_url TEXT,
            youtube_id TEXT,
            transcript_source TEXT,
            content_start_sec REAL,
            content_end_sec REAL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS quizzes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            score INTEGER,
            total_questions INTEGER,
            difficulty TEXT DEFAULT 'medium',
            completed INTEGER DEFAULT 0,
            date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (video_id) REFERENCES videos(id)
        );

        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            quiz_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            option_a TEXT NOT NULL,
            option_b TEXT NOT NULL,
            option_c TEXT NOT NULL,
            option_d TEXT NOT NULL,
            correct_answer TEXT NOT NULL,
            explanation TEXT,
            source_timestamp_sec REAL,
            FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
        );

        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            progress INTEGER DEFAULT 0,
            error_message TEXT,
            timing_json TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (video_id) REFERENCES videos(id)
        );

        CREATE TABLE IF NOT EXISTS transcript_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id INTEGER NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            text TEXT NOT NULL,
            FOREIGN KEY (video_id) REFERENCES videos(id)
        );
        CREATE INDEX IF NOT EXISTS idx_segments_video ON transcript_segments(video_id);

        INSERT OR IGNORE INTO users (id, name, email, password) 
        VALUES (1, 'Demo Student', 'student@eduvision.ai', 'demo123');
    """)

    # Safe migration check before ALTER TABLE on existing SQLite database
    user_cols = [row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()]
    if "username" not in user_cols:
        conn.execute("ALTER TABLE users ADD COLUMN username TEXT")
    if "password_hash" not in user_cols:
        conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username)")

    existing_cols = [row[1] for row in conn.execute("PRAGMA table_info(videos)").fetchall()]
    if "user_id" not in existing_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN user_id INTEGER DEFAULT 1")
    if "is_visual" not in existing_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN is_visual INTEGER DEFAULT 0")
    if "youtube_url" not in existing_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN youtube_url TEXT")
    if "youtube_id" not in existing_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN youtube_id TEXT")
    if "transcript_source" not in existing_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN transcript_source TEXT")
    if "content_start_sec" not in existing_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN content_start_sec REAL")
    if "content_end_sec" not in existing_cols:
        conn.execute("ALTER TABLE videos ADD COLUMN content_end_sec REAL")

    question_cols = [row[1] for row in conn.execute("PRAGMA table_info(questions)").fetchall()]
    if "source_timestamp_sec" not in question_cols:
        conn.execute("ALTER TABLE questions ADD COLUMN source_timestamp_sec REAL")

    job_cols = [row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()]
    if "timing_json" not in job_cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN timing_json TEXT")

    # Mark any unfinished jobs left over from a previous run as failed
    conn.execute(
        """UPDATE jobs
           SET status = 'failed',
               error_message = 'Interrupted by server restart',
               updated_at = CURRENT_TIMESTAMP
           WHERE status NOT IN ('done', 'failed')"""
    )

    conn.commit()
    conn.close()


def update_job(job_id, status, progress, error=None):
    """Update job status, progress (0-100), and optional error message in SQLite."""
    if not job_id:
        return
    conn = get_db()
    try:
        conn.execute(
            """UPDATE jobs
               SET status = ?, progress = ?, error_message = ?, updated_at = CURRENT_TIMESTAMP
               WHERE id = ?""",
            (status, int(progress), error, job_id)
        )
        conn.commit()
    finally:
        conn.close()


def save_job_timing(job_id, timing_data):
    """Persist pipeline step durations as JSON on the jobs row."""
    if not job_id or timing_data is None:
        return
    conn = get_db()
    try:
        conn.execute(
            "UPDATE jobs SET timing_json = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (json.dumps(timing_data), job_id)
        )
        conn.commit()
    finally:
        conn.close()


# Shared thread-safe timing tracker for individual Gemini calls during a pipeline run
_timing_context = threading.local()


def _record_gemini_timing(label, duration_sec):
    """Append an individual Gemini call duration to the active job's collector if present."""
    collector = getattr(_timing_context, "gemini_calls", None)
    if collector is not None:
        collector.append({"label": label, "duration_sec": round(float(duration_sec), 3)})


def save_transcript_segments(video_id, segments):
    """Save timestamped Whisper segments for a video, replacing any prior segments."""
    if not segments:
        return
    conn = get_db()
    try:
        conn.execute("DELETE FROM transcript_segments WHERE video_id = ?", (video_id,))
        conn.executemany(
            """INSERT INTO transcript_segments (video_id, start_sec, end_sec, text)
               VALUES (?, ?, ?, ?)""",
            [(video_id, float(s["start_sec"]), float(s["end_sec"]), s["text"]) for s in segments]
        )
        conn.commit()
    finally:
        conn.close()


def get_video_segments(video_id):
    """Load saved transcript segments ordered by start_sec for a video."""
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, start_sec, end_sec, text FROM transcript_segments WHERE video_id = ? ORDER BY start_sec ASC",
            (video_id,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def format_mm_ss(seconds):
    """Format a timestamp in seconds as mm:ss (e.g. 75 -> '01:15')."""
    if seconds is None:
        return ""
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        return ""
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


app.jinja_env.filters["mmss"] = format_mm_ss


def parse_timestamp_sec(value):
    """Convert numeric seconds or 'mm:ss' / 'hh:mm:ss' strings to float seconds."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return max(0.0, round(float(value), 2))
    text = str(value).strip()
    try:
        return max(0.0, round(float(text), 2))
    except ValueError:
        pass
    parts = text.split(":")
    if len(parts) in (2, 3) and all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        if len(nums) == 2:
            return float(nums[0] * 60 + nums[1])
        return float(nums[0] * 3600 + nums[1] * 60 + nums[2])
    return None


def match_text_to_segment_timestamp(text, segments):
    """Find the best matching segment start_sec using simple keyword overlap."""
    if not segments or not text:
        return None
    tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", str(text).lower())) - nlp_engine.STOPWORDS
    if not tokens:
        return round(float(segments[0]["start_sec"]), 2)
    best_score = 0
    best_sec = None
    for seg in segments:
        seg_tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", seg["text"].lower())) - nlp_engine.STOPWORDS
        overlap = len(tokens & seg_tokens)
        if overlap > best_score:
            best_score = overlap
            best_sec = round(float(seg["start_sec"]), 2)
    return best_sec if best_score > 0 else round(float(segments[0]["start_sec"]), 2)


def format_segments_for_prompt(segments, max_lines=120):
    """Format transcript segments concisely with seconds for Gemini timestamp matching."""
    if not segments:
        return ""
    step = max(1, len(segments) // max_lines)
    sampled = segments[::step][:max_lines]
    return "\n".join(
        f"[{round(float(s['start_sec']), 1)}s | {format_mm_ss(s['start_sec'])}] {s['text']}"
        for s in sampled
    )


def normalize_key_points(raw_points, segments=None):
    """Normalize key points into [{'text': str, 'timestamp_sec': float|None}, ...]."""
    normalized = []
    if not raw_points:
        return normalized
    for item in raw_points:
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("point") or "").strip()
            ts = parse_timestamp_sec(item.get("timestamp_sec"))
        else:
            text = str(item).strip()
            ts = None
        text = nlp_engine.clean_key_point_text(text)
        if not text:
            continue
        if ts is None and segments:
            ts = match_text_to_segment_timestamp(text, segments)
        entry = {"text": text, "timestamp_sec": ts}
        if isinstance(item, dict) and "is_teaching_content" in item:
            entry["is_teaching_content"] = item.get("is_teaching_content")
        normalized.append(entry)
    return normalized


def normalize_topics(raw_topics, segments=None):
    """Ensure every topic dict has normalized fields (timestamp_sec, key_terms, importance)."""
    normalized = []
    if not raw_topics or not isinstance(raw_topics, list):
        return normalized
    for item in raw_topics:
        if not isinstance(item, dict):
            continue
        topic = dict(item)
        ts = parse_timestamp_sec(topic.get("timestamp_sec"))
        if ts is None and topic.get("timestamp"):
            ts = parse_timestamp_sec(topic.get("timestamp"))
        if ts is None and segments:
            query_text = f"{topic.get('title', '')} {topic.get('description', '')}"
            ts = match_text_to_segment_timestamp(query_text, segments)
        topic["timestamp_sec"] = ts
        if ts is not None and not topic.get("timestamp"):
            topic["timestamp"] = format_mm_ss(ts)
        if "key_terms" in topic and isinstance(topic["key_terms"], str):
            topic["key_terms"] = [k.strip() for k in topic["key_terms"].split(",") if k.strip()]
        normalized.append(topic)
    return normalized


# ---------------------------------------------------------------------------
# Intro / Outro Trimming, Candidate Extraction & Topic Quality Filtering (Part A)
# ---------------------------------------------------------------------------

STOP_WORDS = nlp_engine.STOP_WORDS
GENERIC_TITLES = nlp_engine.GENERIC_TITLES
INTRO_OUTRO_PATTERNS = nlp_engine.INTRO_OUTRO_PATTERNS
META_TOPIC_RE = nlp_engine.META_TOPIC_RE
META_EXACT_TITLES = nlp_engine.META_EXACT_TITLES
_is_intro_outro_segment = nlp_engine.is_intro_outro_segment
find_content_range = nlp_engine.find_content_range
extract_candidate_topics = nlp_engine.extract_candidate_topics
clean_topics = nlp_engine.clean_topics

TOPIC_PROMPT_RULES = """Strict topic & content selection rules:
- A topic is a concept, method, definition, technique or subject that the lecture explains.
- A topic title must never be a single stop word, a filler word, a verb, a number, or a generic word such as Introduction, Conclusion, Overview, Summary, Example, Thanks, Welcome, Basics, Things.
- Each topic must have: "title" (2 to 5 words, noun phrase, Title Case), "description" (1 to 2 sentences explaining what the lecture says about it, using words from the transcript), "key_terms" (2 to 4 short terms), "timestamp_sec" (numeric seconds where first explained), "importance" ("core" or "supporting"), and "is_teaching_content" (true or false).
- Only include a topic that is explained for at least a few sentences. Never pad the list with weak items.
- Do NOT include greetings, speaker or channel introductions, agenda, sponsors, requests to like or subscribe, previews, recaps of what was said earlier only, conclusions, thank-yous, or sign-offs.
- Order topics chronologically by the order they are taught."""

STUDY_BUNDLE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "key_points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "timestamp_sec": {"type": "number"},
                    "is_teaching_content": {"type": "boolean"},
                },
                "required": ["text", "timestamp_sec", "is_teaching_content"],
            },
        },
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "key_terms": {"type": "array", "items": {"type": "string"}},
                    "timestamp_sec": {"type": "number"},
                    "importance": {"type": "string"},
                    "is_teaching_content": {"type": "boolean"},
                },
                "required": ["title", "description", "key_terms", "timestamp_sec", "importance", "is_teaching_content"],
            },
        },
    },
    "required": ["summary", "key_points", "topics"],
}

TOPICS_LIST_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "description": {"type": "string"},
            "key_terms": {"type": "array", "items": {"type": "string"}},
            "timestamp_sec": {"type": "number"},
            "importance": {"type": "string"},
            "is_teaching_content": {"type": "boolean"},
        },
        "required": ["title", "description", "key_terms", "timestamp_sec", "importance", "is_teaching_content"],
    },
}


def _topic_count_instruction(segments=None, content_start_sec=None, content_end_sec=None, transcript=""):
    """Return dynamic topic count range instruction scaled by lecture duration."""
    duration_sec = 0.0
    if content_start_sec is not None and content_end_sec is not None and float(content_end_sec) > float(content_start_sec):
        duration_sec = float(content_end_sec) - float(content_start_sec)
    elif segments:
        duration_sec = max(float(s["end_sec"]) for s in segments) - min(float(s["start_sec"]) for s in segments)
    else:
        word_count = len((transcript or "").split())
        duration_sec = word_count / 2.2  # Approx speaking rate

    if duration_sec > 3600:
        return "6 to 10 main topics (up to 10 for long lectures)"
    if duration_sec >= 300:
        return "5 to 8 main topics"
    return "3 to 5 main topics (fewer for short clips; never pad with weak topics)"


def get_trimmed_content(segments, raw_transcript="", content_start_sec=None, content_end_sec=None):
    """Return (start_sec, end_sec, trimmed_segments, trimmed_transcript) inside content bounds."""
    if segments:
        ordered = sorted(segments, key=lambda s: float(s["start_sec"]))
        if content_start_sec is None or content_end_sec is None:
            c_start, c_end = find_content_range(ordered)
        else:
            c_start = float(content_start_sec)
            c_end = float(content_end_sec)

        trimmed = [
            s for s in ordered
            if ((float(s["start_sec"]) + float(s["end_sec"])) / 2.0) >= c_start - 0.01
            and ((float(s["start_sec"]) + float(s["end_sec"])) / 2.0) <= c_end + 0.01
        ]
        if not trimmed:
            trimmed = ordered
        trimmed_text = " ".join((s.get("text") or "").strip() for s in trimmed if (s.get("text") or "").strip())
        return round(c_start, 2), round(c_end, 2), trimmed, trimmed_text or (raw_transcript or "")

    cleaned = clean_summary_text(raw_transcript or "", strip_meta=True)
    return None, None, [], cleaned


def _is_meta_topic_or_point(title_or_text, description=""):
    """Return True if an item describes intro/outro/channel talk rather than lecture content."""
    clean_title = re.sub(r"[^a-zA-Z0-9\s&]+", " ", (title_or_text or "")).strip().lower()
    clean_title = re.sub(r"\s+", " ", clean_title)
    if clean_title in META_EXACT_TITLES:
        return True
    combined = f"{title_or_text or ''} {description or ''}"
    return bool(META_TOPIC_RE.search(combined))


def _timestamp_outside_range(ts, content_start_sec, content_end_sec):
    """Check whether a non-null timestamp falls outside a valid [start, end] content range."""
    if ts is None or content_start_sec is None or content_end_sec is None:
        return False
    if content_end_sec <= content_start_sec:
        return False
    return float(ts) < float(content_start_sec) - 0.05 or float(ts) > float(content_end_sec) + 0.05


def filter_topics_items(topics, trimmed_text="", content_start_sec=None, content_end_sec=None, segments=None):
    """Filter, validate, deduplicate, and backfill topics using the unified clean_topics pipeline."""
    return nlp_engine.clean_topics(
        topics,
        segments=segments,
        content_range=(content_start_sec, content_end_sec)
        if content_start_sec is not None and content_end_sec is not None else None,
        raw_transcript=trimmed_text,
    )


def filter_key_points_items(key_points, trimmed_text="", content_start_sec=None, content_end_sec=None):
    """Filter out intro/outro, filler-starter, or out-of-range key points."""
    if not key_points:
        return []
    cleaned = nlp_engine.clean_key_points(
        key_points,
        trimmed_text=trimmed_text,
        content_start_sec=content_start_sec,
        content_end_sec=content_end_sec,
    )
    if not cleaned:
        print("[!] Warning: key-point filter removed all items; returning trimmed list.")
        return []
    return cleaned


def clean_summary_text(summary, strip_meta=True):
    """Remove greeting, subscribe, sponsor, and sign-off filler sentences from a summary."""
    raw = (summary or "").strip()
    if not raw or not strip_meta:
        return raw

    cleaned_lines = []
    for line in raw.splitlines():
        s_line = line.strip()
        if not s_line:
            cleaned_lines.append("")
            continue
        sentences = re.split(r"(?<=[.!?])\s+", s_line)
        kept_sents = []
        for sent in sentences:
            low = sent.strip().lower()
            if not low:
                continue
            if any(re.search(pat, low) for pat in INTRO_OUTRO_PATTERNS):
                continue
            if META_TOPIC_RE.search(low) and len(low.split()) <= 25:
                continue
            kept_sents.append(sent.strip())
        if kept_sents:
            cleaned_lines.append(" ".join(kept_sents))

    result = "\n".join(cleaned_lines).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result or raw


def get_cleaned_video_data(video, segments, persist_if_dirty=False):
    """
    Build consistent cleaned summary, key_points, topics, and content range for display & PDF export.
    Runs find_content_range() and clean_topics(), optionally saving backfilled legacy rows to SQLite.
    """
    keys = video.keys()
    saved_start = video["content_start_sec"] if "content_start_sec" in keys else None
    saved_end = video["content_end_sec"] if "content_end_sec" in keys else None

    c_start, c_end, trimmed_segments, trimmed_text = get_trimmed_content(
        segments,
        video["transcript"] or "",
        content_start_sec=saved_start,
        content_end_sec=saved_end,
    )

    raw_key_points = json.loads(video["key_points"]) if video["key_points"] else []
    raw_topics = json.loads(video["topics"]) if video["topics"] else []

    kp_norm = normalize_key_points(raw_key_points, segments=trimmed_segments or segments)
    topics_norm = normalize_topics(raw_topics, segments=trimmed_segments or segments)

    key_points = filter_key_points_items(kp_norm, trimmed_text=trimmed_text, content_start_sec=c_start, content_end_sec=c_end)
    active_segs = trimmed_segments or segments
    if video["is_demo"]:
        # Demo Mode offline data still gets validated cleanly against trimmed segments
        topics = clean_topics(
            topics_norm,
            segments=active_segs,
            content_range=(c_start, c_end),
            raw_transcript=trimmed_text,
        )
    else:
        topics = clean_topics(
            topics_norm,
            segments=active_segs,
            content_range=(c_start, c_end),
            raw_transcript=trimmed_text,
        ) if (topics_norm or trimmed_text) else []
    summary = clean_summary_text(video["summary"] or "")

    # Backfill cleaned topics / bounds when opening an older uncleaned DB record
    if persist_if_dirty and video["id"] and (video["status"] == "completed" or raw_topics):
        try:
            dirty = (
                saved_start is None
                or saved_end is None
                or topics != raw_topics
                or key_points != raw_key_points
            )
            if dirty:
                conn = get_db()
                conn.execute(
                    "UPDATE videos SET summary = ?, key_points = ?, topics = ?, content_start_sec = ?, content_end_sec = ? WHERE id = ?",
                    (summary, json.dumps(key_points), json.dumps(topics), c_start, c_end, video["id"]),
                )
                conn.commit()
                conn.close()
        except Exception as e:
            print(f"[!] Legacy backfill warning (video={video['id']}): {e}")

    return {
        "content_start_sec": c_start,
        "content_end_sec": c_end,
        "trimmed_segments": trimmed_segments,
        "trimmed_text": trimmed_text,
        "summary": summary,
        "key_points": key_points,
        "topics": topics,
    }


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------

def allowed_file(filename):
    """Check if file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def has_gemini_api_key():
    """Return True when a non-placeholder Gemini API key is configured."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(api_key and api_key != "your_gemini_api_key_here")


def get_gemini_model(response_mime_type=None, response_schema=None):
    """Initialize and return Gemini model from GEMINI_MODEL env var if key is provided."""
    if not has_gemini_api_key():
        return None
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        if response_mime_type:
            gen_cfg = {"response_mime_type": response_mime_type}
            if response_schema:
                gen_cfg["response_schema"] = response_schema
            try:
                return genai.GenerativeModel(model_name, generation_config=gen_cfg)
            except Exception:
                # Fallback without schema if the configured model/SDK rejects complex schemas
                return genai.GenerativeModel(model_name, generation_config={"response_mime_type": response_mime_type})
        return genai.GenerativeModel(model_name)
    except Exception as e:
        print(f"Error initializing Gemini ({model_name}): {e}")
        return None


def _strip_code_fences(text):
    """Remove markdown code fences like ```json ... ``` around a response."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def call_gemini_json(prompt, label="gemini_json", timeout=None, response_schema=None):
    """
    Send a prompt to Gemini requesting structured JSON (with optional fixed schema),
    request timeout, rate-limit backoff, and one retry on invalid JSON output.
    Returns None if no Gemini API key is configured.
    """
    try:
        model = get_gemini_model(response_mime_type="application/json", response_schema=response_schema)
    except TypeError:
        model = get_gemini_model(response_mime_type="application/json")
    if not model:
        return None

    req_timeout = int(timeout or GEMINI_TIMEOUT_SEC)

    def _invoke_once(active_prompt):
        t0 = time.perf_counter()
        response = None
        last_err = None
        max_attempts = 3
        try:
            for attempt in range(max_attempts):
                try:
                    try:
                        response = model.generate_content(active_prompt, request_options={"timeout": req_timeout})
                    except TypeError:
                        response = model.generate_content(active_prompt)
                    return response
                except Exception as e:
                    last_err = e
                    msg_low = str(e).lower()
                    is_retryable = any(tok in msg_low for tok in ("429", "rate limit", "quota", "resourceexhausted", "unavailable", "503", "timeout", "deadline"))
                    if attempt < max_attempts - 1 and is_retryable:
                        backoff = 1.5 * (2 ** attempt)
                        print(f"[!] Gemini transient error on '{label}' (attempt {attempt + 1}/{max_attempts}), retrying in {backoff:.1f}s: {e}")
                        time.sleep(backoff)
                        continue
                    raise RuntimeError(f"Gemini API error: {e}") from e
            raise RuntimeError(f"Gemini API error: {last_err}")
        finally:
            elapsed = time.perf_counter() - t0
            _record_gemini_timing(label, elapsed)
            print(f"[*] Timing - Gemini call ({label}): {elapsed:.2f}s")

    current_prompt = prompt
    for json_attempt in range(2):
        response = _invoke_once(current_prompt)
        raw_text = (response.text or "").strip() if response else ""
        if raw_text:
            try:
                return json.loads(raw_text)
            except json.JSONDecodeError:
                cleaned_text = _strip_code_fences(raw_text)
                try:
                    return json.loads(cleaned_text)
                except json.JSONDecodeError as e:
                    if json_attempt == 0:
                        print(f"[!] Gemini returned bad JSON on '{label}', retrying once: {e}")
                        if isinstance(prompt, str):
                            current_prompt = (
                                f"{prompt}\n\nIMPORTANT: Your last response was invalid JSON ({e}). "
                                "Reply ONLY with strictly valid JSON matching the exact schema."
                            )
                        continue
                    raise ValueError(f"Gemini returned invalid JSON after retry: {e}") from e
        elif json_attempt == 0:
            print(f"[!] Gemini returned empty output on '{label}', retrying once.")
            continue
        else:
            raise ValueError("Gemini returned an empty response instead of JSON.")


def get_ffmpeg_binary():
    """Find FFmpeg executable path."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return "ffmpeg"


def has_audio_stream(video_path):
    """Check if the video contains an audio stream using FFmpeg."""
    ffmpeg_bin = get_ffmpeg_binary()
    try:
        cmd = [ffmpeg_bin, "-i", video_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return "Audio:" in result.stderr
    except Exception as e:
        print(f"Error checking audio stream: {e}")
        return False


def get_video_duration(video_path):
    """Get video duration in seconds using FFmpeg."""
    ffmpeg_bin = get_ffmpeg_binary()
    try:
        cmd = [ffmpeg_bin, "-i", video_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        match = re.search(r'Duration:\s*(\d+):(\d+):(\d+\.?\d*)', result.stderr)
        if match:
            h, m, s = match.groups()
            return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception as e:
        print(f"Error getting duration: {e}")
    return 60.0


def is_meaningful_speech(text):
    """
    Check if transcribed audio text actually contains meaningful spoken dialogue,
    filtering out Whisper silence hallucinations like '.', 'Thank you.', or punctuation noise.
    """
    if not text or not text.strip():
        return False
    # Find all alphabetic words with length >= 2
    words = re.findall(r'[a-zA-Z]{2,}', text)
    # If fewer than 3 real words, or only punctuation/noise, it's not meaningful speech
    if len(words) < 3:
        return False
    # Common Whisper silence hallucination patterns
    clean_lower = " ".join(words).lower()
    hallucinations = {"thank you", "thanks for watching", "subtitles by", "you", "bye", "subscribe"}
    if clean_lower in hallucinations:
        return False
    return True


def extract_audio(video_path, audio_path):
    """
    Extract audio from video using bundled or system FFmpeg.
    For standard videos (<= 20 min), extracts complete audio track.
    For multi-hour courses (> 20 min, up to 10+ hours), smart-samples the syllabus/roadmap
    and checkpoints across the course to avoid multi-gigabyte files and multi-hour processing delays.
    """
    ffmpeg_bin = get_ffmpeg_binary()
    duration = get_video_duration(video_path)
    sub_timeout = max(120, min(600, int(duration * 0.15)))

    try:
        if duration <= 1200:
            # Full audio extraction for <= 20 minutes
            cmd = [
                ffmpeg_bin, "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                audio_path, "-y"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=sub_timeout)
            return result.returncode == 0 and os.path.exists(audio_path)
        else:
            # Multi-segment smart extraction for long videos (> 20 mins, up to 10+ hours)
            print(f"[*] Long video detected ({duration:.1f}s / {duration/3600:.2f}h). Performing smart segmented audio extraction...")
            with tempfile.TemporaryDirectory() as td:
                # Segment 0: Course Intro / Syllabus / Roadmap (first 5-6 minutes)
                segments = [(0, min(360, int(duration * 0.15)))]
                # Checkpoints at 25%, 50%, 75%
                for frac in [0.25, 0.50, 0.75]:
                    st = int(duration * frac)
                    segments.append((st, 60))

                part_files = []
                for idx, (st, length) in enumerate(segments):
                    part_wav = os.path.join(td, f"seg_{idx}.wav")
                    cmd = [
                        ffmpeg_bin, "-ss", str(st), "-t", str(length),
                        "-i", video_path, "-vn", "-acodec", "pcm_s16le",
                        "-ar", "16000", "-ac", "1",
                        part_wav, "-y"
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                    if res.returncode == 0 and os.path.exists(part_wav):
                        part_files.append(part_wav)

                if not part_files:
                    return False

                # Concatenate the audio segments into audio_path using FFmpeg concat
                concat_list = os.path.join(td, "concat.txt")
                slash = "/"
                with open(concat_list, "w", encoding="utf-8") as f:
                    for pf in part_files:
                        f.write(f"file '{pf.replace(os.sep, slash)}'\n")

                concat_cmd = [
                    ffmpeg_bin, "-f", "concat", "-safe", "0",
                    "-i", concat_list, "-c", "copy",
                    audio_path, "-y"
                ]
                res_concat = subprocess.run(concat_cmd, capture_output=True, text=True, timeout=30)
                return res_concat.returncode == 0 and os.path.exists(audio_path)
    except Exception as e:
        print(f"Audio extraction error with {ffmpeg_bin}: {e}")
        return False


def _check_translation_quality(text, detected_language):
    """
    Check if a Whisper translation is high enough quality to use for educational summarization.
    The 'tiny' model often hallucinates or produces incoherent output when translating noisy
    non-English (e.g. Hindi) educational audio. This function returns False if the translation
    is detected as garbled, causing the pipeline to fall through to visual OCR extraction instead.
    """
    if not text or len(text) < 50:
        return False

    words = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
    if len(words) < 10:
        return False

    # Detect high repetition: e.g. "in the second time in the second time in the second time"
    # Create bigram (2-word pair) repetition ratio
    bigrams = [words[i] + " " + words[i+1] for i in range(len(words)-1)]
    if len(bigrams) > 0:
        unique_bigrams = set(bigrams)
        repetition_ratio = 1.0 - (len(unique_bigrams) / len(bigrams))
        if repetition_ratio > 0.35:
            print(f"[!] High repetition ratio {repetition_ratio:.2f} — translation appears garbled.")
            return False

    # For English audio, always pass
    if detected_language in ("en", "english"):
        return True

    # For non-English audio (Hindi, etc.), require coherent English vocabulary
    # Detect low educational content: too many filler/nonsense phrases common in bad MT output
    filler_phrases = [
        "the road", "the car", "i am going", "we can", "they took",
        "the second time", "the first time", "i will have", "you will have",
        "in the road", "in the building", "how did you start",
        "new car", "the one who", "what happened"
    ]
    text_lower = text.lower()
    filler_hits = sum(1 for phrase in filler_phrases if phrase in text_lower)
    if filler_hits >= 3:
        print(f"[!] Detected {filler_hits} common garbled-translation phrases — output is not educationally relevant.")
        return False

    return True


def get_whisper_model(force_reload=False):
    """
    Load Faster-Whisper ONCE globally, auto-detecting CPU (int8) vs GPU (float16)
    and CPU thread count so individual jobs never pay model-load overhead.
    """
    global _WHISPER_MODEL, _WHISPER_MODEL_NAME
    whisper_model_name = os.getenv("WHISPER_MODEL", "base").strip() or "base"

    with _WHISPER_MODEL_LOCK:
        if _WHISPER_MODEL is not None and _WHISPER_MODEL_NAME == whisper_model_name and not force_reload:
            return _WHISPER_MODEL

        from faster_whisper import WhisperModel
        device = "cpu"
        compute_type = "int8"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
                compute_type = "float16"
        except Exception:
            pass

        cpu_threads = max(1, os.cpu_count() or 4)
        print(f"[*] Loading global Faster-Whisper model '{whisper_model_name}' (device={device}, compute_type={compute_type}, cpu_threads={cpu_threads})...")
        _WHISPER_MODEL = WhisperModel(
            whisper_model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        _WHISPER_MODEL_NAME = whisper_model_name
        return _WHISPER_MODEL


def transcribe_audio(audio_path, language=None):
    """
    Transcribe audio and return (transcript_text, segments_list).
    Each segment in segments_list is {"start_sec": float, "end_sec": float, "text": str}.
    Priority:
    1. Global Faster-Whisper model (beam_size=1, vad_filter=True, condition_on_previous_text=False)
    2. Gemini AI multimodal audio (if configured and Whisper unavailable/low-quality)
    3. Google SpeechRecognition with NLP sentence boundary restoration
    """
    # 1. Try local Faster-Whisper first (reusing the global singleton loaded at app start)
    try:
        model = get_whisper_model()
        lang_hint = (language or os.getenv("WHISPER_LANGUAGE", "")).strip().lower() or None
        if lang_hint and "-" in lang_hint:
            lang_hint = lang_hint.split("-")[0]
        if lang_hint and len(lang_hint) > 3:
            lang_hint = lang_hint[:2]
        task_mode = "transcribe" if lang_hint == "en" else "translate"

        print(f"[*] Transcribing audio with global Faster-Whisper ({_WHISPER_MODEL_NAME}, lang={lang_hint or 'auto'})...")
        segments, info = model.transcribe(
            audio_path,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
            language=lang_hint,
            task=task_mode,
        )
        text_chunks = []
        whisper_segments = []
        for s in segments:
            seg_text = s.text.strip()
            if seg_text:
                text_chunks.append(seg_text)
                whisper_segments.append({
                    "start_sec": round(float(s.start), 2),
                    "end_sec": round(float(s.end), 2),
                    "text": seg_text
                })

        if text_chunks:
            full_whisper_text = " ".join(text_chunks)
            print(f"[*] Faster-Whisper transcribed {len(full_whisper_text)} characters ({len(whisper_segments)} segments, language: {info.language}).")
            if _check_translation_quality(full_whisper_text, info.language):
                return full_whisper_text, whisper_segments
            else:
                print(f"[!] Translation quality too low (language={info.language}) — trying fallback.")
                return None, []
    except Exception as e:
        print(f"Faster-Whisper error: {e}")

    # 2. Try Gemini API direct audio transcription if configured
    if has_gemini_api_key():
        try:
            import google.generativeai as genai
            genai.configure(api_key=os.getenv("GEMINI_API_KEY", "").strip())
            print("[*] Uploading audio to Gemini for speech-to-text transcription...")
            uploaded_audio = genai.upload_file(path=audio_path)
            model = get_gemini_model()
            response = model.generate_content([
                "Please generate a complete, accurate, punctuated transcript of this educational audio recording:",
                uploaded_audio
            ])
            try:
                genai.delete_file(uploaded_audio.name)
            except Exception:
                pass
            if response and response.text:
                print(f"[*] Gemini transcribed {len(response.text)} characters successfully!")
                return response.text.strip(), []
        except Exception as e:
            print(f"Gemini audio transcription error: {e}")

    # 3. Try SpeechRecognition (free Google STT) with boundary normalizer
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(audio_path) as source:
            print("[*] Transcribing audio with SpeechRecognition engine...")
            audio_data = r.record(source)
            text = r.recognize_google(audio_data)
            if text:
                print(f"[*] SpeechRecognition transcribed {len(text)} characters.")
                normalized_sents = nlp_engine.normalize_and_segment(text)
                if normalized_sents:
                    return " ".join(normalized_sents), []
                return text.strip(), []
    except Exception as e:
        print(f"SpeechRecognition fallback error: {e}")

    return None, []


def extract_video_visual_content_local(video_path, status_callback=None):
    """
    Extract educational content from video frames using fast FFmpeg keyframe seeking
    and Local Windows OCR (winocr).
    Samples frames across video duration using rapid container keyframe seeks (-ss before -i),
    extracts on-screen text, deduplicates, and returns a formatted chronological visual transcript string.
    Works rapidly across short videos and 10+ hour multi-hour courses alike without timing out.
    """
    from PIL import Image

    duration = get_video_duration(video_path)
    # Determine sample count adaptively
    if duration <= 15:
        sample_count = max(4, int(duration / 2.0))
    elif duration <= 60:
        sample_count = max(8, int(duration / 3.0))
    elif duration <= 300:
        sample_count = max(15, int(duration / 10.0))
    elif duration <= 1800:
        sample_count = max(25, int(duration / 40.0))
    elif duration <= 3600:
        # 30-60 minutes: sample 40 keyframes for solid topic coverage
        sample_count = 40
    else:
        # For long courses (1 hour up to 10+ hours): sample 80 keyframes
        # At ~1 frame per 500 seconds across 10 hours, this captures all major topic transitions
        sample_count = 80

    if sample_count < 2:
        sample_count = 2

    timestamps = [int(duration * i / (sample_count - 1)) for i in range(sample_count)]
    ffmpeg_bin = get_ffmpeg_binary()

    if status_callback:
        status_callback(f"Extracting {sample_count} keyframes across video for visual analysis...", 30)

    scenes = []
    last_seen_words = set()

    with tempfile.TemporaryDirectory() as temp_dir:
        for idx, ts in enumerate(timestamps):
            frame_path = os.path.join(temp_dir, f"frame_{idx:04d}.jpg")
            # Fast keyframe seeking using -ss before -i (<50ms per frame)
            cmd = [
                ffmpeg_bin, "-ss", str(ts), "-i", video_path,
                "-frames:v", "1", "-q:v", "2",
                frame_path, "-y"
            ]
            try:
                subprocess.run(cmd, capture_output=True, timeout=12)
            except Exception:
                continue

            if not os.path.exists(frame_path):
                continue

            if status_callback and (idx % max(1, sample_count // 5) == 0 or idx == sample_count - 1):
                progress = 30 + int((idx / sample_count) * 30)
                status_callback(f"Reading on-screen text ({idx+1}/{sample_count} keyframes)...", progress)

            frame_text = ""
            try:
                import winocr
                img = Image.open(frame_path)
                ocr_res = winocr.recognize_pil_sync(img, lang="en")
                if ocr_res and "lines" in ocr_res and len(ocr_res["lines"]) > 0:
                    raw_lines = [l.get("text", "").strip() for l in ocr_res["lines"] if isinstance(l, dict) and l.get("text", "").strip()]
                    # Group fragmented lines into coherent concept blocks
                    grouped_blocks = []
                    curr_block = []
                    concept_pat = r'^(?:(?:print|input|len|type|range|int|float|str|sum|max|min|abs|round|sorted|map|filter|open|list|dict|set|tuple|help|bool)\b|[a-zA-Z0-9_]+\(\)|[-*•#]|\d+[.)]|important\b|top\b|step\b|def\b|class\b)'
                    for l in raw_lines:
                        # Clean common OCR typos on common function names
                        l_clean = re.sub(r'\bfloat\s+[0oO]\b', 'float()', l, flags=re.I)
                        l_clean = re.sub(r'\binto\s+(?=Converts\b)', 'int() ', l_clean, flags=re.I)
                        if re.match(concept_pat, l_clean, re.I):
                            if curr_block:
                                grouped_blocks.append(" ".join(curr_block))
                                curr_block = []
                        curr_block.append(l_clean)
                    if curr_block:
                        grouped_blocks.append(" ".join(curr_block))
                    frame_text = "\n".join(grouped_blocks)
                elif ocr_res and "text" in ocr_res:
                    frame_text = ocr_res["text"].strip()
            except Exception as e:
                print(f"Keyframe {idx} OCR error: {e}")
                continue

            if not frame_text:
                continue

            cleaned_text = frame_text.strip()

            # Deduplication: check word overlap with previous frame
            words = set(re.findall(r'\b[a-zA-Z0-9_-]{2,}\b', cleaned_text.lower()))
            if not words:
                continue

            if last_seen_words:
                jaccard = len(words.intersection(last_seen_words)) / max(len(words.union(last_seen_words)), 1)
                # If > 55% of words are shared, treat as the same slide/screen
                if jaccard > 0.55:
                    if len(words) > len(last_seen_words) and scenes:
                        scenes[-1] = (scenes[-1][0], cleaned_text)
                        last_seen_words = words
                    continue

            last_seen_words = words
            if duration >= 3600:
                h = ts // 3600
                m = (ts % 3600) // 60
                s = ts % 60
                timestamp_str = f"{h:02d}:{m:02d}:{s:02d}"
            else:
                m = ts // 60
                s = ts % 60
                timestamp_str = f"{m:02d}:{s:02d}"
            scenes.append((timestamp_str, cleaned_text))

        if not scenes:
            print("[!] No readable text detected in video frames.")
            return None

        # Format into a coherent visual transcript
        formatted_blocks = []
        for ts, text in scenes:
            formatted_blocks.append(f"[{ts}] On-Screen Slide / Demonstration:\n{text}")

        visual_transcript = "\n\n".join(formatted_blocks)
        print(f"[*] Local Visual OCR extracted {len(scenes)} distinct visual scenes ({len(visual_transcript)} chars).")
        return visual_transcript


def analyze_video_visual_gemini(video_path, status_callback=None):
    """
    Use Gemini Multimodal Video Understanding to analyze video frames, on-screen text,
    slides, diagrams, code, and demonstrations.
    Returns dict with keys: transcript, summary, key_points, topics.
    """
    if not has_gemini_api_key():
        return None

    try:
        import google.generativeai as genai
        import time
        genai.configure(api_key=os.getenv("GEMINI_API_KEY", "").strip())
        if status_callback:
            status_callback("Uploading video to Gemini Multimodal AI...", 30)
        print("[*] Uploading video to Gemini for Multimodal Visual & Content Analysis...")
        uploaded_video = genai.upload_file(path=video_path)

        # Wait for file processing
        attempts = 0
        while uploaded_video.state.name == "PROCESSING" and attempts < 30:
            time.sleep(2)
            uploaded_video = genai.get_file(uploaded_video.name)
            attempts += 1
            if status_callback:
                status_callback("Gemini AI is analyzing video frames...", 35 + min(15, attempts))

        if uploaded_video.state.name != "ACTIVE":
            print(f"Gemini video processing state: {uploaded_video.state.name}")
            return None

        model = get_gemini_model()

        if status_callback:
            status_callback("Extracting on-screen concepts, slides, and code...", 55)

        # 1. Detailed visual chronological transcript / content log
        prompt_transcript = """You are an expert educational analyst. Analyze this video thoroughly. 
This video may have no spoken audio or have key visual information displayed on screen.
Watch every scene, slide, code snippet, terminal command, diagram, subtitle, and visual demonstration.
Produce a comprehensive chronological visual transcript/breakdown of all educational content shown on screen.
Format each distinct section or slide with approximate timestamp and description:
[MM:SS] Title / Slide / Demonstration:
- Detailed explanation of what is shown, taught, or demonstrated
- Transcribe any key text, code, definitions, formulas, or steps exactly as shown.

Be thorough, precise, and educational."""

        resp_transcript = model.generate_content([uploaded_video, prompt_transcript])
        transcript = resp_transcript.text.strip() if resp_transcript and resp_transcript.text else None

        # 2. Summary & Key Points using reliable JSON helper
        prompt_summary = """Based on this video, provide:
1. A coherent educational summary paragraph (150-250 words) explaining the concepts, steps, and takeaways shown.
2. Exactly 5 high-impact bullet learning points.

Output strictly as a JSON object in this format:
{
  "summary": "...",
  "key_points": ["Point 1", "Point 2", "Point 3", "Point 4", "Point 5"]
}
"""
        summary_data = call_gemini_json([uploaded_video, prompt_summary])
        summary = summary_data.get("summary") if isinstance(summary_data, dict) else None
        key_points = summary_data.get("key_points", []) if isinstance(summary_data, dict) else []

        # 3. Topics using reliable JSON helper
        prompt_topics = f"""Identify 4 to 8 main topics or concepts demonstrated or explained in this video.

{TOPIC_PROMPT_RULES}

Respond strictly with a JSON array matching the schema:
[{{"title": "Topic Name", "description": "1-2 sentence educational explanation", "key_terms": ["term1", "term2"], "timestamp_sec": 15.0, "importance": "core", "is_teaching_content": true}}]
"""
        topics = call_gemini_json([uploaded_video, prompt_topics], label="visual_topics", response_schema=TOPICS_LIST_SCHEMA)

        try:
            genai.delete_file(uploaded_video.name)
        except Exception:
            pass

        if transcript and summary and key_points:
            return {
                "transcript": transcript,
                "summary": summary,
                "key_points": key_points,
                "topics": topics
            }
    except Exception as e:
        print(f"Gemini multimodal video analysis error: {e}")

    return None


def split_text_into_chunks(text, chunk_words=SUMMARY_CHUNK_WORDS, overlap=SUMMARY_CHUNK_OVERLAP):
    """Split a long transcript into overlapping word chunks."""
    words = text.split()
    if len(words) <= chunk_words:
        return [text]

    chunks = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(words), step):
        end = start + chunk_words
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


def _summarize_chunk_worker(args):
    """Worker helper for parallel chunked Gemini summarization."""
    idx, total, chunk = args
    chunk_prompt = f"""Summarize part {idx} of {total} of this educational video transcript in 120-180 words, keeping only real teaching concepts, tools, and steps. Ignore greetings, sponsors, channel promos, and sign-offs.

Transcript Part {idx}:
{chunk}

Respond strictly with a JSON object:
{{"summary": "..."}}"""
    chunk_data = call_gemini_json(chunk_prompt, label=f"summary_chunk_{idx}")
    if not isinstance(chunk_data, dict) or not chunk_data.get("summary"):
        raise ValueError(f"Gemini returned an unexpected format for chunk {idx}.")
    return idx, f"Part {idx}: {chunk_data['summary'].strip()}"


def _topics_chunk_worker(args):
    """Worker helper for parallel chunked Gemini topic extraction."""
    idx, total, chunk = args
    chunk_prompt = f"""Identify 3 to 5 key teaching topics from part {idx} of {total} of this transcript.

{TOPIC_PROMPT_RULES}

Transcript Part {idx}:
{chunk}

Respond strictly with a JSON array:
[{{"title": "Topic Name", "description": "Brief 1-sentence explanation", "is_teaching_content": true}}]"""
    part_data = call_gemini_json(chunk_prompt, label=f"topics_chunk_{idx}")
    if isinstance(part_data, dict) and "topics" in part_data:
        part_data = part_data["topics"]
    return idx, part_data if isinstance(part_data, list) else []


def _bundle_chunk_worker(args):
    """Worker helper for parallel chunked summary + candidate topic extraction in one call per chunk."""
    idx, total, chunk = args
    chunk_prompt = f"""Analyze part {idx} of {total} of this educational video transcript and extract:
1. A focused summary (120-180 words) covering only real teaching concepts, steps, and methods.
2. 3 to 5 key teaching topics from this section.

{TOPIC_PROMPT_RULES}

Transcript Part {idx}:
{chunk}

Respond strictly with a JSON object:
{{
  "summary": "...",
  "topics": [{{"title": "Topic Name", "description": "Brief 1-sentence explanation", "key_terms": ["term1", "term2"], "importance": "core", "is_teaching_content": true}}]
}}"""
    part_data = call_gemini_json(chunk_prompt, label=f"bundle_chunk_{idx}")
    if not isinstance(part_data, dict) or not part_data.get("summary"):
        raise ValueError(f"Gemini returned an unexpected format for chunk {idx}.")
    part_topics = part_data.get("topics", [])
    return idx, f"Part {idx}: {str(part_data['summary']).strip()}", (part_topics if isinstance(part_topics, list) else [])


def generate_study_bundle_ai(transcript, segments=None, content_start_sec=None, content_end_sec=None):
    """
    Generate summary, 5 key points, and duration-scaled teaching topics from candidates + trimmed transcript:
    - Short transcripts: ONE combined Gemini JSON call instead of two sequential calls.
    - Long transcripts: parallel chunk summarization/topic extraction (ThreadPoolExecutor, max 4 workers).
    - No API key: candidate-driven local NLP engine fallback.
    """
    if not transcript or not transcript.strip():
        return None, None, None

    c_start, c_end, active_segments, active_transcript = get_trimmed_content(
        segments or [], transcript, content_start_sec=content_start_sec, content_end_sec=content_end_sec
    )
    if not active_transcript.strip():
        active_transcript = transcript
        active_segments = segments or []

    local_candidates = extract_candidate_topics(
        active_segments,
        raw_transcript=active_transcript,
        content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
    )
    cand_hint = (
        "\n\nRanked candidate topic phrases extracted from the trimmed transcript:\n"
        + json.dumps([
            {
                "title": c["title"],
                "timestamp_sec": c["timestamp_sec"],
                "key_terms": c["key_terms"],
                "supporting_sentence": c["supporting_sentence"],
            }
            for c in local_candidates
        ])
        if local_candidates else ""
    )
    topic_range_desc = _topic_count_instruction(
        active_segments, content_start_sec=c_start, content_end_sec=c_end, transcript=active_transcript
    )

    chunks = split_text_into_chunks(active_transcript)
    seg_context = format_segments_for_prompt(active_segments)
    seg_hint = (
        f"\n\nTimestamped segments (match each timestamp_sec in seconds):\n{seg_context}"
        if seg_context else ""
    )

    if has_gemini_api_key():
        if len(chunks) == 1:
            prompt = f"""You are an expert educational AI analyst. Analyze the candidate concepts and trimmed lecture transcript below and produce:
1. "summary": a clear, structured educational summary (180-300 words) covering only real teaching content.
2. "key_points": up to 5 concrete learning points (never starting with filler like So, Okay, Basically, In this video), each with "text", "timestamp_sec" (numeric seconds), and "is_teaching_content" (true or false).
3. "topics": {topic_range_desc} actually taught in the lecture, built using the candidate phrases and transcript, ordered chronologically by when they are taught.

{TOPIC_PROMPT_RULES}

Transcript:
{chunks[0]}{cand_hint}{seg_hint}

Respond strictly with a JSON object:
{{
  "summary": "...",
  "key_points": [{{"text": "Point 1", "timestamp_sec": 12.5, "is_teaching_content": true}}],
  "topics": [{{"title": "Topic Name", "description": "1-2 sentence explanation using transcript terms", "key_terms": ["term1", "term2"], "timestamp_sec": 15.0, "importance": "core", "is_teaching_content": true}}]
}}"""
            data = call_gemini_json(prompt, label="study_bundle_single", response_schema=STUDY_BUNDLE_SCHEMA)
        else:
            n_chunks = len(chunks)
            print(f"[*] Long transcript ({len(active_transcript.split())} words) -> parallel bundle over {n_chunks} chunks...")
            worker_args = [(idx, n_chunks, ch) for idx, ch in enumerate(chunks, start=1)]
            chunk_results = []
            with ThreadPoolExecutor(max_workers=min(GEMINI_MAX_WORKERS, n_chunks)) as pool:
                futures = [pool.submit(_bundle_chunk_worker, arg) for arg in worker_args]
                for fut in as_completed(futures):
                    chunk_results.append(fut.result())
            chunk_results.sort(key=lambda item: item[0])

            merged_summaries = "\n\n".join(item[1] for item in chunk_results)
            candidate_topics = list(local_candidates)
            for item in chunk_results:
                candidate_topics.extend(item[2])

            merge_prompt = f"""You are an expert educational AI analyst. Merge these section summaries and candidate topics into:
1. "summary": one cohesive final summary (200-350 words) covering only teaching content.
2. "key_points": up to 5 concrete learning points (no filler starters), each with "text", "timestamp_sec", and "is_teaching_content" (true/false).
3. "topics": {topic_range_desc}, deduplicated and ordered chronologically by when they are taught.

{TOPIC_PROMPT_RULES}

Section Summaries:
{merged_summaries}

Candidate Topics:
{json.dumps(candidate_topics)}{seg_hint}

Respond strictly with a JSON object:
{{
  "summary": "...",
  "key_points": [{{"text": "Point 1", "timestamp_sec": 12.5, "is_teaching_content": true}}],
  "topics": [{{"title": "Topic Name", "description": "1-2 sentence explanation using transcript terms", "key_terms": ["term1", "term2"], "timestamp_sec": 15.0, "importance": "core", "is_teaching_content": true}}]
}}"""
            data = call_gemini_json(merge_prompt, label="study_bundle_merge", response_schema=STUDY_BUNDLE_SCHEMA)

        if not isinstance(data, dict) or not data.get("summary"):
            raise ValueError("Gemini study bundle response missing 'summary'.")

        cleaned_sum = clean_summary_text(str(data["summary"]).strip())
        norm_points = normalize_key_points(data.get("key_points") or [], segments=active_segments)
        filtered_points = filter_key_points_items(
            norm_points, trimmed_text=active_transcript, content_start_sec=c_start, content_end_sec=c_end
        )[:5]
        raw_topics = data.get("topics") or []
        norm_topics = normalize_topics(raw_topics if isinstance(raw_topics, list) else [], segments=active_segments)
        filtered_topics = clean_topics(
            norm_topics,
            segments=active_segments or segments,
            content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
            raw_transcript=active_transcript,
        )
        return cleaned_sum, filtered_points, filtered_topics

    # Offline fallback
    if transcript != DEMO_TRANSCRIPT:
        s_val, kp_val = generate_summary_ai(
            transcript, segments=segments, content_start_sec=content_start_sec, content_end_sec=content_end_sec
        )
        t_val = extract_topics_ai(
            transcript, segments=segments, content_start_sec=content_start_sec, content_end_sec=content_end_sec
        )
        return s_val, kp_val, t_val
    return None, None, None


def generate_summary_ai(transcript, segments=None, content_start_sec=None, content_end_sec=None):
    """
    Generate educational summary and top 5 key points (with timestamp_sec) using Gemini AI
    (parallel chunks for long transcripts) or the offline Local NLP Engine when no API key is configured.
    """
    if not transcript or not transcript.strip():
        return None, None

    c_start, c_end, active_segments, active_transcript = get_trimmed_content(
        segments or [], transcript, content_start_sec=content_start_sec, content_end_sec=content_end_sec
    )
    if not active_transcript.strip():
        active_transcript = transcript
        active_segments = segments or []

    chunks = split_text_into_chunks(active_transcript)
    seg_context = format_segments_for_prompt(active_segments)
    seg_hint = (
        f"\n\nTimestamped segments (match each key point's timestamp_sec in seconds):\n{seg_context}"
        if seg_context else ""
    )

    if has_gemini_api_key():
        if len(chunks) == 1:
            prompt = f"""You are an expert educational AI analyst. Analyze the following video transcript and produce:
1. A clear, comprehensive, well-structured educational summary (180-300 words) covering only the actual lesson content.
2. Exactly 5 high-impact, actionable learning key points, each with "text", "timestamp_sec" (numeric seconds matching the segments below), and "is_teaching_content" (true or false).

{TOPIC_PROMPT_RULES}

Transcript:
{chunks[0]}{seg_hint}

Respond strictly with a JSON object in this format:
{{
  "summary": "...",
  "key_points": [
    {{"text": "Point 1", "timestamp_sec": 12.5, "is_teaching_content": true}},
    {{"text": "Point 2", "timestamp_sec": 45.0, "is_teaching_content": true}}
  ]
}}"""
            data = call_gemini_json(prompt, label="summary_single")
        else:
            n_chunks = len(chunks)
            print(f"[*] Long transcript ({len(active_transcript.split())} words) -> parallel summarizing {n_chunks} chunks...")
            worker_args = [(idx, n_chunks, ch) for idx, ch in enumerate(chunks, start=1)]
            chunk_results = []
            with ThreadPoolExecutor(max_workers=min(GEMINI_MAX_WORKERS, n_chunks)) as pool:
                futures = [pool.submit(_summarize_chunk_worker, arg) for arg in worker_args]
                for fut in as_completed(futures):
                    chunk_results.append(fut.result())
            chunk_results.sort(key=lambda item: item[0])
            merged_input = "\n\n".join(item[1] for item in chunk_results)

            merge_prompt = f"""You are an expert educational AI analyst. Merge the following section summaries from one video into:
1. One cohesive, well-structured final summary (200-350 words) covering the teaching content from start to finish.
2. Exactly 5 high-impact top key points, each with "text", "timestamp_sec" (numeric seconds matching the segments below if provided), and "is_teaching_content" (true or false).

{TOPIC_PROMPT_RULES}

Section Summaries:
{merged_input}{seg_hint}

Respond strictly with a JSON object in this format:
{{
  "summary": "...",
  "key_points": [
    {{"text": "Point 1", "timestamp_sec": 12.5, "is_teaching_content": true}}
  ]
}}"""
            data = call_gemini_json(merge_prompt, label="summary_merge")

        if not isinstance(data, dict) or not data.get("summary") or not isinstance(data.get("key_points"), list):
            raise ValueError("Gemini summary response missing 'summary' or 'key_points'.")

        cleaned_sum = clean_summary_text(str(data["summary"]).strip())
        norm_points = normalize_key_points(data["key_points"], segments=active_segments)
        filtered_points = filter_key_points_items(
            norm_points, trimmed_text=active_transcript, content_start_sec=c_start, content_end_sec=c_end
        )[:5]
        return cleaned_sum, filtered_points

    # Offline fallback (no API key): Local NLP Engine with chunk-and-merge for long transcripts
    if transcript != DEMO_TRANSCRIPT:
        if len(chunks) == 1:
            raw_sum, raw_kps = nlp_engine.generate_accurate_summary(active_transcript)
        else:
            chunk_summaries = []
            for chunk in chunks:
                part_summary, _ = nlp_engine.generate_accurate_summary(chunk)
                if part_summary:
                    chunk_summaries.append(part_summary)
            merged_text = "\n\n".join(chunk_summaries) if chunk_summaries else active_transcript
            raw_sum, raw_kps = nlp_engine.generate_accurate_summary(merged_text)
        cleaned_sum = clean_summary_text(raw_sum or "")
        norm_points = normalize_key_points(raw_kps, segments=active_segments)
        filtered_points = filter_key_points_items(
            norm_points, trimmed_text=active_transcript, content_start_sec=c_start, content_end_sec=c_end
        )[:5]
        return cleaned_sum, filtered_points

    return None, None


def extract_topics_ai(transcript, segments=None, content_start_sec=None, content_end_sec=None):
    """Extract important teaching topics from candidates + trimmed transcript using Gemini AI or candidate-based local NLP."""
    if not transcript or not transcript.strip():
        return None

    c_start, c_end, active_segments, active_transcript = get_trimmed_content(
        segments or [], transcript, content_start_sec=content_start_sec, content_end_sec=content_end_sec
    )
    if not active_transcript.strip():
        active_transcript = transcript
        active_segments = segments or []

    content_range = (c_start, c_end) if c_start is not None and c_end is not None else None
    local_candidates = extract_candidate_topics(
        active_segments, raw_transcript=active_transcript, content_range=content_range
    )
    cand_hint = (
        "\n\nRanked candidate topic phrases extracted from the trimmed transcript:\n"
        + json.dumps([
            {
                "title": c["title"],
                "timestamp_sec": c["timestamp_sec"],
                "key_terms": c["key_terms"],
                "supporting_sentence": c["supporting_sentence"],
            }
            for c in local_candidates
        ])
        if local_candidates else ""
    )
    topic_range_desc = _topic_count_instruction(
        active_segments, content_start_sec=c_start, content_end_sec=c_end, transcript=active_transcript
    )

    chunks = split_text_into_chunks(active_transcript)
    seg_context = format_segments_for_prompt(active_segments)
    seg_hint = (
        f"\n\nTimestamped segments (match each topic's timestamp_sec in seconds):\n{seg_context}"
        if seg_context else ""
    )

    if has_gemini_api_key():
        if len(chunks) == 1:
            prompt = f"""Based on these extracted candidates and the trimmed lecture transcript, select and refine {topic_range_desc} actually taught in the lecture.

{TOPIC_PROMPT_RULES}

Transcript:
{chunks[0]}{cand_hint}{seg_hint}

Respond strictly with a JSON array matching the schema:
[{{"title": "Topic Name", "description": "1-2 sentence explanation using transcript words", "key_terms": ["term1", "term2"], "timestamp_sec": 15.0, "importance": "core", "is_teaching_content": true}}]"""
            data = call_gemini_json(prompt, label="topics_single", response_schema=TOPICS_LIST_SCHEMA)
        else:
            n_chunks = len(chunks)
            worker_args = [(idx, n_chunks, ch) for idx, ch in enumerate(chunks, start=1)]
            chunk_results = []
            with ThreadPoolExecutor(max_workers=min(GEMINI_MAX_WORKERS, n_chunks)) as pool:
                futures = [pool.submit(_topics_chunk_worker, arg) for arg in worker_args]
                for fut in as_completed(futures):
                    chunk_results.append(fut.result())
            chunk_results.sort(key=lambda item: item[0])
            candidate_topics = list(local_candidates)
            for _, part_list in chunk_results:
                candidate_topics.extend(part_list)

            merge_prompt = f"""Merge and deduplicate these candidate topics into {topic_range_desc} covering the full video in chronological order.

{TOPIC_PROMPT_RULES}

Candidate Topics:
{json.dumps(candidate_topics)}{seg_hint}

Respond strictly with a JSON array of objects matching the schema:
[{{"title": "Topic Name", "description": "1-2 sentence explanation using transcript words", "key_terms": ["term1", "term2"], "timestamp_sec": 15.0, "importance": "core", "is_teaching_content": true}}]"""
            data = call_gemini_json(merge_prompt, label="topics_merge", response_schema=TOPICS_LIST_SCHEMA)

        if isinstance(data, dict) and isinstance(data.get("topics"), list):
            data = data["topics"]
        if not isinstance(data, list) or not data:
            raise ValueError("Gemini topics response was not a non-empty JSON array.")
        norm_topics = normalize_topics(data, segments=active_segments)
        return clean_topics(
            norm_topics,
            segments=active_segments or segments,
            content_range=content_range,
            raw_transcript=active_transcript,
        )

    # Offline fallback (no API key): candidate-driven Local NLP Engine
    if transcript != DEMO_TRANSCRIPT:
        topics = nlp_engine.extract_accurate_topics(
            active_transcript,
            segments=active_segments or segments,
            content_range=content_range,
        )
        norm_topics = normalize_topics(topics or [], segments=active_segments)
        return clean_topics(
            norm_topics,
            segments=active_segments or segments,
            content_range=content_range,
            raw_transcript=active_transcript,
        )

    return None


def generate_quiz_ai(transcript, difficulty="medium", count=5, segments=None, content_start_sec=None, content_end_sec=None):
    """Generate MCQ quiz questions from trimmed teaching content using Gemini AI or Local NLP Engine."""
    c_start, c_end, active_segments, active_transcript = get_trimmed_content(
        segments or [], transcript or "", content_start_sec=content_start_sec, content_end_sec=content_end_sec
    )
    if not active_transcript.strip():
        active_transcript = transcript or ""
        active_segments = segments or []

    seg_context = format_segments_for_prompt(active_segments)
    seg_hint = (
        f"\n\nTimestamped segments (include 'source_timestamp_sec' in seconds for each question):\n{seg_context}"
        if seg_context else ""
    )

    if has_gemini_api_key():
        difficulty_desc = {
            "easy": "basic recall and simple understanding questions",
            "medium": "conceptual and application-based questions",
            "hard": "analytical, comparison, and reasoning questions"
        }

        prompt = f"""Based on this video transcript, generate exactly {count} multiple-choice quiz questions covering only actual concepts taught in the lecture.
Do NOT ask questions about channel greetings, speaker introductions, sponsors, subscribe reminders, or sign-offs.

Difficulty level: {difficulty} ({difficulty_desc.get(difficulty, 'conceptual')})

Transcript:
{active_transcript[:80000]}{seg_hint}

Respond strictly with a JSON array of question objects. Each object must have:
- "question": the question text
- "option_a": first option
- "option_b": second option
- "option_c": third option
- "option_d": fourth option
- "correct_answer": letter of correct answer ("A", "B", "C", or "D")
- "explanation": brief explanation of why the answer is correct
- "source_timestamp_sec": numeric seconds where this topic is explained in the video (or null if unknown)"""

        questions = call_gemini_json(prompt)
        if isinstance(questions, dict) and isinstance(questions.get("questions"), list):
            questions = questions["questions"]
        if not isinstance(questions, list):
            raise ValueError("Gemini quiz response was not a JSON array.")

        valid = []
        for q in questions:
            if isinstance(q, dict) and all(k in q for k in ["question", "option_a", "option_b", "option_c", "option_d", "correct_answer", "explanation"]):
                if _is_meta_topic_or_point(q.get("question", "")):
                    continue
                if str(q["correct_answer"]).upper() in ["A", "B", "C", "D"]:
                    q["correct_answer"] = str(q["correct_answer"]).upper()
                    ts = parse_timestamp_sec(q.get("source_timestamp_sec"))
                    if _timestamp_outside_range(ts, c_start, c_end) and active_segments:
                        ts = match_text_to_segment_timestamp(f"{q['question']} {q['explanation']}", active_segments)
                    if ts is None and active_segments:
                        ts = match_text_to_segment_timestamp(f"{q['question']} {q['explanation']}", active_segments)
                    q["source_timestamp_sec"] = ts
                    valid.append(q)
        if valid:
            return valid[:count]
        raise ValueError("Gemini returned no valid quiz questions.")

    # Fallback to Local NLP Engine with realistic distractors
    if active_transcript and transcript != DEMO_TRANSCRIPT:
        questions = nlp_engine.generate_accurate_quiz(active_transcript, count=count)
        if questions:
            for q in questions:
                if active_segments and q.get("source_timestamp_sec") is None:
                    q["source_timestamp_sec"] = match_text_to_segment_timestamp(
                        f"{q.get('question', '')} {q.get('explanation', '')}", active_segments
                    )
            return questions

    return None

def extract_youtube_id(url):
    """Validate that url is a youtube.com or youtu.be link and return its 11-char video ID."""
    if not url or not isinstance(url, str):
        return None
    raw = url.strip()
    try:
        parsed = urlparse(raw)
    except Exception:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("m."):
        host = host[2:]

    vid = None
    if host == "youtu.be":
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            vid = parts[0]
    elif host in ("youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
                vid = parts[1]
    else:
        return None

    if vid and re.fullmatch(r"[a-zA-Z0-9_-]{11}", vid):
        return vid
    return None


def friendly_yt_error(exc):
    """Translate yt-dlp exceptions into clear, student-friendly failure messages."""
    msg = str(exc or "").strip()
    lower = msg.lower()
    if "private video" in lower or "this video is private" in lower:
        return "This YouTube video is private and cannot be downloaded."
    if "sign in to confirm your age" in lower or "age-restricted" in lower or "confirm your age" in lower:
        return "This YouTube video is age-restricted and cannot be accessed."
    if "live" in lower and ("stream" in lower or "premiere" in lower or "not supported" in lower or "upcoming" in lower):
        return "Live streams and upcoming premieres are not supported."
    if "video unavailable" in lower or "unavailable" in lower or "removed" in lower or "does not exist" in lower:
        return "This YouTube video is unavailable or has been removed."
    if "too long" in lower or "maximum allowed duration" in lower:
        return msg
    return f"YouTube download failed: {msg or 'Unknown yt-dlp error'}"


def _parse_vtt_ts(ts_str):
    """Parse VTT/SRT timestamp like '00:01:02.345' or '01:02,345' to float seconds."""
    cleaned = ts_str.strip().replace(",", ".")
    parts = cleaned.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
    except ValueError:
        return None
    return None


def parse_caption_file_to_segments(caption_path):
    """
    Parse VTT/SRT subtitle file, remove duplicate rolling auto-caption lines,
    and merge short lines into 5-15 second segments.
    """
    with open(caption_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    # Split cues cleanly on timestamp arrow lines
    ts_re = re.compile(
        r"((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
    )
    raw_cues = []
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        m = ts_re.search(lines[i])
        if m:
            st = _parse_vtt_ts(m.group(1))
            en = _parse_vtt_ts(m.group(2))
            i += 1
            cue_lines = []
            while i < len(lines) and lines[i].strip() != "" and not ts_re.search(lines[i]):
                # Strip inline VTT tags (<00:00:01.000>, <c>, </c>, HTML entities)
                clean = re.sub(r"<[^>]+>", "", lines[i])
                clean = html_lib.unescape(clean).strip()
                if clean and not clean.isdigit() and not re.fullmatch(r"\[[^\]]+\]", clean):
                    cue_lines.append(clean)
                i += 1
            if st is not None and en is not None and en >= st and cue_lines:
                raw_cues.append((st, en, cue_lines))
        else:
            i += 1

    # Deduplicate overlapping/repeated rolling lines generated by YouTube auto-captions
    deduped = []
    last_lines = []
    for st, en, cue_lines in raw_cues:
        fresh = []
        for ln in cue_lines:
            norm = re.sub(r"\s+", " ", ln.lower()).strip()
            if not norm:
                continue
            if norm in last_lines:
                continue
            fresh.append(ln)
        if cue_lines:
            last_lines = [re.sub(r"\s+", " ", x.lower()).strip() for x in cue_lines[-3:]]
        if fresh:
            deduped.append((st, en, " ".join(fresh)))

    if not deduped:
        return []

    # Merge short caption lines into 5 to 15 second segments
    merged = []
    cur_start, cur_end, cur_parts = None, None, []
    for st, en, txt in deduped:
        if cur_start is None:
            cur_start, cur_end, cur_parts = st, en, [txt]
            continue
        cur_span = cur_end - cur_start
        next_span = en - cur_start
        if cur_span < 5.0 or (next_span <= 15.0 and len(" ".join(cur_parts)) < 260):
            cur_end = max(cur_end, en)
            cur_parts.append(txt)
        else:
            merged.append({
                "start_sec": round(cur_start, 2),
                "end_sec": round(cur_end, 2),
                "text": " ".join(cur_parts).strip(),
            })
            cur_start, cur_end, cur_parts = st, en, [txt]

    if cur_start is not None and cur_parts:
        merged.append({
            "start_sec": round(cur_start, 2),
            "end_sec": round(cur_end, 2),
            "text": " ".join(cur_parts).strip(),
        })
    return merged


def _pick_caption_lang(sub_dict):
    """Choose English first (en, en-US, etc.), otherwise return the first available track key."""
    if not isinstance(sub_dict, dict) or not sub_dict:
        return None
    for preferred in ("en", "en-US", "en-GB", "en-orig"):
        if preferred in sub_dict:
            return preferred
    for lang_key in sub_dict.keys():
        if str(lang_key).lower().startswith("en"):
            return lang_key
    return next(iter(sub_dict.keys()))


def fetch_youtube_captions(youtube_url):
    """
    Check YouTube subtitles with yt-dlp (manual first, then auto-generated; English first)
    WITHOUT downloading audio/video. Returns (transcript, segments, title, duration, language).
    """
    yt_id = extract_youtube_id(youtube_url)
    if not yt_id:
        raise ValueError("Invalid YouTube URL. Please enter a valid youtube.com or youtu.be link.")

    import yt_dlp

    base_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(base_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)

    if not info:
        raise ValueError("This YouTube video is unavailable.")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise ValueError("Live streams and upcoming premieres are not supported.")

    duration = float(info.get("duration") or 0)
    max_seconds = MAX_YT_MINUTES * 60
    if duration > max_seconds:
        raise ValueError(
            f"YouTube video is too long ({int(duration // 60)} min). Maximum allowed duration is {MAX_YT_MINUTES} minutes."
        )

    title = (info.get("title") or f"YouTube Video ({yt_id})").strip()
    video_lang = (info.get("language") or "").strip() or None

    manual_subs = info.get("subtitles") or {}
    auto_subs = info.get("automatic_captions") or {}
    lang = _pick_caption_lang(manual_subs)
    use_auto = False
    if not lang:
        lang = _pick_caption_lang(auto_subs)
        use_auto = bool(lang)

    if not lang:
        return None, [], title, duration, video_lang

    with tempfile.TemporaryDirectory() as sub_dir:
        sub_opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
            "writesubtitles": not use_auto,
            "writeautomaticsub": use_auto,
            "subtitleslangs": [lang],
            "subtitlesformat": "vtt/srt/best",
            "outtmpl": os.path.join(sub_dir, "subs.%(ext)s"),
        }
        try:
            with yt_dlp.YoutubeDL(sub_opts) as ydl:
                ydl.download([youtube_url])
        except Exception as e:
            print(f"[!] Caption download note (falling back to audio): {e}")
            return None, [], title, duration, video_lang

        cap_files = [
            os.path.join(sub_dir, fn)
            for fn in os.listdir(sub_dir)
            if fn.lower().endswith((".vtt", ".srt"))
        ]
        if not cap_files:
            return None, [], title, duration, video_lang

        segments = parse_caption_file_to_segments(cap_files[0])
        transcript_text = " ".join(s["text"] for s in segments if s.get("text")).strip()
        if is_meaningful_speech(transcript_text):
            print(f"[*] Fetched YouTube captions ({lang}, {'auto' if use_auto else 'manual'}): {len(segments)} segments.")
            return transcript_text, segments, title, duration, lang

    return None, [], title, duration, video_lang


def download_youtube_audio(youtube_url):
    """
    Inspect YouTube metadata with yt-dlp (checking live status and MAX_YT_MINUTES)
    and download the smallest audio-only stream into uploads/.
    Returns (audio_path, audio_filename, title, duration_sec, language).
    """
    yt_id = extract_youtube_id(youtube_url)
    if not yt_id:
        raise ValueError("Invalid YouTube URL. Please enter a valid youtube.com or youtu.be link.")

    import yt_dlp

    ffmpeg_bin = get_ffmpeg_binary()
    base_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    if ffmpeg_bin and os.path.isabs(ffmpeg_bin):
        base_opts["ffmpeg_location"] = os.path.dirname(ffmpeg_bin)

    # Step 1: Read metadata first without downloading
    with yt_dlp.YoutubeDL(base_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)

    if not info:
        raise ValueError("This YouTube video is unavailable.")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise ValueError("Live streams and upcoming premieres are not supported.")

    duration = float(info.get("duration") or 0)
    max_seconds = MAX_YT_MINUTES * 60
    if duration > max_seconds:
        raise ValueError(
            f"YouTube video is too long ({int(duration // 60)} min). Maximum allowed duration is {MAX_YT_MINUTES} minutes."
        )

    title = (info.get("title") or f"YouTube Video ({yt_id})").strip()
    yt_language = (info.get("language") or "").strip() or None

    # Step 2: Download smallest audio-only stream with a UUID filename in uploads/
    audio_uuid = uuid.uuid4().hex
    outtmpl = os.path.join(UPLOAD_FOLDER, f"{audio_uuid}.%(ext)s")
    dl_opts = dict(base_opts)
    dl_opts.update({
        "format": "worstaudio[ext=m4a]/worstaudio/bestaudio[abr<=96]/bestaudio",
        "outtmpl": outtmpl,
    })

    with yt_dlp.YoutubeDL(dl_opts) as ydl:
        dl_info = ydl.extract_info(youtube_url, download=True)

    downloaded_path = None
    ext = (dl_info.get("ext") or "").strip() if isinstance(dl_info, dict) else ""
    if ext:
        candidate = os.path.join(UPLOAD_FOLDER, f"{audio_uuid}.{ext}")
        if os.path.isfile(candidate):
            downloaded_path = candidate

    if not downloaded_path:
        matches = glob.glob(os.path.join(UPLOAD_FOLDER, f"{audio_uuid}.*"))
        if matches:
            downloaded_path = matches[0]

    if not downloaded_path or not os.path.isfile(downloaded_path):
        raise RuntimeError("Audio download did not produce a readable file.")

    return downloaded_path, os.path.basename(downloaded_path), title, duration, yt_language


def process_video_pipeline(video_id, video_path, job_id=None):
    """Run the background video processing worker thread with per-step job tracking."""
    conn = get_db()

    def update_status(job_status, progress, message=None, compat_stage=None):
        """Update both the persistent jobs table and in-memory compatibility tracker."""
        info = {"stage": compat_stage or job_status, "progress": progress}
        if message:
            info["message"] = message
        processing_status[video_id] = info
        if job_id is not None:
            update_job(job_id, job_status, progress)

    def fail_job(progress, error_msg):
        """Mark the job and video as failed with a readable error message."""
        print(f"Pipeline error (video={video_id}, job={job_id}): {error_msg}")
        processing_status[video_id] = {"stage": "error", "progress": progress, "message": error_msg}
        if job_id is not None:
            update_job(job_id, "failed", progress, error=error_msg)
        conn.execute("UPDATE videos SET status = 'error' WHERE id = ?", (video_id,))
        conn.commit()

    try:
        pipeline_t0 = time.perf_counter()
        timings = {
            "download_sec": 0.0,
            "audio_extraction_sec": 0.0,
            "transcription_sec": 0.0,
            "summary_sec": 0.0,
            "topics_sec": 0.0,
            "gemini_calls": [],
            "db_save_sec": 0.0,
            "total_sec": 0.0,
        }
        _timing_context.gemini_calls = timings["gemini_calls"]

        transcript = None
        whisper_segments = []
        transcript_source = None
        summary = None
        key_points = None
        topics = None
        is_visual = 0

        video_meta = conn.execute(
            "SELECT youtube_url, youtube_id, filename FROM videos WHERE id = ?",
            (video_id,)
        ).fetchone()
        youtube_url = video_meta["youtube_url"] if video_meta and "youtube_url" in video_meta.keys() else None

        audio_path = None
        yt_audio_path_to_clean = None
        audio_ok = False
        has_audio = False
        cleanup_audio_path = False
        duration = 0.0
        yt_language = None

        if youtube_url:
            # YouTube link flow: try captions first BEFORE downloading audio
            try:
                update_status("extracting_audio", 15, "Checking YouTube captions...")
                dl_t0 = time.perf_counter()
                cap_transcript, cap_segments, yt_title, duration, yt_language = fetch_youtube_captions(youtube_url)
                if cap_transcript and cap_segments:
                    timings["download_sec"] = round(time.perf_counter() - dl_t0, 3)
                    print(f"[*] Timing - captions download: {timings['download_sec']:.2f}s (skipped audio & Whisper)")
                    transcript = cap_transcript
                    whisper_segments = cap_segments
                    transcript_source = "captions"
                    save_transcript_segments(video_id, whisper_segments)
                    conn.execute(
                        "UPDATE videos SET original_name = ?, transcript_source = ? WHERE id = ?",
                        (yt_title, transcript_source, video_id)
                    )
                    conn.commit()
                else:
                    update_status("extracting_audio", 20, "No captions found; downloading smallest audio stream...")
                    dl_ret = download_youtube_audio(youtube_url)
                    if len(dl_ret) == 5:
                        yt_audio_path, yt_filename, yt_title, duration, yt_language = dl_ret
                    else:
                        yt_audio_path, yt_filename, yt_title, duration = dl_ret
                    timings["download_sec"] = round(time.perf_counter() - dl_t0, 3)
                    print(f"[*] Timing - download: {timings['download_sec']:.2f}s")
                    yt_audio_path_to_clean = yt_audio_path
                    conn.execute(
                        "UPDATE videos SET filename = ?, original_name = ? WHERE id = ?",
                        (yt_filename, yt_title, video_id)
                    )
                    conn.commit()
                    has_audio = True
                    ext = os.path.splitext(yt_audio_path)[1].lower()
                    if ext in WHISPER_READABLE_AUDIO_EXTS:
                        # Skip FFmpeg conversion when Whisper/PyAV can decode the audio file directly
                        audio_path = yt_audio_path
                        audio_ok = True
                    else:
                        ex_t0 = time.perf_counter()
                        audio_path = yt_audio_path.rsplit(".", 1)[0] + ".wav"
                        audio_ok = extract_audio(yt_audio_path, audio_path)
                        timings["audio_extraction_sec"] = round(time.perf_counter() - ex_t0, 3)
                        print(f"[*] Timing - audio extraction: {timings['audio_extraction_sec']:.2f}s")
                        cleanup_audio_path = True
            except Exception as e:
                fail_job(20, friendly_yt_error(e))
                return
        else:
            if not os.path.exists(video_path):
                fail_job(5, "Uploaded video file could not be found on disk.")
                return

            # Step 1: Detect duration and audio stream, then extract audio
            try:
                update_status("queued", 10, "Inspecting video file...")
                ex_t0 = time.perf_counter()
                duration = get_video_duration(video_path)
                has_audio = has_audio_stream(video_path)
                print(f"[*] Video ID {video_id} - Audio stream present: {has_audio}, Duration: {duration:.1f}s")

                if has_audio:
                    update_status("extracting_audio", 20, "Extracting audio track from video...")
                    audio_path = video_path.rsplit(".", 1)[0] + ".wav"
                    audio_ok = extract_audio(video_path, audio_path)
                    cleanup_audio_path = True
                    if not audio_ok:
                        print("[!] Audio extraction failed despite audio stream header. Falling back to visual extraction.")
                else:
                    print("[*] No audio track detected. Proceeding to Visual Video & OCR Analysis...")
                timings["audio_extraction_sec"] = round(time.perf_counter() - ex_t0, 3)
                print(f"[*] Timing - audio extraction: {timings['audio_extraction_sec']:.2f}s")
            except Exception as e:
                fail_job(20, f"Audio extraction failed: {e}")
                return

        # Step 2: Transcription (Whisper/audio) or Visual Content Extraction (unless YouTube captions already succeeded)
        try:
            tr_t0 = time.perf_counter()
            if transcript_source != "captions":
                if has_audio and audio_ok and audio_path:
                    update_status("transcribing", 40, "Transcribing speech from audio...")
                    transcript, whisper_segments = transcribe_audio(audio_path, language=yt_language)
                    if whisper_segments:
                        save_transcript_segments(video_id, whisper_segments)
                    if is_meaningful_speech(transcript):
                        transcript_source = "whisper"

                # Clean up downloaded YT audio & extracted WAV immediately once transcript is extracted
                for tmp_f in (cleanup_audio_path and audio_path, yt_audio_path_to_clean):
                    if tmp_f and os.path.exists(tmp_f):
                        try:
                            os.remove(tmp_f)
                        except Exception:
                            pass

                if youtube_url:
                    if not is_meaningful_speech(transcript):
                        fail_job(40, "Could not extract spoken transcript from this YouTube audio.")
                        return
                # Fall back to visual extraction only for uploaded video files
                elif not is_meaningful_speech(transcript):
                    print(f"[*] Audio contains no meaningful speech (transcription raw: {repr(transcript)}). Activating Visual Content Extraction Pipeline...")
                    transcript = None
                    whisper_segments = []
                    is_visual = 1
                    transcript_source = "visual"
                    update_status("transcribing", 45, "No voice audio detected. Analyzing on-screen visual content...", compat_stage="extracting_visual")

                    def gemini_status_cb(msg, prog):
                        update_status("transcribing", min(58, max(45, prog)), msg, compat_stage="analyzing_visuals")

                    visual_data = analyze_video_visual_gemini(video_path, status_callback=gemini_status_cb)
                    if visual_data:
                        transcript = visual_data.get("transcript")
                        summary = visual_data.get("summary")
                        key_points = visual_data.get("key_points")
                        topics = visual_data.get("topics")
                        print("[*] Successfully extracted visual content via Gemini Multimodal AI!")

                    if not transcript or not transcript.strip():
                        def local_status_cb(msg, prog):
                            update_status("transcribing", min(58, max(45, prog)), msg, compat_stage="reading_visuals")

                        transcript = extract_video_visual_content_local(video_path, status_callback=local_status_cb)
                        if transcript:
                            print(f"[*] Successfully extracted {len(transcript)} chars of visual text via Local OCR!")
                else:
                    # For long educational courses (> 20 mins), enrich speech with on-screen visual slides
                    if duration > 1200:
                        print("[*] Long educational course detected. Augmenting speech with on-screen visual slides & code...")
                        update_status("transcribing", 55, "Enriching lecture with on-screen visual code and slides...", compat_stage="reading_visuals")
                        try:
                            visual_text = extract_video_visual_content_local(video_path)
                            if visual_text and visual_text.strip():
                                transcript = f"--- LECTURE & SYLLABUS OVERVIEW ---\n{transcript}\n\n--- ON-SCREEN SLIDES & CODE DEMONSTRATIONS ---\n{visual_text}"
                                is_visual = 1
                        except Exception as ex:
                            print(f"Visual augmentation note: {ex}")
            timings["transcription_sec"] = round(time.perf_counter() - tr_t0, 3)
            print(f"[*] Timing - transcription: {timings['transcription_sec']:.2f}s")
        except Exception as e:
            fail_job(40, f"Transcription failed: {e}")
            return

        # Determine non-intro/outro teaching range (keeping all transcript_segments untouched for seek)
        c_start, c_end, trimmed_segments, trimmed_transcript = get_trimmed_content(
            whisper_segments, transcript or ""
        )

        # Persist transcript immediately so the user can open /result/<id> early while AI finishes
        if transcript and transcript.strip():
            conn.execute(
                """UPDATE videos
                   SET transcript = ?, transcript_source = ?, content_start_sec = ?, content_end_sec = ?, is_visual = ?
                   WHERE id = ?""",
                (transcript, transcript_source or "whisper", c_start, c_end, is_visual, video_id)
            )
            conn.commit()

        # Step 3 & 4: Combined / Parallel Summarization, Key Points & Topic Extraction
        try:
            sum_t0 = time.perf_counter()
            if transcript and (not summary or not topics):
                update_status("summarizing", 65, "Generating summary, key points & topics...")
                bundle_sum, bundle_kps, bundle_topics = generate_study_bundle_ai(
                    transcript,
                    segments=whisper_segments,
                    content_start_sec=c_start,
                    content_end_sec=c_end,
                )
                if not summary:
                    summary = bundle_sum
                if not key_points:
                    key_points = bundle_kps
                if not topics:
                    topics = bundle_topics
            timings["summary_sec"] = round(time.perf_counter() - sum_t0, 3)
            timings["topics_sec"] = 0.0
            print(f"[*] Timing - summary & topics: {timings['summary_sec']:.2f}s")
        except Exception as e:
            fail_job(65, f"AI generation failed: {e}")
            return

        # Step 5: Fallback if neither speech nor visual text could be extracted, then persist
        try:
            db_t0 = time.perf_counter()
            if not transcript or not transcript.strip():
                print("[!] Neither speech nor on-screen visual text could be found. Using fallback demo content.")
                transcript = DEMO_TRANSCRIPT
                summary = DEMO_SUMMARY
                key_points = DEMO_KEY_POINTS
                topics = DEMO_TOPICS
                transcript_source = "demo"
                c_start, c_end = find_content_range(DEMO_SEGMENTS)
            else:
                active_segs = trimmed_segments if trimmed_segments else whisper_segments
                active_text = trimmed_transcript if trimmed_transcript.strip() else transcript
                if not summary:
                    summary, key_points = nlp_engine.generate_accurate_summary(active_text)
                if topics is None:
                    topics = nlp_engine.extract_accurate_topics(
                        active_text,
                        segments=active_segs,
                        content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
                    )
                summary = clean_summary_text(summary)
                key_points = filter_key_points_items(
                    normalize_key_points(key_points, segments=active_segs),
                    trimmed_text=active_text,
                    content_start_sec=c_start,
                    content_end_sec=c_end,
                )
                topics = clean_topics(
                    normalize_topics(topics, segments=active_segs),
                    segments=active_segs or whisper_segments,
                    content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
                    raw_transcript=active_text,
                )

            conn.execute(
                """UPDATE videos SET transcript = ?, transcript_source = ?, summary = ?, key_points = ?, 
                   topics = ?, is_visual = ?, content_start_sec = ?, content_end_sec = ?, status = 'completed' WHERE id = ?""",
                (transcript, transcript_source or "whisper", summary, json.dumps(key_points), json.dumps(topics), is_visual, c_start, c_end, video_id)
            )
            conn.commit()
            timings["db_save_sec"] = round(time.perf_counter() - db_t0, 3)
            timings["total_sec"] = round(time.perf_counter() - pipeline_t0, 3)
            print(
                f"[*] Timing Summary (video={video_id}, job={job_id}, source={transcript_source}): "
                f"download={timings['download_sec']}s, audio={timings['audio_extraction_sec']}s, "
                f"transcribe={timings['transcription_sec']}s, summary_topics={timings['summary_sec']}s, "
                f"db={timings['db_save_sec']}s, total={timings['total_sec']}s"
            )
            if job_id is not None:
                save_job_timing(job_id, timings)

            update_status("done", 100, "Processing complete!", compat_stage="completed")
        except Exception as e:
            fail_job(95, f"Failed to save study materials: {e}")
            return

    except Exception as e:
        fail_job(0, f"Unexpected pipeline error: {e}")
    finally:
        _timing_context.gemini_calls = None
        conn.close()


# ---------------------------------------------------------------------------
# Record Lookup Helpers
# ---------------------------------------------------------------------------

def get_video_with_access(video_id, allow_demo=True):
    """Fetch a video row by ID or return 404 if missing (or disallowed demo)."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    conn.close()

    if not video or (video["is_demo"] and not allow_demo):
        abort(404)

    return video, None


def get_quiz_with_access(quiz_id):
    """Fetch a quiz and its parent video by ID or return 404 if missing."""
    conn = get_db()
    quiz_row = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
    video = None
    if quiz_row:
        video = conn.execute("SELECT * FROM videos WHERE id = ?", (quiz_row["video_id"],)).fetchone()
    conn.close()

    if not quiz_row or not video:
        abort(404)

    return quiz_row, video, None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Home / Landing page."""
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Upload educational video file or submit a YouTube link."""
    if request.method == "POST":
        youtube_url = (request.form.get("youtube_url") or "").strip()
        if youtube_url:
            yt_id = extract_youtube_id(youtube_url)
            if not yt_id:
                flash("Invalid YouTube link. Please paste a valid youtube.com or youtu.be URL.", "error")
                return redirect(request.url)

            force_reprocess = request.form.get("force_reprocess") == "1"
            conn = get_db()
            if not force_reprocess:
                cached_yt = conn.execute(
                    "SELECT id FROM videos WHERE youtube_id = ? AND status = 'completed' ORDER BY id DESC LIMIT 1",
                    (yt_id,)
                ).fetchone()
                if cached_yt:
                    conn.close()
                    flash("Loaded previously processed study materials from cache.", "success")
                    return redirect(url_for("result", video_id=cached_yt["id"]))

            cursor = conn.execute(
                """INSERT INTO videos (user_id, filename, original_name, youtube_url, youtube_id, status)
                   VALUES (1, ?, ?, ?, ?, 'uploaded')""",
                (f"yt_{yt_id}", f"YouTube Video ({yt_id})", youtube_url, yt_id)
            )
            video_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return redirect(url_for("processing", video_id=video_id))

        if "video" not in request.files:
            flash("No file selected. Please choose a video file or paste a YouTube link.", "error")
            return redirect(request.url)

        file = request.files["video"]
        if file.filename == "":
            flash("No file selected. Please choose a video file.", "error")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash(f"Unsupported file format. Please upload: {', '.join(ALLOWED_EXTENSIONS)}", "error")
            return redirect(request.url)

        original_name = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{original_name}"
        file_path = os.path.join(UPLOAD_FOLDER, unique_name)
        file.save(file_path)

        conn = get_db()
        cursor = conn.execute(
            "INSERT INTO videos (user_id, filename, original_name, status) VALUES (1, ?, ?, 'uploaded')",
            (unique_name, original_name)
        )
        video_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return redirect(url_for("processing", video_id=video_id))

    return render_template("upload.html")


@app.route("/process/<int:video_id>")
def processing(video_id):
    """Processing page with live animated pipeline."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    latest_job = conn.execute(
        "SELECT * FROM jobs WHERE video_id = ? ORDER BY id DESC LIMIT 1",
        (video_id,)
    ).fetchone()
    conn.close()

    if not video:
        flash("Video not found.", "error")
        return redirect(url_for("upload"))

    job = dict(latest_job) if latest_job else None
    return render_template("processing.html", video=video, job=job)


@app.route("/api/start-processing/<int:video_id>", methods=["POST"])
def start_processing(video_id):
    """Create a tracked job and start the background processing pipeline thread."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    if not video:
        conn.close()
        return jsonify({"error": "Video not found"}), 404

    # Reuse any active in-flight job so duplicate clicks/tabs don't double-process
    active_job = conn.execute(
        "SELECT id, status, progress FROM jobs WHERE video_id = ? AND status NOT IN ('done', 'failed') ORDER BY id DESC LIMIT 1",
        (video_id,)
    ).fetchone()

    if active_job:
        conn.close()
        return jsonify({
            "job_id": active_job["id"],
            "status": active_job["status"],
            "progress": active_job["progress"],
            "message": "Already processing"
        }), 200

    cursor = conn.execute(
        "INSERT INTO jobs (video_id, status, progress) VALUES (?, 'queued', 5)",
        (video_id,)
    )
    job_id = cursor.lastrowid
    conn.commit()
    conn.close()

    video_path = os.path.join(UPLOAD_FOLDER, video["filename"])
    processing_status[video_id] = {"stage": "queued", "progress": 5}

    thread = threading.Thread(target=process_video_pipeline, args=(video_id, video_path, job_id))
    thread.daemon = True
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued", "progress": 5, "message": "Processing started"}), 200


def _estimate_eta_seconds(created_at_str, progress):
    """Estimate remaining seconds from job elapsed time and percentage progress."""
    try:
        prog = int(progress or 0)
    except (TypeError, ValueError):
        prog = 0
    if prog <= 5 or prog >= 100 or not created_at_str:
        return None
    try:
        started_dt = datetime.strptime(created_at_str[:19], "%Y-%m-%d %H:%M:%S")
        elapsed = max(1.0, (datetime.now(timezone.utc).replace(tzinfo=None) - started_dt).total_seconds())
        return max(2, min(900, int(elapsed * (100 - prog) / prog)))
    except Exception:
        return None


@app.route("/api/job/<int:job_id>")
def get_job_status(job_id):
    """Return persistent job status JSON including early transcript_ready flag and ETA."""
    conn = get_db()
    job = conn.execute(
        "SELECT id, video_id, status, progress, error_message, created_at, timing_json FROM jobs WHERE id = ?",
        (job_id,)
    ).fetchone()
    if not job:
        conn.close()
        return jsonify({"error": "Job not found"}), 404

    video = conn.execute("SELECT transcript FROM videos WHERE id = ?", (job["video_id"],)).fetchone()
    conn.close()

    transcript_ready = bool(video and video["transcript"] and video["transcript"].strip())
    eta_sec = _estimate_eta_seconds(job["created_at"], job["progress"]) if job["status"] not in ("done", "failed") else None
    timing_data = None
    if "timing_json" in job.keys() and job["timing_json"]:
        try:
            timing_data = json.loads(job["timing_json"])
        except Exception:
            timing_data = None

    return jsonify({
        "video_id": job["video_id"],
        "status": job["status"],
        "progress": job["progress"],
        "error_message": job["error_message"],
        "transcript_ready": transcript_ready,
        "eta_seconds": eta_sec,
        "timing": timing_data,
    })


@app.route("/api/video/<int:video_id>/study-status")
def get_video_study_status(video_id):
    """Poll study materials readiness on result.html for early transcript display."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=True)
    if auth_resp:
        return auth_resp

    conn = get_db()
    latest_job = conn.execute(
        "SELECT id, status, progress, error_message, created_at FROM jobs WHERE video_id = ? ORDER BY id DESC LIMIT 1",
        (video_id,)
    ).fetchone()
    conn.close()

    segments = get_video_segments(video_id)
    cleaned = get_cleaned_video_data(video, segments)
    transcript_ready = bool(video["transcript"] and video["transcript"].strip())
    summary_ready = bool(cleaned["summary"] and cleaned["summary"].strip())
    topics_ready = bool(cleaned["topics"])
    is_done = video["status"] == "completed" or (latest_job and latest_job["status"] == "done")
    is_failed = video["status"] == "error" or (latest_job and latest_job["status"] == "failed")

    eta_sec = None
    if latest_job and latest_job["status"] not in ("done", "failed"):
        eta_sec = _estimate_eta_seconds(latest_job["created_at"], latest_job["progress"])

    payload = {
        "video_id": video_id,
        "status": "done" if is_done else ("failed" if is_failed else (latest_job["status"] if latest_job else video["status"])),
        "progress": 100 if is_done else (latest_job["progress"] if latest_job else 0),
        "error_message": latest_job["error_message"] if latest_job else None,
        "transcript_ready": transcript_ready,
        "summary_ready": summary_ready,
        "topics_ready": topics_ready,
        "eta_seconds": eta_sec,
        "transcript_source": video["transcript_source"] if "transcript_source" in video.keys() else None,
    }
    if is_done or (summary_ready and topics_ready):
        payload["summary"] = cleaned["summary"]
        payload["key_points"] = cleaned["key_points"]
        payload["topics"] = cleaned["topics"]
    return jsonify(payload)


@app.route("/api/job/<int:job_id>/retry", methods=["POST"])
def retry_job(job_id):
    """Restart a failed job in a fresh background thread."""
    conn = get_db()
    job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not job:
        conn.close()
        return jsonify({"error": "Job not found"}), 404

    video = conn.execute("SELECT * FROM videos WHERE id = ?", (job["video_id"],)).fetchone()
    if not video:
        conn.close()
        return jsonify({"error": "Associated video not found"}), 404

    if job["status"] not in ("failed",):
        conn.close()
        return jsonify({
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "message": "Job is not in failed state"
        }), 400

    conn.execute(
        """UPDATE jobs
           SET status = 'queued', progress = 5, error_message = NULL, updated_at = CURRENT_TIMESTAMP
           WHERE id = ?""",
        (job_id,)
    )
    conn.execute("UPDATE videos SET status = 'uploaded' WHERE id = ?", (video["id"],))
    conn.commit()
    conn.close()

    video_path = os.path.join(UPLOAD_FOLDER, video["filename"])
    processing_status[video["id"]] = {"stage": "queued", "progress": 5}

    thread = threading.Thread(target=process_video_pipeline, args=(video["id"], video_path, job_id))
    thread.daemon = True
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued", "progress": 5, "message": "Job restarted"}), 200


@app.route("/api/status/<int:video_id>")
def get_status(video_id):
    """Legacy status endpoint backed by the latest job row or in-memory tracker."""
    conn = get_db()
    job = conn.execute(
        "SELECT status, progress, error_message FROM jobs WHERE video_id = ? ORDER BY id DESC LIMIT 1",
        (video_id,)
    ).fetchone()
    conn.close()
    if job:
        return jsonify({
            "stage": "completed" if job["status"] == "done" else ("error" if job["status"] == "failed" else job["status"]),
            "status": job["status"],
            "progress": job["progress"],
            "message": job["error_message"]
        })
    status = processing_status.get(video_id, {"stage": "unknown", "progress": 0})
    return jsonify(status)


@app.route("/video/<int:video_id>/stream")
def stream_video(video_id):
    """Stream the uploaded video file tied to this DB record with range request support."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=False)
    if auth_resp:
        return auth_resp

    yt_id = video["youtube_id"] if "youtube_id" in video.keys() else None
    if video["is_demo"] or yt_id or not video["filename"]:
        return ("Video not found", 404)

    # Only serve the file registered in the database (never accept a raw path from URL)
    safe_name = os.path.basename(video["filename"])
    file_path = os.path.join(UPLOAD_FOLDER, safe_name)
    if not os.path.isfile(file_path):
        return ("Video file not found", 404)

    return send_file(file_path, conditional=True)


@app.route("/result/<int:video_id>")
def result(video_id):
    """Study materials result page (Transcript, Summary, Key Points, Topics)."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=True)
    if auth_resp:
        return auth_resp

    segments = get_video_segments(video_id)
    cleaned = get_cleaned_video_data(video, segments, persist_if_dirty=True)

    safe_name = os.path.basename(video["filename"]) if video["filename"] else ""
    youtube_id = video["youtube_id"] if "youtube_id" in video.keys() else None
    transcript_source = video["transcript_source"] if "transcript_source" in video.keys() else None
    has_video_file = bool(
        not video["is_demo"]
        and not youtube_id
        and safe_name
        and os.path.isfile(os.path.join(UPLOAD_FOLDER, safe_name))
    )
    initial_time = request.args.get("t", type=float)
    is_partial_processing = bool(
        not video["is_demo"]
        and video["status"] not in ("completed", "error")
        and (not cleaned["summary"] or not cleaned["topics"])
    )

    return render_template(
        "result.html",
        video=video,
        cleaned_summary=cleaned["summary"],
        key_points=cleaned["key_points"],
        topics=cleaned["topics"],
        segments=segments,
        has_video_file=has_video_file,
        youtube_id=youtube_id,
        transcript_source=transcript_source,
        is_partial_processing=is_partial_processing,
        initial_time=initial_time,
    )


def _tokenize_for_qa(text):
    """Extract lowercase content tokens (excluding stopwords) for simple TF-IDF matching."""
    return [
        w for w in re.findall(r"[a-zA-Z0-9]{2,}", (text or "").lower())
        if w not in nlp_engine.STOPWORDS
    ]


def retrieve_relevant_windows(question, segments, transcript="", top_k=4):
    """
    Group transcript segments into overlapping windows (6 segments for full videos)
    and rank them against the question using simple TF-IDF matching (no vector DB).
    """
    q_tokens = _tokenize_for_qa(question)
    if not q_tokens:
        return []
    q_set = set(q_tokens)

    # Build windows from segments, or fallback to transcript sentences when no segments exist
    windows = []
    if segments:
        # Group segments into overlapping windows of 6 segments (or all segments if shorter)
        win_size = min(6, len(segments))
        step = 3 if len(segments) > win_size else 1
        for start_idx in range(0, len(segments), step):
            chunk = segments[start_idx:start_idx + win_size]
            if not chunk:
                continue
            combined = " ".join(s["text"] for s in chunk)
            # Pick the best matching individual segment inside this window for accurate timestamp jump
            best_seg = max(
                chunk,
                key=lambda s: len(q_set & set(_tokenize_for_qa(s["text"])))
            )
            windows.append({
                "start_sec": round(float(best_seg["start_sec"]), 2),
                "text": combined,
                "best_text": best_seg["text"]
            })
            if start_idx + win_size >= len(segments):
                break
    elif transcript and transcript.strip():
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript.strip()) if s.strip()]
        for start_idx in range(0, len(sents), 3):
            chunk = sents[start_idx:start_idx + 6]
            if chunk:
                combined = " ".join(chunk)
                windows.append({
                    "start_sec": 0.0,
                    "text": combined,
                    "best_text": chunk[0]
                })

    if not windows:
        return []

    # Compute document frequency and TF-IDF score across windows
    n_docs = len(windows)
    win_tokens_list = [_tokenize_for_qa(w["text"]) for w in windows]
    df = {}
    for w_tokens in win_tokens_list:
        for tok in set(w_tokens):
            df[tok] = df.get(tok, 0) + 1

    scored = []
    for win, w_tokens in zip(windows, win_tokens_list):
        if not w_tokens:
            continue
        w_set = set(w_tokens)
        matched = q_set & w_set
        if not matched:
            continue
        # Require meaningful keyword coverage when the question has multiple terms
        if len(q_set) >= 3 and (len(matched) < 2 or (len(matched) / len(q_set)) < 0.4):
            continue

        tfidf = 0.0
        for t in matched:
            tf = w_tokens.count(t)
            idf = math.log((n_docs + 1) / (df.get(t, 0) + 1)) + 1.0
            tfidf += tf * idf
        score = tfidf / math.sqrt(len(w_tokens))
        if score > 0:
            scored.append((score, win))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [win for _, win in scored[:top_k]]


def answer_question_offline(question, top_windows):
    """Build a concise grounded answer from retrieved windows without an API key."""
    if not top_windows:
        return "This is not covered in the video.", []

    q_set = set(_tokenize_for_qa(question))
    min_sent_overlap = 2 if len(q_set) >= 3 else 1
    best_sents = []
    for win in top_windows:
        for sent in re.split(r"(?<=[.!?])\s+", win["text"]):
            s_tokens = set(_tokenize_for_qa(sent))
            overlap = len(q_set & s_tokens)
            if overlap >= min_sent_overlap:
                best_sents.append((overlap, sent.strip()))

    if not best_sents and len(q_set) < 3:
        return "This is not covered in the video.", []
    if not best_sents:
        # Fall back to single-token sentence matches inside an already-verified window
        for win in top_windows:
            for sent in re.split(r"(?<=[.!?])\s+", win["text"]):
                overlap = len(q_set & set(_tokenize_for_qa(sent)))
                if overlap > 0:
                    best_sents.append((overlap, sent.strip()))

    if not best_sents:
        return "This is not covered in the video.", []

    best_sents.sort(key=lambda x: x[0], reverse=True)
    chosen = []
    for _, s in best_sents:
        if s not in chosen:
            chosen.append(s)
        if len(chosen) >= 2:
            break

    sources = [
        {"start_sec": w["start_sec"], "text": w["best_text"]}
        for w in top_windows[:3]
    ]
    return " ".join(chosen), sources


@app.route("/api/video/<int:video_id>/ask", methods=["POST"])
def ask_video_question(video_id):
    """Answer a student's question grounded strictly in the video's transcript segments."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=True)
    if auth_resp:
        return auth_resp

    # Simple rate limiting: max 1 request every 2 seconds per client
    rate_key = f"ip:{request.remote_addr or 'anon'}"
    now_ts = time.time()
    last_ts = ask_rate_limit.get(rate_key, 0.0)
    if now_ts - last_ts < 2.0:
        return jsonify({"error": "Please wait 2 seconds before asking another question."}), 429
    ask_rate_limit[rate_key] = now_ts

    data = request.get_json() or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400
    if len(question) > 300:
        return jsonify({"error": "Question is too long (maximum 300 characters)."}), 400

    segments = get_video_segments(video_id)
    top_windows = retrieve_relevant_windows(question, segments, video["transcript"] or "", top_k=4)

    # For Demo Mode without API key, also fall back to full DEMO_TRANSCRIPT paragraphs if segments missed
    if not top_windows and video["is_demo"] and video["transcript"]:
        top_windows = retrieve_relevant_windows(question, [], video["transcript"], top_k=3)

    if not top_windows:
        return jsonify({
            "answer": "This is not covered in the video.",
            "sources": []
        })

    if has_gemini_api_key():
        excerpts_text = "\n\n".join(
            f"[Excerpt {idx} | {format_mm_ss(w['start_sec'])}] {w['text']}"
            for idx, w in enumerate(top_windows)
        )
        prompt = f"""You are a helpful study assistant. Answer the student's question using ONLY the video transcript excerpts below.
If the answer is not explicitly covered in the excerpts, respond with: "This is not covered in the video."

Video Excerpts:
{excerpts_text}

Student Question: {question}

Respond strictly with a JSON object:
{{
  "answer": "...",
  "source_indices": [0]
}}"""
        try:
            res = call_gemini_json(prompt)
            answer = str(res.get("answer", "")).strip() if isinstance(res, dict) else ""
            indices = res.get("source_indices", []) if isinstance(res, dict) else []
            if not answer:
                answer = "This is not covered in the video."
            if "not covered in the video" in answer.lower():
                return jsonify({"answer": "This is not covered in the video.", "sources": []})
            sources = []
            for i in indices:
                if isinstance(i, int) and 0 <= i < len(top_windows):
                    w = top_windows[i]
                    sources.append({"start_sec": w["start_sec"], "text": w["best_text"]})
            if not sources:
                sources = [{"start_sec": top_windows[0]["start_sec"], "text": top_windows[0]["best_text"]}]
            return jsonify({"answer": answer, "sources": sources})
        except Exception as e:
            return jsonify({"error": f"Failed to answer question: {e}"}), 500

    # Offline / Demo Mode retrieval answer
    answer, sources = answer_question_offline(question, top_windows)
    return jsonify({"answer": answer, "sources": sources})


def clean_pdf_text(text, ascii_only=False):
    """Clean markdown tokens and unsafe glyphs so PDFs render with zero broken characters."""
    if not text:
        return ""
    s = str(text)
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2026": "...",
        "\u2192": "->",
        "\u221e": "infinity",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    # Strip markdown heading hashes / bold / inline code ticks
    s = re.sub(r"(?m)^#{1,6}\s*", "", s)
    s = s.replace("**", "").replace("`", "")
    # Remove 4-byte emojis / supplemental symbols not supported by standard fonts
    s = "".join(ch for ch in s if ord(ch) <= 0xFFFF)
    if ascii_only:
        s = s.encode("latin-1", "replace").decode("latin-1")
    return s.strip()


@app.route("/video/<int:video_id>/export.pdf")
def export_pdf(video_id):
    """Export video summary, key points, topics, and optional latest quiz (?quiz=1) as PDF."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=True)
    if auth_resp:
        return auth_resp

    from fpdf import FPDF

    include_quiz = request.args.get("quiz") == "1"
    segments = get_video_segments(video_id)
    cleaned = get_cleaned_video_data(video, segments, persist_if_dirty=True)
    key_points = cleaned["key_points"]
    topics = cleaned["topics"]
    cleaned_summary = cleaned["summary"]
    c_start = cleaned["content_start_sec"]
    c_end = cleaned["content_end_sec"]

    latest_quiz = None
    quiz_questions = []
    if include_quiz:
        conn = get_db()
        latest_quiz = conn.execute(
            "SELECT * FROM quizzes WHERE video_id = ? ORDER BY id DESC LIMIT 1",
            (video_id,)
        ).fetchone()
        if latest_quiz:
            raw_qs = conn.execute(
                "SELECT * FROM questions WHERE quiz_id = ? ORDER BY id ASC",
                (latest_quiz["id"],)
            ).fetchall()
            for q in raw_qs:
                src_ts = q["source_timestamp_sec"] if "source_timestamp_sec" in q.keys() else None
                if _timestamp_outside_range(src_ts, c_start, c_end):
                    continue
                if _is_meta_topic_or_point(q["question"]):
                    continue
                quiz_questions.append(q)
        conn.close()

    # Prefer a system Unicode TTF font when present so UTF-8 text renders cleanly
    regular_font = r"C:\Windows\Fonts\arial.ttf"
    bold_font = r"C:\Windows\Fonts\arialbd.ttf"
    use_unicode_ttf = os.path.isfile(regular_font) and os.path.isfile(bold_font)
    font_family = "StudyFont" if use_unicode_ttf else "Helvetica"

    def txt(val):
        return clean_pdf_text(val, ascii_only=not use_unicode_ttf)

    class StudyGuidePDF(FPDF):
        def footer(self):
            self.set_y(-13)
            self.set_font(font_family, "", 8.5)
            self.set_text_color(81, 96, 122)
            self.cell(0, 8, txt(f"{APP_NAME}  |  Page {self.page_no()}"), align="C")

    pdf = StudyGuidePDF()
    if use_unicode_ttf:
        pdf.add_font("StudyFont", "", regular_font)
        pdf.add_font("StudyFont", "B", bold_font)
    pdf.set_title(txt(f"{video['original_name']} | {APP_NAME}"))
    pdf.set_author(txt(APP_NAME))
    pdf.set_creator(txt(APP_NAME))
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    def write_heading(heading_text):
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font(font_family, "B", 13)
        pdf.set_text_color(36, 87, 214)
        pdf.multi_cell(0, 7, txt(heading_text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(15, 27, 45)
        pdf.ln(1)

    def write_body(body_text, size=10.5, bold=False):
        pdf.set_x(pdf.l_margin)
        pdf.set_font(font_family, "B" if bold else "", size)
        pdf.multi_cell(0, 6, txt(body_text), new_x="LMARGIN", new_y="NEXT")

    # Document Header
    pdf.set_font(font_family, "B", 10)
    pdf.set_text_color(36, 87, 214)
    pdf.multi_cell(0, 6, txt(APP_NAME), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_family, "B", 17)
    pdf.set_text_color(15, 27, 45)
    pdf.multi_cell(0, 9, txt(video["original_name"]), new_x="LMARGIN", new_y="NEXT")

    upload_date = (video["upload_date"] or "")[:19]
    pdf.set_font(font_family, "", 9.5)
    pdf.set_text_color(81, 96, 122)
    pdf.multi_cell(0, 6, txt(f"Lecture Summary & Topics Guide | Date: {upload_date}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(15, 27, 45)
    pdf.ln(2)

    # Summary
    write_heading("Summary")
    write_body(cleaned_summary or "No summary available.")

    # Key Points
    write_heading("Key Points")
    if key_points:
        for idx, kp in enumerate(key_points, start=1):
            ts_str = f" [{format_mm_ss(kp['timestamp_sec'])}]" if kp.get("timestamp_sec") is not None else ""
            write_body(f"{idx}. {kp['text']}{ts_str}")
            pdf.ln(1)
    else:
        write_body("No key points available.")

    # Topics
    write_heading("Important Topics")
    if topics:
        for idx, topic in enumerate(topics, start=1):
            ts_str = f" [{format_mm_ss(topic['timestamp_sec'])}]" if topic.get("timestamp_sec") is not None else ""
            imp_label = f" ({topic['importance']})" if topic.get("importance") else ""
            write_body(f"{idx}. {topic.get('title', 'Topic')}{imp_label}{ts_str}", size=10.5, bold=True)
            if topic.get("description"):
                write_body(f"   {topic['description']}", size=10)
            if topic.get("key_terms"):
                write_body(f"   Key terms: {', '.join(str(k) for k in topic['key_terms'])}", size=9.5)
            pdf.ln(1)
    else:
        write_body("No topics extracted.")

    # Optional Latest Quiz & Answers
    if include_quiz:
        write_heading("Latest Quiz & Answers")
        if latest_quiz and quiz_questions:
            score_info = (
                f"Score: {latest_quiz['score']}/{latest_quiz['total_questions']}"
                if latest_quiz["completed"] and latest_quiz["score"] is not None
                else "Not completed yet"
            )
            write_body(
                f"Difficulty: {str(latest_quiz['difficulty']).capitalize()} | {score_info}",
                size=10,
                bold=True
            )
            pdf.ln(1)
            for idx, q in enumerate(quiz_questions, start=1):
                write_body(f"Q{idx}. {q['question']}", size=10.5, bold=True)
                write_body(f"   A) {q['option_a']}", size=9.5)
                write_body(f"   B) {q['option_b']}", size=9.5)
                write_body(f"   C) {q['option_c']}", size=9.5)
                write_body(f"   D) {q['option_d']}", size=9.5)
                write_body(f"   Correct Answer: {q['correct_answer']}", size=9.5, bold=True)
                if q["explanation"]:
                    write_body(f"   Explanation: {q['explanation']}", size=9.5)
                pdf.ln(2)
        else:
            write_body("No quiz has been generated for this video yet.")

    pdf_bytes = bytes(pdf.output())
    safe_title = re.sub(r"[^A-Za-z0-9 .\-]+", " ", str(video["original_name"] or f"Video {video_id}")).strip()
    safe_title = re.sub(r"\s+", " ", safe_title).strip(" .-") or f"Video {video_id}"
    download_filename = f"AI-Video-Summarizer-{safe_title}.pdf"
    return send_file(
        BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=download_filename
    )


@app.route("/quiz/<int:video_id>", methods=["GET", "POST"])
def quiz(video_id):
    """Quiz generation setup & creation."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=True)
    if auth_resp:
        return auth_resp

    conn = get_db()
    if request.method == "POST":
        difficulty = request.form.get("difficulty", "medium")
        count = int(request.form.get("count", 5))
        count = min(max(count, 5), 15)
        segments = get_video_segments(video_id)
        saved_start = video["content_start_sec"] if "content_start_sec" in video.keys() else None
        saved_end = video["content_end_sec"] if "content_end_sec" in video.keys() else None
        c_start, c_end, active_segments, active_transcript = get_trimmed_content(
            segments, video["transcript"] or "", content_start_sec=saved_start, content_end_sec=saved_end
        )

        questions = None
        if not video["is_demo"]:
            try:
                questions = generate_quiz_ai(
                    video["transcript"], difficulty, count,
                    segments=segments, content_start_sec=c_start, content_end_sec=c_end
                )
            except Exception as e:
                print(f"Quiz generation error, falling back to local/demo quiz: {e}")
                if active_transcript:
                    questions = nlp_engine.generate_accurate_quiz(active_transcript, count=count)
                    if questions and active_segments:
                        for q in questions:
                            if q.get("source_timestamp_sec") is None:
                                q["source_timestamp_sec"] = match_text_to_segment_timestamp(
                                    f"{q.get('question', '')} {q.get('explanation', '')}", active_segments
                                )

        if not questions:
            questions = get_demo_questions(difficulty, count)
        else:
            questions = questions[:count]

        cursor = conn.execute(
            "INSERT INTO quizzes (video_id, total_questions, difficulty) VALUES (?, ?, ?)",
            (video_id, len(questions), difficulty)
        )
        quiz_id = cursor.lastrowid

        for q in questions:
            src_ts = parse_timestamp_sec(q.get("source_timestamp_sec"))
            if src_ts is None and active_segments:
                src_ts = match_text_to_segment_timestamp(
                    f"{q.get('question', '')} {q.get('explanation', '')}", active_segments
                )
            conn.execute(
                """INSERT INTO questions 
                   (quiz_id, question, option_a, option_b, option_c, option_d, correct_answer, explanation, source_timestamp_sec)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (quiz_id, q["question"], q["option_a"], q["option_b"],
                 q["option_c"], q["option_d"], q["correct_answer"], q["explanation"], src_ts)
            )

        conn.commit()
        conn.close()
        return redirect(url_for("take_quiz", quiz_id=quiz_id))

    conn.close()
    return render_template("quiz_setup.html", video=video)


@app.route("/take-quiz/<int:quiz_id>")
def take_quiz(quiz_id):
    """Interactive quiz-taking page."""
    quiz_row, video, auth_resp = get_quiz_with_access(quiz_id)
    if auth_resp:
        return auth_resp

    conn = get_db()
    questions = conn.execute(
        "SELECT * FROM questions WHERE quiz_id = ? ORDER BY id", (quiz_id,)
    ).fetchall()
    conn.close()

    return render_template("quiz.html", quiz=quiz_row, questions=questions, video=video)


@app.route("/submit-quiz/<int:quiz_id>", methods=["POST"])
def submit_quiz(quiz_id):
    """Submit quiz answers, calculate score & show explanations."""
    quiz_row, video, auth_resp = get_quiz_with_access(quiz_id)
    if auth_resp:
        return auth_resp

    conn = get_db()
    questions = conn.execute(
        "SELECT * FROM questions WHERE quiz_id = ? ORDER BY id", (quiz_id,)
    ).fetchall()

    score = 0
    results = []
    for q in questions:
        user_answer = request.form.get(f"q_{q['id']}", "").upper()
        is_correct = user_answer == q["correct_answer"]
        if is_correct:
            score += 1
        results.append({
            "question": q["question"],
            "option_a": q["option_a"],
            "option_b": q["option_b"],
            "option_c": q["option_c"],
            "option_d": q["option_d"],
            "user_answer": user_answer,
            "correct_answer": q["correct_answer"],
            "is_correct": is_correct,
            "explanation": q["explanation"],
            "source_timestamp_sec": q["source_timestamp_sec"] if "source_timestamp_sec" in q.keys() else None,
        })

    conn.execute(
        "UPDATE quizzes SET score = ?, completed = 1 WHERE id = ?",
        (score, quiz_id)
    )
    conn.commit()
    conn.close()

    total = len(questions)
    percentage = round((score / total) * 100) if total > 0 else 0

    if percentage >= 90:
        recommendation = "Excellent performance! You have mastered the key concepts in this video."
    elif percentage >= 70:
        recommendation = "Good job! Review the questions you missed to reinforce your understanding."
    elif percentage >= 50:
        recommendation = "Fair attempt. We recommend reviewing the video summary and key points before retaking the quiz."
    else:
        recommendation = "Needs improvement. Review the transcript and topic cards carefully before re-attempting."

    return render_template(
        "score.html",
        quiz=quiz_row, video=video, results=results,
        score=score, total=total, percentage=percentage,
        recommendation=recommendation
    )


@app.route("/history")
def history():
    """Learning history page."""
    conn = get_db()
    videos = conn.execute(
        "SELECT * FROM videos ORDER BY upload_date DESC"
    ).fetchall()

    video_list = []
    for v in videos:
        best_quiz = conn.execute(
            """SELECT score as best_score, total_questions
               FROM quizzes WHERE video_id = ? AND completed = 1
               ORDER BY (CAST(score AS FLOAT) / NULLIF(total_questions, 0)) DESC, date DESC
               LIMIT 1""",
            (v["id"],)
        ).fetchone()
        video_list.append({
            "id": v["id"],
            "original_name": v["original_name"],
            "upload_date": v["upload_date"],
            "status": v["status"],
            "is_demo": v["is_demo"],
            "is_visual": v["is_visual"] if "is_visual" in v.keys() else 0,
            "best_score": best_quiz["best_score"] if best_quiz and best_quiz["best_score"] is not None else None,
            "total_questions": best_quiz["total_questions"] if best_quiz and best_quiz["total_questions"] else None,
        })

    conn.close()
    return render_template("history.html", videos=video_list)


@app.route("/demo")
def demo():
    """Instant offline demo mode."""
    conn = get_db()
    c_start, c_end = find_content_range(DEMO_SEGMENTS)

    existing = conn.execute("SELECT id, key_points, content_start_sec FROM videos WHERE is_demo = 1").fetchone()
    if existing:
        demo_id = existing["id"]
        # Refresh demo key_points/topics if an older DB record lacked timestamp_sec, key_terms, or content bounds
        try:
            kps = json.loads(existing["key_points"]) if existing["key_points"] else []
            t_row = conn.execute("SELECT topics FROM videos WHERE id = ?", (demo_id,)).fetchone()
            tlist = json.loads(t_row["topics"]) if t_row and t_row["topics"] else []
            has_ts = bool(kps and isinstance(kps[0], dict) and "timestamp_sec" in kps[0])
            has_terms = bool(tlist and isinstance(tlist[0], dict) and "key_terms" in tlist[0] and "importance" in tlist[0])
            in_bounds = all(not _timestamp_outside_range(k.get("timestamp_sec"), c_start, c_end) for k in kps if isinstance(k, dict))
            needs_refresh = (not has_ts) or (not has_terms) or (not in_bounds) or (existing["content_start_sec"] is None)
        except Exception:
            needs_refresh = True
        if needs_refresh:
            conn.execute(
                "UPDATE videos SET key_points = ?, topics = ?, content_start_sec = ?, content_end_sec = ? WHERE id = ?",
                (json.dumps(DEMO_KEY_POINTS), json.dumps(DEMO_TOPICS), c_start, c_end, demo_id)
            )
            conn.commit()
            save_transcript_segments(demo_id, DEMO_SEGMENTS)
        seg_count = conn.execute(
            "SELECT COUNT(*) FROM transcript_segments WHERE video_id = ?", (demo_id,)
        ).fetchone()[0]
        conn.close()
        if seg_count == 0:
            save_transcript_segments(demo_id, DEMO_SEGMENTS)
        return redirect(url_for("result", video_id=demo_id))

    cursor = conn.execute(
        """INSERT INTO videos 
           (filename, original_name, transcript, summary, key_points, topics, content_start_sec, content_end_sec, status, is_demo)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', 1)""",
        ("demo.mp4", DEMO_VIDEO_TITLE, DEMO_TRANSCRIPT, DEMO_SUMMARY,
         json.dumps(DEMO_KEY_POINTS), json.dumps(DEMO_TOPICS), c_start, c_end)
    )
    video_id = cursor.lastrowid
    conn.commit()
    conn.close()

    save_transcript_segments(video_id, DEMO_SEGMENTS)
    return redirect(url_for("result", video_id=video_id))


@app.route("/api/regenerate/<int:video_id>", methods=["POST"])
def regenerate_summary(video_id):
    """Regenerate AI summary & key points using trimmed content and intro/outro filters."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=False)
    if auth_resp:
        return auth_resp

    if not video["transcript"]:
        return jsonify({"error": "Video or transcript not found"}), 404

    segments = get_video_segments(video_id)
    c_start, c_end, active_segs, active_text = get_trimmed_content(segments, video["transcript"] or "")
    try:
        summary, key_points = generate_summary_ai(
            video["transcript"], segments=segments, content_start_sec=c_start, content_end_sec=c_end
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if summary and key_points:
        summary = clean_summary_text(summary)
        key_points = filter_key_points_items(
            normalize_key_points(key_points, segments=active_segs or segments),
            trimmed_text=active_text,
            content_start_sec=c_start,
            content_end_sec=c_end,
        )
        conn = get_db()
        conn.execute(
            "UPDATE videos SET summary = ?, key_points = ?, content_start_sec = ?, content_end_sec = ? WHERE id = ?",
            (summary, json.dumps(key_points), c_start, c_end, video_id)
        )
        conn.commit()
        conn.close()
        return jsonify({"summary": summary, "key_points": key_points})
    
    return jsonify({"error": "Could not regenerate summary. Check your API key."}), 500


@app.route("/api/video/<int:video_id>/regenerate-topics", methods=["POST"])
def regenerate_topics(video_id):
    """Re-run topics and key points with intro/outro range trimming and quality filters."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=True)
    if auth_resp:
        return auth_resp

    if not video["transcript"]:
        return jsonify({"error": "Video transcript not found."}), 404

    segments = get_video_segments(video_id)
    c_start, c_end, active_segs, active_text = get_trimmed_content(segments, video["transcript"] or "")

    if video["is_demo"]:
        c_start, c_end = find_content_range(DEMO_SEGMENTS)
        clean_topics_list = clean_topics(
            normalize_topics(DEMO_TOPICS, segments=DEMO_SEGMENTS),
            segments=DEMO_SEGMENTS,
            content_range=(c_start, c_end),
            raw_transcript=DEMO_TRANSCRIPT,
        )
        clean_kps = filter_key_points_items(
            normalize_key_points(DEMO_KEY_POINTS, segments=DEMO_SEGMENTS),
            trimmed_text=DEMO_TRANSCRIPT,
            content_start_sec=c_start,
            content_end_sec=c_end,
        )
    else:
        try:
            topics = extract_topics_ai(
                video["transcript"], segments=segments, content_start_sec=c_start, content_end_sec=c_end
            )
            _, key_points = generate_summary_ai(
                video["transcript"], segments=segments, content_start_sec=c_start, content_end_sec=c_end
            )
        except Exception as e:
            return jsonify({"error": f"Failed to regenerate topics: {e}"}), 500

        if topics is None:
            topics = nlp_engine.extract_accurate_topics(
                active_text or video["transcript"],
                segments=active_segs or segments,
                content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
            )
        if not key_points:
            _, key_points = nlp_engine.generate_accurate_summary(active_text or video["transcript"])

        clean_topics_list = clean_topics(
            normalize_topics(topics or [], segments=active_segs or segments),
            segments=active_segs or segments,
            content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
            raw_transcript=active_text,
        )
        clean_kps = filter_key_points_items(
            normalize_key_points(key_points or [], segments=active_segs or segments),
            trimmed_text=active_text,
            content_start_sec=c_start,
            content_end_sec=c_end,
        )

    cleaned_summary = clean_summary_text(video["summary"] or "")
    conn = get_db()
    conn.execute(
        """UPDATE videos
           SET summary = ?, key_points = ?, topics = ?, content_start_sec = ?, content_end_sec = ?
           WHERE id = ?""",
        (cleaned_summary, json.dumps(clean_kps), json.dumps(clean_topics_list), c_start, c_end, video_id)
    )
    conn.commit()
    conn.close()

    return jsonify({
        "topics": clean_topics_list,
        "key_points": clean_kps,
        "content_start_sec": c_start,
        "content_end_sec": c_end,
    })


@app.route("/delete/<int:video_id>", methods=["POST"])
def delete_video(video_id):
    """Delete a video and its records."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=True)
    if auth_resp:
        return auth_resp

    conn = get_db()
    file_path = os.path.join(UPLOAD_FOLDER, os.path.basename(video["filename"]))
    if not video["is_demo"] and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except Exception:
            pass

    quizzes = conn.execute("SELECT id FROM quizzes WHERE video_id = ?", (video_id,)).fetchall()
    for q in quizzes:
        conn.execute("DELETE FROM questions WHERE quiz_id = ?", (q["id"],))
    # Delete all child rows referencing this video (including any legacy tables preserved on existing DBs)
    tbl_rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    for tbl in tbl_rows:
        tname = tbl["name"]
        if tname in ("videos", "sqlite_sequence", "questions"):
            continue
        for fk in conn.execute(f'PRAGMA foreign_key_list("{tname}")').fetchall():
            if fk["table"] == "videos" and fk["from"] == "video_id":
                conn.execute(f'DELETE FROM "{tname}" WHERE video_id = ?', (video_id,))
    conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
    conn.commit()
    conn.close()

    flash("Video deleted successfully.", "success")
    return redirect(url_for("history"))


# ---------------------------------------------------------------------------
@app.route("/api/settings/engine-status")
def engine_status():
    """Return status of Gemini API and local NLP engine."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_gemini = bool(api_key and api_key != "your_gemini_api_key_here")
    return jsonify({
        "has_gemini": has_gemini,
        "engine": "gemini" if has_gemini else "local_nlp",
        "engine_label": "Google Gemini 2.0 AI" if has_gemini else "Advanced Local NLP (Offline)",
        "masked_key": (api_key[:6] + "..." + api_key[-4:]) if has_gemini and len(api_key) > 10 else ""
    })


@app.route("/api/settings/api-key", methods=["POST"])
def save_api_key():
    """Save and validate Gemini API key."""
    data = request.get_json() or {}
    key = data.get("api_key", "").strip()

    if not key:
        return jsonify({"error": "Please provide an API key."}), 400

    # Test key with Gemini
    try:
        import google.generativeai as genai
        genai.configure(api_key=key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
        test_model = genai.GenerativeModel(model_name)
        resp = test_model.generate_content("Hi")
        if not resp:
            raise Exception("No response received.")
    except Exception as e:
        return jsonify({"error": f"Invalid Gemini API key or connection failed: {str(e)}"}), 400

    # Save to environment
    os.environ["GEMINI_API_KEY"] = key

    # Persist to .env file
    env_path = os.path.join(BASE_DIR, ".env")
    try:
        env_lines = []
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                env_lines = f.readlines()
        
        found = False
        new_lines = []
        for line in env_lines:
            if line.strip().startswith("GEMINI_API_KEY="):
                new_lines.append(f"GEMINI_API_KEY={key}\n")
                found = True
            else:
                new_lines.append(line)
        if not found:
            new_lines.append(f"GEMINI_API_KEY={key}\n")

        with open(env_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
    except Exception as e:
        print(f"Error saving to .env: {e}")

    return jsonify({"success": True, "message": "Gemini API key validated and activated successfully!"})


@app.route("/api/reprocess/<int:video_id>", methods=["POST"])
def reprocess_video(video_id):
    """Re-process summary, key points, and topics for a video using audio or visual engine."""
    video, auth_resp = get_video_with_access(video_id, allow_demo=False)
    if auth_resp:
        return auth_resp

    conn = get_db()

    video_path = os.path.join(UPLOAD_FOLDER, video["filename"])
    transcript = video["transcript"]
    is_visual = video["is_visual"] if "is_visual" in video.keys() else 0
    summary = None
    key_points = None
    topics = None

    if os.path.exists(video_path):
        has_audio = has_audio_stream(video_path)
        if has_audio:
            audio_path = video_path.rsplit(".", 1)[0] + "_reprocess.wav"
            if extract_audio(video_path, audio_path):
                new_transcript, new_segments = transcribe_audio(audio_path)
                if is_meaningful_speech(new_transcript):
                    transcript = new_transcript
                    is_visual = 0
                    if new_segments:
                        save_transcript_segments(video_id, new_segments)
                else:
                    transcript = None
                if os.path.exists(audio_path):
                    try:
                        os.remove(audio_path)
                    except Exception:
                        pass

        # If video is silent or has no speech, re-extract visually
        if not is_meaningful_speech(transcript) or is_visual:
            visual_data = analyze_video_visual_gemini(video_path)
            if visual_data:
                transcript = visual_data.get("transcript")
                summary = visual_data.get("summary")
                key_points = visual_data.get("key_points")
                topics = visual_data.get("topics")
                is_visual = 1
            else:
                visual_text = extract_video_visual_content_local(video_path)
                if visual_text:
                    transcript = visual_text
                    is_visual = 1

    if not transcript:
        conn.close()
        return jsonify({"error": "No transcript or visual content available to process."}), 400

    segments = get_video_segments(video_id)
    c_start, c_end, active_segs, active_text = get_trimmed_content(segments, transcript or "")
    try:
        if not summary:
            summary, key_points = generate_summary_ai(
                transcript, segments=segments, content_start_sec=c_start, content_end_sec=c_end
            )
        if not topics:
            topics = extract_topics_ai(
                transcript, segments=segments, content_start_sec=c_start, content_end_sec=c_end
            )
    except Exception as e:
        conn.close()
        return jsonify({"error": f"AI processing failed: {e}"}), 500

    if not summary:
        summary, key_points = nlp_engine.generate_accurate_summary(active_text or transcript)
    if topics is None:
        topics = nlp_engine.extract_accurate_topics(
            active_text or transcript,
            segments=active_segs or segments,
            content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
        )
    summary = clean_summary_text(summary)
    key_points = filter_key_points_items(
        normalize_key_points(key_points, segments=active_segs or segments),
        trimmed_text=active_text,
        content_start_sec=c_start,
        content_end_sec=c_end,
    )
    topics = clean_topics(
        normalize_topics(topics, segments=active_segs or segments),
        segments=active_segs or segments,
        content_range=(c_start, c_end) if c_start is not None and c_end is not None else None,
        raw_transcript=active_text,
    )

    conn.execute(
        """UPDATE videos SET transcript = ?, summary = ?, key_points = ?, topics = ?, is_visual = ?, content_start_sec = ?, content_end_sec = ? 
           WHERE id = ?""",
        (transcript, summary, json.dumps(key_points), json.dumps(topics), is_visual, c_start, c_end, video_id)
    )
    conn.commit()
    conn.close()

    return jsonify({
        "success": True,
        "transcript": transcript,
        "summary": summary,
        "key_points": key_points,
        "topics": topics,
        "is_visual": is_visual
    })


@app.route("/api/run_code", methods=["POST"])
def api_run_code():
    """Execute Python code in an isolated subprocess sandbox with timeout and security restrictions."""
    data = request.get_json() or {}
    code = data.get("code", "")
    if not code or not code.strip():
        return jsonify({"success": False, "stdout": "", "stderr": "No Python code provided to execute.", "output": "", "error": "No Python code provided to execute."}), 400

    if len(code) > 8000:
        return jsonify({"success": False, "stdout": "", "stderr": "Code snippet exceeds the 8,000 character limit.", "output": "", "error": "Code snippet exceeds the 8,000 character limit."}), 400

    # Disallow high-risk OS destructive system modifications
    forbidden_terms = [
        "os.system", "shutil.rmtree", "rmdir", "unlink",
        "socket.", "http.", "urllib.", "requests.", "subprocess"
    ]
    for term in forbidden_terms:
        if term in code:
            return jsonify({
                "success": False,
                "status": "blocked",
                "stdout": "",
                "stderr": f"Security Notice: '{term}' is restricted in the interactive learning environment.",
                "output": "",
                "error": f"Security Notice: '{term}' is restricted in the interactive learning environment."
            }), 400

    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=4.0
        )
        return jsonify({
            "success": proc.returncode == 0,
            "status": "success" if proc.returncode == 0 else "error",
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "output": proc.stdout,
            "error": proc.stderr,
            "exit_code": proc.returncode
        })
    except subprocess.TimeoutExpired:
        return jsonify({
            "success": False,
            "status": "timeout",
            "stdout": "",
            "stderr": "Execution timed out (maximum 4 seconds limit exceeded). If you are using a loop, verify that loop conditions terminate properly.",
            "output": "",
            "error": "Execution timed out (maximum 4 seconds limit exceeded). If you are using a loop, verify that loop conditions terminate properly."
        }), 400
    except Exception as e:
        return jsonify({
            "success": False,
            "status": "error",
            "stdout": "",
            "stderr": f"Failed to execute code: {str(e)}",
            "output": "",
            "error": f"Failed to execute code: {str(e)}"
        }), 500


# App Entry Point
# ---------------------------------------------------------------------------

with app.app_context():
    init_db()
    if os.getenv("PRELOAD_WHISPER", "1") == "1":
        try:
            get_whisper_model()
        except Exception as _w_err:
            print(f"[!] Whisper preload note (will load on demand): {_w_err}")

if __name__ == "__main__":
    print("\n[+] AI Video Summarizer & Quiz Generator")
    print("=" * 45)
    print(f"[*] Upload folder: {UPLOAD_FOLDER}")
    print(f"[*] Database: {DATABASE_PATH}")
    api_key = os.getenv("GEMINI_API_KEY", "")
    if api_key and api_key != "your_gemini_api_key_here":
        print("[*] Gemini API: Configured (Active)")
    else:
        print("[*] Gemini API: Not configured (Demo mode available)")
    print("=" * 45)
    print("[*] Starting server at http://127.0.0.1:5000\n")
    # Disable the stat reloader so Windows/OneDrive file syncs do not restart active jobs mid-request
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
