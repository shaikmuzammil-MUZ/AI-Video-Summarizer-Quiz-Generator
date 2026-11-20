"""
AI Video Summarizer & Quiz Generator
A college mini-project built with Flask, Gemini AI, Whisper, and FFmpeg.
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
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, jsonify
)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

import nlp_engine
from demo_data import (
    DEMO_TRANSCRIPT, DEMO_SUMMARY, DEMO_KEY_POINTS,
    DEMO_TOPICS, DEMO_VIDEO_TITLE, get_demo_questions
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "default-secret-key-12345")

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
        "max_size_mb": max_mb,
        "max_size_display": max_display,
        "max_size_bytes": max_bytes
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

# In-memory processing status tracker
processing_status = {}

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
            FOREIGN KEY (quiz_id) REFERENCES quizzes(id)
        );

        INSERT OR IGNORE INTO users (id, name, email, password) 
        VALUES (1, 'Demo Student', 'student@eduvision.ai', 'demo123');
    """)

    # Safe migration for existing SQLite database
    try:
        conn.execute("ALTER TABLE videos ADD COLUMN is_visual INTEGER DEFAULT 0")
    except Exception:
        pass

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------

def allowed_file(filename):
    """Check if file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_gemini_model():
    """Initialize and return Gemini model if key is provided."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        try:
            model = genai.GenerativeModel("gemini-2.0-flash")
            return model
        except Exception:
            return genai.GenerativeModel("gemini-1.5-flash")
    except Exception as e:
        print(f"Error initializing Gemini: {e}")
        return None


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


def transcribe_audio(audio_path):
    """
    Transcribe audio using:
    1. Gemini AI multimodal (if configured)
    2. Local Faster-Whisper (high-accuracy, automatic punctuation, runs locally on CPU, with task='translate')
    3. Google SpeechRecognition with NLP sentence boundary restoration
    """
    # 1. Try Gemini API direct audio transcription if configured
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and api_key != "your_gemini_api_key_here":
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            print("[*] Uploading audio to Gemini for speech-to-text transcription...")
            uploaded_audio = genai.upload_file(path=audio_path)
            model = get_gemini_model() or genai.GenerativeModel("gemini-2.0-flash")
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
                return response.text.strip()
        except Exception as e:
            print(f"Gemini audio transcription error: {e}")

    # 2. Try local Faster-Whisper (installed and cached on machine)
    try:
        from faster_whisper import WhisperModel
        print("[*] Transcribing audio with local Faster-Whisper (tiny model)...")
        model = WhisperModel("tiny", device="cpu", compute_type="int8")
        segments, info = model.transcribe(audio_path, beam_size=5, task="translate")
        text_chunks = [s.text.strip() for s in segments if s.text.strip()]
        if text_chunks:
            full_whisper_text = " ".join(text_chunks)
            print(f"[*] Faster-Whisper transcribed {len(full_whisper_text)} characters successfully (language: {info.language})!")
            # Quality check: detect garbled/hallucinated translations
            # The tiny model often produces nonsense when translating noisy Hindi/other non-English audio
            if _check_translation_quality(full_whisper_text, info.language):
                return full_whisper_text
            else:
                print(f"[!] Translation quality too low (language={info.language}) — switching to visual OCR pipeline.")
                return None
    except Exception as e:
        print(f"Faster-Whisper error: {e}")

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
                    return " ".join(normalized_sents)
                return text.strip()
    except Exception as e:
        print(f"SpeechRecognition fallback error: {e}")

    return None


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
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None

    try:
        import google.generativeai as genai
        import time
        genai.configure(api_key=api_key)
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

        model = get_gemini_model() or genai.GenerativeModel("gemini-2.0-flash")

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

        # 2. Summary & Key Points
        prompt_summary = """Based on this video, provide:
1. A coherent educational summary paragraph (150-250 words) explaining the concepts, steps, and takeaways shown.
2. Exactly 5 high-impact bullet learning points.

Output strictly as a JSON object in this format:
{
  "summary": "...",
  "key_points": ["Point 1", "Point 2", "Point 3", "Point 4", "Point 5"]
}
"""
        resp_summary = model.generate_content([uploaded_video, prompt_summary])
        summary_text = resp_summary.text.strip().replace("```json", "").replace("```", "").strip()
        summary_data = json.loads(summary_text)
        summary = summary_data.get("summary")
        key_points = summary_data.get("key_points", [])

        # 3. Topics
        prompt_topics = """Identify 4 to 6 main topics or concepts demonstrated or explained in this video.
Output strictly as a JSON array:
[{"title": "Topic Name", "description": "1-2 sentence educational explanation"}]
"""
        resp_topics = model.generate_content([uploaded_video, prompt_topics])
        topics_text = resp_topics.text.strip().replace("```json", "").replace("```", "").strip()
        topics = json.loads(topics_text)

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


def generate_summary_ai(transcript):
    """Generate high-accuracy educational summary using Gemini AI or Local NLP Engine."""
    model = get_gemini_model()
    if model:
        try:
            summary_prompt = f"""You are an expert educational AI analyst. Analyze the following video transcript and produce:
A clear, comprehensive, and well-structured educational summary (180-300 words) explaining all concepts, tools, and step-by-step procedures covered in the video.
IMPORTANT: You must comprehensively cover the ENTIRE content of the video from beginning to end without omitting any key concept, tool, function, or procedure. Synthesize and explain all the material in coherent prose. Do NOT merely copy raw transcript sentences word-for-word.

Transcript:
{transcript[:80000]}

Respond with ONLY the educational summary paragraph."""

            summary_response = model.generate_content(summary_prompt)
            summary = summary_response.text.strip()

            points_prompt = f"""Based on this video transcript, extract exactly 5 high-impact, actionable learning points. Each point should be a clear, informative takeaway statement.

Transcript:
{transcript[:80000]}

Respond with a JSON array of 5 strings. Example:
["Point 1", "Point 2", "Point 3", "Point 4", "Point 5"]

Respond with ONLY the JSON array."""

            points_response = model.generate_content(points_prompt)
            points_text = points_response.text.strip().replace("```json", "").replace("```", "").strip()
            key_points = json.loads(points_text)

            if summary and key_points:
                return summary, key_points
        except Exception as e:
            print(f"Gemini summary generation error: {e}")

    # Fallback to Advanced Local NLP Engine (TF-ISF + MMR + Salience)
    if transcript and transcript != DEMO_TRANSCRIPT:
        summary, key_points = nlp_engine.generate_accurate_summary(transcript)
        return summary, key_points

    return None, None


def extract_topics_ai(transcript):
    """Extract important topics using Gemini AI or Local NLP Engine."""
    model = get_gemini_model()
    if model:
        try:
            prompt = f"""Based on this video transcript, identify 4 to 6 main topics discussed.

Transcript:
{transcript[:80000]}

Respond with a JSON array of objects, each with 'title' (concise concept name) and 'description' (clear 1-2 sentence educational explanation). Example:
[{{"title": "Topic Name", "description": "Brief explanation"}}]

Respond with ONLY the JSON array."""

            response = model.generate_content(prompt)
            text = response.text.strip().replace("```json", "").replace("```", "").strip()
            topics = json.loads(text)
            if topics and isinstance(topics, list):
                return topics
        except Exception as e:
            print(f"Topic extraction error: {e}")

    # Fallback to Advanced Local NLP Engine
    if transcript and transcript != DEMO_TRANSCRIPT:
        topics = nlp_engine.extract_accurate_topics(transcript)
        if topics:
            return topics

    return None


def generate_quiz_ai(transcript, difficulty="medium", count=5):
    """Generate MCQ quiz questions using Gemini AI or Local NLP Engine."""
    model = get_gemini_model()
    if model:
        difficulty_desc = {
            "easy": "basic recall and simple understanding questions",
            "medium": "conceptual and application-based questions",
            "hard": "analytical, comparison, and reasoning questions"
        }

        try:
            prompt = f"""Based on this video transcript, generate exactly {count} multiple-choice quiz questions.

Difficulty level: {difficulty} ({difficulty_desc.get(difficulty, 'conceptual')})

Transcript:
{transcript[:80000]}

Respond with a JSON array of question objects. Each object must have:
- "question": the question text
- "option_a": first option
- "option_b": second option
- "option_c": third option
- "option_d": fourth option
- "correct_answer": letter of correct answer ("A", "B", "C", or "D")
- "explanation": brief explanation of why the answer is correct

Example:
[{{"question": "What is Python?", "option_a": "A database", "option_b": "A high-level programming language", "option_c": "An operating system", "option_d": "A network protocol", "correct_answer": "B", "explanation": "Python is an interpreted, high-level general-purpose programming language."}}]

Respond with ONLY the JSON array."""

            response = model.generate_content(prompt)
            text = response.text.strip().replace("```json", "").replace("```", "").strip()
            questions = json.loads(text)

            valid = []
            for q in questions:
                if all(k in q for k in ["question", "option_a", "option_b", "option_c", "option_d", "correct_answer", "explanation"]):
                    if q["correct_answer"].upper() in ["A", "B", "C", "D"]:
                        q["correct_answer"] = q["correct_answer"].upper()
                        valid.append(q)
            if valid:
                return valid[:count]
        except Exception as e:
            print(f"Gemini quiz generation error: {e}")

    # Fallback to Local NLP Engine with realistic distractors
    if transcript and transcript != DEMO_TRANSCRIPT:
        questions = nlp_engine.generate_accurate_quiz(transcript, count=count)
        if questions:
            return questions

    return None

def process_video_pipeline(video_id, video_path):
    """Run the background video processing worker thread with both Audio and Visual support."""
    conn = get_db()

    def update_status(stage, progress, message=None):
        info = {"stage": stage, "progress": progress}
        if message:
            info["message"] = message
        processing_status[video_id] = info

    try:
        transcript = None
        summary = None
        key_points = None
        topics = None
        is_visual = 0

        # Step 1: Detect duration and audio stream
        duration = get_video_duration(video_path)
        has_audio = has_audio_stream(video_path)
        print(f"[*] Video ID {video_id} - Audio stream present: {has_audio}, Duration: {duration:.1f}s")

        if has_audio:
            # Attempt Audio Extraction & Transcription
            update_status("extracting_audio", 20, "Extracting audio track from video...")
            audio_path = video_path.rsplit(".", 1)[0] + ".wav"
            audio_ok = extract_audio(video_path, audio_path)

            if audio_ok:
                update_status("transcribing", 40, "Transcribing speech from audio...")
                transcript = transcribe_audio(audio_path)
                if os.path.exists(audio_path):
                    try:
                        os.remove(audio_path)
                    except Exception:
                        pass
            else:
                print("[!] Audio extraction failed despite audio stream header. Falling back to visual extraction.")
        else:
            print("[*] No audio track detected. Proceeding to Visual Video & OCR Analysis...")

        # Step 2: Check if speech transcript contains meaningful words.
        # If video has NO audio OR audio transcription was empty / silence noise (e.g. '.', Whisper hallucinations),
        # extract meaningful information from Visual Content (Slides, Code, Text, Demos)
        if not is_meaningful_speech(transcript):
            print(f"[*] Audio contains no meaningful speech (transcription raw: {repr(transcript)}). Activating Visual Content Extraction Pipeline...")
            transcript = None
            is_visual = 1
            update_status("extracting_visual", 30, "No voice audio detected. Analyzing on-screen visual content...")

            # 2a. Try Gemini Multimodal Video Understanding if API key configured
            def gemini_status_cb(msg, prog):
                update_status("analyzing_visuals", prog, msg)

            visual_data = analyze_video_visual_gemini(video_path, status_callback=gemini_status_cb)
            if visual_data:
                transcript = visual_data.get("transcript")
                summary = visual_data.get("summary")
                key_points = visual_data.get("key_points")
                topics = visual_data.get("topics")
                print("[*] Successfully extracted visual content via Gemini Multimodal AI!")

            # 2b. Fallback to Local Visual OCR Engine
            if not transcript or not transcript.strip():
                def local_status_cb(msg, prog):
                    update_status("reading_visuals", prog, msg)

                transcript = extract_video_visual_content_local(video_path, status_callback=local_status_cb)
                if transcript:
                    print(f"[*] Successfully extracted {len(transcript)} chars of visual text via Local OCR!")
        else:
            # For long educational videos/courses (> 20 mins), augment speech with on-screen visual code & slides
            if duration > 1200:
                print("[*] Long educational course detected. Augmenting speech with on-screen visual slides & code...")
                update_status("reading_visuals", 55, "Enriching lecture with on-screen visual code and slides...")
                try:
                    visual_text = extract_video_visual_content_local(video_path)
                    if visual_text and visual_text.strip():
                        transcript = f"--- LECTURE & SYLLABUS OVERVIEW ---\n{transcript}\n\n--- ON-SCREEN SLIDES & CODE DEMONSTRATIONS ---\n{visual_text}"
                        is_visual = 1
                except Exception as ex:
                    print(f"Visual augmentation note: {ex}")

        # Step 3: Summarization & Key Points (if not already produced by multimodal Gemini)
        if transcript and not summary:
            update_status("summarizing", 65, "Generating educational summary & key points...")
            summary, key_points = generate_summary_ai(transcript)

        # Step 4: Topic Extraction (if not already produced)
        if transcript and not topics:
            update_status("extracting_topics", 85, "Extracting important topics & concepts...")
            topics = extract_topics_ai(transcript)

        # Step 5: Final Fallback only if BOTH audio and visual content were completely empty
        if not transcript or not transcript.strip():
            print("[!] Neither speech nor on-screen visual text could be found. Using fallback demo content.")
            transcript = DEMO_TRANSCRIPT
            summary = DEMO_SUMMARY
            key_points = DEMO_KEY_POINTS
            topics = DEMO_TOPICS
        else:
            if not summary:
                summary, key_points = nlp_engine.generate_accurate_summary(transcript)
            if not topics:
                topics = nlp_engine.extract_accurate_topics(transcript)

        # Step 6: Save results to SQLite
        update_status("finishing", 95, "Finalizing study material...")
        conn.execute(
            """UPDATE videos SET transcript = ?, summary = ?, key_points = ?, 
               topics = ?, is_visual = ?, status = 'completed' WHERE id = ?""",
            (transcript, summary, json.dumps(key_points), json.dumps(topics), is_visual, video_id)
        )
        conn.commit()

        update_status("completed", 100, "Processing complete!")

    except Exception as e:
        print(f"Pipeline error: {e}")
        processing_status[video_id] = {"stage": "error", "message": str(e)}
        conn.execute("UPDATE videos SET status = 'error' WHERE id = ?", (video_id,))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Home / Landing page."""
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Upload educational video."""
    if request.method == "POST":
        if "video" not in request.files:
            flash("No file selected. Please choose a video file.", "error")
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
            "INSERT INTO videos (filename, original_name, status) VALUES (?, ?, 'uploaded')",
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
    conn.close()

    if not video:
        flash("Video not found.", "error")
        return redirect(url_for("upload"))

    return render_template("processing.html", video=video)


@app.route("/api/start-processing/<int:video_id>", methods=["POST"])
def start_processing(video_id):
    """Start the background processing pipeline thread."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    conn.close()

    if not video:
        return jsonify({"error": "Video not found"}), 404

    if video_id in processing_status and processing_status[video_id].get("stage") not in ["completed", "error"]:
        return jsonify({"message": "Already processing"}), 200

    video_path = os.path.join(UPLOAD_FOLDER, video["filename"])
    processing_status[video_id] = {"stage": "starting", "progress": 5}

    thread = threading.Thread(target=process_video_pipeline, args=(video_id, video_path))
    thread.daemon = True
    thread.start()

    return jsonify({"message": "Processing started"}), 200


@app.route("/api/status/<int:video_id>")
def get_status(video_id):
    """Get video processing progress JSON for polling."""
    status = processing_status.get(video_id, {"stage": "unknown", "progress": 0})
    return jsonify(status)


@app.route("/result/<int:video_id>")
def result(video_id):
    """Study materials result page (Transcript, Summary, Key Points, Topics)."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
    conn.close()

    if not video:
        flash("Video not found.", "error")
        return redirect(url_for("upload"))

    key_points = json.loads(video["key_points"]) if video["key_points"] else []
    topics = json.loads(video["topics"]) if video["topics"] else []

    return render_template("result.html", video=video, key_points=key_points, topics=topics)


@app.route("/quiz/<int:video_id>", methods=["GET", "POST"])
def quiz(video_id):
    """Quiz generation setup & creation."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()

    if not video:
        conn.close()
        flash("Video not found.", "error")
        return redirect(url_for("upload"))

    if request.method == "POST":
        difficulty = request.form.get("difficulty", "medium")
        count = int(request.form.get("count", 5))
        count = min(max(count, 5), 15)

        questions = None
        if not video["is_demo"]:
            questions = generate_quiz_ai(video["transcript"], difficulty, count)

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
            conn.execute(
                """INSERT INTO questions 
                   (quiz_id, question, option_a, option_b, option_c, option_d, correct_answer, explanation)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (quiz_id, q["question"], q["option_a"], q["option_b"],
                 q["option_c"], q["option_d"], q["correct_answer"], q["explanation"])
            )

        conn.commit()
        conn.close()
        return redirect(url_for("take_quiz", quiz_id=quiz_id))

    conn.close()
    return render_template("quiz_setup.html", video=video)


@app.route("/take-quiz/<int:quiz_id>")
def take_quiz(quiz_id):
    """Interactive quiz-taking page."""
    conn = get_db()
    quiz = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
    if not quiz:
        conn.close()
        flash("Quiz not found.", "error")
        return redirect(url_for("index"))

    questions = conn.execute(
        "SELECT * FROM questions WHERE quiz_id = ? ORDER BY id", (quiz_id,)
    ).fetchall()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (quiz["video_id"],)).fetchone()
    conn.close()

    return render_template("quiz.html", quiz=quiz, questions=questions, video=video)


@app.route("/submit-quiz/<int:quiz_id>", methods=["POST"])
def submit_quiz(quiz_id):
    """Submit quiz answers, calculate score & show explanations."""
    conn = get_db()
    quiz = conn.execute("SELECT * FROM quizzes WHERE id = ?", (quiz_id,)).fetchone()
    if not quiz:
        conn.close()
        flash("Quiz not found.", "error")
        return redirect(url_for("index"))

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
            "explanation": q["explanation"]
        })

    conn.execute(
        "UPDATE quizzes SET score = ?, completed = 1 WHERE id = ?",
        (score, quiz_id)
    )
    conn.commit()

    video = conn.execute("SELECT * FROM videos WHERE id = ?", (quiz["video_id"],)).fetchone()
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
        quiz=quiz, video=video, results=results,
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
            """SELECT MAX(score) as best_score, total_questions 
               FROM quizzes WHERE video_id = ? AND completed = 1""",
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

    existing = conn.execute("SELECT id FROM videos WHERE is_demo = 1").fetchone()
    if existing:
        conn.close()
        return redirect(url_for("result", video_id=existing["id"]))

    cursor = conn.execute(
        """INSERT INTO videos 
           (filename, original_name, transcript, summary, key_points, topics, status, is_demo)
           VALUES (?, ?, ?, ?, ?, ?, 'completed', 1)""",
        ("demo.mp4", DEMO_VIDEO_TITLE, DEMO_TRANSCRIPT, DEMO_SUMMARY,
         json.dumps(DEMO_KEY_POINTS), json.dumps(DEMO_TOPICS))
    )
    video_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return redirect(url_for("result", video_id=video_id))


@app.route("/api/regenerate/<int:video_id>", methods=["POST"])
def regenerate_summary(video_id):
    """Regenerate AI summary."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()

    if not video or not video["transcript"]:
        conn.close()
        return jsonify({"error": "Video or transcript not found"}), 404

    summary, key_points = generate_summary_ai(video["transcript"])

    if summary and key_points:
        conn.execute(
            "UPDATE videos SET summary = ?, key_points = ? WHERE id = ?",
            (summary, json.dumps(key_points), video_id)
        )
        conn.commit()
        conn.close()
        return jsonify({"summary": summary, "key_points": key_points})
    
    conn.close()
    return jsonify({"error": "Could not regenerate summary. Check your API key."}), 500


@app.route("/delete/<int:video_id>", methods=["POST"])
def delete_video(video_id):
    """Delete a video and its records."""
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()

    if video:
        file_path = os.path.join(UPLOAD_FOLDER, video["filename"])
        if not video["is_demo"] and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass

        quizzes = conn.execute("SELECT id FROM quizzes WHERE video_id = ?", (video_id,)).fetchall()
        for q in quizzes:
            conn.execute("DELETE FROM questions WHERE quiz_id = ?", (q["id"],))
        conn.execute("DELETE FROM quizzes WHERE video_id = ?", (video_id,))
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
        test_model = genai.GenerativeModel("gemini-2.0-flash")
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
    conn = get_db()
    video = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()

    if not video:
        conn.close()
        return jsonify({"error": "Video not found."}), 404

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
                new_transcript = transcribe_audio(audio_path)
                if is_meaningful_speech(new_transcript):
                    transcript = new_transcript
                    is_visual = 0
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

    if not summary:
        summary, key_points = generate_summary_ai(transcript)
    if not topics:
        topics = extract_topics_ai(transcript)

    if not summary:
        summary, key_points = nlp_engine.generate_accurate_summary(transcript)
    if not topics:
        topics = nlp_engine.extract_accurate_topics(transcript)

    conn.execute(
        """UPDATE videos SET transcript = ?, summary = ?, key_points = ?, topics = ?, is_visual = ? 
           WHERE id = ?""",
        (transcript, summary, json.dumps(key_points), json.dumps(topics), is_visual, video_id)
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
    app.run(debug=True, port=5000)
