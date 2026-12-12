"""
Tests for Part A: Precise Topic Extraction, Validation, Key Point Cleanup, PDF Sync, and Demo Mode.
"""

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from io import BytesIO
from unittest.mock import patch

WEB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WEB_DIR not in sys.path:
    sys.path.insert(0, WEB_DIR)

import app as app_module
import nlp_engine


def _read_pdf_text(pdf_bytes):
    """Extract plain text from generated PDF bytes using fpdf2/pypdf if present or fallback decoder."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(pdf_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        pass
    # Fallback ASCII text extraction inside PDF content streams
    raw = pdf_bytes.decode("latin-1", errors="ignore")
    chunks = re.findall(r"\(([^()]{2,})\)\s*Tj", raw)
    return "\n".join(chunks)


def test_filler_only_transcript():
    """A transcript full of filler words must produce zero filler or stop-word topics."""
    segs = [
        {"start_sec": 0.0, "end_sec": 12.0, "text": "So okay basically we are going to look at the thing right now guys."},
        {"start_sec": 12.0, "end_sec": 25.0, "text": "Um uh yeah so like this stuff is kind of cool and basically that sort of bit is it."},
    ]
    cands = nlp_engine.extract_candidate_topics(segs)
    assert cands == [], f"Expected zero filler candidates, got {cands}"

    offline = nlp_engine.extract_accurate_topics(
        " ".join(s["text"] for s in segs), segments=segs, content_range=(0.0, 25.0)
    )
    assert offline == [], f"Expected zero offline filler topics, got {offline}"


def test_clean_topics_filters_and_exceptions():
    """Verify stop words, short words, generic titles, intro exception, meta chatter, and dedup."""
    segs = [
        {"start_sec": 0.0, "end_sec": 12.0, "text": "Welcome to my channel! My name is Arjun. Subscribe now for more."},
        {"start_sec": 12.0, "end_sec": 60.0, "text": "Introduction to machine learning focuses on learning from labeled data. Supervised learning uses labeled training data to predict targets."},
        {"start_sec": 60.0, "end_sec": 120.0, "text": "Gradient descent is an iterative optimization method that minimizes loss functions across epochs."},
        {"start_sec": 120.0, "end_sec": 170.0, "text": "Neural networks apply layered transformations and backpropagation updates layer weights during training."},
        {"start_sec": 170.0, "end_sec": 190.0, "text": "Thanks for watching! Like and subscribe and see you in the next video. Bye!"},
    ]
    c_range = app_module.find_content_range(segs)
    assert c_range[0] >= 12.0 and c_range[1] <= 170.0, f"Unexpected trim range: {c_range}"

    noisy_topics = [
        {"title": "Welcome", "description": "Welcome greeting to channel viewers.", "timestamp_sec": 2.0, "is_teaching_content": True},
        {"title": "So", "description": "Spoken transition filler in lecture.", "timestamp_sec": 15.0, "is_teaching_content": True},
        {"title": "AI", "description": "Short acronym under 4 letters alone.", "timestamp_sec": 20.0, "is_teaching_content": True},
        {"title": "Introduction", "description": "Opening remarks before lecture concepts.", "timestamp_sec": 15.0, "is_teaching_content": True},
        {"title": "Conclusion", "description": "Closing wrap up section.", "timestamp_sec": 150.0, "is_teaching_content": True},
        {"title": "Overview", "description": "High-level outline of topics.", "timestamp_sec": 20.0, "is_teaching_content": True},
        {"title": "Basics", "description": "General basics covered in the session.", "timestamp_sec": 25.0, "is_teaching_content": True},
        {"title": "Example", "description": "A short illustrative example mentioned quickly.", "timestamp_sec": 30.0, "is_teaching_content": True},
        {"title": "Arjun", "description": "Speaker introducing himself at start of class.", "timestamp_sec": 20.0, "is_teaching_content": True},
        {"title": "Hallucinated Quantum Biology", "description": "Unmentioned quantum topic not in trimmed audio.", "timestamp_sec": 45.0, "is_teaching_content": True},
        {"title": "Too Short Desc Concept", "description": "Short text.", "timestamp_sec": 45.0, "is_teaching_content": True},
        {"title": "Introduction to Machine Learning", "description": "Machine learning focuses on learning patterns from labeled training data in predictive modeling.", "key_terms": ["Labeled Data", "Supervised Learning"], "timestamp_sec": 14.0, "importance": "core", "is_teaching_content": True},
        {"title": "Gradient Descent", "description": "Short gradient description sentence here.", "key_terms": ["Optimization", "Loss"], "timestamp_sec": 62.0, "importance": "core", "is_teaching_content": True},
        {"title": "Gradient Descent", "description": "Gradient descent is an iterative optimization method that minimizes loss functions across epochs in training.", "key_terms": ["Optimization", "Epochs", "Loss"], "timestamp_sec": 62.0, "importance": "core", "is_teaching_content": True},
        {"title": "Neural Networks", "description": "Neural networks stack layers and use backpropagation to update model weights across iterations.", "key_terms": ["Backpropagation", "Layers"], "timestamp_sec": 122.0, "importance": "supporting", "is_teaching_content": True},
        {"title": "Thanks For Watching", "description": "Closing subscribe reminder at end of video.", "timestamp_sec": 175.0, "is_teaching_content": False},
    ]

    cleaned = nlp_engine.clean_topics(noisy_topics, segments=segs, content_range=c_range)
    titles = [t["title"] for t in cleaned]

    assert "Introduction to Machine Learning" in titles, f"Expected valid intro subject kept: {titles}"
    assert "Gradient Descent" in titles and titles.count("Gradient Descent") == 1, f"Expected deduped Gradient Descent: {titles}"
    assert "Neural Networks" in titles

    # Kept duplicate must have the longer description
    gd = [t for t in cleaned if t["title"] == "Gradient Descent"][0]
    assert "minimizes loss functions" in gd["description"]

    for forbidden in ("Welcome", "So", "AI", "Introduction", "Conclusion", "Overview", "Basics", "Example", "Arjun", "Hallucinated Quantum Biology", "Too Short Desc Concept", "Thanks For Watching"):
        assert forbidden not in titles, f"Forbidden topic leaked: {forbidden}"

    # Verify strict time ordering & required fields
    timestamps = [t["timestamp_sec"] for t in cleaned]
    assert timestamps == sorted(timestamps), f"Topics not in chronological order: {timestamps}"
    for t in cleaned:
        assert t["description"] and len(t["description"]) >= 25
        assert isinstance(t["key_terms"], list) and len(t["key_terms"]) >= 2
        assert t["timestamp_sec"] is not None
        assert t["importance"] in ("core", "supporting")


def test_thirty_minute_lecture_offline_and_key_points():
    """A 30-minute synthetic lecture produces 5-8 clean multi-word topics offline in time order."""
    topic_scripts = [
        ("Linear Regression", "Linear regression is a statistical method that models a linear relationship between input features and continuous output values."),
        ("Gradient Descent", "Gradient descent is an optimization algorithm that computes partial derivatives to iteratively reduce prediction error."),
        ("Decision Trees", "Decision trees partition feature space using entropy and information gain splits to classify samples clearly."),
        ("Random Forests", "Random forests combine multiple bagged decision trees to reduce overfitting and improve predictive stability."),
        ("Support Vector Machines", "Support vector machines find optimal separating hyperplanes maximizing margin across high dimensional classes."),
        ("Neural Networks", "Artificial neural networks layer linear weights with nonlinear activation functions trained through backpropagation."),
        ("Clustering Algorithms", "Unsupervised clustering groups unlabeled samples into coherent clusters using centroid distance metrics like k means."),
    ]
    segs = [
        {"start_sec": 0.0, "end_sec": 25.0, "text": "Hello everyone! Welcome to my channel, don't forget to hit the bell icon and subscribe."}
    ]
    cur_t = 30.0
    # Spread 7 rich topics across ~30 minutes (up to ~1770s)
    for round_idx in range(3):
        for title, body in topic_scripts:
            segs.append({
                "start_sec": cur_t,
                "end_sec": cur_t + 80.0,
                "text": f"{body} Notice how {title} improves real model generalization across validation datasets."
            })
            cur_t += 82.0
    segs.append({"start_sec": cur_t, "end_sec": cur_t + 30.0, "text": "That's all for today! Thanks for watching and see you in the next video."})

    offline_topics = nlp_engine.extract_accurate_topics("", segments=segs)
    assert 5 <= len(offline_topics) <= 8, f"Expected 5-8 topics for ~30 min lecture, got {len(offline_topics)}: {offline_topics}"
    ts_list = [t["timestamp_sec"] for t in offline_topics]
    assert ts_list == sorted(ts_list), "Offline topics must be in chronological time order"

    for t in offline_topics:
        words = re.findall(r"[A-Za-z0-9]+", t["title"].lower())
        assert len(words) >= 2, f"Offline fallback emitted single word instead of multi-word phrase: {t['title']}"
        assert not (len(words) == 1 and len(words[0]) < 4)
        assert t["title"].lower() not in nlp_engine.GENERIC_TITLES
        assert t["title"].lower() not in nlp_engine.STOP_WORDS
        assert isinstance(t.get("key_terms"), list) and len(t["key_terms"]) >= 2
        assert t.get("description") and len(t["description"]) >= 25

    # Verify key point filler starter filter
    raw_kps = [
        {"text": "So, basically gradient descent iteratively updates weights to lower loss.", "timestamp_sec": 120.0, "is_teaching_content": True},
        {"text": "Okay in this video linear regression models continuous outcomes from features.", "timestamp_sec": 45.0, "is_teaching_content": True},
        {"text": "Thanks for watching and subscribe.", "timestamp_sec": 1800.0, "is_teaching_content": False},
    ]
    cleaned_kps = app_module.filter_key_points_items(raw_kps, trimmed_text="...", content_start_sec=30.0, content_end_sec=1780.0)
    assert len(cleaned_kps) == 2
    for kp in cleaned_kps:
        low = kp["text"].lower()
        for bad_start in ("so ", "okay ", "basically ", "in this video"):
            assert not low.startswith(bad_start), f"Key point started with filler: {kp['text']}"


def test_call_gemini_json_retry_once():
    """Verify call_gemini_json retries once on malformed JSON and succeeds on valid second response."""
    calls = []

    class FakeResp:
        def __init__(self, text):
            self.text = text

    class FakeModel:
        def generate_content(self, prompt, **kwargs):
            calls.append(prompt)
            if len(calls) == 1:
                return FakeResp("{not valid json")
            return FakeResp('[{"title": "Linear Regression", "description": "Models relationships cleanly.", "key_terms": ["Weights", "Loss"], "timestamp_sec": 30.0, "importance": "core", "is_teaching_content": true}]')

    with (
        patch.object(app_module, "has_gemini_api_key", return_value=True),
        patch.object(app_module, "get_gemini_model", return_value=FakeModel()),
    ):
        parsed = app_module.call_gemini_json("Extract topics", label="test_retry", response_schema=app_module.TOPICS_LIST_SCHEMA)
        assert len(calls) == 2, f"Expected 1 retry on bad JSON (2 total calls), got {len(calls)}"
        assert isinstance(parsed, list) and parsed[0]["title"] == "Linear Regression"


def test_pdf_sync_legacy_backfill_and_demo_mode():
    """Verify result page & PDF share the exact same saved clean topics and Demo Mode works offline."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "test_part_a.db")
        app_module.DATABASE_PATH = tmp_db
        app_module.init_db()
        app_module.app.config["TESTING"] = True
        app_module.app.config["WTF_CSRF_ENABLED"] = False

        # Insert legacy video with junk + good topics in unsorted order and NULL bounds
        segs = [
            {"start_sec": 0.0, "end_sec": 10.0, "text": "Welcome to my channel, like and subscribe before we start."},
            {"start_sec": 10.0, "end_sec": 55.0, "text": "Introduction to Python variables stores typed values cleanly in memory."},
            {"start_sec": 55.0, "end_sec": 110.0, "text": "Loop structures such as for loops iterate sequentially over collections."},
            {"start_sec": 110.0, "end_sec": 165.0, "text": "Reusable functions encapsulate parameters and return values across programs."},
            {"start_sec": 165.0, "end_sec": 180.0, "text": "Thanks for watching this tutorial, see you next time!"},
        ]
        legacy_topics = [
            {"title": "Thanks", "description": "Closing thanks message.", "timestamp_sec": 170.0},
            {"title": "Reusable Functions", "description": "Functions encapsulate parameters and return values across Python programs cleanly.", "timestamp_sec": 112.0},
            {"title": "Introduction", "description": "Generic intro label.", "timestamp_sec": 12.0},
            {"title": "So", "description": "Filler word.", "timestamp_sec": 20.0},
            {"title": "Python Variables", "description": "Variables bind names to objects and store typed data in memory.", "timestamp_sec": 12.0},
            {"title": "Loop Structures", "description": "For loops and while loops iterate cleanly across sequence collections.", "timestamp_sec": 56.0},
        ]

        with closing(sqlite3.connect(tmp_db)) as conn:
            cur = conn.execute(
                """INSERT INTO videos (filename, original_name, transcript, summary, key_points, topics, status)
                   VALUES (?, ?, ?, ?, ?, ?, 'completed')""",
                (
                    "legacy.mp4",
                    "Python Basics Lecture",
                    " ".join(s["text"] for s in segs),
                    "Python variables store values in memory while loops iterate and functions organize reusable logic.",
                    json.dumps(["So basically variables bind typed data in memory."]),
                    json.dumps(legacy_topics),
                ),
            )
            vid = cur.lastrowid
            conn.commit()
        app_module.save_transcript_segments(vid, segs)

        client = app_module.app.test_client()

        # Result page backfills clean topics without Gemini and keeps full transcript segments for click-to-seek
        from fpdf import FPDF
        orig_mc = FPDF.multi_cell
        written_pdf_lines = []

        def tracked_mc(self, w, h, text="", *args, **kwargs):
            written_pdf_lines.append(str(text))
            return orig_mc(self, w, h, text, *args, **kwargs)

        with patch.object(app_module, "call_gemini_json", side_effect=AssertionError("Must not call Gemini")):
            res_resp = client.get(f"/result/{vid}")
            assert res_resp.status_code == 200
            html = res_resp.get_data(as_text=True)
            assert "Welcome to my channel" in html  # Full transcript intact for seek
            assert "Python Basics Lecture" in html
            assert "topic-importance-badge" in html
            assert "key-term-chip" in html

            topics_m = re.search(r"let ALL_TOPICS = (\[.*?\]);", html)
            assert topics_m
            result_titles = [t["title"] for t in json.loads(topics_m.group(1))]
            assert result_titles == ["Python Variables", "Loop Structures", "Reusable Functions"], (
                f"Unexpected cleaned UI topic list: {result_titles}"
            )

            # PDF export reads the same cleaned topics and never calls Gemini
            with patch.object(FPDF, "multi_cell", tracked_mc):
                pdf_resp = client.get(f"/video/{vid}/export.pdf")
            assert pdf_resp.status_code == 200 and pdf_resp.data.startswith(b"%PDF-")
            pdf_text = "\n".join(written_pdf_lines)
            assert "Python Variables" in pdf_text
            assert "Loop Structures" in pdf_text
            assert "Reusable Functions" in pdf_text
            assert "Key terms:" in pdf_text
            topics_section = pdf_text.split("Important Topics", 1)[-1]
            for bad_line in ("Introduction [", "Thanks [", "So [", "Closing thanks message", "Generic intro label", "Filler word."):
                assert bad_line not in topics_section, f"Junk item leaked into PDF Important Topics: {bad_line}"
            assert pdf_text.index("Python Variables") < pdf_text.index("Loop Structures") < pdf_text.index("Reusable Functions")

        # Validate Demo Mode offline with NO API key
        with patch.object(app_module, "has_gemini_api_key", return_value=False):
            demo_resp = client.get("/demo", follow_redirects=True)
            assert demo_resp.status_code == 200
            demo_html = demo_resp.get_data(as_text=True)
            demo_topics_m = re.search(r"let ALL_TOPICS = (\[.*?\]);", demo_html)
            assert demo_topics_m
            demo_titles = [t["title"] for t in json.loads(demo_topics_m.group(1))]
            assert demo_titles == [
                "Artificial Intelligence",
                "Narrow and General AI",
                "Machine Learning",
                "Deep Learning & Neural Networks",
                "Natural Language Processing & Computer Vision",
                "Ethical AI Considerations",
            ], f"Unexpected Demo topics: {demo_titles}"
            assert "topic-key-terms" in demo_html
            # Validate inline JS syntax
            for idx, sm in enumerate(re.finditer(r"<script(?![^>]*src=)[^>]*>([\s\S]*?)</script>", demo_html)):
                js_f = os.path.join(tmpdir, f"demo_{idx}.js")
                with open(js_f, "w", encoding="utf-8") as fp:
                    fp.write(sm.group(1))
                chk = subprocess.run(["node", "--check", js_f], capture_output=True, text=True)
                assert chk.returncode == 0, chk.stderr


if __name__ == "__main__":
    test_filler_only_transcript()
    test_clean_topics_filters_and_exceptions()
    test_thirty_minute_lecture_offline_and_key_points()
    test_call_gemini_json_retry_once()
    test_pdf_sync_legacy_backfill_and_demo_mode()
    print("PART_A_ALL_TESTS_PASSED")
