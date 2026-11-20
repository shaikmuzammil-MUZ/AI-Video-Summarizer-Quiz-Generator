# 🎓 AI Video Summarizer & Quiz Generator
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

2. **Smart Transcription (Speech-to-Text)**:
   - Automated audio extraction using **FFmpeg**.
   - Speech-to-text transcription powered by **Whisper**.
   - Copy-to-clipboard functionality for study notes.

3. **AI-Powered Summarization & Key Points**:
   - Structured summary paragraphs highlighting core ideas using **Google Gemini AI**.
   - Extracts top 5 key bullet points for rapid revision.
   - One-click summary regeneration.

4. **Important Topic Extraction**:
   - Automated identification of key technical topics with dedicated descriptive concept cards.

5. **Dynamic MCQ Quiz Generator**:
   - Generates multiple-choice questions with 4 distinct options based directly on the video transcript.
   - Configurable difficulty settings: **Easy** (recall), **Medium** (conceptual), and **Hard** (analytical/reasoning).
   - Selectable question count (5, 7, 10, or 15 questions).

6. **Interactive Quiz & Instant Assessment**:
   - Interactive exam interface with smooth navigation, question counter, and progress bar.
   - Comprehensive score card with percentage and visual performance indicators.
   - Detailed per-question answer review displaying student answer, correct answer, and conceptual explanation.
   - Personalized AI study recommendations based on performance.

7. **Learning History**:
   - Persistent learning history powered by SQLite.
   - Tracks processed videos, upload timestamps, and highest quiz scores.

8. **Offline Demo Mode (Viva & Presentation Friendly)**:
   - Dedicated Demo Mode with pre-configured educational content (*"Introduction to Artificial Intelligence"*).
   - Works 100% offline without needing an active internet connection or API keys.

9. **Modern UI/UX**:
   - Fully responsive design for mobile, tablet, and desktop.
   - Dark mode & Light mode with persistent user preference.
   - Glassmorphic accents and clean typography (Google Fonts Inter).

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | HTML5, CSS3, JavaScript (Vanilla ES6+) | Responsive UI, interactive quiz engine, theme management |
| **Backend** | Python 3.9+, Flask | RESTful routes, session management, background worker threads |
| **AI / LLM** | Google Gemini API (`gemini-2.0-flash`) | Contextual summarization, key points, topic extraction, quiz generation |
| **Speech-to-Text** | OpenAI Whisper | Local automated audio transcription |
| **Media Engine** | FFmpeg | High-efficiency audio stream extraction from video |
| **Database** | SQLite3 | Relational persistence for videos, transcripts, quizzes, questions, scores |

---

## 📂 Project Directory Structure

```text
web/
├── app.py                  # Main Flask application and API routes
├── demo_data.py            # Pre-built offline demo dataset
├── requirements.txt        # Python dependency declarations
├── .env.example            # Environment configuration template
├── .env                    # Local environment variables (API keys)
├── database/
│   └── app.db              # SQLite relational database
├── uploads/                # Video file storage directory
├── templates/              # Jinja2 HTML templates
│   ├── base.html           # Master layout with navigation and theme toggle
│   ├── index.html          # Modern hero landing page
│   ├── upload.html         # Drag-and-drop upload interface
│   ├── processing.html     # Real-time animated pipeline progress
│   ├── result.html         # Transcript, summary, and topics tabbed view
│   ├── quiz_setup.html     # Difficulty and question count configuration
│   ├── quiz.html           # Interactive quiz-taking interface
│   ├── score.html          # Performance analytics and answer explanations
│   └── history.html        # Video history and score tracking table
└── static/
    ├── css/
    │   └── style.css       # Complete CSS design system (Light & Dark themes)
    └── js/
        └── script.js       # Theme switcher, mobile nav, UI helpers
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9 or higher
- (Optional for custom video transcription) [FFmpeg](https://ffmpeg.org/download.html) installed and added to system PATH.

### 2. Installation

1. Open your terminal in the project directory:
   ```bash
   cd c:\Users\ADMIN\Desktop\web
   ```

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

### 3. Configure API Key (Optional)

1. Get a free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Open the `.env` file in the root folder and paste your key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   SECRET_KEY=my-super-secret-key
   MAX_UPLOAD_SIZE_MB=2048   # Default 2 GB, can be set to 4096 (4 GB) or higher
   ```
> *Note: If you do not provide an API key, the application will automatically use Demo Mode and fallback datasets without throwing runtime errors.*

### 4. Run the Application

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 🎤 College Presentation & Viva Guide

### 1. How does the application process uploaded videos?
1. The user uploads a video through the drag-and-drop interface.
2. Flask handles the multipart upload and assigns a unique UUID to prevent file name collisions.
3. A background daemon thread extracts the 16kHz mono audio channel using FFmpeg.
4. Whisper processes the audio file into timestamped raw text.
5. The raw transcript is passed to Google Gemini with structured prompt templates instructing the LLM to output valid JSON for summaries, key points, topics, and quizzes.
6. The generated results are persisted into SQLite relational tables.

### 2. What happens if the internet or API is unavailable during a viva demonstration?
The application includes a built-in **Demo Mode** (`/demo`) and internal fallback mechanisms. If an API key is missing or an external service fails, the system seamlessly falls back to pre-indexed educational content (*"Introduction to Artificial Intelligence"*), ensuring a smooth and uninterrupted demonstration.

### 3. What are the database tables and relationships?
- `users`: Stores user credentials.
- `videos`: Stores video file metadata, transcript text, summary, key points JSON, and topic JSON.
- `quizzes`: Stores quiz instances linked to a `video_id` with total questions, selected difficulty, and calculated score.
- `questions`: Stores individual MCQ questions linked to a `quiz_id` with four options, the correct answer letter, and an explanation.

---

## 🔮 Future Enhancements
- Video timestamp synchronization (jumping directly to the video moment where a quiz question or concept was discussed).
- Multi-language translation for international lecture materials.
- PDF and flashcard study notes export.
- User authentication and multi-student progress dashboards.
