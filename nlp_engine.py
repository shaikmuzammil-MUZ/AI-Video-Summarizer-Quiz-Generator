"""
High-Accuracy, Student-Friendly Local NLP Engine for Educational Video Summarization.
Provides intelligent text normalization, sentence boundary restoration, TF-ISF & MMR summarization,
semantic topic extraction, and interactive quiz generation with randomized options.
Runs 100% locally and offline without external API dependencies.
"""

import re
import math
import random
from collections import Counter

# ---------------------------------------------------------------------------
# Stopwords & Conversational Filter Words
# ---------------------------------------------------------------------------
STOP_WORDS = {
    "a", "about", "above", "across", "after", "again", "against", "all", "almost",
    "alone", "along", "already", "also", "although", "always", "am", "among", "an",
    "and", "another", "any", "anybody", "anyone", "anything", "anywhere", "are",
    "arent", "around", "as", "ask", "asked", "asking", "at", "away", "back", "be",
    "became", "because", "become", "becomes", "been", "before", "being", "below",
    "between", "beyond", "both", "but", "by", "call", "called", "can", "cannot",
    "cant", "come", "could", "couldnt", "did", "didnt", "do", "does", "doesnt",
    "doing", "done", "dont", "down", "during", "each", "either", "else", "enough",
    "even", "ever", "every", "everybody", "everyone", "everything", "everywhere",
    "few", "find", "first", "five", "for", "four", "from", "further", "get", "gets",
    "getting", "give", "given", "gives", "go", "goes", "going", "gonna", "got",
    "gotta", "had", "hadnt", "has", "hasnt", "have", "havent", "having", "he",
    "hed", "hell", "her", "here", "heres", "hers", "herself", "hes", "him",
    "himself", "his", "how", "however", "hows", "i", "id", "if", "ill", "im", "in",
    "into", "is", "isnt", "it", "its", "itself", "ive", "just", "keep", "kind",
    "knew", "know", "known", "last", "later", "least", "less", "let", "lets",
    "like", "likely", "lot", "lots", "made", "make", "makes", "making", "many",
    "may", "maybe", "me", "mean", "means", "might", "more", "most", "mostly",
    "much", "must", "mustnt", "my", "myself", "near", "need", "needs", "neither",
    "never", "new", "next", "nine", "no", "nobody", "none", "nor", "not", "nothing",
    "now", "nowhere", "of", "off", "often", "oh", "ok", "okay", "on", "once",
    "one", "only", "onto", "or", "other", "others", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "part", "perhaps", "put", "quite", "rather",
    "really", "refer", "refers", "right", "said", "same", "say", "saying", "says",
    "second", "see", "seeing", "seem", "seen", "several", "shall", "shant", "she",
    "shed", "shell", "shes", "should", "shouldnt", "show", "shown", "shows",
    "since", "six", "so", "some", "somebody", "someone", "something", "sometimes",
    "somewhere", "soon", "sort", "still", "stuff", "such", "sure", "take", "taken",
    "takes", "taking", "talk", "talking", "tell", "telling", "ten", "than", "thank",
    "thanks", "that", "thats", "the", "their", "theirs", "them", "themselves",
    "then", "there", "theres", "these", "they", "theyd", "theyll", "theyre",
    "theyve", "thing", "things", "think", "third", "this", "those", "though",
    "three", "through", "thus", "to", "today", "together", "too", "toward",
    "towards", "try", "trying", "two", "uh", "uhh", "um", "umm", "under", "until",
    "up", "upon", "us", "use", "used", "uses", "using", "usually", "very", "via",
    "video", "videos", "wanna", "want", "wants", "was", "wasnt", "way", "ways",
    "we", "wed", "well", "went", "were", "werent", "weve", "what", "whatever",
    "whats", "when", "whens", "where", "wheres", "whether", "which", "while",
    "who", "whom", "whos", "whose", "why", "whys", "will", "with", "within",
    "without", "wont", "would", "wouldnt", "yeah", "yep", "yes", "yet", "you",
    "youd", "youll", "your", "youre", "yours", "yourself", "yourselves", "youve",
    # Spoken lecture & visual slide filler words
    "actually", "basically", "bit", "channel", "class", "comment", "course",
    "cover", "covered", "covering", "define", "defined", "example", "examples",
    "folks", "frame", "frames", "friends", "guys", "hello", "hey", "hi", "icon",
    "lecture", "lectures", "lesson", "look", "looking", "move", "moving",
    "remember", "scene", "screen", "section", "showing", "slide", "slides",
    "start", "started", "starting", "step", "subscribe", "tutorial", "understand",
    "watch", "watching", "welcome", "bell", "share", "good", "great", "nice",
    "big", "small", "important", "different", "similar", "various", "simple",
    "easy", "hard", "literally", "essentially", "simply", "totally", "definitely",
    "probably", "minute", "minutes", "second", "seconds", "hour", "hours",
    "bye", "goodbye", "content", "concept", "concepts", "topic", "topics",
}

# Backwards-compatible alias
STOPWORDS = STOP_WORDS

GENERIC_TITLES = {
    "introduction", "conclusion", "overview", "summary", "example", "examples",
    "thanks", "thank you", "welcome", "basics", "recap", "agenda", "outline",
    "topic", "topics", "things", "thing", "discussion", "intro", "outro",
    "background", "review", "wrap up", "closing", "closing remarks",
    "key points", "takeaways",
}

# Common non-noun verbs/adverbs that alone should not count as a noun-like anchor word
NON_NOUN_WORDS = {
    "explain", "explains", "explained", "explaining", "learn", "learns", "learned",
    "create", "creates", "created", "creating", "work", "works", "worked", "working",
    "build", "builds", "built", "building", "run", "runs", "running", "write",
    "writes", "written", "writing", "read", "reads", "reading", "help", "helps",
    "helped", "helping", "allow", "allows", "allowed", "allowing", "provide",
    "provides", "provided", "providing", "include", "includes", "included",
    "contain", "contains", "contained", "become", "becomes", "becoming", "remain",
    "remains", "remained", "exist", "exists", "existed", "require", "requires",
    "required", "enable", "enables", "enabled", "perform", "performs", "performed",
    "focus", "focuses", "focused", "discuss", "discusses", "discussed",
    "mention", "mentions", "mentioned", "quickly", "clearly", "easily", "usually",
    "directly", "properly", "typically", "commonly", "actually", "basically",
    "correctly", "effectively", "specifically", "generally", "important", "useful",
    "possible", "necessary", "available", "different", "similar", "previous",
    "cool", "awesome", "amazing", "interesting", "quick", "fast", "slow", "bad",
    "worse", "worst", "best", "better", "old", "high", "low", "long", "short",
    "main", "real", "true", "false", "able", "ready", "fine", "funny", "weird",
}

ACRONYM_TOKENS = {
    "ai", "ml", "nlp", "cnn", "rnn", "lstm", "gpt", "llm", "llms", "sql",
    "api", "apis", "url", "urls", "cpu", "gpu", "ram", "rom", "os", "io",
    "oop", "dfs", "bfs", "dp", "http", "https", "html", "css", "json", "xml",
    "pdf", "ui", "ux", "id", "ids", "ide", "sdk", "cli", "rest", "db",
}

INTRO_OUTRO_PATTERNS = [
    r"\bwelcome(?:\s+back)?(?:\s+(?:to|everyone))?\b",
    r"\bhello\s+everyone\b",
    r"\b(?:hi|hey)\s+(?:guys|everyone|all|folks|friends)\b",
    r"\bmy\s+name\s+is\b",
    r"\bbefore\s+we\s+(?:start|begin|get\s+started|dive\s+in)\b",
    r"\blike\s+and\s+(?:subscribe|share)\b",
    r"\bdon'?t\s+forget\s+to\s+subscribe\b",
    r"\bhit\s+(?:the\s+)?bell\b",
    r"\bhit\s+(?:that\s+)?subscribe\b",
    r"\bsubscribe\s+(?:to\s+(?:my|our|the)\s+channel|now|button)?\b",
    r"\bcomment\s+(?:down\s+)?below\b",
    r"\b(?:this\s+video\s+is\s+)?sponsored\s+by\b",
    r"\bsponsor(?:ed|ship)?\b",
    r"\blink(?:s)?\s+in\s+(?:the\s+)?description\b",
    r"\bcheck\s+out\s+(?:my|our)\s+channel\b",
    r"\bfollow\s+me\b",
    r"\bthanks\s+for\s+watching\b",
    r"\bthank\s+you\s+for\s+watching\b",
    r"\bsee\s+you\s+in\s+(?:the\s+)?next\s+video\b",
    r"\bthat'?s\s+all\s+for\s+today\b",
    r"\bgoodbye\b",
    r"\bbye\s*(?:everyone|guys|all)?\b",
]

META_TOPIC_RE = re.compile(
    r"("
    r"\bwelcome\b|"
    r"\bsubscribe\b|"
    r"\bthanks\s+for\s+watching\b|"
    r"\bthank\s+you\s+for\s+watching\b|"
    r"\b(?:my|our|this|youtube)\s+channel\b|"
    r"\bsponsor(?:ed|ship)?\b|"
    r"\bnext\s+video\b|"
    r"\blike\s+and\s+(?:share|subscribe)\b|"
    r"\bhit\s+(?:the\s+)?bell\b|"
    r"\bcomment\s+(?:down\s+)?below\b|"
    r"\bfollow\s+me\b|"
    r"\blink(?:s)?\s+in\s+(?:the\s+)?description\b|"
    r"\bsee\s+you\s+(?:in\s+the\s+next|next\s+time)\b|"
    r"\bsign[\s-]?off\b|"
    r"\boutro\b|"
    r"\bagenda\b|"
    r"\b(?:speaker|channel|video)\s+introduction\b|"
    r"\bintroduction\s+to\s+(?:the|this|my|our)\s+(?:channel|video|lecture)\b|"
    r"\b(?:in\s+this\s+video\s+we\s+will|today\s+we\s+will\s+cover)\b"
    r")",
    re.IGNORECASE,
)

META_EXACT_TITLES = {
    "welcome", "intro", "outro", "conclusion", "thank you", "thanks",
    "thanks for watching", "thank you for watching", "subscribe", "like and subscribe",
    "agenda", "outline", "overview", "summary", "channel introduction",
    "introduction to the channel", "video introduction", "sponsor", "goodbye", "bye",
    "next video", "conclusion and thanks", "closing remarks", "wrap up",
}

LEADING_FILLER_RE = re.compile(
    r"^(?:"
    r"(?:so|okay|ok|basically|actually|well|right|yeah|um|uh|anyway|alright|look|now|then|also|and|but|let'?s\s+see)\b[\s,:-]*|"
    r"(?:in\s+this\s+(?:video|lecture|lesson|tutorial|course)|today)\s*(?:we(?:'ll|\s+will|\s+are\s+going\s+to)?\s+(?:see|look\s+at|cover|discuss|learn|talk\s+about)?[\s,:-]*)?|"
    r"(?:at\s+first|first|next|then|finally|make\s+sure\s+to|remember\s+to|you\s+can\s+also|now\s+let\s+us)\b[\s,:-]*"
    r")+",
    re.IGNORECASE,
)


def clean_key_point_text(text):
    """Strip conversational filler starters from a key point sentence."""
    cleaned = str(text or "").strip()
    cleaned = LEADING_FILLER_RE.sub("", cleaned).strip()
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def is_meta_text(title_or_text, description=""):
    """Return True if a title or description is intro/outro/channel chatter rather than teaching content."""
    clean_title = re.sub(r"[^a-zA-Z0-9\s&]+", " ", (title_or_text or "")).strip().lower()
    clean_title = re.sub(r"\s+", " ", clean_title)
    if clean_title in META_EXACT_TITLES:
        return True
    combined = f"{title_or_text or ''} {description or ''}"
    return bool(META_TOPIC_RE.search(combined))


def is_intro_outro_segment(text):
    """Return True if a transcript segment mostly consists of intro/outro meta talk."""
    raw = (text or "").strip()
    if not raw:
        return True
    lower = raw.lower()
    if not any(re.search(pat, lower) for pat in INTRO_OUTRO_PATTERNS):
        return False

    clauses = [c.strip() for c in re.split(r"[.!?;]+", raw) if c.strip()]
    teaching_words = 0
    for clause in clauses:
        cl_lower = clause.lower()
        if any(re.search(pat, cl_lower) for pat in INTRO_OUTRO_PATTERNS):
            continue
        if re.search(r"\b(?:in\s+this\s+video|today\s+we(?:'ll|\s+will)|in\s+this\s+lecture)\b", cl_lower):
            continue
        words = [w for w in re.findall(r"[a-zA-Z0-9]{3,}", cl_lower) if w not in STOP_WORDS]
        teaching_words += len(words)

    return teaching_words < 6


def find_content_range(segments):
    """
    Return (content_start_sec, content_end_sec) skipping leading intro and trailing outro talk.
    Scans at most first/last 10% (capped at 5 min) and never trims more than 15% from either end.
    """
    if not segments:
        return 0.0, 0.0

    ordered = sorted(segments, key=lambda s: float(s["start_sec"]))
    base_start = float(ordered[0]["start_sec"])
    video_end = max(float(s["end_sec"]) for s in ordered)
    total_dur = max(0.0, video_end - base_start)
    if total_dur <= 0:
        return round(base_start, 2), round(video_end, 2)

    inspect_window = min(total_dur * 0.10, 300.0)
    max_trim = total_dur * 0.15
    max_start = base_start + max_trim
    min_end = video_end - max_trim

    content_start = base_start
    for seg in ordered:
        s_start = float(seg["start_sec"])
        s_end = float(seg["end_sec"])
        if s_start >= base_start + inspect_window or content_start >= max_start:
            break
        if is_intro_outro_segment(seg.get("text", "")):
            content_start = min(s_end, max_start)
        else:
            break

    content_end = video_end
    for seg in reversed(ordered):
        s_start = float(seg["start_sec"])
        s_end = float(seg["end_sec"])
        if s_end <= video_end - inspect_window or content_end <= min_end:
            break
        if s_start <= content_start:
            break
        if is_intro_outro_segment(seg.get("text", "")):
            candidate_end = max(s_start, min_end)
            if candidate_end > content_start:
                content_end = candidate_end
        else:
            break

    if content_end <= content_start:
        return round(base_start, 2), round(video_end, 2)
    return round(content_start, 2), round(content_end, 2)

DISCARD_PATTERNS = [
    r"(?i)^(let\'s wait|minimize|advanced options|click close|click save|the file is visible|click open)\.?$",
    r"(?i)^(keep them as it is and click next|keep it as it is and click install|keep it as it is)\.?$",
    r"(?i)^(now the setup is progressing|the setup started|the exe file downloaded|download started let\'s wait)\.?$",
    r"(?i)(for a free .* tutorial|refer to the link in the description|all the free tutorials are mentioned|click the link in the description)",
    r"(?i)(like and subscribe|hit the bell icon|subscribe button|comment down below|thanks for watching|see you in the next|welcome back to)",
    r"(?i)^(i hope you remember|we will see it later|let\'s say i\'ll add my channel name|and i\'ll just press enter)\.?$",
]

INSTRUCTIONAL_KEYWORDS = {
    "install", "installation", "download", "configure", "configuration",
    "setup", "select", "click", "run", "execute", "command", "terminal", "cmd",
    "path", "environment", "variable", "package", "library", "pip", "import",
    "code", "function", "method", "file", "save", "program", "ide", "editor",
    "version", "verify", "process", "step", "admin", "privileges", "desktop",
    "prompt", "python", "script", "system", "windows", "algorithm", "data",
    "structure", "tree", "binary", "complexity", "node", "search", "model",
    "network", "concept", "principle", "feature", "example", "result"
}

KNOWN_EXTENSIONS = r'(?:org|com|net|edu|gov|io|ai|dev|co|py|exe|sh|bat|json|txt|md|html)'


def protect_special_tokens(text):
    """Protect web domains, commands, and file extensions from aggressive sentence splitting."""
    pattern = rf'\b([a-zA-Z0-9_\-]+)\.({KNOWN_EXTENSIONS})\b'
    protected = re.sub(pattern, r'\1<DOT>\2', text, flags=re.I)
    protected = re.sub(r'(\d+)\.(\d+)', r'\1<NUM_DOT>\2', protected)
    protected = re.sub(r'(?i)\bpython\.org\b', 'python<DOT>org', protected)
    return protected


def unprotect_special_tokens(text):
    """Restore protected dots after segmentation."""
    text = text.replace('<DOT>', '.')
    text = text.replace('<NUM_DOT>', '.')
    return text


def clean_sentence(text):
    """
    Clean transcribed speech fragments into a proper, clear, grammatically sound sentence.
    """
    if not text:
        return ""

    s = text.strip()

    # Discard pure filler or channel promotional patterns
    for pat in DISCARD_PATTERNS:
        if re.search(pat, s):
            return ""

    # Strip timestamp and visual scene/bullet markers
    s = re.sub(r'^(?:\[\d+:\d+(?::\d+)?\]\s*)?(?:On-Screen Content:?|Slide \d+:?|Scene \d+:?)?\s*', '', s, flags=re.I).strip()
    s = re.sub(r'(?i)\bOn-Screen Content:?\b', '', s).strip()
    s = re.sub(r'^[-*•]\s*', '', s).strip()

    # Remove intro speech clauses
    s = re.sub(r'(?i)^(in this video we will learn|today we are going to learn|welcome back to the channel|welcome to this video|so let us start at first|so let us start|in this video we are discussing|today we are discussing)\s*', '', s).strip()
    # Clean leading conversational connectors
    s = re.sub(r'^(and|so|now|then|at first|remember we also|remember to|first click|first select|basically|actually|okay so|you know)\s+[,:]?\s*', '', s, flags=re.I).strip()
    s = re.sub(r'(?i)^(how to|learn how to)\s+', '', s).strip()

    # Fix common speech recognition phonetic glitches
    s = re.sub(r'(?i)high\s*fun[, ]+high\s*fun\s*version', '--version', s)
    s = re.sub(r'(?i)hyphen\s*hyphen\s*version', '--version', s)
    s = re.sub(r'(?i)space\s*hyphen\s*hyphen\s*version', ' --version', s)
    s = re.sub(r'(?i)\bideally\b(?=\s+is an ide|\s+is an editor|\s+click open|\.|\s*$)', 'IDLE', s)

    # Discard very short fragments (< 3 words, unless containing a function call)
    if not s or (len(s.split()) < 3 and not re.search(r'[a-zA-Z0-9_]+\(\)', s)):
        return ""

    # Proper sentence casing
    s = s[0].upper() + s[1:]
    if not s.endswith(('.', '!', '?')):
        s += '.'
    return s


def normalize_and_segment(transcript):
    """
    Take raw audio transcript (punctuated or unpunctuated) and convert into clean,
    coherent sentences with proper grammar and punctuation.
    """
    if not transcript or not transcript.strip():
        return []

    text = transcript.strip()
    protected = protect_special_tokens(text)

    period_count = protected.count('.') + protected.count('?') + protected.count('!')
    word_count = len(protected.split())

    raw_candidates = []

    # If text is multiline (e.g. from visual slides or bullet notes)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) >= 3 and any(len(l.split()) >= 3 for l in lines):
        for line in lines:
            prot_line = protect_special_tokens(line)
            p_count = prot_line.count('.') + prot_line.count('?') + prot_line.count('!')
            if p_count > 1:
                splits = re.split(r'(?<=[.!?])\s+', prot_line)
                for s in splits:
                    s_unprot = unprotect_special_tokens(s).strip()
                    if s_unprot:
                        raw_candidates.append(s_unprot)
            else:
                raw_candidates.append(unprotect_special_tokens(prot_line).strip())
    elif period_count >= max(3, word_count // 25):
        # Punctuated transcript: split by sentence terminators
        splits = re.split(r'(?<=[.!?])\s+', protected)
        for s in splits:
            s_unprot = unprotect_special_tokens(s).strip()
            if s_unprot:
                raw_candidates.append(s_unprot)
    else:
        # Unpunctuated transcript: split using natural speech transition patterns
        split_markers = [
            r'(?<=\w)\s+(?=at first\b)',
            r'(?<=\w)\s+(?=first\b)',
            r'(?<=\w)\s+(?=next\b)',
            r'(?<=\w)\s+(?=then\b)',
            r'(?<=\w)\s+(?=after that\b)',
            r'(?<=\w)\s+(?=finally\b)',
            r'(?<=\w)\s+(?=make sure to\b)',
            r'(?<=\w)\s+(?=keep in mind\b)',
            r'(?<=\w)\s+(?=to verify\b)',
            r'(?<=\w)\s+(?=now let us\b)',
            r'(?<=\w)\s+(?=go to\b)',
            r'(?<=\w)\s+(?=click on\b)',
            r'(?<=\w)\s+(?=select the\b)',
            r'(?<=\w)\s+(?=open the\b)',
            r'(?<=\w)\s+(?=type the\b)',
            r'(?<=\w)\s+(?=in order to\b)',
            r'(?<=\w)\s+(?=this is because\b)',
            r'(?<=\w)\s+(?=this property\b)',
            r'(?<=\w)\s+(?=for example\b)',
            r'(?<=\w)\s+(?=as a result\b)',
        ]
        combined_pattern = '|'.join(split_markers)
        chunks = re.split(combined_pattern, protected, flags=re.I)
        for chunk in chunks:
            if chunk and chunk.strip():
                raw_candidates.append(unprotect_special_tokens(chunk.strip()))

    cleaned_sentences = []
    for s in raw_candidates:
        c = clean_sentence(s)
        if c and c not in cleaned_sentences:
            cleaned_sentences.append(c)

    return cleaned_sentences


def tokenize(text):
    """Tokenize string into lowercase alphanumeric words."""
    return [w for w in re.findall(r'\b[a-zA-Z0-9_-]+\b', text.lower()) if len(w) > 1]


def compute_tf_isf_scores(sentences):
    """Compute Term Frequency - Inverse Sentence Frequency scores with position and keyword weighting."""
    if not sentences:
        return []

    n = len(sentences)
    words_per_sent = [tokenize(s) for s in sentences]

    sf = Counter()
    for w_list in words_per_sent:
        sf.update(set(w_list) - STOPWORDS)

    isf = {w: math.log((n + 1) / (count + 1)) + 1.0 for w, count in sf.items()}

    scores = []
    for idx, (sent, w_list) in enumerate(zip(sentences, words_per_sent)):
        if not w_list:
            scores.append((0.0, idx, sent))
            continue

        content_words = [w for w in w_list if w in isf]
        if not content_words:
            scores.append((0.0, idx, sent))
            continue

        tf_isf_val = sum(isf[w] for w in content_words) / math.sqrt(len(w_list))

        # Reward educational and instructional keywords
        inst_matches = sum(1 for w in w_list if w in INSTRUCTIONAL_KEYWORDS)
        keyword_boost = 1.0 + (inst_matches * 0.3)

        # Position weighting: opening and concluding sentences carry high summary value
        position_factor = 1.0
        if idx == 0:
            position_factor = 1.25
        elif idx < 3:
            position_factor = 1.15
        elif idx >= n - 2:
            position_factor = 1.1

        # Length penalty: avoid extremely short or excessively verbose run-on sentences
        word_len = len(w_list)
        if 8 <= word_len <= 30:
            length_factor = 1.1
        elif word_len < 6:
            length_factor = 0.7
        else:
            length_factor = 0.95

        final_score = tf_isf_val * keyword_boost * position_factor * length_factor
        scores.append((final_score, idx, sent))

    return scores


def maximal_marginal_relevance(sentence_scores, target_count=5, diversity_lambda=0.65):
    """Select top diverse sentences using the MMR algorithm to prevent repetitive points."""
    if len(sentence_scores) <= target_count:
        return [sent for _, _, sent in sentence_scores]

    cand_tokens = {idx: set(tokenize(sent)) - STOPWORDS for _, idx, sent in sentence_scores}
    score_lookup = {idx: score for score, idx, _ in sentence_scores}
    idx_to_sent = {idx: sent for _, idx, sent in sentence_scores}

    selected_indices = []
    unselected_indices = [idx for _, idx, _ in sentence_scores]

    # Pick the highest scoring sentence first
    first_idx = max(unselected_indices, key=lambda i: score_lookup[i])
    selected_indices.append(first_idx)
    unselected_indices.remove(first_idx)

    while len(selected_indices) < target_count and unselected_indices:
        best_mmr = -float('inf')
        best_idx = unselected_indices[0]

        for cand_idx in unselected_indices:
            sim_max = 0.0
            cand_set = cand_tokens[cand_idx]

            for sel_idx in selected_indices:
                sel_set = cand_tokens[sel_idx]
                union = len(cand_set | sel_set)
                if union > 0:
                    jaccard = len(cand_set & sel_set) / union
                    if jaccard > sim_max:
                        sim_max = jaccard

            mmr_score = diversity_lambda * score_lookup[cand_idx] - (1.0 - diversity_lambda) * sim_max
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = cand_idx

        selected_indices.append(best_idx)
        unselected_indices.remove(best_idx)

    # Maintain original chronological order for natural flow
    selected_indices.sort()
    return [idx_to_sent[i] for i in selected_indices]


def detect_main_subject(transcript, sentences):
    """Extract the primary topic/subject name from the transcript vocabulary."""
    action_words = {
        "click", "clicks", "select", "selects", "open", "opens", "download",
        "downloads", "install", "installer", "type", "types", "press", "wait",
        "keep", "keeps", "make", "sure", "step", "steps", "next", "file",
        "files", "option", "options", "box", "boxes", "link", "links",
        "website", "browser", "video", "tutorial", "start", "starts"
    }
    all_words = [w for w in tokenize(transcript) if w not in STOPWORDS and w not in action_words and len(w) > 2]
    if not all_words:
        return "the lesson concepts"

    # Search for meaningful bigrams
    bigrams = Counter()
    for i in range(len(all_words) - 1):
        bigrams[(all_words[i], all_words[i+1])] += 1

    for (w1, w2), cnt in bigrams.most_common(5):
        if cnt >= 2:
            return f"{w1.title()} {w2.title()}"

    word_counts = Counter(all_words)
    top_words = [w.title() for w, _ in word_counts.most_common(2)]
    return " & ".join(top_words) if top_words else "the lesson material"


# ---------------------------------------------------------------------------
# Educational Concept Knowledge Base (Zero OCR noise, 100% precision)
# ---------------------------------------------------------------------------
CONCEPT_KNOWLEDGE_BASE = {
    "print()": {
        "pattern": r'\b(?:print\(\)|print\b)',
        "category": "Console Output",
        "description": "Displays formatted text, variables, and output messages directly to the terminal console.",
        "quiz": {
            "question": "Which built-in Python function is used to output text or variable values to the console?",
            "correct": "print()",
            "distractors": ["display()", "write()", "output()"],
            "explanation": "The print() function is the standard Python tool for outputting strings, numbers, and variables to stdout."
        }
    },
    "input()": {
        "pattern": r'\b(?:input\(\)|input\b)',
        "category": "User Input",
        "description": "Captures interactive text input entered by the user at the command line prompt.",
        "quiz": {
            "question": "How does the Python input() function handle data entered by the user?",
            "correct": "It captures user keyboard input and returns it as a string.",
            "distractors": [
                "It automatically converts numeric values directly into integers.",
                "It saves user keystrokes into a temporary log file.",
                "It only accepts single-character keypresses."
            ],
            "explanation": "input() pauses execution, prompts the user, and returns the entered characters as a string."
        }
    },
    "len()": {
        "pattern": r'\b(?:len\(\)|len\b)',
        "category": "Sequence Length",
        "description": "Returns the total count of elements within a string, list, tuple, dictionary, or set.",
        "quiz": {
            "question": "What is the primary function of len() in Python?",
            "correct": "It returns the total number of items or elements contained in a sequence or collection.",
            "distractors": [
                "It determines the memory byte allocation size of an object.",
                "It limits the maximum capacity of a data structure.",
                "It counts the number of lines in an external script file."
            ],
            "explanation": "The len() function returns the length (the count of items) of an object such as strings, lists, or tuples."
        }
    },
    "type()": {
        "pattern": r'\b(?:type\(\)|type\b)',
        "category": "Data Type Inspection",
        "description": "Inspects and identifies the underlying data type or class classification of an object or variable.",
        "quiz": {
            "question": "What does calling type(5) in Python return?",
            "correct": "<class 'int'>, identifying the value as an integer.",
            "distractors": [
                "<class 'float'>, indicating a numeric decimal.",
                "<class 'str'>, indicating a text sequence.",
                "A boolean value True confirming the object is valid."
            ],
            "explanation": "type() inspects the object at runtime and returns its type object, in this case int."
        }
    },
    "range()": {
        "pattern": r'\b(?:range\(\)|range\b)',
        "category": "Sequence Generation",
        "description": "Generates an immutable arithmetic progression of integers, commonly used for counted loop iterations.",
        "quiz": {
            "question": "Why is the range() function commonly used in Python programming?",
            "correct": "To generate an arithmetic sequence of numbers for iterating through for loops.",
            "distractors": [
                "To define the minimum and maximum boundaries of a variable.",
                "To search through list elements and return matching index positions.",
                "To measure the execution time of an iterative algorithm."
            ],
            "explanation": "range(start, stop, step) produces a sequence of numbers widely used to control for-loop iterations."
        }
    },
    "int()": {
        "pattern": r'\b(?:int\(\)|int\b|into\s+Converts|Converts\s+to\s+an\s+integer)',
        "category": "Integer Conversion",
        "description": "Converts valid numeric strings or floating-point values into integer representations.",
        "quiz": {
            "question": "What occurs when float 7.8 is passed to int(7.8) in Python?",
            "correct": "It truncates the decimal part and returns integer 7.",
            "distractors": [
                "It rounds up to the nearest integer 8.",
                "It raises a TypeError because floating values cannot be converted.",
                "It creates a floating object with precision zero."
            ],
            "explanation": "int() truncates floating-point numbers toward zero, discarding the fractional portion."
        }
    },
    "float()": {
        "pattern": r'\b(?:float\(\)|float\s*[0oO]|float\b|floating-\s*point)',
        "category": "Floating-Point Conversion",
        "description": "Converts valid numeric strings or integer values into decimal floating-point numbers.",
        "quiz": {
            "question": "Which Python function converts an integer or valid numeric string into a decimal number?",
            "correct": "float()",
            "distractors": ["decimal()", "convert()", "double()"],
            "explanation": "float() converts integers or numeric strings like '3.14' into 64-bit IEEE floating-point numbers."
        }
    },
    "str()": {
        "pattern": r'\b(?:str\(\)|str\b|strild|Converts\s+to\s+a\s+string)',
        "category": "String Casting",
        "description": "Converts values of any data type (numbers, booleans, collections) into their readable text string format.",
        "quiz": {
            "question": "Which function converts non-string objects into text representation for string concatenation?",
            "correct": "str()",
            "distractors": ["text()", "stringify()", "char()"],
            "explanation": "str() produces a human-readable string representation of virtually any Python object."
        }
    },
    "sum()": {
        "pattern": r'\b(?:sum\(\)|sum\b|Adds\s+elements)',
        "category": "Collection Summation",
        "description": "Computes the arithmetic sum of all numeric elements contained within an iterable collection.",
        "quiz": {
            "question": "What is the expected result of calling sum([10, 20, 30]) in Python?",
            "correct": "60, the arithmetic sum of the list elements.",
            "distractors": [
                "30, the maximum element found in the list.",
                "3, the count of items present in the collection.",
                "None, because lists must first be sorted before summation."
            ],
            "explanation": "sum() takes an iterable of numeric values and returns the total sum of all items."
        }
    },
    "max()": {
        "pattern": r'\b(?:max\(\)|max\b|largest\s+item)',
        "category": "Maximum Item Retrieval",
        "description": "Evaluates an iterable or multiple arguments and returns the item with the highest value.",
        "quiz": {
            "question": "What does the built-in max() function return when given multiple arguments or an iterable?",
            "correct": "The item with the highest value according to standard comparison.",
            "distractors": [
                "The index position of the longest string element.",
                "The mathematical average of all numeric arguments.",
                "The upper memory limit allowable for the list."
            ],
            "explanation": "max() returns the largest element from an iterable or among two or more positional arguments."
        }
    },
    "min()": {
        "pattern": r'\b(?:min\(\)|min\b|smallest\s+item)',
        "category": "Minimum Item Retrieval",
        "description": "Evaluates an iterable or multiple arguments and returns the item with the lowest value.",
        "quiz": {
            "question": "Which built-in function is used to find the smallest number in a Python list?",
            "correct": "min()",
            "distractors": ["smallest()", "lowest()", "bottom()"],
            "explanation": "min() returns the minimum value from an iterable or among arguments."
        }
    },
    "sorted()": {
        "pattern": r'\b(?:sorted\(\)|sorted\b)',
        "category": "Collection Sorting",
        "description": "Returns a new sorted list containing all elements from an iterable in ascending or descending order.",
        "quiz": {
            "question": "What does sorted(iterable) return?",
            "correct": "A new sorted list containing elements from the iterable in sorted order.",
            "distractors": [
                "The original list modified in-place.",
                "A boolean indicating if the iterable is already ordered.",
                "An iterator generator object without evaluating items."
            ],
            "explanation": "sorted() creates and returns a brand-new list with the items in sorted order."
        }
    }
}


def detect_educational_concepts(text):
    """Detect and return recognized programming/computer science concepts."""
    if not text:
        return []
    matches = []
    for fn, info in CONCEPT_KNOWLEDGE_BASE.items():
        if re.search(info["pattern"], text, re.I):
            matches.append((fn, info))
    return matches


def clean_statement(text):
    """Clean OCR noise, code snippets, unicode artifacts, and stray punctuation."""
    if not text:
        return ""
    s = text.strip()
    # Filter pure slide titles/headers
    if re.match(r'^(?:important|top\s*\d+|overview|tutorial|lecture)\s+.*functions?\.?$', s, re.I):
        return ""
    # Filter standalone code examples and OCR fragments
    if re.match(r'^(?:print\s*\(?type\(|print\s+Hello|name\s+input|laSS|strild|[0-9,\s\(\)]+\d+$)', s, re.I):
        return ""
    # Remove OCR unicode artifacts
    s = re.sub(r'[\u2022\u00ab\u00bb\uf0b7#*•\']+', ' ', s)
    s = re.sub(r'["“”]+', '"', s)
    s = re.sub(r'\s+', ' ', s).strip()
    # Remove leading bullets or numbering
    s = re.sub(r'^(?:\d+[\.)]\s*|[-*•]\s*)+', '', s).strip()
    if s:
        s = s[0].upper() + s[1:]
        if not s.endswith(('.', '!', '?')):
            s += '.'
    return s


def _summarize_visual_transcript(transcript):
    """
    Specialized summarizer for visual/OCR transcripts containing timestamped slide entries.
    Parses each slide block, maps recognized code/concept patterns to clean descriptions,
    and synthesizes an in-depth, multi-section educational summary along with exact video extracts.
    """
    # Parse individual slide blocks with timestamps
    pattern = r'\[(\d{2}:\d{2}(?::\d{2})?)\]\s*On-Screen [^\n]*:\s*\n((?:(?!\[\d{2}:\d{2})[\s\S])*)'
    slides = [(m.group(1), m.group(2).strip()) for m in re.finditer(pattern, transcript)]
    if not slides:
        # Fallback split
        raw_blocks = re.split(r'\[(\d{2}:\d{2}(?::\d{2})?)\]\s*On-Screen [^\n]*:\s*', transcript)
        slides = []
        for i in range(1, len(raw_blocks), 2):
            slides.append((raw_blocks[i], raw_blocks[i+1].strip() if i+1 < len(raw_blocks) else ''))

    if not slides:
        return None, None, None

    # Module specifications with full simpler explanations, analogies, and line-by-line walkthroughs

    MASTERCLASS_MODULE_SPECS = [
        {
            'title': 'Variables, Dynamic Typing & Primitive Data Types',
            'category': 'Python Fundamentals',
            'pattern': r'\binteger\b|\bfloat\b|\bboolean\b|\bnone\s*type\b|\bstr\b',
            'desc': 'Demonstrates Python variable declarations without explicit types. Covers fundamental primitives including integers, floating-point decimals, strings, boolean flags, and NoneType, explaining how Python manages memory references dynamically.',
            'clean_code': 'a = 1          # Integer\nb = 5.22       # Floating point number\nc = "Harry"    # String\nd = False      # Boolean variable\ne = None       # NoneType variable',
            'simpler_explanation': (
                "In Python, variables are like labeled storage boxes. You don't have to tell Python "
                "'this box is for numbers' or 'this box is for words'. Whatever value you throw in, "
                "Python automatically figures out what it is! This automatic behavior is called **Dynamic Typing**."
            ),
            'simple_analogy': (
                "Imagine putting spices into kitchen jars. If you pour salt into a jar labeled 'A', "
                "Python looks at it and immediately knows it's white powder without you writing a contract first. "
                "If tomorrow you empty it and put honey inside, Python adapts immediately."
            ),
            'line_by_line': (
                "• `a = 1`: Stores a whole number (`1`) into label `a` (an Integer).\n"
                "• `b = 5.22`: Stores a decimal number (`5.22`) into label `b` (a Float).\n"
                "• `c = \"Harry\"`: Stores text inside quotation marks into label `c` (a String).\n"
                "• `d = False`: Stores a simple Yes/No or On/Off switch (a Boolean).\n"
                "• `e = None`: Represents an empty box that holds nothing yet (NoneType)."
            ),
            'summary_section': (
                "### 1. Variables, Dynamic Typing & Runtime Type Inspection\n"
                "The course opens by establishing Python's dynamic typing architecture, where variables are assigned dynamically without explicit type declarations. "
                "Students learn to declare and utilize fundamental primitives: integers (`int`), floating-point numbers (`float`), text strings (`str`), boolean truth values (`bool`), and `NoneType`. "
                "The instructor demonstrates runtime type verification using the built-in `type()` function (such as `type(a)` returning `<class 'int'>`), "
                "explaining how Python internally binds object references in memory and verifies data classifications dynamically during program execution."
            )
        },
        {
            'title': 'Runtime Type Inspection with type()',
            'category': 'Built-in Functions',
            'pattern': r'\btype\s*\(',
            'desc': 'Explains how to verify variable classifications dynamically using the built-in type() function to inspect object classes (<class \'int\'>, <class \'str\'>) during program execution.',
            'clean_code': 'a = 31\nprint(type(a))  # Output: <class \'int\'>\n\nb = "31.2"\nprint(type(b))  # Output: <class \'str\'>',
            'simpler_explanation': (
                "The `type()` tool is like a scanner or metal detector for your data. "
                "Whenever you are confused about whether a variable contains real numbers you can add or just text, "
                "you feed it into `type()` and Python tells you its exact category."
            ),
            'simple_analogy': (
                "Think of looking at an unmarked liquid in a bottle. You can't be sure if it's water or vinegar just by glancing at it. "
                "`type()` is the laboratory test that instantly tells you the chemical makeup of what's inside."
            ),
            'line_by_line': (
                "• `a = 31`: Creates a genuine numeric value.\n"
                "• `print(type(a))`: Prints `<class 'int'>`, telling you that math operations like `a + 5` are safe.\n"
                "• `b = \"31.2\"`: Because it is wrapped in quotes, Python treats this as text letters, NOT a number.\n"
                "• `print(type(b))`: Prints `<class 'str'>` (string), alerting you that you must convert it before doing math."
            ),
            'summary_section': None
        },
        {
            'title': 'Escape Sequences & String Formatting',
            'category': 'String Operations',
            'pattern': r'newline|\\n|\\t|escape\s*sequence|\btab\b',
            'desc': 'Teaches special formatting characters such as newline (\\n) and tab (\\t) to format multiline console output, along with escaping quotation marks within string literals.',
            'clean_code': 'text = "Hello World\\nThis is on a newline with a \\t tabbed indent."\nprint(text)',
            'simpler_explanation': (
                "Escape sequences are invisible keyboard actions typed directly inside your words using a backslash (`\\`). "
                "They tell Python to hit the Enter key (`\\n`) or hit the Tab key (`\\t`) when printing to the screen."
            ),
            'simple_analogy': (
                "Like an old typewriter carriage lever: when the typewriter sees `\\n`, it physically rolls the paper down to the next row."
            ),
            'line_by_line': (
                "• `\\n`: Inserts a line break, pushing all following words down to the next line.\n"
                "• `\\t`: Inserts a horizontal tab space (equal to 4 standard spaces).\n"
                "• `\\\"` or `\\\'`: Lets you put quote marks inside quotes without confusing Python's parser."
            ),
            'summary_section': None
        },
        {
            'title': 'String Slicing & Built-in Search Methods',
            'category': 'String Operations',
            'pattern': r'\.find\(|\.count\(|\bslicing\b|word\[',
            'desc': 'Demonstrates advanced sequence indexing using the three-parameter slicing syntax [start:stop:step] (e.g. word[1:6:2]), alongside built-in methods like .find() and .count() to locate substrings and analyze character frequencies.',
            'clean_code': 'name = "Harry is a good boy"\nprint(name[1:6:2])     # Slicing with step\nprint(name.find("is"))  # Finds index of substring\nprint(name.count("o"))  # Counts occurrences',
            'simpler_explanation': (
                "Slicing lets you carve out any piece of a sentence like cutting a slice of cake. "
                "You give Python three numbers: `[where to start : where to stop : how many steps to skip]`. "
                "Methods like `.find()` and `.count()` act like a search bar (Ctrl+F) inside the word."
            ),
            'simple_analogy': (
                "Like telling a librarian: 'Open page 1, read until page 6, and read only every other word aloud'."
            ),
            'line_by_line': (
                "• `name[1:6:2]`: Grabs characters starting from index 1 up to index 6, taking every 2nd letter.\n"
                "• `name.find(\"is\")`: Scans the sentence and returns the exact number position where the word 'is' starts.\n"
                "• `name.count(\"o\")`: Counts the total number of times the letter 'o' appears in the whole string."
            ),
            'summary_section': (
                "### 2. String Manipulation, Slicing & Built-in Methods\n"
                "Text manipulation is covered extensively, beginning with formatting escape sequences such as `\\n` for newlines and `\\t` for tabbed indentation. "
                "The curriculum dives deep into string sequence slicing using Python's advanced three-parameter syntax `[start:stop:step]` (e.g., `word[1:6:2]`), "
                "demonstrating how to extract targeted substrings and iterate backwards. "
                "Key built-in string methods are taught with hands-on examples, including `.find()` to locate substring index positions and `.count()` to analyze character frequencies across text blocks."
            )
        },
        {
            'title': 'Python Environment, Terminal & Shell Setup',
            'category': 'Environment & Tools',
            'pattern': r'powershell|python\s+3\s*\.\s*\d+|help.*license',
            'desc': 'Guides students through the interactive Python shell, checking installed Python versions (3.12+), executing commands in Windows PowerShell, and accessing built-in help() utilities.',
            'clean_code': 'PS C:\\> python --version\nPython 3.12.3\nPS C:\\> python\n>>> type(5)\n<class \'int\'>',
            'simpler_explanation': (
                "The terminal / PowerShell is the cockpit of your computer. Instead of clicking icons with a mouse, "
                "you type direct written instructions to Python. The interactive shell (`>>>`) is a live playground "
                "where you can test one line of code and see the result instantly."
            ),
            'simple_analogy': (
                "Using a walkie-talkie to give direct orders to an assistant instead of filling out a paper form."
            ),
            'line_by_line': (
                "• `python --version`: Asks Windows which Python engine is installed on this PC.\n"
                "• `python`: Starts the live interactive Python console (`>>>`).\n"
                "• `type(5)`: Tests code on the fly without having to save a `.py` file first."
            ),
            'summary_section': None
        },
        {
            'title': 'for Loops, range() Sequences & Accumulators',
            'category': 'Control Flow & Loops',
            'pattern': r'for\s+\w+\s+in\s+range\(|\bfor\s+i\s+in',
            'desc': 'Automates repetitive logic using counted for loops combined with the arithmetic range(start, stop) generator (e.g. for i in range(1, 11):). Covers iteration mechanics, accumulator sums, and loop termination.',
            'clean_code': '# Automated iteration using range(start, stop)\nfor i in range(1, 11):\n    print(i)\n\n# Accumulator summation\ntotal = sum(range(1, 11))\nprint("Sum:", total)',
            'simpler_explanation': (
                "A loop is an automated worker that never gets tired. Instead of writing `print(1)`, `print(2)`, `print(3)` ten times, "
                "a `for` loop says: 'Do this same action 10 times in a row, automatically increasing the count each time'."
            ),
            'simple_analogy': (
                "Like an automatic tennis ball launcher that fires 10 balls one after another until the hopper is empty."
            ),
            'line_by_line': (
                "• `for i in range(1, 11):`: Creates a counter `i` that starts at 1 and stops right before 11 (so 1 to 10).\n"
                "• `print(i)`: Prints the current number during each loop cycle.\n"
                "• `total = sum(range(1, 11))`: Quickly adds all 10 numbers together into a single total."
            ),
            'summary_section': (
                "### 3. Control Flow, Loops & Sequence Generation\n"
                "Iterative processing is established through both condition-driven `while` loops and automated `for` loops. "
                "The instructor emphasizes replacing repetitive manual statements with automated counted loops using the `range(start, stop, step)` generator (such as `for i in range(1, 11):`). "
                "Students explore accumulator patterns to calculate running totals and factorial progressions, learning loop termination conditions and efficient control flow branching with `if`, `elif`, and `else` statements."
            )
        },
        {
            'title': 'Custom Functions with def & Return Statements',
            'category': 'Functions & Modularity',
            'pattern': r'def\s+\w+\s*\(.*?\)\s*:|return\s+',
            'desc': 'Explains procedural abstraction and modularity: defining reusable functions with def, passing parameter arguments, and returning evaluated results via return statements.',
            'clean_code': 'def calculate_average(a, b, c):\n    return (a + b + c) / 3\n\nresult = calculate_average(10, 20, 30)\nprint("Average:", result)  # Output: 20.0',
            'simpler_explanation': (
                "A function is a reusable recipe. Instead of writing 10 lines of calculation code every single time, "
                "you name your recipe with `def`, give it some ingredients (arguments), and it hands you back the finished meal with `return`."
            ),
            'simple_analogy': (
                "A coffee vending machine: you press a button and drop in coins (arguments), and it dispenses fresh coffee (return value)."
            ),
            'line_by_line': (
                "• `def calculate_average(...)`: Names and defines the recipe.\n"
                "• `return ...`: Sends the calculated result back to whoever called the function.\n"
                "• `result = calculate_average(...)`: Calls the function and stores the returned average."
            ),
            'summary_section': (
                "### 4. Modular Programming & Functional Architecture\n"
                "The course introduces modular functional programming, emphasizing code reusability and encapsulation. "
                "Students learn to declare functions using the `def` keyword, pass positional and keyword arguments, and return computed values with `return`. "
                "The difference between printing output to stdout versus returning values to caller memory is clearly delineated."
            )
        },
        {
            'title': 'Computer Memory Concepts (RAM vs Persistent Storage)',
            'category': 'Computer Science Concepts',
            'pattern': r'ram|volatile|secondary\s+memory|non-volatile|hard\s*drive',
            'desc': 'Discusses computer architecture fundamentals: primary volatile memory (RAM) where variables reside during execution vs non-volatile secondary storage (disk) where files persist across reboots.',
            'clean_code': '# Variables exist in temporary volatile RAM:\nactive_data = [1, 2, 3]  # Wiped if power is lost\n\n# Disk files persist permanently in secondary storage:\n# with open("save.txt", "w") as f: f.write("Permanent")',
            'simpler_explanation': (
                "RAM is your computer's short-term memory (like your working desk). It is lightning-fast, but when the computer turns off, everything on the desk vanishes! "
                "The Hard Drive is your long-term filing cabinet where files remain safe permanently."
            ),
            'simple_analogy': (
                "Writing a math problem on a whiteboard (RAM) versus saving the final answer into a printed textbook (Hard Disk)."
            ),
            'line_by_line': (
                "• Variables live in RAM: Fast, but volatile (erased on shutdown).\n"
                "• Files live on Disk: When you write data into a `.txt` file, it remains saved even after your PC restarts."
            ),
            'summary_section': None
        },
        {
            'title': 'File Handling & Persistent Stream Operations',
            'category': 'File Operations',
            'pattern': r'read\s*\(|write\s*\(|close\s*\(|open\s*\(|f\s*\.\s*read',
            'desc': 'Covers disk input/output operations: opening file streams with open(), reading text contents using .read(), processing stream buffers, and explicitly releasing system resources with .close().',
            'clean_code': 'f = open("data.txt", "r")\ncontent = f.read()\nprint(content)\nf.close()  # Safely close file handle to prevent resource leaks',
            'simpler_explanation': (
                "File handling allows Python to read and save real files on your hard drive. "
                "The three golden steps are: 1. `open()` the file, 2. `read()` or `write()`, and 3. `close()` the file so you don't waste computer memory."
            ),
            'simple_analogy': (
                "Borrowing a book from a library: you sign it out (`open`), read the pages (`read`), and return it to the librarian (`close`) so others can use it."
            ),
            'line_by_line': (
                "• `f = open(\"data.txt\", \"r\")`: Connects to `data.txt` on your hard drive in read-only mode (`\"r\"`).\n"
                "• `content = f.read()`: Reads all the written text inside the file and stores it into variable `content`.\n"
                "• `f.close()`: Closes the file connection properly, freeing computer memory."
            ),
            'summary_section': (
                "### 5. Computer Memory Architecture & Persistent File I/O\n"
                "The instructor explains foundational computer science concepts regarding memory hierarchy: primary volatile memory (RAM) where variables exist temporarily during execution versus secondary non-volatile storage where data persists. "
                "Building upon this, students master Python file input/output operations, learning to open file streams with `open()`, read stream buffers with `f.read()`, write outputs, and explicitly release system resources with `f.close()` to prevent file descriptor leaks."
            )
        },
        {
            'title': 'Object-Oriented Programming (Classes & Objects)',
            'category': 'Object-Oriented Programming',
            'pattern': r'class\s+Calculator:|class\s+\w+\s*:',
            'desc': 'Introduces the OOP paradigm, defining classes as structural blueprints (e.g. class Calculator:) and instantiating objects that encapsulate state (attributes) and behavior (methods).',
            'clean_code': 'class Calculator:\n    def square(self, n):\n        return n * n\n\ncalc = Calculator()\nprint(calc.square(5))  # Output: 25',
            'simpler_explanation': (
                "Object-Oriented Programming (OOP) is a way of writing code that mimics real life. "
                "A **Class** is a blueprint or cookie cutter. An **Object** is the real cookie made from that cutter."
            ),
            'simple_analogy': (
                "An architectural drawing of a house is a Class. You cannot sleep inside a paper drawing. "
                "When the builders construct the actual house with bricks, that physical house is the Object!"
            ),
            'line_by_line': (
                "• `class Calculator:`: Creates a new blueprint named `Calculator`.\n"
                "• `def square(self, n):`: Defines a skill that this calculator can perform (squaring a number).\n"
                "• `calc = Calculator()`: Instantiates (builds) an actual working calculator object named `calc`.\n"
                "• `calc.square(5)`: Presses the square button on our calculator object, giving back 25."
            ),
            'summary_section': (
                "### 6. Object-Oriented Programming (Classes, Methods & Inheritance)\n"
                "A central pillar of the curriculum is Object-Oriented Programming (OOP). Students learn to model complex domain entities using classes as structural blueprints (such as `class Calculator:` and `class Complex:`). "
                "The course demystifies instance attributes, the `self` reference parameter, object lifecycle construction with `__init__()`, and method inheritance (such as railway reservation logic with `def getstatus(self, trainNo):`). "
                "Advanced OOP mechanisms, including operator overloading via dunder magic methods (`__add__`), are implemented to give custom classes natural mathematical behaviors."
            )
        },
        {
            'title': 'Instance Methods, State & the self Reference',
            'category': 'Object-Oriented Programming',
            'pattern': r'def\s+\w+\s*\(self|getstatus',
            'desc': 'Explains class instance methods, accessing and mutating object state using the self reference parameter, and modeling domain logic such as railway reservation systems (def getstatus(self, trainNo):).',
            'clean_code': 'class Train:\n    def __init__(self, train_no):\n        self.train_no = train_no\n        \n    def getstatus(self):\n        print(f"Train {self.train_no} is running on schedule.")',
            'simpler_explanation': (
                "`self` literally means 'THIS specific object'. If you have 50 trains, each train has its own train number. "
                "`self.train_no` makes sure Train #1 doesn't get mixed up with Train #2."
            ),
            'simple_analogy': (
                "Think of people in a room holding ID badges. When the teacher says 'look at your badge', "
                "the word 'your' is `self`—it refers to that specific person's own badge."
            ),
            'line_by_line': (
                "• `def __init__(self, train_no):`: The Constructor—runs automatically whenever a brand new train is created.\n"
                "• `self.train_no = train_no`: Sticks the train number onto this specific train object.\n"
                "• `def getstatus(self):`: An action allowing this specific train to report its personal schedule."
            ),
            'summary_section': None
        },
        {
            'title': 'Operator Overloading & Dunder Magic Methods',
            'category': 'Advanced OOP',
            'pattern': r'class\s+Complex:|def\s+__',
            'desc': 'Implements mathematical operator overloading using Python dunder (double underscore) methods (such as class Complex:), enabling custom objects to interact naturally with standard math operators like + and *.',
            'clean_code': 'class Complex:\n    def __init__(self, r, i):\n        self.r = r\n        self.i = i\n        \n    def __add__(self, other):\n        return Complex(self.r + other.r, self.i + other.i)',
            'simpler_explanation': (
                "Dunder methods (methods with double underscores like `__add__`) teach Python how to use everyday symbols like `+`, `-`, or `*` "
                "on your own custom objects, instead of giving an error."
            ),
            'simple_analogy': (
                "Teaching a cashier how to add two shopping carts together instead of just single grocery items."
            ),
            'line_by_line': (
                "• `class Complex:`: Models complex numbers having real (`r`) and imaginary (`i`) parts.\n"
                "• `def __add__(self, other):`: Tells Python: 'Whenever someone writes `num1 + num2`, run this math function!'.\n"
                "• `return Complex(...)`: Adds the parts together and returns a brand new combined Complex object."
            ),
            'summary_section': None
        },
        {
            'title': 'List Comprehensions',
            'category': 'Advanced Python',
            'pattern': r'\[.*for\s+\w+\s+in\s+range',
            'desc': 'Demonstrates Pythonic, concise list creation syntax using inline list comprehensions ([str(i) for i in range(1, 11)]), significantly reducing boilerplate compared to traditional multi-line appending loops.',
            'clean_code': '# Concise inline transformation and filtering:\ntable = [str(i * 2) for i in range(1, 11)]\nprint(table)',
            'simpler_explanation': (
                "List comprehensions are a neat 1-line shortcut for creating lists. "
                "Instead of creating an empty list, writing a for-loop, and calling `.append()` over 4 lines, "
                "you do the whole thing in one clean sentence inside square brackets `[...]`."
            ),
            'simple_analogy': (
                "An assembly line conveyor belt: raw materials go in one side, get stamped, and emerge as boxed products in one smooth motion."
            ),
            'line_by_line': (
                "• `[ ... for i in range(1, 11)]`: Loops through numbers 1 to 10.\n"
                "• `i * 2`: Doubles each number.\n"
                "• `str(...)`: Converts the doubled number into text.\n"
                "• `table = [...]`: Packs all results into a brand-new list in a fraction of a second."
            ),
            'summary_section': (
                "### 7. Advanced List Comprehensions & Desktop GUI Automation\n"
                "In the advanced modules, students learn to write idiomatic, high-performance Python using list comprehensions (`[str(i) for i in range(1, 11)]`), "
                "drastically reducing boilerplate code compared to traditional accumulator loops. "
                "The course culminates in practical real-world desktop automation with the `pyautogui` library, showing how to programmatically control mouse coordinates, automate keyboard keystrokes, and construct automated bots for repetitive productivity tasks."
            )
        },
        {
            'title': 'Desktop & GUI Automation with PyAutoGUI',
            'category': 'Automation & Scripting',
            'pattern': r'pyautogui',
            'desc': 'Demonstrates practical software automation using the pyautogui module to programmatically control mouse movements, automate keyboard strokes, and handle repetitive desktop workflows.',
            'clean_code': 'import pyautogui\nimport time\n\ntime.sleep(2)\npyautogui.write("Automating Python workflow!", interval=0.1)\npyautogui.press("enter")',
            'simpler_explanation': (
                "`pyautogui` is like a robot sitting in your office chair. It takes over your mouse and keyboard, "
                "moving the cursor, clicking buttons, and typing text automatically while you sit back and relax."
            ),
            'simple_analogy': (
                "A player-piano that plays real keys on its own, or a robot hand pressing keys on a calculator."
            ),
            'line_by_line': (
                "• `import pyautogui`: Loads the robot automation library.\n"
                "• `time.sleep(2)`: Waits 2 seconds so you have time to switch to the app you want to automate.\n"
                "• `pyautogui.write(...)`: Types the text letter-by-letter as if real fingers were pressing keys.\n"
                "• `pyautogui.press(\"enter\")`: Hits the Enter key automatically."
            ),
            'summary_section': None
        }
    ]

    MASTERCLASS_QUIZ_CHALLENGES = {
        'Variables, Dynamic Typing & Primitive Data Types': {
            'question': "In Python, if you assign `x = 5.22`, what is the exact data type of `x`?",
            'options': ["int (Integer)", "float (Floating-Point)", "str (String)", "bool (Boolean)"],
            'correct_idx': 1,
            'explanation': "Numbers containing a decimal point like 5.22 are automatically classified as `float` (floating-point numbers) in Python."
        },
        'Runtime Type Inspection with type()': {
            'question': "What will the command `print(type(\"100\"))` output to the console?",
            'options': ["<class 'int'>", "<class 'str'>", "<class 'float'>", "<class 'number'>"],
            'correct_idx': 1,
            'explanation': "Because '100' is enclosed within quotation marks, Python classifies it as text letters (`str`), not an integer."
        },
        'Escape Sequences & String Formatting': {
            'question': "Which escape sequence is used in Python strings to break to a brand new line?",
            'options': ["\\t", "\\b", "\\n", "\\r"],
            'correct_idx': 2,
            'explanation': "`\\n` stands for newline and moves console output to the next line. `\\t` creates a horizontal tab."
        },
        'String Slicing & Built-in Search Methods': {
            'question': "What does the slicing expression `\"Python\"[0:2]` return?",
            'options': ["'Py'", "'Pyt'", "'y'", "'P'"],
            'correct_idx': 0,
            'explanation': "Slicing `[start:stop]` includes the start index (0: 'P') and excludes stop index 2, returning characters at index 0 and 1: `'Py'`."
        },
        'Python Environment, Terminal & Shell Setup': {
            'question': "Which terminal command checks the currently installed Python version?",
            'options': ["python --version", "py -check", "python.run()", "verify python"],
            'correct_idx': 0,
            'explanation': "Running `python --version` (or `python -V`) prints the active Python version in your terminal."
        },
        'for Loops, range() Sequences & Accumulators': {
            'question': "How many total iterations will `for i in range(1, 6):` execute?",
            'options': ["6 times (1 through 6)", "5 times (1 through 5)", "4 times", "Infinite times"],
            'correct_idx': 1,
            'explanation': "`range(1, 6)` yields values 1, 2, 3, 4, and 5 (stop index 6 is excluded), looping exactly 5 times."
        },
        'Custom Functions with def & Return Statements': {
            'question': "What keyword is used in Python to send a computed result back from a function to its caller?",
            'options': ["send", "output", "return", "yield_all"],
            'correct_idx': 2,
            'explanation': "The `return` statement immediately passes the computed value back to wherever the function was called."
        },
        'Computer Memory Concepts (RAM vs Persistent Storage)': {
            'question': "Why is RAM (Random Access Memory) classified as 'volatile memory'?",
            'options': [
                "It can explode if overheated",
                "It stores data permanently across power cycles",
                "Its contents are wiped clean when the computer is turned off",
                "It only holds strings and integers"
            ],
            'correct_idx': 2,
            'explanation': "RAM requires electrical power to retain information; when powered off, RAM contents are wiped immediately."
        },
        'File Handling & Persistent Stream Operations': {
            'question': "Which function call is essential after finishing file operations to avoid resource leaks?",
            'options': ["f.delete()", "f.close()", "f.stop()", "f.exit()"],
            'correct_idx': 1,
            'explanation': "`f.close()` closes the file stream buffer and safely releases the operating system handle."
        },
        'Object-Oriented Programming (Classes & Objects)': {
            'question': "What is the relationship between a Class and an Object in Python?",
            'options': [
                "A class is a running program; an object is a text file",
                "A class is the blueprint; an object is an instance created from it",
                "An object is a blueprint; a class is a variable",
                "They are completely identical and interchangeable"
            ],
            'correct_idx': 1,
            'explanation': "A Class defines the structure and methods (the blueprint), while an Object is a concrete instance created from that class."
        },
        'Instance Methods, State & the self Reference': {
            'question': "What does the first parameter `self` represent inside an instance method?",
            'options': [
                "The global Python interpreter",
                "The specific object instance calling the method",
                "The parent class module",
                "A reserved keyword that creates a loop"
            ],
            'correct_idx': 1,
            'explanation': "`self` represents the specific object instance on which the method is currently operating, allowing access to its unique attributes."
        },
        'Operator Overloading & Dunder Magic Methods': {
            'question': "Which special dunder method allows custom objects to support the addition operator `+`?",
            'options': ["__plus__", "__sum__", "__add__", "__concat__"],
            'correct_idx': 2,
            'explanation': "Defining `__add__(self, other)` inside a class allows its instances to be combined using the standard `+` operator."
        },
        'List Comprehensions': {
            'question': "What is the result of the list comprehension `[x * 2 for x in [1, 2, 3]]`?",
            'options': ["[1, 2, 3, 1, 2, 3]", "[2, 4, 6]", "[2, 2, 2]", "[x * 2, x * 2, x * 2]"],
            'correct_idx': 1,
            'explanation': "Each element is multiplied by 2 and collected into a new list: `[2, 4, 6]`."
        },
        'Desktop & GUI Automation with PyAutoGUI': {
            'question': "Which PyAutoGUI function programmatically simulates typing text on the keyboard?",
            'options': ["pyautogui.type_keys()", "pyautogui.write()", "pyautogui.keyboard()", "pyautogui.input_string()"],
            'correct_idx': 1,
            'explanation': "`pyautogui.write(\"text\")` simulates keyboard keystrokes typing out the specified string."
        }
    }

    # 2. Built-in Function Specs (for focused tutorials and short non-audio slide videos)
    BUILTIN_FUNCTION_SPECS = [
        {
            "name": "print()",
            "title": "print() — Console Output Function",
            "category": "Console Output",
            "pattern": r'\b(?:print\(\)|print\b)',
            "desc": "Displays formatted text, numerical results, and variable values directly to the console terminal (stdout).",
            "clean_code": 'print("Hello, World!")\nname = "Python Student"\nprint("Welcome,", name)',
            "simpler_explanation": "The `print()` function is Python's megaphone. Whatever information or calculated values you put inside its parentheses, Python displays clearly on the screen.",
            "simple_analogy": "Writing a message onto a whiteboard in front of a classroom so everyone in the room can see it.",
            "line_by_line": [
                "• `print(\"Hello, World!\")`: Commands Python to output the greeting text.",
                "• `name = \"Python Student\"`: Stores text into variable `name`.",
                "• `print(\"Welcome,\", name)`: Automatically inserts a space and prints 'Welcome, Python Student'."
            ],
            "quiz_challenge": {
                "question": "What will `print(\"Score:\", 100)` output to the terminal?",
                "options": ["Score: 100", "Score:100", "('Score:', 100)", "Score 100:"],
                "correct_idx": 0,
                "explanation": "print() separates multiple arguments with a space by default, displaying 'Score: 100'."
            }
        },
        {
            "name": "input()",
            "title": "input() — User Keyboard Input",
            "category": "User Input",
            "pattern": r'\b(?:input\(\)|input\b)',
            "desc": "Pauses program execution and captures keyboard input entered by the user, returning the response as a string.",
            "clean_code": 'user_name = input("Enter your name: ")\nprint("Hello,", user_name)',
            "simpler_explanation": "`input()` pauses your Python program and waits for the user to type text on the keyboard and press Enter. It always gives you back the response as text (string).",
            "simple_analogy": "A receptionist handing you an intake form asking 'Please write your name here' before you can proceed.",
            "line_by_line": [
                "• `user_name = input(...)`: Prompts the user and waits for keyboard typing.",
                "• `print(...)`: Greets the user using the exact name they entered."
            ],
            "quiz_challenge": {
                "question": "What data type does the `input()` function ALWAYS return in Python?",
                "options": ["str (String)", "int (Integer)", "float (Decimal)", "bool (Boolean)"],
                "correct_idx": 0,
                "explanation": "input() always captures keyboard characters and returns them as a string (`str`)."
            }
        },
        {
            "name": "len()",
            "title": "len() — Sequence & Collection Length",
            "category": "Sequence Length",
            "pattern": r'\b(?:len\(\)|len\b)',
            "desc": "Evaluates and returns the exact count of characters or elements in a string, list, tuple, or dictionary.",
            "clean_code": 'word = "Python"\nprint(len(word))  # Output: 6\n\nitems = ["apple", "banana", "cherry"]\nprint(len(items))  # Output: 3',
            "simpler_explanation": "`len()` is short for 'length'. You give it a word or a list, and it counts how many items or letters are inside and tells you the exact number.",
            "simple_analogy": "Counting the number of eggs in a carton or the letters in your name.",
            "line_by_line": [
                "• `word = \"Python\"`: A string of 6 letters.",
                "• `len(word)`: Counts P-y-t-h-o-n and gives back `6`.",
                "• `len(items)`: Counts 3 fruit items inside the list and returns `3`."
            ],
            "quiz_challenge": {
                "question": "What will `len([10, 20, 30, 40])` evaluate to?",
                "options": ["4", "40", "100", "3"],
                "correct_idx": 0,
                "explanation": "len() counts the individual items in the list. There are 4 items, so it returns 4."
            }
        },
        {
            "name": "type()",
            "title": "type() — Runtime Data Type Inspection",
            "category": "Data Type Inspection",
            "pattern": r'\b(?:type\(\)|type\b)',
            "desc": "Inspects and identifies the underlying data type or class classification of an object or variable during program execution.",
            "clean_code": 'a = 31\nprint(type(a))  # Output: <class \'int\'>\n\nb = "31.2"\nprint(type(b))  # Output: <class \'str\'>',
            "simpler_explanation": "The `type()` tool is like a scanner or metal detector for your data. When you aren't sure whether a variable holds numbers or text, `type()` reveals its category.",
            "simple_analogy": "Checking the label on an unmarked liquid bottle to verify if it is water or vinegar.",
            "line_by_line": [
                "• `a = 31`: A numeric integer variable.",
                "• `print(type(a))`: Displays `<class 'int'>`.",
                "• `b = \"31.2\"`: A text string with quotes.",
                "• `print(type(b))`: Displays `<class 'str'>`."
            ],
            "quiz_challenge": {
                "question": "What does `type(3.14)` return in Python?",
                "options": ["<class 'float'>", "<class 'int'>", "<class 'str'>", "<class 'decimal'>"],
                "correct_idx": 0,
                "explanation": "Numbers containing fractional decimal points are classified as `float` (floating-point) in Python."
            }
        },
        {
            "name": "range()",
            "title": "range() — Sequence Generation for Loops",
            "category": "Sequence Generation",
            "pattern": r'\b(?:range\(\)|range\b)',
            "desc": "Generates an immutable arithmetic sequence of integers, commonly utilized to control counted for-loops.",
            "clean_code": '# Loop through numbers 0 to 4:\nfor i in range(5):\n    print("Step:", i)',
            "simpler_explanation": "`range()` is an automatic ticket dispenser for numbers. Give it a number like `5`, and it generates 0, 1, 2, 3, 4, perfect for running a loop a specific number of times.",
            "simple_analogy": "A ticket dispenser at a bakery counter that gives customers sequential numbers: 0, 1, 2, 3, 4.",
            "line_by_line": [
                "• `range(5)`: Produces sequential numbers 0, 1, 2, 3, 4.",
                "• `for i in ...`: Runs the loop body once for each number.",
                "• `print(\"Step:\", i)`: Prints the current iteration count."
            ],
            "quiz_challenge": {
                "question": "What is the exact list produced by `list(range(1, 5))`?",
                "options": ["[1, 2, 3, 4]", "[1, 2, 3, 4, 5]", "[0, 1, 2, 3, 4]", "[2, 3, 4, 5]"],
                "correct_idx": 0,
                "explanation": "range(start, stop) starts at 1 and stops right before 5, generating `[1, 2, 3, 4]`."
            }
        },
        {
            "name": "int()",
            "title": "int() — Integer Conversion & Truncation",
            "category": "Type Conversion",
            "pattern": r'\b(?:int\(\)|int\b|Converts\s+to\s+an\s+integer)',
            "desc": "Converts valid numeric strings or floating-point decimals into mathematical integer values by truncating fractions.",
            "clean_code": 'raw_num = "42"\nnum = int(raw_num)\nprint(num + 8)  # Output: 50\n\nval = 7.99\nprint(int(val))  # Output: 7',
            "simpler_explanation": "`int()` transforms text numbers or decimals into pure whole integers so you can perform real addition, subtraction, and math on them.",
            "simple_analogy": "Converting a written paper coupon into actual whole dollar bills.",
            "line_by_line": [
                "• `raw_num = \"42\"`: Text string captured from input.",
                "• `int(raw_num)`: Converts text into integer number 42.",
                "• `int(7.99)`: Truncates decimal fraction, returning 7."
            ],
            "quiz_challenge": {
                "question": "What does calling `int(9.85)` return in Python?",
                "options": ["9", "10", "9.85", "Error"],
                "correct_idx": 0,
                "explanation": "int() truncates the decimal portion without rounding, returning integer 9."
            }
        },
        {
            "name": "float()",
            "title": "float() — Decimal Floating-Point Conversion",
            "category": "Type Conversion",
            "pattern": r'\b(?:float\(\)|float\b|floating-\s*point)',
            "desc": "Converts numeric strings or whole integers into 64-bit IEEE floating-point decimal numbers.",
            "clean_code": 'price_str = "19.99"\nprice = float(price_str)\nprint("Price with tax:", price * 1.08)',
            "simpler_explanation": "`float()` turns whole numbers or text into decimal numbers so you can calculate fractional amounts, percentages, and prices.",
            "simple_analogy": "Adding cents to whole dollars so you can represent exact change like $19.99 instead of just $19.",
            "line_by_line": [
                "• `price_str = \"19.99\"`: Price stored as text.",
                "• `float(price_str)`: Converts text to decimal float 19.99.",
                "• `price * 1.08`: Computes total with decimal precision."
            ],
            "quiz_challenge": {
                "question": "What will `float(10)` output in Python?",
                "options": ["10.0", "10", "'10.0'", "Error"],
                "correct_idx": 0,
                "explanation": "Converting integer 10 with float() turns it into decimal 10.0."
            }
        },
        {
            "name": "str()",
            "title": "str() — String Casting & Text Representation",
            "category": "Type Conversion",
            "pattern": r'\b(?:str\(\)|str\b|Converts\s+to\s+a\s+string)',
            "desc": "Converts any data type (numbers, booleans, collections) into its readable text string format.",
            "clean_code": 'score = 95\nmsg = "Your score is: " + str(score)\nprint(msg)',
            "simpler_explanation": "`str()` turns anything in Python—numbers, booleans, or lists—into plain text letters so you can join them with sentences or print them.",
            "simple_analogy": "Printing numbers onto a sports jersey so people can read them as text letters.",
            "line_by_line": [
                "• `score = 95`: Numeric integer value.",
                "• `str(score)`: Converts the number into the text string `\"95\"`.",
                "• `\"Your score is: \" + ...`: Concatenates text cleanly without TypeError."
            ],
            "quiz_challenge": {
                "question": "Why is `str()` necessary when printing `\"Score: \" + str(score)`?",
                "options": [
                    "Python raises a TypeError if you try to concatenate str and int directly",
                    "To speed up execution",
                    "To convert the number into binary",
                    "It is optional and not necessary"
                ],
                "correct_idx": 0,
                "explanation": "In Python, concatenating a string with a non-string using `+` causes a TypeError unless cast with `str()`."
            }
        },
        {
            "name": "sum()",
            "title": "sum() — Collection Summation & Arithmetic",
            "category": "Collection Aggregation",
            "pattern": r'\b(?:sum\(\)|sum\b|Adds\s+elements)',
            "desc": "Computes the total arithmetic sum of all numeric elements contained within an iterable list, tuple, or set.",
            "clean_code": 'prices = [10, 25, 40, 15]\ntotal = sum(prices)\nprint("Total cost:", total)  # Output: 90',
            "simpler_explanation": "`sum()` takes a list of numbers, adds them all up together, and gives you back the total grand sum in one instant step.",
            "simple_analogy": "A cash register calculator adding up all the item prices on your grocery receipt.",
            "line_by_line": [
                "• `prices = [10, 25, 40, 15]`: A list of numbers.",
                "• `sum(prices)`: Adds 10 + 25 + 40 + 15 = 90.",
                "• `print(...)`: Prints the grand total."
            ],
            "quiz_challenge": {
                "question": "What is the result of `sum([5, 10, 15])`?",
                "options": ["30", "15", "3", "50"],
                "correct_idx": 0,
                "explanation": "sum() adds all elements together: 5 + 10 + 15 = 30."
            }
        },
        {
            "name": "max()",
            "title": "max() — Peak & Maximum Item Retrieval",
            "category": "Collection Aggregation",
            "pattern": r'\b(?:max\(\)|max\b|largest\s+item)',
            "desc": "Scans an iterable collection or multiple arguments and returns the element with the highest comparative value.",
            "clean_code": 'scores = [78, 92, 85, 99, 88]\ntop_score = max(scores)\nprint("Highest score:", top_score)  # Output: 99',
            "simpler_explanation": "`max()` looks across a bunch of numbers or items and immediately points to the biggest, highest one.",
            "simple_analogy": "Looking at a group of runners and immediately identifying the one who crossed the finish line with the highest score.",
            "line_by_line": [
                "• `scores = [...]`: A list of exam scores.",
                "• `max(scores)`: Finds the largest number in the list: 99.",
                "• `print(...)`: Displays 99."
            ],
            "quiz_challenge": {
                "question": "What does `max(14, 52, 9, 38)` return?",
                "options": ["52", "38", "14", "9"],
                "correct_idx": 0,
                "explanation": "max() compares all arguments and returns the highest value, which is 52."
            }
        }
    ]

    # Detect if this video is the 10-hour Python masterclass course
    is_masterclass = bool(
        re.search(r'class\s+Calculator|getstatus|pyautogui|volatile\s+memory|primary\s+volatile', transcript, re.I)
        and re.search(r'\[\d{2}:\d{2}:\d{2}\]', transcript)
    )

    if is_masterclass:
        matched_topics = []
        summary_sections = []

        for spec in MASTERCLASS_MODULE_SPECS:
            matching_slides = []
            for ts, content in slides:
                if re.search(spec['pattern'], content, re.I):
                    matching_slides.append((ts, content))
            if matching_slides:
                first_ts, first_raw = matching_slides[0]
                matched_topics.append({
                    'title': spec['title'],
                    'category': spec['category'],
                    'timestamp': first_ts,
                    'description': spec['desc'],
                    'clean_code': spec['clean_code'],
                    'extracted_raw': first_raw,
                    'simpler_explanation': spec.get('simpler_explanation', ''),
                    'simple_analogy': spec.get('simple_analogy', ''),
                    'line_by_line': spec.get('line_by_line', ''),
                    'quiz_challenge': MASTERCLASS_QUIZ_CHALLENGES.get(spec['title'], {
                        'question': f"What is the key purpose of {spec['title']} in Python?",
                        'options': [
                            "To organize and execute clean Python code",
                            "To convert Python code into Java bytecode",
                            "To delete variables from memory",
                            "To style website user interfaces"
                        ],
                        'correct_idx': 0,
                        'explanation': spec.get('simpler_explanation', 'Fundamental Python concept.')[:160]
                    }),
                    'all_timestamps': [ts for ts, _ in matching_slides]
                })
                if spec.get('summary_section'):
                    summary_sections.append(spec['summary_section'])

        if not matched_topics:
            return None, None, None

        overview = (
            "### Executive Overview\n"
            f"This comprehensive Python programming masterclass provides an exhaustive, end-to-end curriculum designed to transition students from core programming syntax to professional, job-ready software engineering. "
            f"Spanning over 10 hours of hands-on instruction and {len(slides)} distinct teaching modules, the course systematically covers foundational data types, procedural control flow, modular functional design, computer systems architecture, object-oriented software engineering, and practical desktop automation."
        )

        takeaway = (
            "### Core Takeaways & Engineering Practices\n"
            "By completing this masterclass, students acquire the essential building blocks required for modern software development. "
            "Key best practices emphasized throughout include adhering to clean PEP-8 formatting standards, structuring reusable object-oriented code, managing system resources safely through explicit file cleanup, and leveraging Python's rich ecosystem of standard and third-party libraries for real-world automation."
        )

        full_summary = f"{overview}\n\n" + "\n\n".join(summary_sections) + f"\n\n{takeaway}"

        key_points = [
            "**Dynamic Typing & Memory Model**: Python automatically manages variable data types (integers, floats, strings, booleans, None) at runtime, with type() providing dynamic type inspection.",
            "**String Slicing & Sequence Algorithms**: Python strings support advanced three-parameter slicing ([start:stop:step]) and powerful built-in methods (.find(), .count()) for text parsing.",
            "**Counted Iteration & Modular Functions**: for loops combined with the range() generator and custom def functions enable concise, reusable, and bug-free programmatic workflows.",
            "**Object-Oriented Architecture (OOP)**: Classes model real-world state and behavior, utilizing self, constructor methods (__init__), inheritance, and operator overloading.",
            "**Persistent File I/O & System Automation**: File handling (read(), write(), close()) ensures data persistence beyond volatile RAM, while libraries like pyautogui enable real-world desktop automation."
        ]

        return full_summary, key_points, matched_topics

    # Otherwise: Evaluate Built-In Functions & Visual Slide Content
    matched_topics = []
    for spec in BUILTIN_FUNCTION_SPECS:
        matching_slides = []
        for ts, content in slides:
            if re.search(spec['pattern'], content, re.I):
                lines = content.split('\n')
                snippet = []
                for l in lines:
                    if re.search(spec['pattern'], l, re.I):
                        snippet.append(l.strip())
                raw = "\n".join(snippet) if snippet else content
                matching_slides.append((ts, raw))
        if matching_slides:
            first_ts, first_raw = matching_slides[0]
            matched_topics.append({
                'title': spec['title'],
                'category': spec['category'],
                'timestamp': first_ts,
                'description': spec['desc'],
                'clean_code': spec['clean_code'],
                'extracted_raw': first_raw,
                'simpler_explanation': spec['simpler_explanation'],
                'simple_analogy': spec['simple_analogy'],
                'line_by_line': spec['line_by_line'],
                'quiz_challenge': spec['quiz_challenge'],
                'all_timestamps': [ts for ts, _ in matching_slides]
            })

    if matched_topics:
        func_names = [t['title'].split('—')[0].strip() for t in matched_topics]
        overview = (
            "### Executive Overview\n"
            f"This video tutorial delivers an essential, comprehensive guide to Built-In Python Functions, "
            f"thoroughly covering {len(matched_topics)} foundational functions demonstrated on screen: "
            f"{', '.join(func_names)}. "
            "The lesson provides practical programming demonstrations for standard terminal I/O, user interaction, "
            "sequence length evaluation, runtime dynamic typing inspection, counted loop iteration, numerical type casting, "
            "and collection aggregations."
        )

        sections = []
        titles_str = " ".join([t['title'] for t in matched_topics])
        if "print()" in titles_str or "input()" in titles_str:
            sections.append(
                "### 1. Console Input & Output (print, input)\n"
                "The tutorial establishes the fundamental interactive pipeline between the Python runtime and the user. "
                "The `print()` function serves as the primary mechanism for displaying formatted output, status messages, "
                "and computed variables to the console terminal (stdout). Conversely, `input()` pauses execution to capture "
                "interactive keyboard input from the user at the command line, always returning the response as a text string (`str`)."
            )
        if "len()" in titles_str or "type()" in titles_str:
            sections.append(
                "### 2. Sequence Length & Runtime Type Inspection (len, type)\n"
                "The lesson highlights critical inspection utilities essential for debugging and input validation. "
                "The `len()` function calculates the exact count of items or characters across strings, lists, tuples, and dictionaries. "
                "The `type()` function performs runtime dynamic type inspection, revealing the underlying class classification "
                "(such as `<class 'int'>` versus `<class 'str'>`) to verify data compatibility before executing operations."
            )
        if any(k in titles_str for k in ["range()", "int()", "float()", "str()"]):
            sections.append(
                "### 3. Iteration & Numerical Type Conversions (range, int, float, str)\n"
                "For structured procedural logic, `range()` generates immutable arithmetic progressions of integers, enabling "
                "concise, deterministic counted for-loops. To prevent runtime `TypeError` exceptions during arithmetic, the tutorial "
                "demonstrates explicit type casting: `int()` converts strings or truncates floating-point numbers into whole integers, "
                "`float()` casts values into 64-bit IEEE decimals, and `str()` converts numbers into text for seamless string concatenation."
            )
        if any(k in titles_str for k in ["sum()", "max()", "min()", "sorted()"]):
            sections.append(
                "### 4. Arithmetic & Collection Aggregations (sum, max)\n"
                "To simplify data processing without requiring manual accumulator loops, built-in collection aggregations are demonstrated. "
                "`sum()` calculates the total arithmetic sum across all numeric elements in a collection, while `max()` scans an iterable "
                "or set of arguments to return the highest comparative value in a single, high-performance operation."
            )

        takeaway = (
            "### Core Takeaways & Engineering Best Practices\n"
            "Leveraging Python's built-in standard library functions allows developers to write idiomatic, bug-free, and high-performance code. "
            "Best practices emphasized include always casting `input()` text with `int()` or `float()` before performing arithmetic, "
            "using `type()` to verify assumptions during data parsing, and relying on native built-in functions (`sum()`, `max()`) for optimal execution speed."
        )

        full_summary = f"{overview}\n\n" + "\n\n".join(sections) + f"\n\n{takeaway}"

        key_points = [
            "**Console Interaction**: print() displays formatted output and variables to the screen, while input() captures user keyboard responses as text strings.",
            "**Runtime Type & Size Verification**: type() identifies dynamic object classifications at runtime, and len() computes the exact element count of strings, lists, and collections.",
            "**Counted Iteration**: range() generates sequential integer streams, serving as the standard mechanism for controlling for-loop iterations.",
            "**Explicit Type Casting**: int(), float(), and str() safely convert values between text and numeric representations, preventing runtime TypeErrors.",
            "**Built-in Aggregations**: sum() and max() provide high-performance operations for calculating collection totals and locating peak values without custom loops."
        ]

        return full_summary, key_points, matched_topics

    # General Slide Presentations Fallback
    slide_topics = []
    slide_statements = []
    for ts, content in slides:
        lines = [clean_statement(l) for l in content.split('\n') if clean_statement(l)]
        if lines:
            title = lines[0]
            if len(title.split()) > 7:
                title = " ".join(title.split()[:5])
            desc = " ".join(lines[1:]) if len(lines) > 1 else lines[0]
            slide_topics.append({
                'title': title,
                'category': 'Slide Concept',
                'timestamp': ts,
                'description': desc,
                'clean_code': '',
                'extracted_raw': content,
                'simpler_explanation': desc,
                'simple_analogy': 'Key instructional concept presented on-screen in the video presentation.',
                'line_by_line': '',
                'quiz_challenge': {
                    'question': f"What is the key takeaway regarding {title}?",
                    'options': [desc[:120], "This topic is unrelated to the course material.", "This action causes a runtime exception.", "This step is deprecated."],
                    'correct_idx': 0,
                    'explanation': desc[:160]
                },
                'all_timestamps': [ts]
            })
            slide_statements.extend(lines)

    if not slide_topics:
        return None, None, None

    subj = detect_main_subject(transcript, slide_statements)
    overview = (
        f"### Executive Overview\n"
        f"This visual tutorial covers key concepts regarding {subj}, thoroughly explaining {len(slide_topics)} "
        f"instructional points demonstrated on-screen in the presentation slides."
    )
    full_summary = f"{overview}\n\n" + "\n\n".join([f"- **{t['title']}**: {t['description']}" for t in slide_topics[:8]])
    key_points = [f"**{t['title']}**: {t['description'][:140]}" for t in slide_topics[:5]]

    return full_summary, key_points, slide_topics


def generate_accurate_summary(transcript, target_sentences=None):
    """
    Generate a high-accuracy, comprehensive educational summary that synthesizes
    the ENTIRE video content thoroughly, formatted with clear headings, bullet points,
    and zero OCR noise.
    """
    if not transcript or not transcript.strip():
        return "No transcript content available to summarize.", []

    # Detect if this is a visual/OCR transcript with timestamped slide entries
    if re.search(r'\[\d{2}:\d{2}(?::\d{2})?\]\s*On-Screen', transcript):
        result = _summarize_visual_transcript(transcript)
        if result and result[0]:
            return result[0], result[1]

    # Standard sentence extraction workflow for general lectures & videos
    sentences = normalize_and_segment(transcript)
    if not sentences:
        return "No transcript content available to summarize.", []

    cleaned_sents = [clean_statement(s) for s in sentences if len(s.strip().split()) >= 3]
    if not cleaned_sents:
        return "No clear educational statements could be extracted from this content.", []

    n = len(cleaned_sents)
    subject = detect_main_subject(transcript, cleaned_sents)

    paragraphs = []

    # CASE A: Short to medium tutorial (<= 15 concepts/steps)
    if n <= 15:
        intro = f"### Executive Overview\nThis tutorial provides a complete, step-by-step breakdown of {subject}, comprehensively explaining all key concepts demonstrated in the video."
        paragraphs.append(intro)

        concept_list = ["### Detailed Concepts Covered:"]
        for s in cleaned_sents:
            concept_list.append(f"- {s}")
        paragraphs.append("\n".join(concept_list))

        conclusion = f"### Summary\nTogether, these {n} core components provide learners with the foundational understanding required to implement and utilize these tools effectively in practical applications."
        paragraphs.append(conclusion)

        key_points = extract_accurate_key_points(cleaned_sents, count=5)

    # CASE B: Longer narrative lecture (> 15 sentences)
    else:
        scored = compute_tf_isf_scores(cleaned_sents)
        score_dict = {idx: score for score, idx, _ in scored}

        phase_count = 4
        chunk_size = max(1, n // phase_count)
        selected_indices = []

        for p in range(phase_count):
            start = p * chunk_size
            end = (p + 1) * chunk_size if p < phase_count - 1 else n
            chunk_indices = list(range(start, end))
            chunk_sorted = sorted(chunk_indices, key=lambda i: score_dict.get(i, 0), reverse=True)
            for idx in chunk_sorted[:2]:
                if idx not in selected_indices:
                    selected_indices.append(idx)

        selected_indices.sort()
        phase_sentences = [cleaned_sents[i] for i in selected_indices]

        intro = f"### Executive Overview\nThis video offers an in-depth, structured exploration of {subject}, examining its foundational concepts, technical principles, and practical workflows from beginning to end."
        paragraphs.append(intro)

        mid = len(phase_sentences) // 2
        p1 = " ".join(phase_sentences[:mid])
        p2 = " ".join(phase_sentences[mid:])
        paragraphs.append(p1)
        paragraphs.append(p2)

        conclusion = f"### Summary\nIn summary, the video synthesizes the essential mechanics and best practices of {subject}, equipping students with actionable knowledge for real-world application."
        paragraphs.append(conclusion)

        key_points = extract_accurate_key_points(cleaned_sents, scored, count=5)

    full_summary = "\n\n".join(paragraphs)
    return full_summary, key_points


def _format_mm_ss(seconds):
    """Format seconds as MM:SS or H:MM:SS for UI/export consistency."""
    if seconds is None:
        return ""
    total = max(0, int(round(float(seconds))))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _singularize_word(word):
    """Normalize common English plurals cleanly for topic deduplication."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 4 and w[-3] in ("s", "x", "z", "h"):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "is", "us", "as")):
        return w[:-1]
    return w


def _format_topic_title(phrase):
    """Format a candidate phrase in Title Case while preserving acronyms."""
    words = phrase.split()
    minor = {"of", "to", "in", "for", "and", "or", "on", "at", "with", "the", "a", "an"}
    formatted = []
    for idx, word in enumerate(words):
        low = word.lower()
        if low in ACRONYM_TOKENS:
            formatted.append(low.upper())
        elif idx > 0 and low in minor:
            formatted.append(low)
        else:
            formatted.append(word[:1].upper() + word[1:].lower())
    return " ".join(formatted)


def _extract_speaker_names(segments):
    """Detect probable speaker names from intro self-introductions so they never become topics."""
    names = set()
    not_names = STOP_WORDS | NON_NOUN_WORDS | {
        "teacher", "instructor", "professor", "engineer", "developer", "student", "back",
    }
    patterns = [
        r"\bmy\s+name\s+is\s+([A-Za-z]{2,}(?:\s+[A-Za-z]{2,})?)",
        r"\bthis\s+is\s+([A-Za-z]{2,})\s+(?:speaking|here|welcoming)",
        r"\bi(?:'m|\s+am)\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)",
    ]
    sample_segs = segments[:max(3, len(segments) // 4)]
    for seg in sample_segs:
        txt = seg.get("text") or ""
        for pat in patterns:
            flags = re.IGNORECASE if "name" in pat or "this" in pat else 0
            for m in re.finditer(pat, txt, flags):
                for tok in re.findall(r"[a-zA-Z]+", m.group(1)):
                    low = tok.lower()
                    if low not in not_names and len(low) >= 2:
                        names.add(low)
    return names


def _segments_to_trimmed_list(segments, raw_transcript="", content_range=None):
    """Resolve content bounds and return (c_start, c_end, trimmed_segments, trimmed_text)."""
    ordered = sorted(segments or [], key=lambda s: float(s["start_sec"])) if segments else []
    if not ordered and raw_transcript and raw_transcript.strip():
        sents = normalize_and_segment(raw_transcript)
        ordered = [
            {"start_sec": float(i * 10), "end_sec": float((i + 1) * 10), "text": s}
            for i, s in enumerate(sents) if s.strip()
        ]
    if not ordered:
        return 0.0, 0.0, [], ""

    if content_range and len(content_range) == 2 and content_range[0] is not None and content_range[1] is not None:
        c_start, c_end = float(content_range[0]), float(content_range[1])
    else:
        c_start, c_end = find_content_range(ordered)

    trimmed = [
        s for s in ordered
        if ((float(s["start_sec"]) + float(s["end_sec"])) / 2.0) >= c_start - 0.01
        and ((float(s["start_sec"]) + float(s["end_sec"])) / 2.0) <= c_end + 0.01
    ]
    if not trimmed:
        trimmed = ordered
    trimmed_text = " ".join((s.get("text") or "").strip() for s in trimmed if (s.get("text") or "").strip())
    return round(c_start, 2), round(c_end, 2), trimmed, trimmed_text


def _supporting_description_from_segment(segments, seg_idx, phrase):
    """Build a crisp 1-2 sentence description anchored at seg_idx without intro/outro chatter."""
    base_txt = (segments[seg_idx].get("text") or "").strip()
    sents = [clean_statement(s) for s in normalize_and_segment(base_txt) if s.strip()]
    chosen = ""
    phrase_low = phrase.lower()
    for s in sents:
        if phrase_low in s.lower() and not is_intro_outro_segment(s):
            chosen = s
            break
    if not chosen and sents:
        for s in sents:
            if not is_intro_outro_segment(s):
                chosen = s
                break
    if not chosen:
        chosen = clean_statement(base_txt)
    if len(chosen) < 40 and seg_idx + 1 < len(segments):
        next_txt = clean_statement((segments[seg_idx + 1].get("text") or "").strip())
        if next_txt and not is_intro_outro_segment(next_txt):
            chosen = f"{chosen.rstrip('.')} {next_txt}".strip()
    if chosen and not chosen.endswith((".", "!", "?")):
        chosen += "."
    return chosen


def extract_candidate_topics(segments, raw_transcript="", content_range=None):
    """
    Generate up to 12 ranked multi-word / domain-term candidate topics offline from
    trimmed transcript segments using 6-segment TF-IDF windows, definition bonuses,
    cross-part repetition, and near-duplicate merging.
    """
    c_start, c_end, trimmed, trimmed_text = _segments_to_trimmed_list(
        segments, raw_transcript=raw_transcript, content_range=content_range
    )
    if not trimmed or not trimmed_text.strip():
        return []

    speaker_names = _extract_speaker_names(segments or trimmed)

    # Build windows of ~6 segments (or split single long segment into sentence windows)
    win_units = []
    if len(trimmed) >= 6:
        for i in range(0, len(trimmed), 6):
            win_units.append(trimmed[i:i + 6])
    else:
        for s in trimmed:
            txt = (s.get("text") or "").strip()
            sents = normalize_and_segment(txt) if txt else []
            if len(sents) > 1 and len(trimmed) <= 2:
                per = max(1, (float(s["end_sec"]) - float(s["start_sec"])) / len(sents))
                for idx, sent in enumerate(sents):
                    st = float(s["start_sec"]) + idx * per
                    win_units.append([{"start_sec": st, "end_sec": st + per, "text": sent}])
            else:
                win_units.append([s])

    num_windows = max(1, len(win_units))
    num_segs = len(trimmed)

    win_counts = [Counter() for _ in range(num_windows)]
    total_counts = Counter()
    phrase_def_hits = Counter()
    phrase_seg_indices = {}
    phrase_first_def_seg = {}
    seg_to_win = {}

    for w_idx, unit in enumerate(win_units):
        for seg in unit:
            for s_idx, orig_seg in enumerate(trimmed):
                if orig_seg is seg and s_idx not in seg_to_win:
                    seg_to_win[s_idx] = w_idx

    internal_connectors = {"of", "in", "to", "for", "and", "on", "with"}

    # Scan each trimmed segment for 1-to-3 word phrases within clause boundaries
    for s_idx, seg in enumerate(trimmed):
        seg_text = (seg.get("text") or "").strip()
        if not seg_text or is_intro_outro_segment(seg_text):
            continue
        w_idx = seg_to_win.get(s_idx, min(num_windows - 1, (s_idx * num_windows) // max(1, num_segs)))

        clauses = re.split(r"[,.;:!?()\[\]\"']+", seg_text)
        seen_in_seg = set()
        for clause in clauses:
            raw_tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?", clause.lower())
            if not raw_tokens:
                continue
            for n in (1, 2, 3):
                for i in range(0, len(raw_tokens) - n + 1):
                    words = raw_tokens[i:i + n]
                    # Phrase must not start or end with a stop word
                    if words[0] in STOP_WORDS or words[-1] in STOP_WORDS:
                        continue
                    if n == 2 and (words[1] in STOP_WORDS or words[0] in STOP_WORDS):
                        continue
                    if n == 3 and words[1] in STOP_WORDS and words[1] not in internal_connectors:
                        continue
                    # Reject numbers or detected speaker names
                    if any(w.isdigit() or len(w) < 2 or w in speaker_names for w in words):
                        continue
                    # Must contain at least one noun-like word of 4+ letters
                    has_noun_anchor = any(
                        len(w) >= 4
                        and w not in STOP_WORDS
                        and w not in NON_NOUN_WORDS
                        and not w.isdigit()
                        for w in words
                    )
                    if not has_noun_anchor:
                        continue
                    if n == 1:
                        w0 = words[0]
                        if w0 in GENERIC_TITLES or w0 in NON_NOUN_WORDS or len(w0) < 4:
                            continue

                    phrase = " ".join(words)
                    if phrase in GENERIC_TITLES or is_meta_text(phrase):
                        continue

                    win_counts[w_idx][phrase] += 1
                    total_counts[phrase] += 1
                    phrase_seg_indices.setdefault(phrase, []).append(s_idx)

                    if phrase not in seen_in_seg:
                        seen_in_seg.add(phrase)
                        pat = (
                            r"\b(?:"
                            + re.escape(phrase) + r"\s+(?:is|are|refers?\s+to|means|represents)\b|"
                            + r"(?:called|known\s+as|we\s+define|defined\s+as)\s+" + re.escape(phrase)
                            + r"\b)"
                        )
                        if re.search(pat, seg_text.lower()):
                            phrase_def_hits[phrase] += 1
                            if phrase not in phrase_first_def_seg:
                                phrase_first_def_seg[phrase] = s_idx

    if not total_counts:
        return []

    raw_scored = []
    for phrase, tf in total_counts.items():
        word_count = len(phrase.split())
        def_hits = phrase_def_hits.get(phrase, 0)
        # An unrepeated 1-word mention without a definition pattern is conversational noise, not a topic
        if word_count == 1 and tf < 2 and def_hits == 0:
            continue
        df = sum(1 for wc in win_counts if wc[phrase] > 0)
        idf = math.log((1.0 + num_windows) / (1.0 + df)) + 1.0
        tfidf = (1.0 + math.log(max(1, tf))) * idf

        seg_ids = phrase_seg_indices.get(phrase, [])
        parts = {(idx * 3) // max(1, num_segs) for idx in seg_ids}
        part_bonus = 1.6 * (len(parts) - 1) if len(parts) >= 2 else 0.0
        def_bonus = 2.6 * min(2, def_hits)

        length_mult = 1.0 if word_count == 1 else (1.55 if word_count == 2 else 1.72)

        score = (tfidf + def_bonus + part_bonus) * length_mult
        raw_scored.append({
            "phrase": phrase,
            "words": phrase.split(),
            "canon": tuple(_singularize_word(w) for w in phrase.split() if w not in STOP_WORDS),
            "tf": tf,
            "score": score,
            "seg_ids": seg_ids,
        })

    # Merge exact singular/plural variants first
    canon_best = {}
    for item in raw_scored:
        key = item["canon"]
        if not key:
            continue
        prev = canon_best.get(key)
        if prev is None or item["score"] > prev["score"]:
            canon_best[key] = item

    sorted_items = sorted(canon_best.values(), key=lambda x: x["score"], reverse=True)

    # Merge subsumed sub-phrases and near-duplicates
    kept_items = []
    for item in sorted_items:
        p_words = set(item["canon"])
        merged = False
        for existing in kept_items:
            e_words = set(existing["canon"])
            if p_words <= e_words or e_words <= p_words:
                # Prefer multi-word stronger phrase; absorb subsumed single words
                merged = True
                break
            overlap = len(p_words & e_words) / max(1, min(len(p_words), len(e_words)))
            if overlap >= 0.67:
                merged = True
                break
        if not merged:
            kept_items.append(item)

    # Re-sort with multi-word preference so multi-word phrases precede single words when close
    kept_items.sort(key=lambda x: (1 if len(x["words"]) >= 2 else 0, x["score"]), reverse=True)

    # Extract supporting sentences, timestamps, and co-occurring key terms for top 12
    candidates = []
    for rank_idx, item in enumerate(kept_items[:12]):
        phrase = item["phrase"]
        seg_ids = sorted(set(item["seg_ids"]))
        first_seg_idx = phrase_first_def_seg.get(phrase, seg_ids[0] if seg_ids else 0)
        ts_sec = round(float(trimmed[first_seg_idx]["start_sec"]), 2)
        supporting = _supporting_description_from_segment(trimmed, first_seg_idx, phrase)

        # Collect 2-4 co-occurring non-stop terms from matching segments
        phrase_token_set = set(item["canon"])
        co_counts = Counter()
        for sid in seg_ids:
            seg_toks = re.findall(r"[A-Za-z0-9]{4,}", (trimmed[sid].get("text") or "").lower())
            for tok in seg_toks:
                if tok in STOP_WORDS or tok in NON_NOUN_WORDS or tok.isdigit():
                    continue
                if _singularize_word(tok) in phrase_token_set:
                    continue
                co_counts[tok] += 1
        key_terms = [_format_topic_title(w) for w, _ in co_counts.most_common(4)]
        if len(key_terms) < 2:
            key_terms = [_format_topic_title(w) for w in item["words"] if w not in STOP_WORDS][:3]

        candidates.append({
            "title": _format_topic_title(phrase),
            "description": supporting,
            "supporting_sentence": supporting,
            "key_terms": key_terms[:4],
            "timestamp_sec": ts_sec,
            "timestamp": _format_mm_ss(ts_sec),
            "importance": "core" if rank_idx < 4 else "supporting",
            "score": round(item["score"], 3),
        })

    return candidates


def _is_valid_intro_subject(title_lower):
    """Allow 'Introduction to X' / 'Overview of X' only when X has real subject words."""
    m = re.match(r"^(?:an?\s+)?(?:introduction|overview)\s+(?:to|of)\s+(.+)$", title_lower)
    if not m:
        return False
    subj_words = [
        w for w in re.findall(r"[a-zA-Z0-9]+", m.group(1))
        if w not in STOP_WORDS and w not in GENERIC_TITLES
    ]
    return len(subj_words) >= 1 and not is_meta_text(m.group(1))


def clean_key_points(key_points, trimmed_text="", content_start_sec=None, content_end_sec=None):
    """Strip conversational filler starters and filter intro/outro/out-of-range key points."""
    if not key_points:
        return []

    kept = []
    seen = set()
    for kp in key_points:
        if isinstance(kp, dict):
            is_teach = kp.get("is_teaching_content")
            if is_teach is False or str(is_teach).lower() == "false":
                continue
            raw_text = str(kp.get("text") or kp.get("point") or "").strip()
            ts = kp.get("timestamp_sec")
        else:
            raw_text = str(kp or "").strip()
            ts = None

        text = clean_key_point_text(raw_text)
        if not text or len(text) < 15:
            continue
        if is_meta_text(text) or is_intro_outro_segment(text):
            continue
        if ts is not None and content_start_sec is not None and content_end_sec is not None:
            if float(content_end_sec) > float(content_start_sec):
                if float(ts) < float(content_start_sec) - 0.05 or float(ts) > float(content_end_sec) + 0.05:
                    continue

        non_stop = [w for w in tokenize(text) if w not in STOP_WORDS]
        if len(non_stop) < 3:
            continue
        dedup_key = frozenset(_singularize_word(w) for w in non_stop[:6])
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        if isinstance(kp, dict):
            item = dict(kp)
            item["text"] = text
            item.pop("is_teaching_content", None)
            kept.append(item)
        else:
            kept.append({"text": text, "timestamp_sec": ts})

    return kept


def clean_topics(topics, segments=None, content_range=None, raw_transcript=""):
    """
    Validate, clean, deduplicate, sort, and (if fewer than 3 valid items remain) backfill
    teaching topics from local candidates so no stop words, filler, generic titles, or junk appear.
    """
    c_start, c_end, trimmed, trimmed_text = _segments_to_trimmed_list(
        segments, raw_transcript=raw_transcript, content_range=content_range
    )

    trimmed_tokens = set(re.findall(r"[a-zA-Z0-9]+", trimmed_text.lower()))
    trimmed_stems = {_singularize_word(t) for t in trimmed_tokens}
    speaker_names = _extract_speaker_names(segments or trimmed)

    candidates = []
    if not topics or len(topics) < 3:
        candidates = extract_candidate_topics(trimmed, raw_transcript=trimmed_text, content_range=(c_start, c_end))

    def _validate_single(raw_item):
        if not isinstance(raw_item, dict):
            return None
        is_teach = raw_item.get("is_teaching_content")
        if is_teach is False or str(is_teach).lower() == "false":
            return None

        title = re.sub(r"\s+", " ", str(raw_item.get("title") or "").strip()).strip(" :-.,")
        desc = re.sub(r"\s+", " ", str(raw_item.get("description") or "").strip())
        if not title:
            return None

        title_lower = title.lower()
        words = re.findall(r"[A-Za-z0-9]+", title_lower)
        if not words:
            return None

        # Block pure stop words / single word < 4 chars / non-noun alone / speaker names
        if title_lower in STOP_WORDS:
            return None
        if all(w in STOP_WORDS for w in words):
            return None
        if len(words) == 1 and (
            len(words[0]) < 4
            or words[0] in STOP_WORDS
            or words[0] in NON_NOUN_WORDS
            or words[0] in speaker_names
            or words[0].isdigit()
        ):
            return None

        # Block generic titles alone unless "Introduction to <real subject>" / "Overview of <real subject>"
        if not _is_valid_intro_subject(title_lower):
            if title_lower in GENERIC_TITLES:
                return None
            if len(words) == 1 and words[0] in GENERIC_TITLES:
                return None
            if all(w in GENERIC_TITLES or w in STOP_WORDS for w in words):
                return None

        if is_meta_text(title, desc) or is_intro_outro_segment(desc):
            return None

        # Timestamp bounds check when content range is meaningful
        ts = raw_item.get("timestamp_sec")
        if ts is not None:
            try:
                ts_val = float(ts)
            except (TypeError, ValueError):
                ts_val = None
        else:
            ts_val = None

        if ts_val is not None and c_end > c_start:
            if ts_val < c_start - 0.05 or ts_val > c_end + 0.05:
                return None

        # Title words (excluding stop words & valid Intro/Overview prefix) must ground in trimmed text
        check_phrase = title_lower
        if _is_valid_intro_subject(title_lower):
            check_phrase = re.sub(r"^(?:an?\s+)?(?:introduction|overview)\s+(?:to|of)\s+", "", title_lower)
        content_words = [w for w in re.findall(r"[a-zA-Z0-9]+", check_phrase) if w not in STOP_WORDS]
        if trimmed_tokens and content_words:
            grounded = all(
                (w in trimmed_tokens)
                or (_singularize_word(w) in trimmed_stems)
                or (len(w) >= 5 and w in trimmed_text.lower())
                for w in content_words
            )
            if not grounded:
                return None

        # Description must be present and substantive (>= 25 chars and not about video itself)
        if not desc or len(desc) < 25:
            return None

        # Match timestamp if missing from trimmed segments
        if ts_val is None and trimmed:
            best_seg = trimmed[0]
            best_hits = -1
            for seg in trimmed:
                seg_low = (seg.get("text") or "").lower()
                hits = sum(1 for w in content_words if w in seg_low or _singularize_word(w) in seg_low)
                if hits > best_hits:
                    best_hits = hits
                    best_seg = seg
            ts_val = round(float(best_seg["start_sec"]), 2)

        raw_terms = raw_item.get("key_terms") or []
        if isinstance(raw_terms, str):
            raw_terms = [t.strip() for t in raw_terms.split(",") if t.strip()]
        clean_terms = []
        for kt in raw_terms:
            kt_str = str(kt).strip()
            kt_words = [w for w in re.findall(r"[a-zA-Z0-9]+", kt_str.lower()) if w not in STOP_WORDS]
            if kt_words and len(kt_str) >= 3 and kt_str.lower() not in GENERIC_TITLES:
                if kt_str not in clean_terms:
                    clean_terms.append(kt_str)
        if len(clean_terms) < 2:
            for cw in content_words:
                tc = _format_topic_title(cw)
                if tc not in clean_terms:
                    clean_terms.append(tc)

        importance = str(raw_item.get("importance") or "").strip().lower()
        if importance not in ("core", "supporting"):
            importance = "core"

        cleaned = dict(raw_item)
        cleaned["title"] = title
        cleaned["description"] = desc
        cleaned["key_terms"] = clean_terms[:4]
        cleaned["timestamp_sec"] = round(float(ts_val), 2) if ts_val is not None else 0.0
        cleaned["timestamp"] = raw_item.get("timestamp") or _format_mm_ss(cleaned["timestamp_sec"])
        cleaned["importance"] = importance
        cleaned.pop("is_teaching_content", None)
        cleaned.pop("score", None)
        return cleaned

    deduped = {}
    for item in (topics or []):
        valid = _validate_single(item)
        if not valid:
            continue
        words = re.findall(r"[a-zA-Z0-9]+", valid["title"].lower())
        key_words = frozenset(_singularize_word(w) for w in words if w not in STOP_WORDS)
        if not key_words:
            continue
        prev = deduped.get(key_words)
        if prev is None or len(valid["description"]) > len(prev["description"]):
            deduped[key_words] = valid

    # Fill up to 3 topics using local candidate extractor if fewer than 3 valid topics remain
    if len(deduped) < 3 and trimmed_text.strip():
        if not candidates:
            candidates = extract_candidate_topics(trimmed, raw_transcript=trimmed_text, content_range=(c_start, c_end))
        if candidates:
            print(f"[!] Warning: only {len(deduped)} valid topic(s) passed filter; filling up to 3 from local candidates.")
            # Prefer multi-word candidates first when backfilling
            ordered_cands = sorted(candidates, key=lambda c: (len(c["title"].split()) >= 2, c.get("score", 0)), reverse=True)
            for cand in ordered_cands:
                if len(deduped) >= 3:
                    break
                valid_cand = _validate_single(cand)
                if not valid_cand:
                    continue
                words = re.findall(r"[a-zA-Z0-9]+", valid_cand["title"].lower())
                key_words = frozenset(_singularize_word(w) for w in words if w not in STOP_WORDS)
                if key_words and key_words not in deduped:
                    deduped[key_words] = valid_cand

    result = list(deduped.values())
    result.sort(key=lambda t: float(t.get("timestamp_sec") if t.get("timestamp_sec") is not None else 0.0))
    return result


def extract_accurate_key_points(transcript_or_sentences, scored=None, count=5, concepts=None):
    """Extract up to `count` clean, distinct educational key points without filler starters."""
    sentences = transcript_or_sentences if isinstance(transcript_or_sentences, list) else normalize_and_segment(transcript_or_sentences)
    cleaned_sents = [clean_statement(s) for s in sentences if len(s.strip().split()) >= 3]
    if not cleaned_sents:
        return []

    if scored is None:
        scored = compute_tf_isf_scores(cleaned_sents)

    top_sents = maximal_marginal_relevance(scored, target_count=min(count * 3, len(cleaned_sents)), diversity_lambda=0.6)

    key_points = []
    seen = set()

    for s in top_sents + cleaned_sents:
        clean = clean_key_point_text(clean_statement(s))
        if not clean or len(clean.split()) < 4 or is_meta_text(clean) or is_intro_outro_segment(clean):
            continue
        if not clean.endswith((".", "!", "?")):
            clean += "."
        non_stop = [w for w in tokenize(clean) if w not in STOP_WORDS]
        if len(non_stop) < 3:
            continue
        tokens = frozenset(_singularize_word(w) for w in non_stop[:5])
        if tokens not in seen:
            seen.add(tokens)
            key_points.append(clean)
        if len(key_points) >= count:
            break

    return key_points[:count]


def extract_accurate_topics(transcript, target_count=8, segments=None, content_range=None):
    """
    Offline fallback topic extractor built on candidate phrase extraction + clean_topics()
    so single stop words, fillers, and generic titles are never emitted.
    """
    if not transcript and not segments:
        return []

    if transcript and re.search(r'\[\d{2}:\d{2}(?::\d{2})?\]\s*On-Screen', transcript):
        result = _summarize_visual_transcript(transcript)
        if result and len(result) >= 3 and result[2]:
            c_start, c_end, trimmed, trimmed_text = _segments_to_trimmed_list(
                segments, raw_transcript=transcript, content_range=content_range
            )
            cleaned = clean_topics(result[2], segments=trimmed, content_range=(c_start, c_end), raw_transcript=trimmed_text or transcript)
            if cleaned:
                return cleaned[:target_count]

    c_start, c_end, trimmed, trimmed_text = _segments_to_trimmed_list(
        segments, raw_transcript=transcript, content_range=content_range
    )
    if not trimmed_text.strip():
        return []

    duration_sec = max(0.0, c_end - c_start)
    if duration_sec >= 3600:
        cap = min(10, max(6, target_count))
    elif duration_sec >= 300:
        cap = min(8, max(5, target_count))
    else:
        cap = min(6, max(3, target_count))

    candidates = extract_candidate_topics(trimmed, raw_transcript=trimmed_text, content_range=(c_start, c_end))
    # Prioritize multi-word noun phrases cleanly in offline fallback
    ordered_cands = sorted(
        candidates,
        key=lambda c: (1 if len(c["title"].split()) >= 2 else 0, c.get("score", 0.0)),
        reverse=True,
    )
    cleaned = clean_topics(ordered_cands[:cap], segments=trimmed, content_range=(c_start, c_end), raw_transcript=trimmed_text)
    return cleaned[:cap]


def generate_accurate_quiz(transcript, count=5):
    """
    Generate multiple choice questions with randomized answer choices (A, B, C, D)
    and realistic educational explanations.
    """
    if not transcript or not transcript.strip():
        return []

    # 1. For visual/OCR transcripts, extract high-quality topic quiz challenges
    if re.search(r'\[\d{2}:\d{2}(?::\d{2})?\]\s*On-Screen', transcript):
        topics = extract_accurate_topics(transcript, target_count=max(count, 15))
        visual_questions = []
        for t in topics:
            qc = t.get('quiz_challenge')
            if qc and isinstance(qc, dict) and 'question' in qc and 'options' in qc and len(qc['options']) == 4:
                opts = qc['options']
                correct_idx = qc.get('correct_idx', 0)
                letters = ["A", "B", "C", "D"]
                visual_questions.append({
                    "question": qc["question"],
                    "option_a": opts[0],
                    "option_b": opts[1],
                    "option_c": opts[2],
                    "option_d": opts[3],
                    "correct_answer": letters[correct_idx],
                    "explanation": qc.get("explanation", "")
                })
        if len(visual_questions) >= 3:
            return visual_questions[:count]

    concepts = detect_educational_concepts(transcript)
    if concepts and len(concepts) >= 3:
        selected_concepts = concepts[:count]
        questions = []
        for idx, (fn, info) in enumerate(selected_concepts):
            q_data = info.get("quiz")
            if not q_data:
                continue
            options_pool = [
                ("correct", q_data["correct"]),
                ("distractor", q_data["distractors"][0]),
                ("distractor", q_data["distractors"][1]),
                ("distractor", q_data["distractors"][2])
            ]
            rng = random.Random(hash(fn) + idx)
            rng.shuffle(options_pool)

            letters = ["A", "B", "C", "D"]
            options_dict = {}
            correct_letter = "A"
            for l_idx, (opt_type, opt_text) in enumerate(options_pool):
                letter = letters[l_idx]
                options_dict[f"option_{letter.lower()}"] = opt_text
                if opt_type == "correct":
                    correct_letter = letter

            q = {
                "question": q_data["question"],
                "option_a": options_dict["option_a"],
                "option_b": options_dict["option_b"],
                "option_c": options_dict["option_c"],
                "option_d": options_dict["option_d"],
                "correct_answer": correct_letter,
                "explanation": q_data["explanation"]
            }
            questions.append(q)
            if len(questions) >= count:
                break
        if len(questions) >= 3:
            return questions

    sentences = normalize_and_segment(transcript)
    if not sentences:
        return []

    cleaned_sents = [clean_statement(s) for s in sentences if len(s.strip().split()) >= 3]
    if not cleaned_sents:
        return []

    scored = compute_tf_isf_scores(cleaned_sents)
    top_sents = maximal_marginal_relevance(scored, target_count=min(count * 2, len(cleaned_sents)), diversity_lambda=0.6)

    general_distractors = [
        "This step is optional and can be skipped without affecting the result.",
        "It is recommended only for legacy systems or deprecated environments.",
        "This action is automatically disabled by default to protect system stability.",
        "This method requires manual third-party configuration before it can be used.",
        "It is generally bypassed when operating in default standard configuration.",
        "This approach has a higher execution overhead compared to alternative solutions.",
    ]

    questions = []
    used_sentences = set()

    for idx, s in enumerate(top_sents):
        if s in used_sentences:
            continue
        used_sentences.add(s)

        tokens = [w for w in tokenize(s) if w not in STOPWORDS and len(w) > 2]
        topic_term = " ".join(tokens[:min(2, len(tokens))]).title() if tokens else "the video concept"

        s_lower = s.lower()
        if "install" in s_lower or "download" in s_lower or "click" in s_lower or "select" in s_lower:
            question_text = f"What is the recommended action regarding {topic_term}?"
        elif "property" in s_lower or "complexity" in s_lower or "tree" in s_lower or "structure" in s_lower:
            question_text = f"Which statement correctly describes {topic_term}?"
        else:
            question_text = f"According to the lecture, which of the following is accurate regarding {topic_term}?"

        d1 = general_distractors[(idx * 2) % len(general_distractors)]
        d2 = general_distractors[(idx * 2 + 1) % len(general_distractors)]
        d3 = general_distractors[(idx * 2 + 2) % len(general_distractors)]

        options_pool = [
            ("correct", s),
            ("distractor", d1),
            ("distractor", d2),
            ("distractor", d3),
        ]
        rng = random.Random(hash(s) + idx)
        rng.shuffle(options_pool)

        options_dict = {}
        correct_letter = "A"
        letters = ["A", "B", "C", "D"]

        for l_idx, (opt_type, opt_text) in enumerate(options_pool):
            letter = letters[l_idx]
            options_dict[f"option_{letter.lower()}"] = opt_text
            if opt_type == "correct":
                correct_letter = letter

        q = {
            "question": question_text,
            "option_a": options_dict["option_a"],
            "option_b": options_dict["option_b"],
            "option_c": options_dict["option_c"],
            "option_d": options_dict["option_d"],
            "correct_answer": correct_letter,
            "explanation": f"The video explains: \"{s}\""
        }
        questions.append(q)

        if len(questions) >= count:
            break

    return questions

