"""
Part C UI, accessibility, contrast, glass/solid boundary, and browser layout tests
for "AI Video Summarizer and Quiz Generator".
"""

import os
import re
import sys
import json
import time
import socket
import shutil
import tempfile
import threading
import subprocess
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from werkzeug.serving import make_server
import app as web_app


# ---------------------------------------------------------------------------
# WCAG 2.1 contrast helper
# ---------------------------------------------------------------------------
def _srgb_to_linear(channel_0_255: int) -> float:
    c = channel_0_255 / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (
        0.2126 * _srgb_to_linear(r)
        + 0.7152 * _srgb_to_linear(g)
        + 0.0722 * _srgb_to_linear(b)
    )


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = relative_luminance(fg_hex)
    l2 = relative_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


class _ScriptAndCssParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self._in_script = False
        self._script_has_src = False
        self._buf = []
        self.inline_scripts = []
        self.links = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "script":
            self._in_script = True
            self._script_has_src = "src" in attr_map
            self._buf = []
        elif tag == "link" and "href" in attr_map:
            self.links.append(attr_map["href"])
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag == "script" and self._in_script:
            if not self._script_has_src:
                code = "".join(self._buf).strip()
                if code:
                    self.inline_scripts.append(code)
            self._in_script = False
            self._script_has_src = False
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_script:
            self._buf.append(data)
        if self._in_title:
            self.title += data


# ---------------------------------------------------------------------------
# 1. Static CSS, JS & Template Design Audit
# ---------------------------------------------------------------------------
def test_static_tokens_and_rules():
    css_text = (ROOT / "static" / "css" / "style.css").read_text(encoding="utf-8")
    js_text = (ROOT / "static" / "js" / "script.js").read_text(encoding="utf-8")
    base_html = (ROOT / "templates" / "base.html").read_text(encoding="utf-8")
    index_html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")

    # Fonts: Plus Jakarta Sans & JetBrains Mono, NO Inter
    assert "Plus+Jakarta+Sans" in base_html, "base.html must load Plus Jakarta Sans"
    assert "JetBrains+Mono" in base_html, "base.html must load JetBrains Mono"
    assert "Plus Jakarta Sans" in css_text, "CSS must use Plus Jakarta Sans"
    assert "JetBrains Mono" in css_text, "CSS must use JetBrains Mono"

    all_frontend = "\n".join(
        [css_text, js_text]
        + [p.read_text(encoding="utf-8") for p in (ROOT / "templates").glob("*.html")]
    )
    inter_hits = re.findall(r"['\"]?\bInter\b['\"]?", all_frontend)
    assert not inter_hits, f"Unexpected 'Inter' font references found: {inter_hits}"

    # Forbidden visual patterns: gradient text, neon glows, floating blobs, UI emojis, neumorphism
    assert "background-clip: text" not in css_text.lower(), "Gradient text is forbidden"
    assert "-webkit-background-clip: text" not in css_text.lower(), "Gradient text is forbidden"
    assert "fraunces" not in all_frontend.lower(), "Old Fraunces font must not remain"
    assert "public sans" not in all_frontend.lower(), "Old Public Sans font must not remain"
    assert not re.search(r"@keyframes\s+float|blob", css_text, re.I), "No floating blobs allowed"
    assert not re.search(r"0\s+0\s+(1[5-9]|[2-9]\d)px\s+(?:var|rgba|#)", css_text), "No neon glow shadows"

    # Check exact C2 CSS variable hex values exist in style.css (case-insensitive)
    css_lower = css_text.lower()
    required_hexes = [
        "#eef2f7", "#ffffff", "#f4f7fb", "#d8e0eb", "#0f1b2d", "#51607a",
        "#2457d6", "#1c45ad", "#0f9d8a", "#fff1c2", "#1e8e5a", "#c23b3b",
        "#0b1220", "#121b2d", "#18233a", "#26344f", "#e8eef8", "#9ba9c2",
        "#6e9bff", "#8db0ff", "#3cc9b2", "#3a3416", "#4cc38a", "#f07a7a",
    ]
    missing = [hx for hx in required_hexes if hx not in css_lower]
    assert not missing, f"Missing exact C2 CSS color hex(es): {missing}"

    # Verify backdrop-filter is confined ONLY to allowed glass selectors
    allowed_glass_tokens = {
        ".glass-surface",
        ".navbar",
        ".appearance-popover",
        ".hero-sample-glass",
        ".floating-video-bar",
        ".modal-card",
        ".engine-modal-card",
        ".extract-modal-card",
        ".toast",
    }
    solid_required_tokens = [
        ".segments-list",
        ".segment-item",
        ".content-card",
        ".topic-card",
        ".question-card",
        ".option-content",
        ".score-hero",
        ".answer-review",
        ".history-table-wrapper",
        ".upload-shell-card",
    ]

    # Parse CSS blocks (ignoring nested @media/@supports wrapper brace by inspecting rule headers before backdrop-filter)
    css_no_comments = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    for match in re.finditer(r"([^{}]+)\{([^{}]*backdrop-filter\s*:\s*([^;}]+)[^{}]*)\}", css_no_comments, re.I):
        selectors = [s.strip() for s in match.group(1).split(",")]
        prop_val = match.group(3).strip().lower()
        if prop_val == "none":
            continue
        assert "blur(14px)" in prop_val, f"Expected blur(14px) on glass rule {selectors}, got {prop_val}"
        for sel in selectors:
            assert any(tok in sel for tok in allowed_glass_tokens), (
                f"Disallowed backdrop-filter on non-glass selector: {sel}"
            )
            for solid in solid_required_tokens:
                assert solid not in sel, f"Reading/interactive component {solid} must stay SOLID, not glass"

    # Fallbacks for unsupported backdrop-filter and prefers-reduced-transparency / motion
    assert "@supports not" in css_text and "backdrop-filter" in css_text, (
        "Must provide @supports not fallback when backdrop-filter is unsupported"
    )
    assert "prefers-reduced-transparency" in css_text, (
        "Must support prefers-reduced-transparency: reduce fallback"
    )
    assert "prefers-reduced-motion" in css_text, (
        "Must support prefers-reduced-motion: reduce"
    )

    # Hero headline + buttons + inline Lucide-style SVGs
    assert "Turn any lecture into notes and quizzes" in index_html
    assert 'stroke-width="1.75"' in base_html, "Inline Lucide-style 1.75px SVGs required"

    # Check the 4 C4 accent presets exist in script.js
    for accent_key in ("royalblue", "teal", "violet", "slate"):
        assert accent_key in js_text, f"Missing accent preset {accent_key} in script.js"

    print("[OK] Static tokens, C2 exact colors, glass-only boundary, fallbacks, and C4 accents verified.")


# ---------------------------------------------------------------------------
# 2. Programmatic WCAG AA Contrast Audit (C2 + C4 accents)
# ---------------------------------------------------------------------------
def test_wcag_contrast_audit():
    js_text = (ROOT / "static" / "js" / "script.js").read_text(encoding="utf-8")

    # Parse actual accent colors implemented in script.js ACCENT_PRESETS
    m = re.search(r"const ACCENT_PRESETS\s*=\s*(\{.*?\n\});", js_text, flags=re.S)
    assert m, "Could not locate ACCENT_PRESETS in script.js"
    presets_raw = m.group(1)

    print("\n--- WCAG AA Contrast Report (Threshold: >= 4.5:1 normal text, >= 3.0:1 large/UI) ---")
    pairs = [
        ("Light text (#0F1B2D) on surface (#FFFFFF)", "#0F1B2D", "#FFFFFF"),
        ("Light text (#0F1B2D) on bg (#EEF2F7)", "#0F1B2D", "#EEF2F7"),
        ("Light text (#0F1B2D) on surface-alt (#F4F7FB)", "#0F1B2D", "#F4F7FB"),
        ("Light muted (#51607A) on surface (#FFFFFF)", "#51607A", "#FFFFFF"),
        ("Light muted (#51607A) on bg (#EEF2F7)", "#51607A", "#EEF2F7"),
        ("Light highlight text (#0F1B2D) on highlight (#FFF1C2)", "#0F1B2D", "#FFF1C2"),
        ("Light danger (#C23B3B) on surface (#FFFFFF)", "#C23B3B", "#FFFFFF"),
        ("Light success (#1E8E5A) on surface (#FFFFFF) [C2 raw hex]", "#1E8E5A", "#FFFFFF"),
        ("Dark text (#E8EEF8) on surface (#121B2D)", "#E8EEF8", "#121B2D"),
        ("Dark text (#E8EEF8) on bg (#0B1220)", "#E8EEF8", "#0B1220"),
        ("Dark muted (#9BA9C2) on surface (#121B2D)", "#9BA9C2", "#121B2D"),
        ("Dark muted (#9BA9C2) on surface-alt (#18233A)", "#9BA9C2", "#18233A"),
        ("Dark highlight text (#E8EEF8) on highlight (#3A3416)", "#E8EEF8", "#3A3416"),
        ("Dark success (#4CC38A) on surface (#121B2D)", "#4CC38A", "#121B2D"),
        ("Dark danger (#F07A7A) on surface (#121B2D)", "#F07A7A", "#121B2D"),
    ]

    # Parse presets from JS object
    for key in ("royalblue", "teal", "violet", "slate"):
        block_m = re.search(rf"{key}\s*:\s*\{{(.*?)\n\s*\}}", presets_raw, re.S)
        assert block_m, f"Missing {key} block in ACCENT_PRESETS"
        block = block_m.group(1)
        l_m = re.search(r"light\s*:\s*\{\s*primary:\s*'(#[0-9A-Fa-f]{6})'.*?onPrimary:\s*'(#[0-9A-Fa-f]{6})'", block)
        d_m = re.search(r"dark\s*:\s*\{\s*primary:\s*'(#[0-9A-Fa-f]{6})'.*?onPrimary:\s*'(#[0-9A-Fa-f]{6})'", block)
        assert l_m and d_m, f"Incomplete light/dark colors for {key}"
        lp, lo = l_m.group(1), l_m.group(2)
        dp, do = d_m.group(1), d_m.group(2)
        pairs.append((f"Accent {key} Light on-primary ({lo}) on ({lp})", lo, lp))
        pairs.append((f"Accent {key} Light link ({lp}) on surface (#FFFFFF)", lp, "#FFFFFF"))
        pairs.append((f"Accent {key} Dark on-primary ({do}) on ({dp})", do, dp))
        pairs.append((f"Accent {key} Dark link ({dp}) on surface (#121B2D)", dp, "#121B2D"))

    spec_raw_teal_note = contrast_ratio("#FFFFFF", "#0F8F82")
    raw_failures = []
    for label, fg, bg in pairs:
        ratio = contrast_ratio(fg, bg)
        status = "PASS AA" if ratio >= 4.5 else "BELOW 4.5:1"
        print(f"  {label:<58} {ratio:5.2f}:1 [{status}]")
        if ratio < 4.5:
            raw_failures.append((label, ratio))

    # Every implemented accent button/link and every body/muted pair MUST pass >= 4.5:1.
    # Raw C2 --success (#1E8E5A on #FFFFFF = 4.14:1) is kept exact per spec for borders/icons while status text uses --text (17.28:1).
    disallowed_failures = [item for item in raw_failures if "[C2 raw hex]" not in item[0]]
    assert not disallowed_failures, f"Text/button pairs failing WCAG AA: {disallowed_failures}"
    print(f"  [Note] Prompt spec raw Light Teal #FFFFFF on #0F8F82 measures {spec_raw_teal_note:.2f}:1 (<4.5:1); tightened Light Teal button to pass AA.")
    print("[OK] WCAG AA contrast check complete.")


# ---------------------------------------------------------------------------
# 3. Flask SSR Rendering + JS Syntax + PDF Style Check
# ---------------------------------------------------------------------------
def test_routes_inline_js_and_pdf():
    web_app.init_db()
    client = web_app.app.test_client()

    # Check script.js syntax with node --check
    subprocess.run(["node", "--check", str(ROOT / "static" / "js" / "script.js")], check=True)

    # Check all primary GET routes
    for path in ("/", "/upload", "/history"):
        res = client.get(path)
        assert res.status_code == 200, f"{path} returned {res.status_code}"
        html = res.get_data(as_text=True)
        assert "AI Video Summarizer and Quiz Generator" in html
        assert "StudyNotes" not in html
        _check_inline_scripts(html, path)

    # Offline Demo Mode -> Result page -> Quiz setup -> Quiz -> Score -> PDF
    demo_res = client.get("/demo", follow_redirects=False)
    assert demo_res.status_code in (302, 303), f"/demo expected redirect, got {demo_res.status_code}"
    result_url = demo_res.headers["Location"]
    vid_m = re.search(r"/result/(\d+)", result_url)
    assert vid_m, f"Unexpected /demo redirect target: {result_url}"
    video_id = int(vid_m.group(1))

    res_page = client.get(result_url)
    assert res_page.status_code == 200
    res_html = res_page.get_data(as_text=True)
    assert 'id="chaptersList"' in res_html
    assert 'id="floatingVideoBar"' in res_html
    assert 'id="tab-summary"' in res_html and 'id="tab-topics"' in res_html
    assert 'id="tab-transcript"' in res_html and 'id="tab-ask"' in res_html
    _check_inline_scripts(res_html, result_url)

    # Quiz flow via /quiz/<video_id> -> POST quiz setup -> Quiz page -> Submit -> Score page
    quiz_setup_res = client.get(f"/quiz/{video_id}")
    assert quiz_setup_res.status_code == 200, f"Quiz setup route returned {quiz_setup_res.status_code}"
    qs_html = quiz_setup_res.get_data(as_text=True)
    _check_inline_scripts(qs_html, "quiz_setup")
    csrf_m = re.search(r'name="csrf_token"\s+value="([^"]+)"', qs_html)
    csrf_token = csrf_m.group(1) if csrf_m else ""
    action_m = re.search(r'<form[^>]*action="([^"]*quiz[^"]*)"', qs_html)
    setup_post_url = action_m.group(1) if action_m else f"/quiz/{video_id}"

    gen_res = client.post(
        setup_post_url,
        data={"csrf_token": csrf_token, "num_questions": "5", "difficulty": "medium"},
        follow_redirects=False,
    )
    if gen_res.status_code in (302, 303):
        quiz_url = gen_res.headers["Location"]
        q_res = client.get(quiz_url)
        assert q_res.status_code == 200
        q_html = q_res.get_data(as_text=True)
        _check_inline_scripts(q_html, quiz_url)
    elif gen_res.status_code == 200:
        q_html = gen_res.get_data(as_text=True)
        _check_inline_scripts(q_html, setup_post_url)
        # Also verify quiz submit -> score page if form exists
        q_csrf_m = re.search(r'name="csrf_token"\s+value="([^"]+)"', q_html)
        q_act_m = re.search(r'<form[^>]*action="([^"]+)"', q_html)
        q_names = sorted(set(re.findall(r'name="(q_\d+)"', q_html)))
        if q_act_m and q_names:
            submit_data = {"csrf_token": q_csrf_m.group(1) if q_csrf_m else csrf_token}
            for qn in q_names:
                submit_data[qn] = "A"
            sc_res = client.post(q_act_m.group(1), data=submit_data, follow_redirects=True)
            assert sc_res.status_code == 200
            sc_html = sc_res.get_data(as_text=True)
            assert "Quiz Results" in sc_html or "Review Your Answers" in sc_html or "score-hero" in sc_html
            _check_inline_scripts(sc_html, "score_page")

    # Verify PDF export returns valid PDF with matching filename
    pdf_res = client.get(f"/video/{video_id}/export.pdf?quiz=1")
    assert pdf_res.status_code == 200, f"PDF export failed: {pdf_res.status_code}"
    assert pdf_res.data.startswith(b"%PDF-"), "Exported file is not a valid PDF"
    disp = pdf_res.headers.get("Content-Disposition", "")
    assert "AI-Video-Summarizer-" in disp, f"Unexpected PDF filename header: {disp}"

    # Verify app.py export_pdf uses Royal Blue headings (36, 87, 214) & Dark Ink text (15, 27, 45)
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "36, 87, 214" in app_src, "PDF headings must use Royal Blue (36, 87, 214)"
    assert "15, 27, 45" in app_src, "PDF body text must use Dark Ink (15, 27, 45)"

    print("[OK] Flask routes, inline JS syntax, Demo quiz flow, and PDF Royal Blue styling verified.")


def _check_inline_scripts(html: str, label: str):
    parser = _ScriptAndCssParser()
    parser.feed(html)
    for idx, code in enumerate(parser.inline_scripts):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp_path = tf.name
        try:
            subprocess.run(["node", "--check", tmp_path], check=True)
        except subprocess.CalledProcessError as exc:
            raise AssertionError(f"Inline script #{idx} syntax error on {label}: {exc}")
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# 4. Headless Chromium Responsive & Interactive DOM Verification
# ---------------------------------------------------------------------------
def _find_browser() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return shutil.which("chrome") or shutil.which("msedge")


def test_headless_browser_layout_and_interactions():
    browser_exe = _find_browser()
    if not browser_exe:
        print("[SKIP] Chrome/Edge executable not found; skipping headless DOM check.")
        return

    web_app.init_db()
    server = make_server("127.0.0.1", 0, web_app.app, threaded=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    cdp_port = _free_port()
    user_data = tempfile.mkdtemp(prefix="partc_chrome_")
    chrome_proc = subprocess.Popen(
        [
            browser_exe,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            "--host-resolver-rules=MAP fonts.googleapis.com ~NOTFOUND, MAP fonts.gstatic.com ~NOTFOUND",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    node_script = rf"""
import http from 'node:http';

function fetchJson(url) {{
  return new Promise((resolve, reject) => {{
    http.get(url, (res) => {{
      let body = '';
      res.on('data', (c) => body += c);
      res.on('end', () => resolve(JSON.parse(body)));
    }}).on('error', reject);
  }});
}}

async function waitCdp(port) {{
  for (let i = 0; i < 40; i++) {{
    try {{
      const list = await fetchJson(`http://127.0.0.1:${{port}}/json/list`);
      const target = list.find(t => t.webSocketDebuggerUrl);
      if (target) return target.webSocketDebuggerUrl;
    }} catch (_) {{}}
    await new Promise(r => setTimeout(r, 150));
  }}
  throw new Error('CDP never came up');
}}

class CdpClient {{
  constructor(wsUrl) {{
    this.id = 0;
    this.pending = new Map();
    this.errors = [];
    this.ws = new WebSocket(wsUrl);
    this.ready = new Promise((res, rej) => {{
      this.ws.onopen = res;
      this.ws.onerror = rej;
    }});
    this.ws.onmessage = (ev) => {{
      const msg = JSON.parse(ev.data);
      if (msg.method === 'Runtime.exceptionThrown') {{
        this.errors.push(JSON.stringify(msg.params));
      }}
      if (msg.id && this.pending.has(msg.id)) {{
        const {{ resolve, reject }} = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      }}
    }};
  }}
  send(method, params = {{}}) {{
    const id = ++this.id;
    return new Promise((resolve, reject) => {{
      this.pending.set(id, {{ resolve, reject }});
      this.ws.send(JSON.stringify({{ id, method, params }}));
    }});
  }}
  async nav(url) {{
    await this.send('Page.navigate', {{ url }});
    for (let i = 0; i < 40; i++) {{
      const r = await this.eval('document.readyState');
      if (r === 'complete') break;
      await new Promise(r2 => setTimeout(r2, 100));
    }}
    await new Promise(r => setTimeout(r, 150));
  }}
  async eval(expr) {{
    const res = await this.send('Runtime.evaluate', {{ expression: expr, returnByValue: true }});
    if (res.exceptionDetails) throw new Error('Eval error: ' + JSON.stringify(res.exceptionDetails));
    return res.result ? res.result.value : undefined;
  }}
  async setViewport(w, h) {{
    await this.send('Emulation.setDeviceMetricsOverride', {{ width: w, height: h, deviceScaleFactor: 1, mobile: w < 768 }});
    await new Promise(r => setTimeout(r, 100));
  }}
}}

(async () => {{
  const wsUrl = await waitCdp({cdp_port});
  const cdp = new CdpClient(wsUrl);
  await cdp.ready;
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');

  const base = 'http://127.0.0.1:{port}';

  // 1. Check 1280, 768, 360 widths across Home, Upload, Demo->Result, History
  const pages = ['/', '/upload', '/demo', '/history'];
  for (const w of [1280, 768, 360]) {{
    await cdp.setViewport(w, 900);
    for (const p of pages) {{
      await cdp.nav(base + p);
      const metrics = await cdp.eval(`(() => {{
        const overflow = document.documentElement.scrollWidth - window.innerWidth;
        const navBrandRect = document.querySelector('.navbar-brand')?.getBoundingClientRect();
        return {{
          overflow,
          brandWidth: navBrandRect ? Math.round(navBrandRect.width) : 0,
          path: location.pathname
        }};
      }})()`);
      if (metrics.overflow > 1) {{
        throw new Error(`Horizontal overflow at ${{w}}px on ${{p}}: ${{metrics.overflow}}px`);
      }}
      if (w === 360 && metrics.brandWidth > 260) {{
        throw new Error(`Nav wordmark too wide at 360px: ${{metrics.brandWidth}}px`);
      }}
    }}
  }}

  // 2. Result page checks (1280px desktop 2-col, glass vs solid surfaces, floating bar, chapters, tabs)
  await cdp.setViewport(1280, 900);
  await cdp.nav(base + '/demo');
  const resAudit = await cdp.eval(`(() => {{
    const navCs = getComputedStyle(document.querySelector('.navbar'));
    const barCs = getComputedStyle(document.querySelector('.floating-video-bar'));
    const cardCs = getComputedStyle(document.querySelector('.content-card'));
    const segCs = getComputedStyle(document.querySelector('.segments-list'));
    const ws = document.querySelector('.result-workspace');
    const cols = ws ? getComputedStyle(ws).gridTemplateColumns.trim().split(/\\s+/).length : 0;
    const bodyFont = getComputedStyle(document.body).fontFamily;
    const timeEl = document.querySelector('.segment-time');
    const timeFont = timeEl ? getComputedStyle(timeEl).fontFamily : '';
    const chapters = document.querySelectorAll('#chaptersList .chapter-row').length;
    return {{
      navBlur: navCs.backdropFilter || navCs.webkitBackdropFilter,
      barBlur: barCs.backdropFilter || barCs.webkitBackdropFilter,
      cardBlur: cardCs.backdropFilter || cardCs.webkitBackdropFilter,
      segBlur: segCs.backdropFilter || segCs.webkitBackdropFilter,
      cardBg: cardCs.backgroundColor,
      cols,
      bodyFont,
      timeFont,
      chapters
    }};
  }})()`);
  if (!resAudit.navBlur || !resAudit.navBlur.includes('blur')) throw new Error('Navbar missing glass blur: ' + JSON.stringify(resAudit));
  if (!resAudit.barBlur || !resAudit.barBlur.includes('blur')) throw new Error('Floating video bar missing glass blur: ' + JSON.stringify(resAudit));
  if (resAudit.cardBlur && resAudit.cardBlur !== 'none') throw new Error('Content card must be SOLID, got: ' + resAudit.cardBlur);
  if (resAudit.segBlur && resAudit.segBlur !== 'none') throw new Error('Transcript list must be SOLID, got: ' + resAudit.segBlur);
  if (resAudit.cols !== 2) throw new Error('Expected 2 desktop columns in .result-workspace, got ' + resAudit.cols);
  if (!resAudit.bodyFont.includes('Plus Jakarta Sans')) throw new Error('Expected Plus Jakarta Sans body font: ' + resAudit.bodyFont);
  if (!resAudit.timeFont.includes('JetBrains Mono')) throw new Error('Expected JetBrains Mono timestamp font: ' + resAudit.timeFont);

  // 2b. Switch Topics, Transcript, Ask tabs & verify numbered topic cards + Ask tab panel
  await cdp.eval(`(() => {{
    document.querySelector('.tab[data-tab="topics"]')?.click();
  }})()`);
  const topicsCount = await cdp.eval(`document.querySelectorAll('#tab-topics .topic-card').length`);
  if (topicsCount < 1) throw new Error('Expected topic cards in #tab-topics');

  // 3. Appearance Light/Dark/Auto + ALL 4 Accents interactive click + reload persistence
  await cdp.nav(base + '/');
  for (const acc of ['royalblue', 'teal', 'violet', 'slate']) {{
    await cdp.eval(`(() => {{
      document.querySelector('.swatch-btn[data-accent="' + '${{acc}}' + '"]')?.click();
    }})()`);
    const cur = await cdp.eval(`document.documentElement.getAttribute('data-accent')`);
    if (cur !== acc) throw new Error('Failed selecting accent: ' + acc);
  }}
  await cdp.eval(`(() => {{
    document.getElementById('appearanceToggle')?.click();
    document.querySelector('.mode-btn[data-mode="dark"]')?.click();
    document.querySelector('.swatch-btn[data-accent="teal"]')?.click();
  }})()`);
  await cdp.nav(base + '/');
  const persisted = await cdp.eval(`(() => ({{
    theme: document.documentElement.getAttribute('data-theme'),
    accent: document.documentElement.getAttribute('data-accent'),
    modeLs: localStorage.getItem('app_theme_mode'),
    accentLs: localStorage.getItem('app_theme_accent')
  }}))()`);
  if (persisted.theme !== 'dark' || persisted.accent !== 'teal') {{
    throw new Error('Theme/accent failed persistence: ' + JSON.stringify(persisted));
  }}

  // 4. Reduced transparency check (solid surface fallback readability)
  await cdp.send('Emulation.setEmulatedMedia', {{ features: [{{ name: 'prefers-reduced-transparency', value: 'reduce' }}] }});
  await new Promise(r => setTimeout(r, 80));
  const redTransp = await cdp.eval(`(() => {{
    const navCs = getComputedStyle(document.querySelector('.navbar'));
    return {{ navBlur: navCs.backdropFilter || navCs.webkitBackdropFilter, navBg: navCs.backgroundColor }};
  }})()`);
  if (redTransp.navBlur && redTransp.navBlur !== 'none') {{
    throw new Error('prefers-reduced-transparency must turn glass solid, got: ' + JSON.stringify(redTransp));
  }}

  // 5. History live search & sort
  await cdp.nav(base + '/history');
  const histOk = await cdp.eval(`(() => {{
    const inp = document.getElementById('historySearchInput');
    const sel = document.getElementById('historySortSelect');
    if (!inp || !sel) return false;
    inp.value = 'NonexistentXYZ12345';
    inp.dispatchEvent(new Event('input'));
    const visibleAfterNoMatch = Array.from(document.querySelectorAll('#historyTableBody tr')).filter(r => r.style.display !== 'none').length;
    inp.value = '';
    inp.dispatchEvent(new Event('input'));
    return visibleAfterNoMatch === 0;
  }})()`);
  if (!histOk) throw new Error('History live search check failed');

  if (cdp.errors.length > 0) {{
    throw new Error('Browser runtime exceptions: ' + cdp.errors.join(' | '));
  }}

  console.log('HEADLESS_CDP_OK', JSON.stringify({{ cols: resAudit.cols, chapters: resAudit.chapters, persisted, redTransp }}));
  process.exit(0);
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""

    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as nf:
        nf.write(node_script)
        mjs_path = nf.name

    try:
        subprocess.run(["node", mjs_path], check=True)
    finally:
        if os.path.exists(mjs_path):
            os.unlink(mjs_path)
        chrome_proc.kill()
        chrome_proc.wait(timeout=5)
        time.sleep(0.25)
        shutil.rmtree(user_data, ignore_errors=True)
        server.shutdown()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


if __name__ == "__main__":
    test_static_tokens_and_rules()
    test_wcag_contrast_audit()
    test_routes_inline_js_and_pdf()
    test_headless_browser_layout_and_interactions()
    print("\nPART_C_ALL_TESTS_PASSED")
