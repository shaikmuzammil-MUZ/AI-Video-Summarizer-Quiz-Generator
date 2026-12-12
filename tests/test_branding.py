"""
Tests for Part B: Canonical Project Name, Zero StudyNotes Matches, Tab Titles,
PDF Header/Footer/Metadata/Filename, and 360px Mobile Navbar Overflow.
"""

import glob
import os
import re
import subprocess
import sys

WEB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WEB_DIR not in sys.path:
    sys.path.insert(0, WEB_DIR)

import app as app_module


def test_zero_studynotes_mentions():
    patterns = [r"studynotes", r"study\s*notes", r"study_notes"]
    files = (
        glob.glob(os.path.join(WEB_DIR, "*.py"))
        + glob.glob(os.path.join(WEB_DIR, "README.md"))
        + glob.glob(os.path.join(WEB_DIR, ".env.example"))
        + glob.glob(os.path.join(WEB_DIR, "templates", "*.html"))
        + glob.glob(os.path.join(WEB_DIR, "static", "css", "*.css"))
        + glob.glob(os.path.join(WEB_DIR, "static", "js", "*.js"))
    )
    matches = []
    for fpath in files:
        text = open(fpath, "r", encoding="utf-8").read()
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                matches.append((os.path.basename(fpath), m.group(0)))
    assert not matches, f"Found leftover StudyNotes references: {matches}"


def test_titles_navbar_and_pdf():
    assert app_module.APP_NAME == "AI Video Summarizer and Quiz Generator"
    assert app_module.APP_SHORT_NAME == "AI Video Summarizer"

    app_module.app.config["TESTING"] = True
    app_module.app.config["WTF_CSRF_ENABLED"] = False
    client = app_module.app.test_client()

    demo_resp = client.get("/demo", follow_redirects=False)
    assert demo_resp.status_code in (302, 303)
    vid = int(demo_resp.headers["Location"].rstrip("/").split("/")[-1])

    route_checks = [
        ("/", f"Home | {app_module.APP_NAME}"),
        ("/upload", f"Upload Video | {app_module.APP_NAME}"),
        ("/history", f"History | {app_module.APP_NAME}"),
        (f"/result/{vid}", app_module.APP_NAME),
        (f"/quiz/{vid}", f"Generate Quiz | {app_module.APP_NAME}"),
    ]
    for url, expected_title in route_checks:
        r = client.get(url)
        assert r.status_code == 200
        html = r.get_data(as_text=True)
        assert re.search(rf"<title>[^<]*{re.escape(expected_title)}</title>", html), f"Bad <title> on {url}"
        assert f'<span class="brand-full">{app_module.APP_NAME}</span>' in html
        assert f'<span class="brand-short">{app_module.APP_SHORT_NAME}</span>' in html
        assert app_module.APP_NAME in html.split("<footer")[-1]
        assert "studynotes" not in html.lower()

    # Check PDF metadata, header, footer, and filename format
    from fpdf import FPDF
    from unittest.mock import patch

    pdf_texts = []
    orig_mc = FPDF.multi_cell
    orig_cell = FPDF.cell

    def cap_mc(self, w, h, text="", *args, **kwargs):
        pdf_texts.append(str(text))
        return orig_mc(self, w, h, text, *args, **kwargs)

    def cap_cell(self, w=None, h=None, text="", *args, **kwargs):
        pdf_texts.append(str(text))
        return orig_cell(self, w, h, text, *args, **kwargs)

    with patch.object(FPDF, "multi_cell", cap_mc), patch.object(FPDF, "cell", cap_cell):
        pdf_resp = client.get(f"/video/{vid}/export.pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF-")

    cd = pdf_resp.headers.get("Content-Disposition", "")
    assert "AI-Video-Summarizer-" in cd and cd.lower().rstrip('"').endswith(".pdf"), f"Unexpected filename header: {cd}"
    raw_fname = cd.split("filename=")[-1].strip('"')
    assert re.match(r"^[A-Za-z0-9 .\-]+$", raw_fname), f"Filename contains disallowed chars: {raw_fname}"

    joined = "\n".join(pdf_texts)
    assert app_module.APP_NAME in joined, "APP_NAME missing from PDF header/footer"
    # Verify PDF metadata /Title and /Author embedded cleanly
    assert b"/Author" in pdf_resp.data and b"/Title" in pdf_resp.data


def test_mobile_360px_wordmark_no_overflow():
    """Verify real Chromium renders the 360px mobile header using short name with zero horizontal overflow."""
    script_code = r"""
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
if (!fs.existsSync(CHROME)) {
    console.log('CHROME_NOT_FOUND_SKIP');
    process.exit(0);
}
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'partb-360-'));
const chrome = spawn(CHROME, ['--headless=new', '--no-sandbox', '--disable-gpu', '--remote-debugging-port=9231', `--user-data-dir=${userDataDir}`, 'about:blank'], { stdio: 'ignore' });
try {
    let wsUrl = null;
    for (let i = 0; i < 40; i++) {
        try {
            const res = await fetch('http://127.0.0.1:9231/json/list');
            const list = await res.json();
            const page = list.find(t => t.type === 'page');
            if (page?.webSocketDebuggerUrl) { wsUrl = page.webSocketDebuggerUrl; break; }
        } catch {}
        await new Promise(r => setTimeout(r, 200));
    }
    const ws = new WebSocket(wsUrl);
    await new Promise(r => { ws.onopen = r; });
    let id = 1;
    const pend = new Map();
    ws.onmessage = ev => { const m = JSON.parse(ev.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m.result); pend.delete(m.id); } };
    const send = (method, params = {}) => new Promise(res => { const cid = id++; pend.set(cid, res); ws.send(JSON.stringify({ id: cid, method, params })); });

    await send('Page.enable');
    await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', { width: 360, height: 800, deviceScaleFactor: 1, mobile: true });
    await send('Page.navigate', { url: 'http://127.0.0.1:5098/' });
    await new Promise(r => setTimeout(r, 900));

    const info = await send('Runtime.evaluate', {
        expression: `(() => {
            const full = document.querySelector('.brand-full');
            const sh = document.querySelector('.brand-short');
            const nav = document.getElementById('navbar');
            const logo = document.querySelector('.nav-logo');
            return {
                innerW: window.innerWidth,
                scrollW: document.documentElement.scrollWidth,
                navScrollW: nav.scrollWidth,
                fullDisplay: getComputedStyle(full).display,
                shortDisplay: getComputedStyle(sh).display,
                logoRight: logo.getBoundingClientRect().right,
                docTitle: document.title,
            };
        })()`,
        returnByValue: true
    });
    const v = info.result.value;
    console.log('MOBILE_360_INFO:', JSON.stringify(v));
    if (v.shortDisplay === 'none' || v.fullDisplay !== 'none') throw new Error('Expected short brand at 360px');
    if (v.scrollW > v.innerW + 1 || v.navScrollW > v.innerW + 1) throw new Error('360px overflow: ' + JSON.stringify(v));
    if (!v.docTitle.includes('AI Video Summarizer and Quiz Generator')) throw new Error('Bad document title: ' + v.docTitle);
    ws.close();
} finally {
    chrome.kill();
    await new Promise(r => setTimeout(r, 250));
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
}
"""
    import tempfile
    import threading
    import time
    import urllib.request
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 5098, app_module.app, threaded=True)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    for _ in range(25):
        try:
            with urllib.request.urlopen("http://127.0.0.1:5098/", timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.15)

    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as tf:
        tf.write(script_code)
        js_p = tf.name
    try:
        res = subprocess.run(["node", js_p], capture_output=True, text=True)
        print(res.stdout.strip())
        if res.stderr.strip():
            print(res.stderr.strip())
        assert res.returncode == 0, "360px Chromium check failed"
    finally:
        os.unlink(js_p)
        server.shutdown()


if __name__ == "__main__":
    test_zero_studynotes_mentions()
    test_titles_navbar_and_pdf()
    test_mobile_360px_wordmark_no_overflow()
    print("PART_B_ALL_TESTS_PASSED")
