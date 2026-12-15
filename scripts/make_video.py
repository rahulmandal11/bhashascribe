"""Record the narrated demo video of BhashaScribe from the running app.

Playwright drives the real web app in Microsoft Edge while a recording of a Hindi
speaker is fed in as the microphone. Narration uses Microsoft's neural voice "Ryan"
(British English, via edge-tts), captions sit in a band under the picture, and ffmpeg
(bundled by imageio-ffmpeg) puts it together.

Before running, start the backend (`make dev`) and serve a production build of the web
app on port 3000 (`npm run build && npm start` in frontend/). Then:

    uv run --no-project --with-requirements scripts/requirements-video.txt \
        python scripts/make_video.py

Output: data/video/bhashascribe-demo.mp4 and .srt, plus docs/media/VIDEO_SCRIPT.md.
"""

# ruff: noqa: E501  (narration sentences read better unbroken)
from __future__ import annotations

import asyncio
import hashlib
import shutil
import subprocess
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import edge_tts
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import BrowserContext, Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "video"
APP = "http://localhost:3000"
API = "http://localhost:7860"
VOICE = "en-GB-RyanNeural"
SAMPLE_RATE = 24000
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# The page is recorded at 1600x900 and framed in a 1920x1080 video, with the captions
# in their own band below it so they never cover the app.
PAGE_W, PAGE_H = 1600, 900
FRAME_W, FRAME_H = 1920, 1080
VIEW_W, VIEW_H = 1280, 720  # the browser viewport, in CSS pixels
PHONE = (390, 844)
FPS = 30
SLATE = (38, 53, 60)
CREAM = (252, 248, 239)
TERRACOTTA = (232, 140, 110)
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/seguisb.ttf"

# The live demo's "speaker": two FLEURS test sentences with a pause between them that
# leaves room for the narration. Offsets are seconds from when the microphone opens.
LIVE_LEAD, LIVE_GAP = 3.5, 12.0


@dataclass
class Beat:
    """One caption, spoken unless silent, and the action shown meanwhile."""

    text: str
    action: Callable[[Page], None] | None = None
    say: str | None = None  # pronunciation override
    silent: bool = False  # caption only; the action decides how long it lasts
    pause: float = 0.4


@dataclass
class Scene:
    name: str
    chapter: str
    beats: list[Beat]
    start: Callable[[Page], None] | None = None
    phone: bool = False
    offsets: list[float] = field(default_factory=list)
    begin: float = 0.0
    end: float = 0.0


# --------------------------------------------------------------------------- timeline

T0 = [0.0]  # monotonic time at which the main recording started
MARKS: dict[str, float] = {}


def now() -> float:
    return time.monotonic() - T0[0]


def wait_until(page: Page, t: float) -> None:
    remaining = t - now()
    if remaining > 0:
        page.wait_for_timeout(remaining * 1000)


# --------------------------------------------------------------------------- pointer

CURSOR_JS = """
(() => {
  const install = () => {
    if (document.getElementById('__cursor')) return;
    const c = document.createElement('div');
    c.id = '__cursor';
    c.innerHTML = '<svg width="28" height="28" viewBox="0 0 24 24"><path d="M5 2.5l13.5 8.2-6.2 1.4-3.1 6.4z" fill="#26353c" stroke="#fcf8ef" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    Object.assign(c.style, {position: 'fixed', left: '0', top: '0', zIndex: '2147483647',
      pointerEvents: 'none', transform: 'translate(-100px,-100px)'});
    document.documentElement.appendChild(c);
    addEventListener('mousemove', e => {
      c.style.transform = `translate(${e.clientX - 5}px, ${e.clientY - 3}px)`; }, true);
    addEventListener('mousedown', e => {
      const r = document.createElement('div');
      Object.assign(r.style, {position: 'fixed', left: (e.clientX - 18) + 'px', top: (e.clientY - 18) + 'px',
        width: '36px', height: '36px', borderRadius: '50%', border: '3px solid #cf5b3d',
        zIndex: '2147483646', pointerEvents: 'none', transition: 'all .45s ease-out', opacity: '1'});
      document.documentElement.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(1.8)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 500);
    }, true);
  };
  if (document.readyState === 'loading') addEventListener('DOMContentLoaded', install); else install();
})();
"""

# Play, pause and seek events of the file player, so its sound can be put back in the video.
MEDIA_JS = """
(() => {
  window.__media = window.__media || [];
  for (const type of ['playing', 'pause', 'seeking', 'seeked', 'ended']) {
    document.addEventListener(type, e => {
      if (e.target instanceof HTMLMediaElement)
        window.__media.push({type, t: performance.now() + performance.timeOrigin,
                             at: e.target.currentTime, paused: e.target.paused});
    }, true);
  }
})();
"""

THEME_JS = "if (!localStorage.getItem('theme')) localStorage.setItem('theme', 'light');"

_pos = [VIEW_W / 2, VIEW_H / 2]


def glide(page: Page, x: float, y: float, steps: int = 26) -> None:
    page.mouse.move(x, y, steps=steps)
    _pos[0], _pos[1] = x, y


def centre(locator: Locator) -> tuple[float, float]:
    box = locator.bounding_box()
    assert box is not None, locator
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def point(page: Page, locator: Locator) -> None:
    locator.scroll_into_view_if_needed()
    glide(page, *centre(locator))


def click(page: Page, locator: Locator) -> None:
    point(page, locator)
    page.wait_for_timeout(180)
    page.mouse.click(*centre(locator))


def scroll_to(page: Page, target: Locator | int, offset: int = 80) -> None:
    if isinstance(target, int):
        y = target
    else:
        y = page.evaluate("([el, off]) => el.getBoundingClientRect().top + scrollY - off",
                          [target.element_handle(), offset])  # fmt: skip
    page.evaluate("y => scrollTo({top: Math.max(0, y), behavior: 'smooth'})", y)
    page.wait_for_timeout(1000)


def nav(page: Page, name: str) -> None:
    click(page, page.get_by_role("navigation", name="Main").get_by_role("link", name=name))
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(400)


def button(page: Page, name: str, exact: bool = True) -> Locator:
    return page.get_by_role("button", name=name, exact=exact).first


# --------------------------------------------------------------------------- slides

SLIDE_HEAD = """
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght,SOFT@9..144,400..700,50&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono&display=swap" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; }
  html { zoom: 0.8; }  /* laid out at 1600x900, shown in the 1280x720 viewport */
  body { width: 1600px; height: 900px; overflow: hidden; background: #f5ecda; color: #26353c;
         font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; padding: 70px 90px; }
  h1, h2 { font-family: Fraunces, Georgia, serif; font-weight: 600; letter-spacing: -.01em; }
  h1 { font-size: 104px; color: #b9482c; }
  h2 { font-size: 58px; color: #b9482c; }
  .sub { font-size: 30px; margin-top: 14px; max-width: 1200px; line-height: 1.35; }
  .chips { display: flex; gap: 14px; margin-top: 44px; }
  .chip { background: #fcf8ef; border: 2px solid #e5d6bb; border-radius: 999px; padding: 12px 26px;
          font-size: 26px; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 26px; margin-top: 52px; }
  .card { background: #fcf8ef; border-radius: 22px; padding: 30px 28px; border-top: 10px solid #cf5b3d;
          transition: all .5s ease; min-height: 470px; }
  .card:nth-child(2) { border-top-color: #6e9e92; } .card:nth-child(3) { border-top-color: #e2b058; }
  .card:nth-child(4) { border-top-color: #26353c; }
  .k { font-size: 19px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: #6b5a45; }
  .t { font-family: Fraunces, Georgia, serif; font-size: 36px; font-weight: 600; margin-top: 8px; }
  .d { font-size: 22px; line-height: 1.45; margin-top: 16px; color: #3c4a50; }
  .dim { opacity: .2; transform: translateY(10px); } .on { opacity: 1; transform: none; }
  .now { box-shadow: 0 22px 44px -18px rgba(38,53,60,.45); }
  .stats { display: flex; gap: 26px; margin-top: 50px; }
  .stat { background: #fcf8ef; border-radius: 22px; padding: 26px 32px; flex: 1; }
  .num { font-family: Fraunces, Georgia, serif; font-size: 70px; font-weight: 600; color: #b9482c; }
  pre { font-family: 'IBM Plex Mono', monospace; font-size: 27px; background: #26353c; color: #f5ecda;
        border-radius: 20px; padding: 28px 34px; margin-top: 40px; line-height: 1.6; }
</style>
<script>
  function reveal(n) {
    document.querySelectorAll('[data-step]').forEach(el => {
      const s = +el.dataset.step;
      el.classList.toggle('dim', s > n); el.classList.toggle('on', s <= n); el.classList.toggle('now', s === n);
    });
  }
</script>
"""


def slide(body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'>{SLIDE_HEAD}</head><body>{body}</body></html>"


INTRO = slide("""
<div style="height:100%;display:flex;flex-direction:column;justify-content:center">
  <h1>BhashaScribe</h1>
  <div class="sub">Live and file speech recognition for five Indian languages, with English translation.</div>
  <div class="chips">
    <span class="chip">हिन्दी Hindi</span><span class="chip">বাংলা Bengali</span><span class="chip">मराठी Marathi</span>
    <span class="chip">ગુજરાતી Gujarati</span><span class="chip">தமிழ் Tamil</span>
  </div>
  <div class="stats">
    <div class="stat"><div class="num">40%</div><div class="d">word error rate on FLEURS</div></div>
    <div class="stat"><div class="num">90%</div><div class="d">original Whisper small</div></div>
    <div class="stat"><div class="num">58%</div><div class="d">Whisper large-v3, ten times larger</div></div>
  </div>
</div>""")

HOW = slide("""
<h2>How it works</h2>
<div class="grid">
  <div class="card dim" data-step="1"><div class="k">Training</div><div class="t">Whisper small + LoRA</div>
    <div class="d">About 18 hours per language from FLEURS and Kathbath. Noise, phone-line and low-bitrate
    audio mixed in. Trained on a free Kaggle T4.</div></div>
  <div class="card dim" data-step="2"><div class="k">Model</div><div class="t">CTranslate2, 8-bit</div>
    <div class="d">Adapter merged and converted: 238 MB, fast enough for a CPU. Also translates to
    English.</div></div>
  <div class="card dim" data-step="3"><div class="k">Backend</div><div class="t">FastAPI</div>
    <div class="d">REST for files, WebSocket for live audio. Silero VAD finds sentence ends; partials are
    re-decoded about once a second.</div></div>
  <div class="card dim" data-step="4"><div class="k">Web app</div><div class="t">Next.js</div>
    <div class="d">React, TypeScript and Tailwind. Audio captured in an AudioWorklet; history kept in the
    browser.</div></div>
</div>""")

OUTRO = slide("""
<div style="height:100%;display:flex;flex-direction:column;justify-content:center">
  <h2>Run it yourself</h2>
  <div class="sub">Code, training notebook and every evaluation result are in the repository.</div>
  <pre>make setup &amp;&amp; make dev        <span style="color:#9fb8b1"># backend   localhost:7860</span>
cd frontend &amp;&amp; npm install &amp;&amp; npm run dev   <span style="color:#9fb8b1"># app  localhost:3000</span></pre>
  <div class="sub" style="margin-top:34px;font-size:26px;color:#6b5a45">github.com/rahulmandal11/bhashascribe</div>
</div>""")


def show_slide(html: str) -> Callable[[Page], None]:
    def start(page: Page) -> None:
        page.set_content(html, wait_until="networkidle")
        page.wait_for_timeout(500)

    return start


def reveal(n: int) -> Callable[[Page], None]:
    return lambda page: page.evaluate(f"reveal({n})")


# --------------------------------------------------------------------------- scenes


def live_start(page: Page) -> None:
    page.goto(APP + "/", wait_until="networkidle")
    page.get_by_role("status").filter(has_text="Server online").first.wait_for(timeout=60000)
    page.wait_for_timeout(600)


def press_start(page: Page) -> None:
    click(page, button(page, "Start"))
    MARKS["mic"] = now() + 0.25  # getUserMedia opens the fake device right after the click
    page.wait_for_timeout(1200)
    scroll_to(page, page.get_by_role("region", name="Live transcription"), 70)


def open_captions(page: Page) -> None:
    click(page, button(page, "Caption mode"))


def close_captions(page: Page) -> None:
    page.wait_for_timeout(2600)
    page.keyboard.press("Escape")


def toggle(label: str) -> Callable[[Page], None]:
    return lambda page: click(page, page.get_by_role("switch", name=label))


def file_results(page: Page) -> None:
    transcript_region(page).wait_for(timeout=120000)
    page.wait_for_timeout(800)


def transcript_region(page: Page) -> Locator:
    return page.get_by_role("region", name="Transcript", exact=True).first


def build_scenes() -> list[Scene]:
    a_end = LIVE_LEAD + LIVE_CLIPS[0]
    b_start = a_end + LIVE_GAP
    b_end = b_start + LIVE_CLIPS[1]

    return [
        Scene(
            "intro",
            "BhashaScribe",
            start=show_slide(INTRO),
            beats=[
                Beat(
                    "This is BhashaScribe, a speech recognition app for five Indian languages: Hindi, Bengali, Marathi, Gujarati and Tamil.",
                    say="This is Bhasha Scribe, a speech recognition app for five Indian languages: Hindi, Bengali, Marathi, Gujarati and Tamil.",
                ),
                Beat(
                    "It's Whisper small, fine-tuned on about eighteen hours of speech per language, and it runs on an ordinary laptop CPU."
                ),
                Beat(
                    "On the FLEURS test set it gets forty percent of words wrong, against ninety for the original model, and fifty-eight for Whisper large-v3.",
                    say="On the Fleurs test set it gets forty percent of words wrong, against ninety for the original model, and fifty-eight for Whisper large v3.",
                ),
                Beat("Let me show you how it works."),
            ],
        ),
        Scene(
            "live",
            "Live transcription",
            start=live_start,
            beats=[
                Beat(
                    "We'll start with live transcription, on the home page.",
                    action=lambda p: point(p, p.get_by_role("heading", name="Live transcription")),
                ),
                Beat(
                    "On the right, you choose the spoken language or leave it on auto-detect, and decide whether you want an English translation.",
                    action=lambda p: (
                        point(p, p.get_by_role("combobox", name="Spoken language")),
                        p.wait_for_timeout(2200),
                        point(p, p.get_by_role("switch", name="Translate to English")),
                    ),
                ),
                Beat(
                    "I'll keep this one to the transcript, and show translation with a file later on.",
                    action=toggle("Translate to English"),
                ),
                Beat(
                    "I'll press Start, and play a recording of a Hindi speaker into the microphone.",
                    action=press_start,
                ),
                Beat(
                    "[A Hindi speaker, from the FLEURS test set]",
                    silent=True,
                    action=lambda p: wait_until(p, MARKS["mic"] + a_end + 2.4),
                ),
                Beat(
                    "Words appear while the speaker is still talking. The grey ones are tentative, and once the speaker pauses, the sentence settles into its final form."
                ),
                Beat("Now caption mode, for a talk or a video call.", action=open_captions),
                Beat(
                    "[The second sentence, in caption mode]",
                    silent=True,
                    action=lambda p: wait_until(p, MARKS["mic"] + b_end + 2.6),
                ),
                Beat(
                    "It fills the screen with large text. Escape closes it.", action=close_captions
                ),
                Beat(
                    "The language was detected on its own, shown here as Hindi.",
                    action=lambda p: point(
                        p,
                        p.get_by_role("region", name="Live transcription")
                        .get_by_text("Hindi")
                        .first,
                    ),
                ),
                Beat(
                    "When I stop, the session is saved to history, and the transcript tools appear.",
                    action=lambda p: (click(p, button(p, "Stop")), p.wait_for_timeout(2500)),
                ),
                Beat(
                    "This switch shows the text in Roman script, for anyone who can't read Devanagari.",
                    action=toggle("Roman script"),
                ),
                Beat(
                    "And this one underlines the words the model was least sure about.",
                    action=lambda p: (
                        toggle("Roman script")(p),
                        p.wait_for_timeout(400),
                        toggle("Highlight unsure words")(p),
                    ),
                ),
                Beat(
                    "Below the transcript, you can say whether it was right, and send a correction if it wasn't.",
                    action=lambda p: (
                        toggle("Highlight unsure words")(p),
                        p.wait_for_timeout(300),
                        point(p, p.get_by_role("button", name="Not accurate")),
                    ),
                ),
            ],
        ),
        Scene(
            "file",
            "File transcription",
            start=lambda p: scroll_to(p, 0),
            beats=[
                Beat("Next, file mode.", action=lambda p: nav(p, "File")),
                Beat(
                    "You can upload audio or video up to five minutes long, record in the browser, or use one of the sample clips.",
                    action=lambda p: (
                        point(p, p.get_by_role("tab", name="Upload")),
                        p.wait_for_timeout(1500),
                        point(p, p.get_by_role("tab", name="Record")),
                        p.wait_for_timeout(1500),
                        click(p, p.get_by_role("tab", name="Try a sample")),
                    ),
                ),
                Beat(
                    "I'll ask for the transcript and the English translation together, and transcribe the Hindi sample.",
                    action=lambda p: (
                        click(p, p.get_by_role("radio", name="Both")),
                        p.wait_for_timeout(1500),
                        click(
                            p,
                            p.locator("li", has_text="Hindi").get_by_role(
                                "button", name="Transcribe"
                            ),
                        ),
                    ),
                ),
                Beat(
                    "The server finds the pauses, transcribes each stretch of speech, and lines every word up with the audio.",
                    action=file_results,
                ),
                Beat(
                    "Here's the result: the Hindi transcript on the left, the English translation on the right, and the waveform above.",
                    action=lambda p: (
                        scroll_to(p, transcript_region(p), 260),
                        point(p, transcript_region(p)),
                    ),
                ),
                Beat(
                    "Press play, and the sentence being spoken is highlighted.",
                    action=lambda p: click(p, button(p, "Play")),
                ),
                Beat(
                    "[The Hindi sample playing]",
                    silent=True,
                    action=lambda p: p.wait_for_timeout(5000),
                ),
                Beat(
                    "Clicking a timestamp jumps straight to that sentence.",
                    action=lambda p: (
                        click(p, p.get_by_role("button", name="Play from").last),
                        p.wait_for_timeout(2500),
                        click(p, button(p, "Pause")),
                    ),
                ),
                Beat(
                    "If a word is wrong, click it and type the correction. Enter saves it, and Escape cancels.",
                    action=lambda p: (
                        click(p, transcript_region(p).locator("p[role=button] span span").nth(2)),
                        p.wait_for_timeout(2600),
                        p.keyboard.press("Escape"),
                    ),
                ),
                Beat(
                    "Then copy the text, or download it as plain text, subtitles or JSON.",
                    say="Then copy the text, or download it as plain text, subtitles, or Jason.",
                    action=lambda p: (
                        click(p, button(p, "Download")),
                        p.wait_for_timeout(2400),
                        p.keyboard.press("Escape"),
                    ),
                ),
            ],
        ),
        Scene(
            "history",
            "History",
            beats=[
                Beat(
                    "Both sessions are now in History. They're kept only in your browser, never on the server.",
                    action=lambda p: nav(p, "History"),
                ),
                Beat(
                    "You can open one again, rename it or delete it, and every tool from before still works.",
                    action=lambda p: (
                        point(p, p.get_by_role("main").get_by_role("link").first),
                        p.wait_for_timeout(1200),
                        click(p, p.get_by_role("main").get_by_role("link").first),
                        p.wait_for_load_state("networkidle"),
                    ),
                ),
            ],
        ),
        Scene(
            "benchmarks",
            "Benchmarks",
            beats=[
                Beat(
                    "The Benchmarks page shows how the model compares with the original Whisper.",
                    action=lambda p: nav(p, "Benchmarks"),
                ),
                Beat(
                    "On FLEURS, the fine-tuned model is ahead in every language, and on average it makes less than half the errors of Whisper small.",
                    say="On Fleurs, the fine-tuned model is ahead in every language, and on average it makes less than half the errors of Whisper small.",
                    action=lambda p: (
                        scroll_to(
                            p, p.get_by_role("heading", name="Word error rate by language"), 60
                        ),
                        glide(p, VIEW_W * 0.55, VIEW_H * 0.6),
                    ),
                ),
                Beat(
                    "These tabs switch to the Kathbath test sets, including speech recorded over phone lines and in noisy rooms.",
                    say="These tabs switch to the Kathbaath test sets, including speech recorded over phone lines and in noisy rooms.",
                    action=lambda p: click(p, p.get_by_role("radio", name="Kathbath noisy")),
                ),
                Beat(
                    "The next chart adds background noise step by step. The model stays well ahead all the way down.",
                    action=lambda p: scroll_to(
                        p, p.get_by_role("heading", name="Accuracy in noise"), 60
                    ),
                ),
                Beat(
                    "It identifies the language correctly ninety-nine percent of the time. The base models often mistake Marathi for Hindi.",
                    action=lambda p: scroll_to(
                        p, p.get_by_role("heading", name="Language identification"), 60
                    ),
                ),
                Beat(
                    "Further down are the live-mode delays, and how many speakers one server can handle, all measured on a laptop CPU.",
                    action=lambda p: scroll_to(p, p.get_by_role("heading", name="Live mode"), 60),
                ),
            ],
        ),
        Scene(
            "interface",
            "Interface",
            beats=[
                Beat(
                    "The whole interface is also available in Hindi.",
                    action=lambda p: (
                        scroll_to(p, 0),
                        click(p, p.get_by_role("radio", name="हिं")),
                        p.wait_for_timeout(2500),
                        nav(p, "लाइव"),
                        p.wait_for_timeout(2500),
                        nav(p, "परिचय"),
                        p.wait_for_timeout(2500),
                    ),
                ),
                Beat(
                    "And there's a dark theme as well.",
                    action=lambda p: (
                        click(p, p.get_by_role("radio", name="EN")),
                        p.wait_for_timeout(1500),
                        click(p, button(p, "Theme")),
                        p.wait_for_timeout(500),
                        click(p, p.get_by_role("menuitemradio", name="Dark")),
                        p.wait_for_timeout(2500),
                    ),
                ),
            ],
        ),
        Scene(
            "phone",
            "On a phone",
            phone=True,
            start=live_start,
            beats=[
                Beat(
                    "It works on a phone too, with the same features in a layout made for a small screen.",
                    action=lambda p: (
                        p.wait_for_timeout(1500),
                        p.mouse.wheel(0, 650),
                        p.wait_for_timeout(1500),
                    ),
                ),
                Beat(
                    "The menu holds the other pages.",
                    action=lambda p: (
                        p.mouse.wheel(0, -650),
                        p.wait_for_timeout(800),
                        click(p, button(p, "Menu")),
                        p.wait_for_timeout(2400),
                        p.keyboard.press("Escape"),
                    ),
                ),
            ],
        ),
        Scene(
            "how",
            "How it works",
            start=show_slide(HOW),
            beats=[
                Beat("So how does it work?"),
                Beat(
                    "The model is Whisper small, fine-tuned with LoRA on a free Kaggle GPU. Background noise, phone-line filtering and low-bitrate audio were mixed into the training data, so it copes with real recordings.",
                    say="The model is Whisper small, fine-tuned with Laura on a free Kaggle GPU. Background noise, phone-line filtering and low-bitrate audio were mixed into the training data, so it copes with real recordings.",
                    action=reveal(1),
                ),
                Beat(
                    "It's converted to CTranslate2 with eight-bit weights, which makes it two hundred and thirty-eight megabytes, and quick enough on a CPU.",
                    say="It's converted to C Translate 2 with eight-bit weights, which makes it two hundred and thirty-eight megabytes, and quick enough on a CPU.",
                    action=reveal(2),
                ),
                Beat(
                    "A FastAPI backend transcribes uploaded files, and streams live audio over a WebSocket, using voice activity detection to tell when a sentence has ended.",
                    say="A Fast A P I backend transcribes uploaded files, and streams live audio over a web socket, using voice activity detection to tell when a sentence has ended.",
                    action=reveal(3),
                ),
                Beat(
                    "And the web app is built with Next.js, React and TypeScript.",
                    say="And the web app is built with Next J S, React and TypeScript.",
                    action=reveal(4),
                ),
            ],
        ),
        Scene(
            "outro",
            "Run it yourself",
            start=show_slide(OUTRO),
            beats=[
                Beat(
                    "The code, the training notebook and every evaluation result are in the repository."
                ),
                Beat(
                    "To run it yourself, start the backend with make dev, and the web app with npm run dev.",
                    say="To run it yourself, start the backend with make dev, and the web app with N P M run dev.",
                ),
                Beat("Thanks for watching."),
            ],
        ),
    ]


# --------------------------------------------------------------------------- audio


def ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *args], check=True)


def to_pcm(src: Path, dst: Path, rate: int = SAMPLE_RATE) -> np.ndarray:
    ffmpeg("-i", str(src), "-ar", str(rate), "-ac", "1", "-c:a", "pcm_s16le", str(dst))
    return read_wav(dst)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(path: Path, data: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.astype(np.int16).tobytes())


def speak(text: str) -> np.ndarray:
    key = hashlib.sha1(f"{VOICE}|{text}".encode()).hexdigest()[:16]
    final = OUT / "tts" / f"{key}.wav"
    if not final.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        raw = final.with_suffix(".mp3")
        for attempt in range(6):
            try:
                asyncio.run(edge_tts.Communicate(text, VOICE).save(str(raw)))
                break
            except Exception:  # the free service rate-limits bursts; back off and retry
                if attempt == 5:
                    raise
                time.sleep(10 * 2**attempt)
        to_pcm(raw, final)
        raw.unlink()
    return read_wav(final)


LIVE_CLIPS: list[float] = []


def live_speech(work: Path) -> tuple[Path, np.ndarray]:
    """The fake microphone file (48 kHz) and the same audio at the video's rate."""
    # Two FLEURS test sentences (CC BY 4.0), kept next to this script.
    clips = Path(__file__).parent / "video-clips"
    parts16 = [
        to_pcm(clips / name, work / f"{name}.wav", 16000).astype(np.float32) / 32767
        for name in ("fleurs-hi-00.mp3", "fleurs-hi-15.mp3")
    ]
    LIVE_CLIPS[:] = [len(p) / 16000 for p in parts16]
    silence = lambda s: np.zeros(int(s * 16000), np.float32)  # noqa: E731
    audio = np.concatenate(
        [silence(LIVE_LEAD), parts16[0], silence(LIVE_GAP), parts16[1], silence(40)]
    )
    # Half volume: FLEURS peaks near full scale, which the app flags as clipping.
    pcm = (np.clip(audio * 0.5, -1, 1) * 32767).astype(np.int16)
    src = work / "speech16k.wav"
    write_wav(src, pcm, 16000)
    mic = work / "microphone.wav"
    ffmpeg("-i", str(src), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(mic))
    return mic, (to_pcm(src, work / "speech24k.wav").astype(np.int32) * 2).clip(
        -32768, 32767
    ).astype(np.int16)


# --------------------------------------------------------------------------- captions and frames


def caption_png(chapter: str, text: str, silent: bool, path: Path) -> None:
    band = FRAME_H - PAGE_H
    font = ImageFont.truetype(FONT, 34)
    bold = ImageFont.truetype(FONT_BOLD, 22)
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if font.getlength(trial) > FRAME_W - 260:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    image = Image.new("RGB", (FRAME_W, band), SLATE)
    draw = ImageDraw.Draw(image)
    top = (band - (30 + len(lines) * 44)) // 2
    draw.text((130, top), chapter.upper(), font=bold, fill=TERRACOTTA)
    for i, text_line in enumerate(lines):
        draw.text((130, top + 32 + i * 44), text_line, font=font,
                  fill=(190, 200, 198) if silent else CREAM)  # fmt: skip
    image.save(path)


def blank_band(chapter: str, path: Path) -> None:
    caption_png(chapter, "", False, path)


def encode(scene: Scene, video: Path, start: float, length: float, audio: np.ndarray,
           durations: list[float], work: Path) -> Path:  # fmt: skip
    wav = work / f"{scene.name}.wav"
    write_wav(wav, audio)
    band = work / f"{scene.name}_band.png"
    blank_band(scene.chapter, band)
    if scene.phone:
        h = PAGE_H - 40
        frame = f"crop={PHONE[0]}:{PHONE[1]}:0:0,scale=-2:{h}:flags=lanczos,pad={FRAME_W}:{PAGE_H}:(ow-iw)/2:20:color=0x{'{:02x}{:02x}{:02x}'.format(*SLATE)}"
    else:
        # Recorded in CSS pixels; scaled up so the interface is legible at 1080p.
        frame = f"crop={VIEW_W}:{VIEW_H}:0:0,scale={PAGE_W}:{PAGE_H}:flags=lanczos"
    inputs = ["-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(video), "-i", str(wav),
              "-loop", "1", "-i", str(band)]  # fmt: skip
    pad = f"pad={FRAME_W}:{FRAME_H}:(ow-iw)/2:0:color=0x{'{:02x}{:02x}{:02x}'.format(*SLATE)}"
    chain = [f"[0:v]fps={FPS},{frame},setpts=PTS-STARTPTS,{pad}[base]",
             "[base][2:v]overlay=0:H-h:shortest=1[v0]"]  # fmt: skip
    last = "v0"
    for i, beat in enumerate(scene.beats):
        png = work / f"{scene.name}_{i}.png"
        caption_png(scene.chapter, beat.text, beat.silent, png)
        inputs += ["-i", str(png)]
        a = scene.offsets[i]
        b = scene.offsets[i + 1] if i + 1 < len(scene.offsets) else length
        b = max(b, a + durations[i])
        chain.append(
            f"[{last}][{i + 3}:v]overlay=0:H-h:enable='between(t,{a:.2f},{b:.2f})'[v{i + 1}]"
        )
        last = f"v{i + 1}"
    out = work / f"{scene.name}.mp4"
    ffmpeg(*inputs, "-filter_complex", ";".join(chain), "-map", f"[{last}]", "-map", "1:a",
           "-t", f"{length:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
           "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "128k", "-ar", "48000", str(out))  # fmt: skip
    return out


# --------------------------------------------------------------------------- recording


def run_beats(page: Page, scene: Scene, clips: list[np.ndarray]) -> None:
    if scene.start:
        scene.start(page)
    scene.begin = now()
    scene.offsets = []
    for beat, clip in zip(scene.beats, clips, strict=True):
        start = now()
        scene.offsets.append(start - scene.begin)
        if beat.action:
            beat.action(page)
        duration = 0.0 if beat.silent else len(clip) / SAMPLE_RATE
        wait_until(page, start + duration + beat.pause)
    page.wait_for_timeout(600)
    scene.end = now()


def media_intervals(page: Page, clock_offset: float) -> list[tuple[float, float, float]]:
    """(start, end, position in the file) for each stretch the file player was audible."""
    events = page.evaluate("window.__media || []")
    out, playing = [], None
    for e in events:
        t = e["t"] / 1000 - clock_offset
        if e["type"] in ("playing", "seeked") and not e["paused"]:
            if playing is None:
                playing = (t, e["at"])
        elif e["type"] in ("pause", "seeking", "ended") and playing is not None:
            out.append((playing[0], t, playing[1]))
            playing = None
    if playing is not None:
        out.append((playing[0], now(), playing[1]))
    return out


def mix(scene: Scene, clips: list[np.ndarray], extra: list[tuple[float, np.ndarray]]) -> np.ndarray:
    length = scene.end - scene.begin
    buffer = np.zeros(int(length * SAMPLE_RATE) + 1, dtype=np.float32)

    def add(at: float, data: np.ndarray, gain: float = 1.0) -> None:
        i = int(at * SAMPLE_RATE)
        if i < 0:
            data, i = data[-i:], 0
        n = min(len(data), len(buffer) - i)
        if n > 0:
            buffer[i : i + n] += data[:n].astype(np.float32) * gain

    for beat, clip, offset in zip(scene.beats, clips, scene.offsets, strict=True):
        if not beat.silent:
            add(offset, clip)
    for at, data in extra:
        # FLEURS recordings are quieter than the narration; bring their peaks up to match.
        peak = float(np.abs(data).max()) if len(data) else 0.0
        add(at - scene.begin, data, min(4.0, 0.7 * 32767 / peak) if peak else 1.0)
    return np.clip(buffer, -32768, 32767).astype(np.int16)


def new_context(playwright, mic: Path, video_dir: Path, phone: bool) -> BrowserContext:
    size = {"width": PHONE[0], "height": PHONE[1]} if phone else {"width": VIEW_W, "height": VIEW_H}
    profile = OUT / ("profile-phone" if phone else "profile")
    shutil.rmtree(profile, ignore_errors=True)
    context = playwright.chromium.launch_persistent_context(
        str(profile), channel="msedge", headless=True, viewport=size, record_video_dir=str(video_dir),
        record_video_size=size, permissions=["microphone"], is_mobile=phone, has_touch=phone,
        args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
              f"--use-file-for-fake-audio-capture={mic}%noloop", "--autoplay-policy=no-user-gesture-required"],
    )  # fmt: skip
    context.add_init_script(CURSOR_JS)
    context.add_init_script(MEDIA_JS)
    context.add_init_script(THEME_JS)
    return context


def main() -> None:
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    work = OUT / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    mic, speech = live_speech(work)
    sample = to_pcm(
        ROOT / "frontend" / "public" / "samples" / "fleurs-hi.mp3", work / "sample-hi.wav"
    )

    scenes = build_scenes()
    if only:
        scenes = [s for s in scenes if s.name in only]
    print("Narration...")
    audio = {
        id(b): (np.zeros(1, np.int16) if b.silent else speak(b.say or b.text))
        for s in scenes
        for b in s.beats
    }

    main_scenes = [s for s in scenes if not s.phone]
    phone_scenes = [s for s in scenes if s.phone]
    takes: dict[str, tuple[Path, list[tuple[float, np.ndarray]]]] = {}
    with sync_playwright() as playwright:
        for group, phone in ((main_scenes, False), (phone_scenes, True)):
            if not group:
                continue
            video_dir = work / ("phone" if phone else "main")
            context = new_context(playwright, mic, video_dir, phone)
            page = context.pages[0] if context.pages else context.new_page()
            T0[0] = time.monotonic()
            page.goto("about:blank")
            before = time.monotonic()
            perf = page.evaluate("performance.now() + performance.timeOrigin") / 1000
            clock_offset = perf - ((before + time.monotonic()) / 2 - T0[0])
            for scene in group:
                print(f"Recording {scene.name}...")
                run_beats(page, scene, [audio[id(b)] for b in scene.beats])
            extra: list[tuple[float, np.ndarray]] = []
            if "mic" in MARKS and not phone:
                extra.append((MARKS["mic"], speech))
            if not phone:
                for a, b, pos in media_intervals(page, clock_offset):
                    i = int(pos * SAMPLE_RATE)
                    extra.append((a, sample[i : i + int((b - a) * SAMPLE_RATE)]))
            video = page.video
            context.close()
            assert video is not None
            for scene in group:
                takes[scene.name] = (Path(video.path()), extra)

    print("Assembling...")
    parts, srt, elapsed = [], [], 0.0
    order = [s for s in build_scenes() if s.name in {x.name for x in scenes}]
    by_name = {s.name: s for s in scenes}
    for template in order:
        scene = by_name[template.name]
        video, extra = takes[scene.name]
        clips = [audio[id(b)] for b in scene.beats]
        durations = [
            0.0 if b.silent else len(c) / SAMPLE_RATE
            for b, c in zip(scene.beats, clips, strict=True)
        ]
        length = scene.end - scene.begin
        # Video time 0 is when the context opened, a moment before T0.
        parts.append(
            encode(scene, video, scene.begin, length, mix(scene, clips, extra), durations, work)
        )
        for beat, start, duration in zip(scene.beats, scene.offsets, durations, strict=True):
            srt.append((elapsed + start, elapsed + start + max(duration, 2.0), beat.text))
        elapsed += length

    listing = work / "parts.txt"
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    final = OUT / "bhashascribe-demo.mp4"
    ffmpeg(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(listing),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(final),
    )
    (OUT / "bhashascribe-demo.srt").write_text(
        "".join(
            f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n\n" for i, (a, b, t) in enumerate(srt, 1)
        ),
        encoding="utf-8",
    )
    script = [
        "# Demo video script",
        "",
        "Narration of `demo.mp4`, recorded by `scripts/make_video.py`.",
        "",
    ]
    for scene in order:
        script += [f"## {scene.chapter}", ""] + [f"- {b.text}" for b in scene.beats] + [""]
    (ROOT / "docs" / "media").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "media" / "VIDEO_SCRIPT.md").write_text(
        "\n".join(script), encoding="utf-8", newline="\n"
    )
    print(f"Done: {final} ({elapsed / 60:.1f} min)")


def srt_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


if __name__ == "__main__":
    main()
