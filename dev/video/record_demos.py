"""Records the live demos of the MarketCast video from the running app (python -m marketcast app, port 8765):
the research dashboard (08_dashboard) and the trader's hub (09_hub), into dev/video/out/clips/<id>.webm.

Edge (through Playwright) is driven like a person would use it, with a visible cursor; frames are captured
continuously and resampled to 25 fps, then encoded with the ffmpeg build that ships with Playwright.

    python dev/video/record_demos.py [08_dashboard] [09_hub] [--source p5-hybrid-F7-s0]
"""
import os
import subprocess
import sys
import time
import wave

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "clips")
FF = os.path.join(HERE, "bin", "ffmpeg-win64.exe")
URL = "http://localhost:8765"
FPS, TAIL = 25, 0.6
os.makedirs(OUT, exist_ok=True)

CURSOR_JS = """
if(!document.getElementById('__cur')){const c=document.createElement('div');c.id='__cur';
c.innerHTML='<svg width="34" height="34" viewBox="0 0 24 24"><path d="M4 2l15 9-7 1.6L8.6 20z" fill="#1e1e22" stroke="#fff" stroke-width="1.6"/></svg>';
Object.assign(c.style,{position:'fixed',left:'760px',top:'420px',zIndex:2147483647,pointerEvents:'none',transition:'none'});
const r=document.createElement('div');r.id='__ring';Object.assign(r.style,{position:'fixed',width:'44px',height:'44px',marginLeft:'-22px',
marginTop:'-22px',borderRadius:'22px',border:'4px solid #0d736b',opacity:0,zIndex:2147483646,pointerEvents:'none'});
document.documentElement.appendChild(r);document.documentElement.appendChild(c)}"""


def norm(jpg):
    """Every frame exactly 1920x1080 (scaled to the width, then cropped or padded at the bottom)."""
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(jpg)).convert("RGB")
    if im.size != (1920, 1080):
        im = im.resize((1920, round(im.height * 1920 / im.width)), Image.BICUBIC)
        canvas = Image.new("RGB", (1920, 1080), "white")
        canvas.paste(im.crop((0, 0, 1920, min(1080, im.height))), (0, 0))
        im = canvas
    out = io.BytesIO()
    im.save(out, "JPEG", quality=90)
    return out.getvalue()


def zoom(pg):
    """The window is 1536x864; frames are scaled up to 1920x1080, which makes the interface 25 % larger on screen."""


def dur(sid):
    w = wave.open(os.path.join(HERE, "out", "audio", sid + ".wav"))
    return w.getnframes() / w.getframerate() + TAIL


class Rec:
    """Collects the page's screencast (frames arrive as the page paints) with their arrival times."""

    def __init__(self, pg, ctx):
        import base64
        self.pg, self.frames, self.t0 = pg, [], time.time()
        self.cx, self.cy = 760, 420
        self.cdp = ctx.new_cdp_session(pg)

        def on_frame(ev):
            self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
            ts = ev.get("metadata", {}).get("timestamp") or time.time()          # when the frame was painted (epoch s)
            self.frames.append((ts - self.t0, ev["data"]))

        self.cdp.on("Page.screencastFrame", on_frame)
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 88, "maxWidth": 1536, "maxHeight": 864,
                                               "everyNthFrame": 1})
        self.pg.wait_for_timeout(300)
        self.frames, self.t0 = self.frames[-1:], time.time()
        if self.frames:
            self.frames = [(0.0, self.frames[0][1])]   # the page as it stood when recording began

    def snap(self):
        self.pg.wait_for_timeout(16)

    def now(self):
        return time.time() - self.t0

    def hold(self, sec):
        self.pg.wait_for_timeout(int(sec * 1000))

    def cursor(self):
        self.pg.evaluate(CURSOR_JS)

    def move(self, x, y, sec=0.7):
        self.cursor()
        x0, y0, t0 = self.cx, self.cy, time.time()
        while True:
            q = min(1.0, (time.time() - t0) / sec)
            e = 1 - (1 - q) ** 3
            self.pg.evaluate(f"(()=>{{const c=document.getElementById('__cur');c.style.left='{x0 + (x - x0) * e}px';c.style.top='{y0 + (y - y0) * e}px'}})()")
            self.snap()
            if q >= 1:
                break
        self.cx, self.cy = x, y

    def ring(self):
        self.pg.evaluate(f"(()=>{{const r=document.getElementById('__ring');r.style.left='{self.cx + 4}px';r.style.top='{self.cy + 4}px';"
                         "r.style.opacity=1;r.style.transition='opacity .5s';setTimeout(()=>r.style.opacity=0,60)})()")

    def to(self, sel, dx=0.5, dy=0.5, sec=0.7):
        b = self.pg.locator(sel).first.bounding_box()
        self.move(b["x"] + b["width"] * dx, b["y"] + b["height"] * dy, sec)
        return b

    def click(self, sel, sec=0.7):
        self.to(sel, sec=sec)
        self.ring()
        self.pg.locator(sel).first.click()

    def scroll(self, dy, sec=1.0):
        t0, start = time.time(), self.pg.evaluate("scrollY")
        while True:
            q = min(1.0, (time.time() - t0) / sec)
            e = q * q * (3 - 2 * q)
            self.pg.evaluate(f"scrollTo(0,{start + dy * e})")
            self.snap()
            if q >= 1:
                break

    def save(self, sid, T):
        import base64
        self.frames = sorted((max(0.0, t), f) for t, f in self.frames)
        self.frames = [(t, norm(base64.b64decode(f)) if isinstance(f, str) else f) for t, f in self.frames]
        mj = os.path.join(HERE, "out", sid + ".mjpg")
        n, j = int(round(T * FPS)), 0
        with open(mj, "wb") as f:
            for i in range(n):
                t = i / FPS
                while j + 1 < len(self.frames) and self.frames[j + 1][0] <= t:
                    j += 1
                f.write(self.frames[j][1])
                if os.environ.get("MC_DEBUG") and i % 50 == 0:
                    open(os.path.join(HERE, "out", f"dbg_{sid}_{i}.jpg"), "wb").write(self.frames[j][1])
        r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", mj,
                            "-c:v", "libvpx-vp9", "-b:v", "6M", "-pix_fmt", "yuv420p", os.path.join(OUT, sid + ".webm")],
                           capture_output=True, text=True)
        os.remove(mj)
        if r.returncode:
            raise SystemExit(r.stderr)
        self.cdp.send("Page.stopScreencast")
        fps = len(self.frames) / max(self.frames[-1][0], 0.1)
        print(f"{sid}: {len(self.frames)} frames received ({fps:.1f}/s while painting) -> {n} output frames, {T:.1f}s", flush=True)


def ready(pg):
    pg.wait_for_selector("#run:enabled", timeout=900000)


def dashboard(b, source):
    T = dur("08_dashboard")
    ctx = b.new_context(viewport={"width": 1536, "height": 864}, device_scale_factor=1)
    pg = ctx.new_page()
    pg.goto(URL)
    ready(pg)
    pg.select_option("#paths", "256")
    ready(pg)
    if source != "B1":                         # warm: the run for this (source, date, paths) must already be cached
        pg.select_option("#source", source)
        ready(pg)
        pg.select_option("#source", "B1")
        ready(pg)
    zoom(pg)
    pg.wait_for_timeout(800)
    r = Rec(pg, ctx)
    r.cursor()
    r.hold(0.8)
    if source != "B1":
        r.to("#source", sec=0.8)
        r.ring()
        r.hold(0.3)
        pg.select_option("#source", source)
    r.hold(0.4)
    r.click("#run", sec=0.7)
    while not pg.is_enabled("#run"):
        r.snap()
    r.hold(1.6)
    r.to("#tiles", 0.62, 0.3, sec=0.8)
    r.hold(0.6)
    r.scroll(420, 1.2)
    r.to("#fan", 0.35, 0.5, sec=0.8)
    pg.mouse.move(r.cx, r.cy)
    for k in range(14):
        x = r.cx + 22
        r.move(x, r.cy, 0.08)
        pg.mouse.move(r.cx, r.cy)
    r.hold(0.4)
    pg.evaluate("scrollTo(0,0)")
    r.click("button[data-tab=market]", sec=0.6)
    r.hold(1.2)
    r.scroll(380, 1.1)
    while r.now() < T:
        r.snap()
    r.save("08_dashboard", T)
    ctx.close()


def hub(b):
    T = dur("09_hub")
    ctx = b.new_context(viewport={"width": 1536, "height": 864}, device_scale_factor=1)
    pg = ctx.new_page()
    pg.goto(URL + "/hub")
    pg.wait_for_timeout(6000)
    zoom(pg)
    r = Rec(pg, ctx)
    r.cursor()
    r.hold(1.2)
    r.move(520, 300, 0.8)
    r.hold(0.8)
    r.move(900, 560, 0.9)
    r.hold(0.6)
    r.scroll(520, 1.6)
    r.move(700, 420, 0.8)
    while r.now() < T:
        r.snap()
    r.save("09_hub", T)
    ctx.close()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src = sys.argv[sys.argv.index("--source") + 1] if "--source" in sys.argv else "B1"
    args = [a for a in args if a != src] or ["08_dashboard", "09_hub"]
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        if "09_hub" in args:
            hub(b)
        if "08_dashboard" in args:
            dashboard(b, src)
        b.close()
