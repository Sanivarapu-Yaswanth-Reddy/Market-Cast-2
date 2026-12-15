"""Grabs frames from a video file at given seconds by playing it in Edge, and tiles them into one PNG.

    python dev/video/peek.py <video> <out.png> t1 t2 ...
Prints the video's duration and whether it has a sound track (from decoded audio bytes after playing).
"""
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

src, out, times = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:]]
url = "file:///" + src.replace("\\", "/")
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", args=["--autoplay-policy=no-user-gesture-required"])
    pg = b.new_page(viewport={"width": 960, "height": 540})
    import os
    holder = os.path.join(os.path.dirname(src), "_peek.html")
    open(holder, "w").write(f"<body style='margin:0;background:#000'><video id=v src='{os.path.basename(src)}' style='width:960px;height:540px' muted></video></body>")
    pg.goto("file:///" + holder.replace("\\", "/"))
    pg.wait_for_function("document.getElementById('v').readyState>=1", timeout=60000)
    print("duration", round(pg.evaluate("v.duration"), 2))
    shots = []
    for i, t in enumerate(times):
        pg.evaluate(f"new Promise(r=>{{v.onseeked=()=>r();v.currentTime={t}}})")
        pg.wait_for_timeout(250)
        f = out + f".{i}.png"
        pg.screenshot(path=f)
        shots.append(Image.open(f))
    pg.evaluate("v.muted=false;v.currentTime=1;v.play()")
    pg.wait_for_timeout(2500)
    print("audio bytes decoded", pg.evaluate("v.webkitAudioDecodedByteCount"))
    b.close()
cols = min(4, len(shots))
rows = (len(shots) + cols - 1) // cols
sheet = Image.new("RGB", (480 * cols, 270 * rows), "white")
for i, im in enumerate(shots):
    sheet.paste(im.resize((480, 270)), ((i % cols) * 480, (i // cols) * 270))
sheet.save(out)
