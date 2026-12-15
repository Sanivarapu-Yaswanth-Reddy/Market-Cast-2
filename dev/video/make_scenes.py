"""Renders the video's scenes as 1920x1080 PNGs (dev/video/out/scenes): one background visual per scene plus a
transparent subtitle bar, so PowerPoint can zoom the visual slowly while the subtitles stay still.

    python dev/video/make_scenes.py
"""
import json
import os
import textwrap

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "..", "report_assets")
OUT = os.path.join(HERE, "out", "scenes")
os.makedirs(OUT, exist_ok=True)
W, H = 1920, 1080
TEAL, INK, GREY, AMBER, BLUE = (13, 115, 107), (30, 30, 34), (110, 110, 118), (184, 120, 0), (31, 111, 193)
F = "C:/Windows/Fonts/"


def font(size, bold=False):
    return ImageFont.truetype(F + ("segoeuib.ttf" if bold else "segoeui.ttf"), size)


def base(title=None, kicker=None):
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 10], fill=TEAL)
    d.text((80, 44), "MarketCast", font=font(30, True), fill=TEAL)
    if kicker:
        d.text((80, 120), kicker.upper(), font=font(26, True), fill=AMBER)
    if title:
        d.text((80, 156), title, font=font(64, True), fill=INK)
    return im, d


def paste_fit(im, path, box, pad=0):
    x0, y0, x1, y1 = box
    src = Image.open(path).convert("RGB")
    s = min((x1 - x0 - 2 * pad) / src.width, (y1 - y0 - 2 * pad) / src.height)
    src = src.resize((int(src.width * s), int(src.height * s)), Image.LANCZOS)
    im.paste(src, (x0 + (x1 - x0 - src.width) // 2, y0 + (y1 - y0 - src.height) // 2))


def card(d, xy, big, small, col):
    x, y, w, h = xy
    d.rounded_rectangle([x, y, x + w, y + h], 18, outline=col, width=4, fill="white")
    d.text((x + w / 2, y + h * 0.42), big, font=font(64, True), fill=col, anchor="mm")
    d.text((x + w / 2, y + h * 0.75), small, font=font(26), fill=GREY, anchor="mm")


def subtitle(name, text):
    """Transparent PNG with the narration as a subtitle on a soft dark band."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lines = textwrap.wrap(text, 92)
    lh = 44
    top = H - 40 - lh * len(lines) - 24
    d.rounded_rectangle([140, top, W - 140, H - 40], 16, fill=(20, 24, 28, 190))
    for i, ln in enumerate(lines):
        d.text((W / 2, top + 12 + lh * i + lh / 2), ln, font=font(32), fill="white", anchor="mm")
    im.save(os.path.join(OUT, name + "_sub.png"))


def save(im, name):
    im.save(os.path.join(OUT, name + ".png"))


# 1 title -----------------------------------------------------------------------------------------------------
im, d = base()
paste_fit(im, os.path.join(A, "fig_fan.png"), (860, 170, 1880, 820))
d.text((80, 330), "MarketCast", font=font(120, True), fill=INK)
d.text((84, 480), "Forecasting the risk of the", font=font(46), fill=GREY)
d.text((84, 540), "Indian stock market", font=font(46), fill=GREY)
d.rectangle([84, 630, 300, 636], fill=TEAL)
d.text((84, 660), "Artificial Intelligence (843) Investigatory Project", font=font(28, True), fill=TEAL)
d.text((84, 704), "Delhi Public School, Nacharam  \u00b7  2026\u201327", font=font(28), fill=GREY)
save(im, "01_title")

# 2 problem ---------------------------------------------------------------------------------------------------
im, d = base("One number hides the risk", "The problem")
x0 = 120
d.rounded_rectangle([x0, 330, x0 + 760, 760], 24, fill=(250, 240, 240))
d.text((x0 + 380, 400), "What investors usually get", font=font(34, True), fill=(160, 40, 40), anchor="mm")
d.text((x0 + 380, 520), "\u201cTarget: \u20b91,500\u201d", font=font(80, True), fill=INK, anchor="mm")
d.text((x0 + 380, 640), "one guess \u00b7 no range \u00b7 never checked", font=font(30), fill=GREY, anchor="mm")
x1 = 1040
d.rounded_rectangle([x1, 330, x1 + 760, 760], 24, fill=(232, 245, 243))
d.text((x1 + 380, 400), "What they actually need", font=font(34, True), fill=TEAL, anchor="mm")
d.text((x1 + 380, 500), "How much could I lose?", font=font(44, True), fill=INK, anchor="mm")
d.text((x1 + 380, 575), "What are the odds of a big fall?", font=font(44, True), fill=INK, anchor="mm")
d.text((x1 + 380, 650), "Which holdings fall together?", font=font(44, True), fill=INK, anchor="mm")
save(im, "02_problem")

# 3 idea ------------------------------------------------------------------------------------------------------
im, d = base("1,000 possible futures, every evening", "The idea: forecast like the weather")
paste_fit(im, os.path.join(A, "fig_fan.png"), (120, 270, 1800, 840))
save(im, "03_idea")

# 4 data ------------------------------------------------------------------------------------------------------
im, d = base("21 years of honest data", "The data")
for i, (big, small, col) in enumerate((("21 years", "of NSE history", TEAL), ("8.69 M", "daily price rows", BLUE),
                                      ("~500", "stocks forecast together", AMBER), ("15:30", "nothing later may be used", TEAL))):
    card(d, (120 + i * 430, 300, 390, 220), big, small, col)
paste_fit(im, os.path.join(A, "fig_timeline.png"), (120, 560, 1800, 850))
save(im, "04_data")

# 5 model -----------------------------------------------------------------------------------------------------
im, d = base("How the model works", "Architecture")
paste_fit(im, os.path.join(A, "fig_fabric_web.png"), (60, 250, 900, 880))
steps = [("1", "Read the past", "A Transformer reads 60 days of\neach stock\u2019s history", BLUE),
         ("2", "Connect the market", "The sector web links stocks, sectors\nand global drivers (oil, rupee\u2026)", TEAL),
         ("3", "Imagine 1,000 futures", "Shared random \u201cmarket moods\u201d make\nthe futures move together", AMBER)]
for i, (n, t, sub, col) in enumerate(steps):
    y = 290 + i * 190
    d.ellipse([960, y, 1040, y + 80], fill=col)
    d.text((1000, y + 40), n, font=font(40, True), fill="white", anchor="mm")
    d.text((1080, y + 2), t, font=font(42, True), fill=INK)
    d.multiline_text((1080, y + 60), sub, font=font(28), fill=GREY, spacing=6)
save(im, "05_model")

# 6 tide ------------------------------------------------------------------------------------------------------
im, d = base("Tide, current and swimmer", "Long horizons: MarketCast-Q")
for i, (t, sub, col) in enumerate((("Tide", "the whole market", (74, 134, 214)), ("Current", "its sector", (47, 160, 144)),
                                   ("Swimmer", "the company itself", (217, 164, 65)))):
    x = 120 + i * 570
    d.rounded_rectangle([x, 290, x + 530, 420], 20, fill=col)
    d.text((x + 265, 335), t, font=font(50, True), fill="white", anchor="mm")
    d.text((x + 265, 390), sub, font=font(28), fill="white", anchor="mm")
paste_fit(im, os.path.join(A, "fig_decompose.png"), (120, 450, 1800, 860))
save(im, "06_tide")

# 7 test ------------------------------------------------------------------------------------------------------
im, d = base("Tested on years it never saw", "Results")
paste_fit(im, os.path.join(A, "fig_results.png"), (100, 260, 1300, 860))
d.rounded_rectangle([1360, 300, 1820, 520], 20, outline=TEAL, width=5)
d.text((1590, 375), "30\u201345%", font=font(76, True), fill=TEAL, anchor="mm")
d.text((1590, 460), "better volatility forecasts", font=font(28), fill=GREY, anchor="mm")
d.rounded_rectangle([1360, 570, 1820, 790], 20, outline=AMBER, width=5)
d.text((1590, 645), "Withdrawn", font=font(60, True), fill=AMBER, anchor="mm")
d.text((1590, 725), "direction claim (faded)", font=font(28), fill=GREY, anchor="mm")
save(im, "07_test")

# 8 app -------------------------------------------------------------------------------------------------------
im, d = base("From model to app", "Every evening and during the day")
paste_fit(im, os.path.join(A, "screen_portfolio.png"), (80, 270, 1180, 860))
paste_fit(im, os.path.join(A, "screen_hub_phone.png"), (1260, 250, 1840, 870))
save(im, "08_app")

# 9 close -----------------------------------------------------------------------------------------------------
im, d = base()
d.text((W / 2, 380), "Risk, not tips.", font=font(120, True), fill=INK, anchor="mm")
d.text((W / 2, 500), "MarketCast shows the size of the risk, and proves how often it is right.", font=font(40),
       fill=GREY, anchor="mm")
d.rectangle([W / 2 - 110, 580, W / 2 + 110, 586], fill=TEAL)
d.text((W / 2, 650), "Artificial Intelligence (843) Investigatory Project  \u00b7  2026\u201327", font=font(30, True),
       fill=TEAL, anchor="mm")
save(im, "09_close")

for s in json.load(open(os.path.join(HERE, "script.json"), encoding="utf-8")):
    subtitle(s["id"], s["say"].replace("A.I.", "AI").replace("N.S.E.", "NSE"))
print("scenes in", OUT)
