"""Fills the school's AI (843) investigatory project template ("AI Project Logbook") with the MarketCast project.

The template's own front pages (cover, certificate, acknowledgement, logbook partner pages, project details) and its
appendix (assessment rubric) are kept exactly as they are. Everything between them (sections 1 to 11) is rebuilt
here in the template's look: numbered section headings, bold sub-headings, bordered answer boxes and grid tables.
All log dates (project plan and meeting minutes) fall between November and December 2026.

    python dev/build_ai_logbook.py <template .docx> <output .docx>

Then run dev/finish_project_report.ps1 on the output to save the PDF (it also refreshes fields).
"""
import copy
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

TEMPLATE, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "report_assets")
TITLE = "MarketCast: A Probabilistic Scenario Engine for Indian Equities"

# Names, class and the teacher's details live in dev/report_people.json, which is git-ignored so they never reach the
# public repository; dev/report_people.example.json shows the fields and is used when the private file is absent.
import json
_PEOPLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_people.json")
if not os.path.exists(_PEOPLE_FILE):
    _PEOPLE_FILE = _PEOPLE_FILE.replace("report_people.json", "report_people.example.json")
with open(_PEOPLE_FILE, encoding="utf-8") as _f:
    PEOPLE = json.load(_f)
R = PEOPLE["roles"]
FONT = "Arial"
INK = RGBColor(0x1E, 0x1E, 0x22)
GREY = RGBColor(0x59, 0x59, 0x60)
TEAL = RGBColor(0x0D, 0x73, 0x6B)

doc = Document(TEMPLATE)
body = doc.element.body


def text_of(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


# ------------------------------------------------------------------ 1. cut the template's sample content
kids = list(body)
start = next(i for i, k in enumerate(kids) if k.tag == qn("w:p") and text_of(k).strip() == "Introduction")
end = next(i for i, k in enumerate(kids) if k.tag == qn("w:p") and text_of(k).strip() == "Appendix")
APPENDIX = kids[end]
# page set-up of the new content: copy a bordered section of the template, give it comfortable margins
proto_sect = None
for k in kids[start:end]:
    sp = k.find(qn("w:pPr") + "/" + qn("w:sectPr")) if k.tag == qn("w:p") else None
    if sp is not None and sp.find(qn("w:pgBorders")) is not None:
        proto_sect = copy.deepcopy(sp)
        break
for k in kids[start:end]:
    body.remove(k)


# ------------------------------------------------------------------ 2. fill the template's blanks
def append_bold(par, text, size=None):
    r = par.add_run(text)
    r.bold = True
    if size:
        r.font.size = Pt(size)
    return r


for p in doc.paragraphs:
    t = p.text.strip()
    pass


# ------------------------------------------------------------------ 3. helpers in the template's look
NEW = []          # every element made here, moved in front of the appendix at the end


def _track(el):
    NEW.append(el)
    return el


def _font(r, size=None, bold=None, italic=None, color=None, mono=False):
    r.font.name = "Consolas" if mono else FONT
    rpr = r._r.get_or_add_rPr()
    f = rpr.find(qn("w:rFonts"))
    if f is None:
        f = OxmlElement("w:rFonts")
        rpr.insert(0, f)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        f.set(qn(a), "Consolas" if mono else FONT)
    if size:
        r.font.size = Pt(size)
    if bold is not None:
        r.bold = bold
    if italic is not None:
        r.italic = italic
    if color is not None:
        r.font.color.rgb = color


def runs(p, text, size=10.5, color=INK, italic=False):
    """Text with **bold** and *italic* spans."""
    for part in re.split(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*)", text):
        if not part:
            continue
        b = part.startswith("**") and part.endswith("**") and len(part) > 4
        i = not b and part.startswith("*") and part.endswith("*") and len(part) > 2
        r = p.add_run(part[2:-2] if b else part[1:-1] if i else part)
        _font(r, size, b, italic or i, color)
    return p


def para(text="", align="justify", size=11, after=6, italic=False, color=INK):
    p = doc.add_paragraph()
    _track(p._p)
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "left": WD_ALIGN_PARAGRAPH.LEFT,
                   "center": WD_ALIGN_PARAGRAPH.CENTER}[align]
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    if text:
        runs(p, text, size, color, italic)
    return p


def page_break():
    p = doc.add_paragraph()
    _track(p._p)
    p.add_run().add_break(WD_BREAK.PAGE)


GAPS = set()


def H1(num, text, first=False):
    while NEW and NEW[-1] in GAPS:                 # a spacer just before a new page would spill onto a blank page
        el = NEW.pop()
        el.getparent().remove(el)
    p = doc.add_paragraph(style="Heading 1")
    _track(p._p)
    p.paragraph_format.page_break_before = not first
    p.paragraph_format.keep_with_next = True
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(4), Pt(12)
    pf.left_indent, pf.first_line_indent = Cm(0), Cm(0)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(f"{num}.  " if num is not None else "")
    r2 = p.add_run(text)
    for x in (r, r2):
        _font(x, 22, True, color=RGBColor(0x1E, 0x1E, 0x22))
    r.font.color.rgb = TEAL
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "8"), ("w:space", "6"), ("w:color", "0D736B")):
        bot.set(qn(k), v)
    bdr.append(bot)
    pPr.append(bdr)
    return p


def H2(text):
    p = doc.add_paragraph()
    _track(p._p)
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    _font(p.add_run(text), 12, True)
    return p


def H3(text):
    p = doc.add_paragraph()
    _track(p._p)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    _font(p.add_run(text), 10.5, True, color=TEAL)
    return p


def _borders(cell, val="single", sz=6, color="000000", left=None):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        v, s, c = (left if (side == "left" and left) else (val, sz, color))
        e.set(qn("w:val"), v)
        e.set(qn("w:sz"), str(s))
        e.set(qn("w:color"), c)
        b.append(e)
    tcPr.append(b)


def _shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), fill)
    tcPr.append(s)


def _keep(t):
    for k, row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if k < len(t.rows) - 1:
            for c in row.cells:
                for q in c.paragraphs:
                    q.paragraph_format.keep_with_next = True


def box(lines, size=10.5, bullets=False, keep=True):
    """The template's answer box: one bordered cell. lines: a string or a list of paragraphs."""
    if isinstance(lines, str):
        lines = [lines]
    t = doc.add_table(rows=1, cols=1)
    _track(t._tbl)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    c.width = Cm(16.4)
    _borders(c, "single", 4, "595960")
    for i, ln in enumerate(lines):
        q = c.paragraphs[0] if i == 0 else c.add_paragraph()
        q.paragraph_format.space_before = Pt(3 if i == 0 else 0)
        q.paragraph_format.space_after = Pt(3)
        q.paragraph_format.line_spacing = 1.12
        q.alignment = WD_ALIGN_PARAGRAPH.LEFT if bullets else WD_ALIGN_PARAGRAPH.JUSTIFY
        if bullets:
            q.paragraph_format.left_indent = Cm(0.5)
            q.paragraph_format.first_line_indent = Cm(-0.4)
            runs(q, "•  " + ln, size)
        else:
            runs(q, ln, size)
    if keep:
        _keep(t)
    gap()
    return t


def note(label, text, fill=None, bar="0D736B"):
    """A shaded explanation box with a coloured bar on the left (plain-language notes and key results)."""
    t = doc.add_table(rows=1, cols=1)
    _track(t._tbl)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    c.width = Cm(16.4)
    if fill:
        _shade(c, fill)
    _borders(c, "nil", 0, "auto", left=("single", 24, bar))
    q = c.paragraphs[0]
    q.paragraph_format.space_before = Pt(3)
    q.paragraph_format.space_after = Pt(1)
    _font(q.add_run(label.upper()), 8.5, True, color=RGBColor.from_string(bar))
    q2 = c.add_paragraph()
    q2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    q2.paragraph_format.space_after = Pt(4)
    runs(q2, text, 10)
    _keep(t)
    gap()


def gap(after=4):
    p = doc.add_paragraph()
    _track(p._p)
    GAPS.add(p._p)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run()
    r.font.size = Pt(4)


def _tbl_borders(t, color="A6A6AE", sz=4, inside=True):
    tblPr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        on = inside or side in ("top", "bottom", "left", "right")
        e.set(qn("w:val"), "single" if on else "nil")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:color"), color)
        b.append(e)
    tblPr.append(b)


def table(header, rows, widths, size=9.5):
    """Plain table: bold header with a darker rule under it, thin grey lines, no fills or stripes."""
    t = doc.add_table(rows=1, cols=len(header))
    _track(t._tbl)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _tbl_borders(t)
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        _borders(c, "single", 4, "A6A6AE")
        tcb = c._tc.tcPr.find(qn("w:tcBorders"))
        tcb.find(qn("w:bottom")).set(qn("w:sz"), "10")
        tcb.find(qn("w:bottom")).set(qn("w:color"), "1E1E22")
        _font(c.paragraphs[0].add_run(h), size, True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            q = cells[i].paragraphs[0]
            q.paragraph_format.space_after = Pt(0)
            runs(q, v, size)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
        for c in row.cells:
            mar = OxmlElement("w:tcMar")
            for side in ("top", "bottom"):
                e = OxmlElement(f"w:{side}")
                e.set(qn("w:w"), "40")
                e.set(qn("w:type"), "dxa")
                mar.append(e)
            c._tc.get_or_add_tcPr().append(mar)
    _keep(t)
    gap()
    return t


FIG = [0]


def figure(name, caption, width=16):
    p = doc.add_paragraph()
    _track(p._p)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(os.path.join(A, name), width=Cm(width))
    FIG[0] += 1
    para(f"Figure {FIG[0]}: {caption}", "center", 9.5, 10, italic=True, color=GREY)


def tiles(items):
    """Key numbers: large teal figures with a short label, separated by thin rules (no coloured fills)."""
    t = doc.add_table(rows=(len(items) + 2) // 3, cols=3)
    _track(t._tbl)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _tbl_borders(t, "D0D0D6", 4)
    for k, (big, small) in enumerate(items):
        c = t.rows[k // 3].cells[k % 3]
        c.width = Cm(5.4)
        q = c.paragraphs[0]
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        q.paragraph_format.space_before = Pt(5)
        q.paragraph_format.space_after = Pt(0)
        _font(q.add_run(big), 18, True, color=TEAL)
        q2 = c.add_paragraph()
        q2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        q2.paragraph_format.space_after = Pt(5)
        _font(q2.add_run(small), 8.5, color=GREY)
    _keep(t)
    gap()


def minutes(date, purpose, items):
    box([f"**Date of meeting:** {date}", "**Who attended:** All team members", "**Who wasn’t able to attend:** Nil",
         f"**Purpose of meeting:** {purpose}", "**Items discussed:**"] + ["      –  " + x for x in items], size=10)


def code(text):
    t = doc.add_table(rows=1, cols=1)
    _track(t._tbl)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    c.width = Cm(16.4)
    _borders(c, "single", 4, "A6A6AE")
    for i, ln in enumerate(text.strip("\n").split("\n")):
        q = c.paragraphs[0] if i == 0 else c.add_paragraph()
        q.paragraph_format.space_after = Pt(0)
        q.paragraph_format.line_spacing = 1.0
        q.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _font(q.add_run(ln if ln else " "), 7.8, mono=True)
    gap()


# ================================================================== 1. INTRODUCTION
H1(1, "Introduction", first=True)
para("**MarketCast** is an AI system that forecasts the **risk** of the Indian stock market. For a chosen trading "
     "day it reads only what was known at 15:30 that day, imagines **up to 1,000 possible futures** for about "
     "**500 of the most traded NSE stocks** at the same time, and turns them into ranges, volatility, the odds that the "
     "Nifty 50 goes up, sideways or down, and the sectors most exposed to a fall. It never gives buy or sell tips. The "
     "idea comes from the newest AI weather models (GraphCast, GenCast, WeatherNext), which forecast many possible "
     "skies instead of one.")
tiles([("21 years", "of survivorship-free NSE data"), ("8.69 M", "daily price rows"),
       ("~500", "stocks forecast together"), ("1,000", "possible futures per forecast, by design"),
       ("17.3 M", "learned numbers (parameters)"), ("−45%", "volatility error vs GARCH, fresh years")])

H2("Who is in your team and what are their roles?")
table(["Role", "Role description", "Team member name"], [
    ["Leader", "Bridge between the teacher and the team. Sets the weekly plan, makes sure every gate report is "
               "written before its result is seen, and keeps the logbook up to date.", R["Leader"]],
    ["Data scientist", "Decides which questions the model must answer and which data can answer them. Designs the "
                       "targets, the model architecture and the evaluation folds.", R["Data scientist"]],
    ["Data analyst", "Downloads and checks 21 years of NSE, global and intraday data; fixes splits, bonuses and "
                     "survivorship; keeps every fact stamped with the time it became known.", R["Data analyst"]],
    ["Designer and prototype builder", "Builds the graph Transformer, MarketCast-Q heads, the research dashboard "
                                       "and the live trader’s hub.", R["Designer and prototype builder"]],
    ["Communications leader and video producer", "Keeps the team in touch, writes the plain-language explanations "
                                                 "and produces the final video.", R["Communications leader and video producer"]],
    ["Testing", "Runs the 260 automated tests, the walk-forward gates, the fresh-years check and the live ledger "
                "that scores every forecast.", R["Testing"]],
], [4.2, 9.2, 3.0], size=9.5)

H2("1.1 Project Plan")
para("All work took place between **2 November and 22 December 2026**. Blank cells are for the team to fill in.",
     size=10, italic=True, color=GREY).paragraph_format.keep_with_next = True
plan = [
    ["Preparing for the project", "Coursework and readings: AI weather models, volatility research", "02-11-2026", "06-11-2026", "15 hours", "02-11-2026", "07-11-2026", "18 hours", "Leader"],
    ["", "Set up the project folder, Python environments and Git", "07-11-2026", "08-11-2026", "3 hours", "07-11-2026", "08-11-2026", "4 hours", "Data analyst"],
    ["Defining the problem", "Background reading: NSE data, SEBI rules on research", "09-11-2026", "10-11-2026", "8 hours", "09-11-2026", "10-11-2026", "8 hours", "Data scientist"],
    ["", "Team meeting to discuss issues and select one", "11-11-2026", "11-11-2026", "2 hours", "11-11-2026", "11-11-2026", "2 hours", "Leader"],
    ["", "Complete section 2 of the logbook", "12-11-2026", "12-11-2026", "3 hours", "12-11-2026", "12-11-2026", "3 hours", "Leader"],
    ["The users", "Identify users and their problems; empathy map", "12-11-2026", "13-11-2026", "5 hours", "12-11-2026", "13-11-2026", "6 hours", "Communications"],
    ["Brainstorming", "Team meeting to generate ideas for a solution", "14-11-2026", "14-11-2026", "3 hours", "14-11-2026", "14-11-2026", "3 hours", "Leader"],
    ["", "Complete section 4 of the logbook", "15-11-2026", "15-11-2026", "2 hours", "15-11-2026", "15-11-2026", "2 hours", "Leader"],
    ["Designing your solution", "Team meeting to design the solution", "16-11-2026", "16-11-2026", "4 hours", "16-11-2026", "16-11-2026", "4 hours", "Data scientist"],
    ["", "Write the product spec, data contract and model architecture", "16-11-2026", "17-11-2026", "12 hours", "16-11-2026", "16-11-2026", "10 hours", "Data scientist"],
    ["Collecting and preparing data", "Data collection: NSE, FRED, IIMA, RBI, NSDL", "13-11-2026", "16-11-2026", "20 hours", "13-11-2026", "16-11-2026", "22 hours", "Data analyst"],
    ["", "Data preparation: splits, bonuses, survivorship, point-in-time stamps", "16-11-2026", "20-11-2026", "25 hours", "16-11-2026", "20-11-2026", "28 hours", "Data analyst"],
    ["", "Intraday 15-minute bars from Angel One", "03-12-2026", "04-12-2026", "10 hours", "04-12-2026", "05-12-2026", "12 hours", "Data analyst"],
    ["Prototyping", "Baselines B0–B7 and the evaluation harness", "16-11-2026", "25-11-2026", "30 hours", "16-11-2026", "26-11-2026", "34 hours", "Prototype builder"],
    ["", "Train the graph model on cloud GPUs (p3, p4)", "26-11-2026", "29-11-2026", "30 hours", "26-11-2026", "29-11-2026", "36 hours", "Prototype builder"],
    ["", "Hybrid model for long horizons (p5)", "29-11-2026", "02-12-2026", "20 hours", "29-11-2026", "02-12-2026", "24 hours", "Data scientist"],
    ["", "MarketCast-Q heads and calibration", "03-12-2026", "05-12-2026", "18 hours", "03-12-2026", "05-12-2026", "20 hours", "Data scientist"],
    ["", "Dashboard and trader’s hub", "06-12-2026", "08-12-2026", "15 hours", "06-12-2026", "08-12-2026", "16 hours", "Designer"],
    ["Testing", "Pre-registered gates on folds F5–F7", "05-12-2026", "06-12-2026", "10 hours", "05-12-2026", "06-12-2026", "12 hours", "Testing"],
    ["", "Review, bug fixes and fresh-years check (2024–25)", "06-12-2026", "06-12-2026", "8 hours", "06-12-2026", "06-12-2026", "9 hours", "Testing"],
    ["", "Live hub tests: HAR-X, confidence ranges, HAR-IV", "08-12-2026", "08-12-2026", "8 hours", "08-12-2026", "08-12-2026", "10 hours", "Testing"],
    ["", "Users test the prototype; market-mood test", "08-12-2026", "12-12-2026", "10 hours", "08-12-2026", "12-12-2026", "10 hours", "Testing"],
    ["Completing the logbook", "Write the project logbook", "13-12-2026", "14-12-2026", "8 hours", "13-12-2026", "", "", "Leader"],
    ["Creating the video", "Write the video script", "15-12-2026", "16-12-2026", "4 hours", "13-12-2026", "13-12-2026", "2 hours", "Video producer"],
    ["", "Record demos, narrate and edit the video", "17-12-2026", "20-12-2026", "10 hours", "13-12-2026", "13-12-2026", "6 hours", "Video producer"],
    ["", "Review the logbook and video", "21-12-2026", "22-12-2026", "4 hours", "", "", "", "Leader"],
]
table(["Phase", "Task", "Planned start", "Planned end", "Planned duration", "Actual start", "Actual end",
       "Actual duration", "Who is responsible"], plan, [2.1, 4.0, 1.55, 1.55, 1.35, 1.55, 1.55, 1.35, 1.9], size=7.2)

H2("1.2 Communications plan")
box(["We met **twice a week** (Monday and Thursday evenings) and held extra meetings whenever a gate result or a "
     "cloud training run came in.",
     "**Tools used:** Google Meet for meetings, WhatsApp for quick updates, a shared drive and Git for files and code, "
     "and a written progress log in which every decision, result and change was recorded with its date.",
     "**Rule:** the pass mark of every test was written down and shared before anyone saw the result."])

H2("1.3 Team meeting minutes")
minutes("11-11-2026", "Defining the problem",
        ["Problems ordinary investors face: target prices, tips and no idea of risk.",
         "Choosing to forecast ranges and risk instead of prices.",
         "SEBI rules: no public views on individual stocks."])
minutes("14-11-2026", "Brainstorming",
        ["Five AI ideas compared for impact, data and honesty of testing.",
         "Choosing the scenario engine inspired by AI weather models."])
minutes("16-11-2026", "Designing the solution",
        ["Sense → Simulate → Answer design with ten layers (L0–L9).",
         "Point-in-time data rule: only facts known by 15:30 IST on the forecast day.",
         "Walk-forward folds, a sealed vault for 2026 and held-out companies."])
minutes("26-11-2026", "Collecting and preparing data; first cloud training",
        ["Data checks passed: 8.69 million price rows, splits and bonuses found from price gaps.",
         "Baseline scorecard (EWMA, GARCH, LightGBM) finished.",
         "First graph model trained on a Google Cloud L4 GPU."])
minutes("30-11-2026", "Prototyping: long horizons",
        ["The generative model was weak beyond 20 days.",
         "Decision to build the hybrid p5 model with direct horizon heads (17.3 M parameters)."])
minutes("03-12-2026", "Prototyping: MarketCast-Q",
        ["Splitting each stock’s move into tide (market), current (sector) and swimmer (stock).",
         "Plan for calibration and the factor t-copula that joins horizons into paths."])
minutes("06-12-2026", "Testing: gates, review and the final model",
        ["Two-week model passed its gate on 2020–22; bugs found in a review were fixed.",
         "Fresh-years check (2024–25): volatility edge confirmed, return edge withdrawn.",
         "Final model trained on data up to 2025."])
minutes("08-12-2026", "Testing with users: the trader’s hub",
        ["User asked for ranges that depend on the model’s confidence: tested and adopted for stocks.",
         "Option-implied volatility (HAR-IV): adopted for the basket, live trial for stocks until about April 2027."])
minutes("12-12-2026", "Market-mood test and planning the logbook and video",
        ["User asked to weight the past week’s mood: helped 1–3 days, hurt 7–20 days, not adopted.",
         "Logbook to be completed by 14-12-2026; video script, filming and review 15–22 December."])

# ================================================================== 2. PROBLEM DEFINITION
H1(2, "Problem Definition")
H2("2.1 Ideas proposed")
box(["A model that predicts tomorrow’s price of one stock.",
     "A news-sentiment classifier for company announcements.",
     "A chatbot that answers questions about stocks.",
     "A risk engine that shows the range of possible outcomes for the whole market.",
     "A live monitor of how rough the market is during the day."], bullets=True)
H2("2.2 Issue that mattered to us the most")
box("Most people in India who invest see only **target prices, tips and past charts**. These hide how uncertain the "
    "future is. A single number such as “this stock will reach ₹1,500” is almost always wrong, and it "
    "says nothing about how much could be lost. In a crisis almost every stock falls together, yet most tools treat "
    "each stock on its own. Investors therefore take on more risk than they realise, and nobody checks whether the "
    "forecasts they were given were any good.")
H2("2.3 Issue to be focused")
box("Helping a person understand **how much** their stocks and portfolio could move, how likely a large fall is and "
    "which sectors carry the risk, with forecasts that are **checked honestly** against what really happened.")
H2("2.4 Problem statement")
box("**How can AI forecast the range of possible outcomes for the whole Indian stock market every day, in a way that "
    "stocks, sectors and the index move consistently, and prove honestly whether it beats the standard methods?**")
H2("2.5 Problem canvas (the 4 W’s)")
table(["Who?", "What?", "Where?", "Why?"], [[
    "Individual investors, active traders and students of the market in India",
    "They cannot see the size of possible losses or how their stocks move together",
    "When building or holding a portfolio, and during the trading day",
    "Knowing the range of outcomes leads to safer position sizes and fewer panic decisions"]],
    [4.1, 4.1, 4.1, 4.1], size=9.5)

# ================================================================== 3. THE USERS
H1(3, "The Users")
H2("3.1 Users and their problems")
box(["**User 1 – Individual investor:** holds a few stocks or mutual funds and wants to know how bad a bad month could be.",
     "**User 2 – Active trader:** needs to know how rough today and the next few days are likely to be.",
     "**User 3 – Student or researcher:** wants a model whose forecasts are scored honestly every day."])
H2("3.2 Problems affecting the users")
box(["Tools give one target price, not a range.",
     "No warning that many holdings could fall together (for example, too many banks).",
     "Forecasts are rarely checked, so nobody knows which ones to trust.",
     "Professional risk tools are expensive and not built for Indian stocks."], bullets=True)
H2("3.3 Interview questions and user’s responses")
para("Our main user was the project’s research user, who used the dashboard and hub while we built them. The "
     "answers below are their own requests, recorded in our progress log.", size=10, italic=True, color=GREY)
box(["**What do you most need from the system?**",
     "Ans: Ranges and odds, never buy or sell calls; it must work for the whole market at once.",
     "**What money could a person make with it?** (asked on 06-12-2026)",
     "Ans: We ran a trading test. About 5.3 % a year before costs, but about zero after costs, so we tell users "
     "the model is for risk, not for picking stocks.",
     "**Can the ranges depend on how sure the model is?** (08-12-2026)",
     "Ans: Built and tested; adopted for stocks because it passed all four pre-set rules.",
     "**Can the model use the market’s mood over the past week, recent days counting more?** (12-12-2026)",
     "Ans: Built and tested; it helped only for 1–3 days and hurt longer forecasts, so it is shown but not used."])
H2("3.4 Empathy map (4 W’s)")
em = doc.add_table(rows=2, cols=2)
_track(em._tbl)
em.alignment = WD_TABLE_ALIGNMENT.CENTER
_tbl_borders(em)
for (i, j), head, txt in (((0, 0), "What are our users saying?", "“Tell me how much I could lose, not where the price will be.”"),
                          ((0, 1), "What do our users think?", "Tips are often wrong; they would trust a model that shows its own track record."),
                          ((1, 0), "What are our users doing?", "Checking charts and news, guessing their risk, holding too many similar stocks."),
                          ((1, 1), "How do our users feel?", "Before: anxious in falls, surprised by losses. After: calmer, because a fall inside the range was expected.")):
    c = em.rows[i].cells[j]
    c.width = Cm(8.2)
    c.text = ""
    _font(c.paragraphs[0].add_run(head), 10.5, True)
    q = c.add_paragraph()
    runs(q, txt, 10)
_keep(em)
gap()
H2("3.5 Difficulties faced by users")
box("From all our users we found that the main problem is **not knowing the size of the risk**. Users cannot see how "
    "wide the range of outcomes is, how likely a big fall is, or how their holdings fall together, and they have no "
    "way to tell whether a forecast deserves trust.")

# ================================================================== 4. BRAINSTORMING
H1(4, "Brainstorming")
H2("4.1 Ideas")
table(["AI idea", "Description", "Impact", "Data", "Honest test", "Chosen"], [
    ["AI Idea #1", "Predict tomorrow’s price of one stock (LSTM)", "Low", "Easy", "Weak", ""],
    ["AI Idea #2", "News-sentiment classifier for announcements", "Medium", "Hard", "Medium", "Later"],
    ["AI Idea #3", "Stock question-answering chatbot", "Low", "Easy", "Weak", ""],
    ["AI Idea #4", "Scenario engine for the whole market (graph + generative AI)", "High", "Medium", "Strong", "**Yes**"],
    ["AI Idea #5", "Live intraday volatility monitor", "Medium", "Medium", "Strong", "**Yes (hub)**"],
], [2.1, 6.2, 1.6, 1.6, 2.1, 2.2], size=9.5)
H2("4.2 AI solution that is the best fit for our users and for our team to create and implement")
box(["We chose **Idea #4, the scenario engine**, with **Idea #5 as its live companion** (the trader’s hub). "
     "Forecasting the exact price is close to impossible, but forecasting **how much** prices will move is something "
     "AI does well, because calm periods stay calm and storms cluster.",
     "Like a weather model, MarketCast reads the current state of every stock, passes information between related "
     "stocks and sectors, and produces many possible futures. From these the user reads ranges, odds and risk. "
     "Every forecast can be scored the next day, so the users can see whether to trust it."])

# ================================================================== 5. DESIGN (architecture and working)
H1(5, "Design")
H2("5.1 Steps that users will do using the AI solution to address the problem")
figure("fig_user_steps.png", "The five steps a user takes")
H2("5.2 Our AI project cycle")
figure("fig_ai_cycle.png", "The AI project cycle as we followed it for MarketCast", width=13.5)
H2("5.3 Type of AI used")
table(["AI concept", "How MarketCast uses it"], [
    ["Domain", "**Data science**: learning from 21 years of numbers about prices, trading and the economy"],
    ["Machine learning", "Supervised learning: the model learns from the past what happened after each day"],
    ["Deep learning", "A **graph Transformer** with 17.3 million parameters, trained on cloud GPUs"],
    ["Generative AI", "Random “market mood” noise inside the network creates 1,000 different, realistic futures"],
    ["Statistical learning", "HAR models for live volatility; GARCH and EWMA as baselines to beat"],
    ["Evaluation", "Proper scoring rules (CRPS, QLIKE), walk-forward folds and pre-registered gates"],
], [3.6, 12.8], size=9.5)

H2("5.4 Architecture of the model")
para("MarketCast has three parts: **Sense** (what is known at the close of the day), **Simulate** (how the market "
     "could move together) and **Answer** (what it means for a person). They are built as ten layers, L0 to L9.")
figure("fig_architecture.png", "The ten layers of MarketCast", width=13.5)
H3("Step 1 – Reading the past: the temporal encoder")
para("Each stock gets a 60-day window of about 60 measurements: returns, momentum, position in its 52-week range, "
     "volatility, trading volume, delivery percentage, options data and its link to the market. A Transformer with "
     "four blocks reads the 60 days and writes a summary of 256 numbers, the stock’s **state**.")
figure("fig_encoder.png", "The temporal encoder")
note("In simple words", "Like a doctor reading two months of a patient’s charts and writing one short summary, "
     "the encoder turns each stock’s recent history into a few hundred numbers that describe its condition.")
H3("Step 2 – Connecting the market: the sector fabric")
para("Stocks are linked in a graph: market → 13 macro sectors → 23 sectors → 27 industries → "
     "stocks, plus each stock’s 10 most correlated peers and 16 global signals (crude oil, the dollar, US "
     "markets). Bigger companies count more through a **significance weight**, and no single stock may take more than "
     "half of its parent’s attention.")
figure("fig_fabric_web.png", "The sector fabric as a web, drawn from the model\u2019s own graph for the latest month: "
       "237 stocks on the rim, 1,948 correlation-peer links bundled through the middle, sectors and macro sectors "
       "on the inner rings, and global drivers (dashed) outside", width=15.5)
note("How to read the web", "Each dot on the rim is a stock, coloured by its macro sector. Thin curves join stocks "
     "that moved together over the last 120 days; where the curves are thick the market is tightly knit. Spokes lead "
     "from each stock to its sector (open circles), from sectors to macro sectors (filled circles) and on to the "
     "market at the centre. Amber diamonds are global drivers such as crude oil and the rupee.")
H3("Step 3 – Passing messages and adding market moods: the processor")
para("Eight graph-Transformer layers pass information **up** (stocks to market), **down** (market to stocks, through "
     "a learned gate) and **across** (between peers). For every future a draw of 16 random numbers is turned into a "
     "code that shifts every layer at once through a conditional layer norm: "
     "**CondLN(x) = LayerNorm(x)·(1 + γ(c)) + β(c)**. The same draw affects every stock, so it acts "
     "like a market mood.")
figure("fig_processor.png", "One processor layer, steered by a shared noise draw")
note("In simple words", "Roll 16 dice and the network imagines one believable tomorrow; roll them again and you get "
     "another. Rolling 1,000 times gives 1,000 futures, and their spread is the forecast.")
H3("Step 4 – How the model grew")
figure("fig_journey.png", "Each version answered one question before the next was built")
para("The final trunk, **p5-hybrid**, has **17,349,803 parameters**: 1.71 M in the encoders, 14.85 M in the "
     "processor, 0.61 M in the heads and noise network and 0.17 M in the hybrid block. It is trained with the "
     "**fair CRPS** loss, which rewards forecasts that are both narrow and correct.")
H3("Step 5 – Making long forecasts honest: MarketCast-Q")
para("MarketCast-Q runs the trunk once per date without noise, stores the states, and trains small heads (about "
     "309,000 parameters, minutes on a laptop). It splits each stock’s move into a **tide** (the whole market), "
     "a **current** (its sector) and a **swimmer** (the company itself):")
para("location = β·tide + γ·current + λ·swimmer", "center", 10.5)
figure("fig_model_q.png", "MarketCast-Q: from the frozen trunk to 1,000 scenario paths", width=15)
figure("fig_decompose.png", "Where a stock’s risk comes from (illustrative stock types)")
bullet_lines = [
    "**Safe start:** before training, the Q heads give exactly the simple EWMA baseline, so training can only add "
    "skill the data supports.",
    "**Calibration:** the 80 % ranges are widened or narrowed by a rolling factor so they contain the truth about 80 % "
    "of the time, using only the last 250 known days.",
    "**Coherent paths:** a factor t-copula links the horizons (10, 20, 63, 84, 126 sessions) and the stocks, with an "
    "extra “stress” number per path so some futures are stormy for everyone.",
]
box(bullet_lines, bullets=True)
H3("Step 6 – From futures to answers")
figure("fig_fan.png", "How 1,000 possible futures become one honest range (illustration)")
para("The last layer is ordinary code: price ranges, Value-at-Risk, chance of a 5 % or 10 % dip, Nifty trend odds and "
     "each sector’s share of the risk. Every answer comes from the **same 1,000 paths**, so the answers can never "
     "contradict each other.")
H2("5.5 How the system is run")
figure("fig_timeline.png", "The rhythm of one forecast")
figure("fig_flowchart.png", "The nightly data run and a forecast, step by step", width=11)

# ================================================================== 6. DATA
H1(6, "Data")
H2("6.1 Data used")
table(["Data", "What it contains", "Size / period"], [
    ["NSE cash prices (bhavcopy)", "Daily open, high, low, close, volume, turnover", "8,686,602 rows, 4,210 securities, 2005–2026"],
    ["NSE delivery data", "Share of traded shares actually delivered", "2005–2026"],
    ["NSE futures and options", "Open interest, put-call ratio, implied volatility", "2010–2026"],
    ["NSE indices", "About 150 indices including the Nifty 50 and India VIX", "2012–2026"],
    ["Global data (FRED)", "About 40 series: US rates, crude oil, the dollar, credit spreads", "2005–2026"],
    ["IIMA, RBI, NSDL", "Indian factor returns, policy rates, foreign investor flows", "2005–2026"],
    ["Angel One 15-minute bars", "Intraday prices for 1,696 stocks", "Oct 2016–2026"],
    ["NSE announcements", "Company filings, collected live for future news features", "From Dec 2026"],
], [4.2, 7.4, 4.8], size=9.5)
H2("6.2 Sources of data")
table(["Data needed", "Where will the data come from?", "Who owns the data?", "Do you have permission to use the data?"], [
    ["**Have** – daily prices, delivery, F&O, indices", "NSE public archives", "National Stock Exchange of India", "Yes (public download for research)"],
    ["**Have** – global and macro series", "FRED (Federal Reserve Bank of St. Louis)", "Federal Reserve Bank of St. Louis", "Yes (public data)"],
    ["**Have** – Indian factor returns", "IIM Ahmedabad data library", "IIM Ahmedabad", "Yes (public data)"],
    ["**Have** – policy rates, investor flows", "RBI and NSDL websites", "RBI, NSDL", "Yes (public data)"],
    ["**Have** – 15-minute intraday bars", "Angel One SmartAPI", "Angel One", "Yes (account holder’s own API access)"],
    ["**Want/Need** – company filings", "NSE announcements feed", "NSE / companies", "Yes (public; collecting since Dec 2026)"],
    ["**Want/Need** – news, demand and industry data", "News and industry sources (future)", "Various publishers", "Not yet: to be checked before use"],
], [4.4, 4.0, 3.8, 4.2], size=9)
H2("6.3 Rules that keep the data honest")
box(["**Point-in-time:** every fact carries the time it became known; a forecast for day t uses only facts known by 15:30 IST on day t.",
     "**Survivorship-free:** delisted and merged companies stay in the data, so the past does not look safer than it was.",
     "**One identity per company** (first nine characters of the ISIN), so a ticker change does not break its history.",
     "**Splits and bonuses** are found from price gaps and checked against known cases (Reliance 2017, HDFC Bank 2019).",
     "**Raw files are never edited;** every table is rebuilt from them.",
     "**Sealed data:** January–June 2026 is a sealed vault and 20 named companies are never used for training."],
    bullets=True)
H2("6.4 How the data is split and how it flows")
figure("fig_folds.png", "Training, validation and test years (walk-forward folds), the vault and the live window")
figure("fig_dfd.png", "How data flows through MarketCast (Level 1 data flow diagram)", width=15)
# ================================================================== 7. PROTOTYPE
H1(7, "Prototype")
H2("7.1 AI tools for building our prototype")
table(["Tool", "What we used it for"], [
    ["Python 3.11", "All the code: about 17,000 lines in 14 packages"],
    ["PyTorch", "The encoder, graph processor, noise network and heads (our own graph attention layer)"],
    ["Google Cloud Vertex AI", "Rented NVIDIA L4 and T4 GPUs to train the 17.3 M-parameter trunk (budget capped at US$290)"],
    ["pandas, NumPy, DuckDB, Parquet", "Fast storage and queries over 8.69 million rows on a laptop"],
    ["LightGBM, arch (GARCH), statsmodels", "Strong baselines the model must beat"],
    ["pytest and Git", "260 automated tests and a full history of every change"],
], [5.2, 11.2], size=9.5)
H2("7.2 AI tools for building our solution")
table(["Part of the solution", "How it was built"], [
    ["Nightly updater", "A Windows scheduled task at 19:00 on weekdays: download, rebuild, check the past did not change"],
    ["Research dashboard", "HTML, CSS and JavaScript pages served by Python on the user’s own computer"],
    ["Trader’s hub", "HAR volatility models on Angel One 15-minute bars, updated during the day"],
    ["Forecast ledger", "Every live hub forecast written before the outcome and chained with SHA-256 hashes"],
], [4.4, 12.0], size=9.5)
H2("7.3 Training the model")
box(["**Stage 1 (trunk):** trained for each fold on cloud GPUs; every run is logged with its settings, data and code version.",
     "**Stage 2 (Q heads):** hidden size 64, learning rate 0.001, up to 60 epochs with early stopping after 6 epochs "
     "without improvement, on the laptop CPU.",
     "**Final model (q10final):** trained on 2008–2024, best epoch chosen on 2025 (epoch 5), then refitted on "
     "2008–2025. It forecasts 10, 20, 63, 84 and 126 trading sessions ahead."], bullets=True)
H2("7.4 The updated live model (December 2026)")
para("The trader’s hub was improved after the users started testing it. Each idea was written down with its pass "
     "mark before testing, and only ideas that passed were switched on.")
figure("fig_hub_updates.png", "What was tried in the live hub model, and what was adopted")
H2("7.5 Screens of the working prototype")
for title, f, cap, w in (
        ("Research dashboard – portfolio risk", "screen_portfolio.png", "Portfolio range, bad-case loss and dip odds", 15.5),
        ("Market and sectors", "screen_market.png", "Nifty trend odds and the most exposed sectors", 15.5),
        ("Volatility", "screen_volatility.png", "Forecast volatility compared with what happened", 15.5),
        ("Model scores", "screen_scores.png", "The model’s track record against the baselines", 15.5),
        ("Training runs", "screen_training.png", "The record of every training run", 15.5),
        ("Trader’s hub", "screen_hub.png", "Live basket and stock volatility ranges from 15-minute bars", 15.5),
        ("Trader’s hub on a phone", "screen_hub_phone.png", "The hub on a phone-sized screen", 6.2)):
    H3(title)
    figure(f, cap, width=w)

# ================================================================== 8. TESTING
H1(8, "Testing")
H2("8.1 Users who tested the prototype")
box(["**Research user:** used the dashboard and the trader’s hub every trading day from 08-12-2026 and asked for "
     "the changes listed in section 3.3.",
     "**Automated tester:** 260 tests in 35 files (all passing on 13-12-2026) check the data rules and the model maths after every change.",
     "**History as a tester:** every version was scored on years it never saw (walk-forward folds, 2017–2025) "
     "and finally on fresh years 2024–25.",
     "**The live ledger:** every hub forecast since December 2026 is stored before the outcome and scored automatically."],
    bullets=True)
H2("8.2 Observations of users who tested the prototype")
figure("fig_results.png", "Return skill fades on fresh years; volatility skill holds (negative = better than baseline)")
table(["Test", "Returns (CRPS vs EWMA / GARCH)", "Volatility (QLIKE)", "Result"], [
    ["Validation 2020–22, 10 days", "−1.49 % / −1.19 %", "−42.65 % vs GARCH", "Gate passed"],
    ["Test 2021–23, 10 days", "−0.97 % / −0.62 %", "–", "Smaller gain"],
    ["Fresh years 2024–25", "−0.61 % / −1.37 % (not significant)", "−30 % vs EWMA, −45 % vs GARCH", "Volatility confirmed; return claim withdrawn"],
], [4.0, 4.4, 4.0, 4.0], size=9)
note("Key result", "MarketCast forecasts **how much** stocks will move far better than the standard methods (30–45 % "
     "lower error on fresh years). It does **not** reliably forecast **which way** they will move, and we withdrew "
     "that claim after the fresh-years check.", bar="B87800")
box(["The users found the **ranges and dip odds** the most useful part, and the **track record page** the reason to trust them.",
     "Ranking stocks by forecast volatility matched reality with correlation **0.74**, against 0.64 for the usual EWMA method.",
     "The 80 % ranges were right at two weeks (82 % coverage in 2025) and safely wide at six months (91 %).",
     "In the live hub, the 90 % ranges for stocks covered 91–93 % of outcomes; confidence-based ranges were 3–5 % narrower "
     "with coverage still 90.3–91.7 %.",
     "A simple trading test earned about 5.3 % a year before costs but about **zero after costs**: the model is for risk, not stock picking."],
    bullets=True)
figure("fig_final.png", "The final model’s 80 % range width and its 2025 coverage by horizon")
figure("fig_har.png", "Live hub (HAR): gain over the simple forecast by horizon")
H2("8.3 Improvements needed to be made")
table(["Found during testing", "Improvement", "Status"], [
    ["A statistical test used a wrong lag for overlapping days", "Replaced its variance formula and re-ran the gate results", "Done (06-12-2026)"],
    ["Intraday data left out delisted stocks", "Filled gaps from the nearest similar stock; AUC fell from 0.772 to an honest 0.695", "Done (05-12-2026)"],
    ["Ranges were the same width for every stock", "Ranges now depend on the model’s confidence", "Done (08-12-2026)"],
    ["Basket ignored option prices", "HAR-IV adopted for the basket; stocks on a live trial", "Done / trial to ~Apr 2027"],
    ["Past week’s mood not used", "Tested; helped only 1–3 days, so shown but not used", "Tested (12-12-2026)"],
    ["Nightly run stopped on battery power", "Run on mains power; task settings to be changed", "To do"],
    ["Trained model is slow on a laptop", "Dashboard runs 64 to 512 paths; speed up to reach the full 1,000", "Future"],
    ["No news in the model yet", "Turn the company filings being collected into model inputs", "Future"],
], [4.6, 8.0, 3.8], size=9)

# ================================================================== 9. TEAM COLLABORATION
H1(9, "Team collaboration")
box(["After we agreed on the problem on 11 November, we split the work by role. The data analyst downloaded and checked "
     "21 years of data while the data scientist wrote the design, so that by 16 November the data, the plan and the "
     "code skeleton were ready together.",
     "From 16 to 26 November we built the baselines and the evaluation harness before the model, so that every model "
     "would be judged against the same yardstick. The prototype builder then trained the graph model on rented cloud "
     "GPUs, and the team met after each result to decide the next step: the generative model, then the hybrid model, "
     "then MarketCast-Q.",
     "From 5 to 6 December the testers ran the pre-registered gates and a review that found and fixed real bugs. When "
     "the fresh-years check showed that the return claim did not hold, the whole team agreed to withdraw it and say so "
     "openly. From 8 December our user tested the dashboard and the trader’s hub, and their requests led to the "
     "confidence-based ranges and the option-implied volatility trial.",
     "Writing every decision in a shared progress log, and writing every pass mark before seeing the result, kept the "
     "team honest and made it easy for everyone to follow the work."])

# ================================================================== 10. INDIVIDUAL LEARNING REFLECTION
H1(10, "Individual learning reflection")
NAMES = {k: v.replace(", ", " and ") for k, v in R.items()}
for role, text in (
        ("Leader", "Planning a project with a fixed pass mark for every test taught me to decide what counts as success "
                   "before seeing the result. Keeping the log every day made the whole team calmer."),
        ("Data scientist", "I learnt how weather-forecasting AI works and how to adapt it to markets. The biggest lesson "
                           "was that a fair test matters more than a bigger model."),
        ("Data analyst", "Cleaning 8.69 million rows showed me how easily data can lie: unadjusted splits, missing "
                         "delisted companies and facts used before they were known."),
        ("Designer and prototype builder", "Building a graph Transformer, training it on cloud GPUs and turning its "
                                           "output into simple pages taught me to make complex AI usable."),
        ("Communications leader and video producer", "Explaining tide, current and swimmer to people without a "
                                                     "finance background helped me understand the model better myself."),
        ("Testing", "Finding real bugs and watching a promising result disappear on fresh years taught me why honest "
                    "testing is the most important part of AI.")):
    para(f"**Team member name:** {NAMES[role]}   (*{role}*)", "left", 10.5, 3)
    box(text)

# ================================================================== SOURCE CODE
H1(None, "Source Code (key parts of our Python code)")
para("The full project has about 17,000 lines of Python in 14 packages. Three short, central parts are shown below.",
     size=10, italic=True, color=GREY)
box(["**Complete code on GitHub:** https://github.com/Sanivarapu-Yaswanth-Reddy/Market-Cast-2",
     "All of the code, the 260 automated tests, the configuration files and the instructions to run the project. "
     "Data, trained model files and account keys are not included."])
H3("1. The market-mood noise layer (src/marketcast/model/fgn.py)")
code('''class CondLN(nn.Module):
    """LayerNorm whose gain and bias are shifted by the noise embedding, separately per node type."""

    def __init__(self, d: int, cond_dim: int = 128, n_types: int = N_NODE_TYPES):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.gamma = nn.Linear(cond_dim, d)
        self.beta = nn.Linear(cond_dim, d)
        self.type_gain_g = nn.Parameter(torch.ones(n_types, d))
        self.type_gain_b = nn.Parameter(torch.ones(n_types, d))
        for lin in (self.gamma, self.beta):
            nn.init.zeros_(lin.weight)        # start as the plain model:
            nn.init.zeros_(lin.bias)          # every future identical at first

    def forward(self, x, c, node_type):
        y = self.ln(x)
        if c is None:
            return y
        g = self.gamma(c).unsqueeze(1) * self.type_gain_g[node_type].unsqueeze(0)
        b = self.beta(c).unsqueeze(1) * self.type_gain_b[node_type].unsqueeze(0)
        return y * (1.0 + g) + b''')
H3("2. Tide + current + swimmer (src/marketcast/model/q_heads.py, part of forward)")
code('''# ---- tide (the market): median and spread from the market head's quantiles
mu_m = tq[:, I50]
sd_m = ((tq[:, I90] - tq[:, I10]) / (2.0 * Z90)).clamp_min(1e-6)
# ---- current (the sector): sector medians, demeaned so sectors explain differences
mu_s = self.mu_s(self.sector(x["Es"]))
mu_s = mu_s - _wmean(mu_s, x["sec_w"])
# ---- swimmer (the stock): its own median, scaled by lambda_h (starts near zero)
lam = torch.sigmoid(self.theta)
mu_e = self.mu_e(hs)
mu_e = mu_e - _wmean(mu_e, x["stock_w"])
# ---- location in the stock's own units
loc = (x["beta"].unsqueeze(-1) * sig_m * mu_m.unsqueeze(0)
       + (gamma * sig_s[sec0]).unsqueeze(-1) * mu_s[sec0]) / sig.unsqueeze(-1) + lam * mu_e''')
H3("3. Live volatility and confidence-based ranges (src/marketcast/live/har.py)")
code('''def predict_var(m: dict, x: np.ndarray, h: int) -> np.ndarray:
    """Features -> forecast variance over the next h sessions (HAR on 15-minute realised variance)."""
    c = np.asarray(m["coef"])
    return h * np.exp(c[0] + x @ c[1:] + m["s2"] / 2)


def range_k(rm: dict, c: np.ndarray) -> np.ndarray:
    """Confidence inputs -> the range multiplier (fixed 1.645 when no range model is given)."""
    if not rm:
        return np.full(len(c), Z90)
    g = np.asarray(rm["coef"])
    return np.exp(g[0] + c @ g[1:])''')

# ================================================================== 11. VIDEO LINK
H1(11, "Video Link")
box(["**Team video URL:** https://claude.ai/artifact/5zV7hG5SGy6D698VVxftCa",
     "**File:** MarketCast_video.mp4 (1 minute 55 seconds, 720p, narrated with subtitles, final edit in Descript). Made on 13-12-2026 "
     "from real material: screen recordings of the working app, the project’s own source code and the real test run."])
H2("11.1 Storyboard")
table(["#", "Scene", "What is shown", "Source"], [
    ["1", "Introduction", "Project title and the kind of AI used, over the live dashboard", "Dashboard screen"],
    ["2", "Project at a glance", "21 years of data, 8.69 M rows, ~500 stocks, 260 tests; the nightly chain from NSE files to the app", "Project numbers"],
    ["3", "The code: no peeking", "The point-in-time query in src/marketcast/pit/store.py, lines 93–107", "Real source code"],
    ["4", "How the model works", "60 days of a stock → Transformer → state; messages passing on the real sector web", "Model graph data"],
    ["5", "The code: market moods", "CondLN in src/marketcast/model/fgn.py beside 16 random numbers changing per future", "Real source code"],
    ["6", "From futures to a forecast", "1,000 paths drawn one by one, then the 80 % and 90 % bands", "Animation (illustrative paths)"],
    ["7", "The model, tested", "The test suite in a terminal: 260 passed in 260.47 s", "Real test run"],
    ["8", "Demo: research dashboard", "Picking a scenario source (the fast baseline is shown), running scenarios, the fan chart and the market and sector view", "Screen recording"],
    ["9", "Demo: trader’s hub", "Today’s market move, its expected range and stock ranges from 15-minute bars", "Screen recording"],
    ["10", "Results", "Volatility 30–45 % better on fresh years; direction claim withdrawn", "Fresh-years check"],
    ["11", "Close", "“Risk, not tips.”", "–"],
], [0.8, 3.6, 8.6, 3.4], size=9)

# ------------------------------------------------------------------ 4. close the new section and move it in place
end_p = doc.add_paragraph()
_track(end_p._p)
sect = proto_sect if proto_sect is not None else copy.deepcopy(doc.sections[0]._sectPr)
for tag in ("w:headerReference", "w:footerReference", "w:titlePg"):
    for e in sect.findall(qn(tag)):
        sect.remove(e)
ty = sect.find(qn("w:type"))
if ty is None:
    ty = OxmlElement("w:type")
    sect.insert(0, ty)
ty.set(qn("w:val"), "nextPage")
mar = sect.find(qn("w:pgMar"))
for k, v in (("w:top", 1134), ("w:bottom", 1134), ("w:left", 1134), ("w:right", 1134)):
    mar.set(qn(k), str(v))
end_p._p.get_or_add_pPr().append(sect)
for el in NEW:
    APPENDIX.addprevious(el)


# ------------------------------------------------------------------ 5. clean front pages (cover, certificate, acknowledgement)
# The template builds these three pages from stacks of empty paragraphs, spaces and tabs, so its signature lines and
# colons do not line up and its certificate spills onto a blank page. They are rebuilt here in the template's own font
# (Bookman Old Style) and colours, with real tables for alignment; the school logo is the template's own picture.
SERIF = "Bookman Old Style"
RED, GREEN_S = RGBColor(0xC0, 0x00, 0x00), RGBColor(0x00, 0x80, 0x00)
fkids = list(body)
front_end = next(i for i, k in enumerate(fkids) if k.tag == qn("w:p") and text_of(k).strip() == "AI PROJECT LOGBOOK")
while front_end > 0 and not text_of(fkids[front_end - 1]).strip() and fkids[front_end - 1].find(".//" + qn("w:drawing")) is not None:
    front_end -= 1                                  # keep the partner page's own decoration with it
logo_src = next(k for k in fkids[:front_end] if k.find(".//" + qn("w:drawing")) is not None)
part_end = next(i for i in range(front_end, len(fkids)) if fkids[i].find(".//" + qn("w:sectPr")) is not None)
for k in fkids[front_end:part_end]:                 # the "Resource for Students" partner page is left out
    body.remove(k)
FIRST_KEEP = fkids[part_end]
for r in FIRST_KEEP.findall(qn("w:r")):             # its section break stays (it ends the front pages), its logos go
    FIRST_KEEP.remove(r)
logo_el = copy.deepcopy(logo_src)
for k in fkids[:front_end]:
    body.remove(k)
FRONT = []


def fpar(text="", size=12, bold=False, italic=False, color=None, align="center", before=0, after=0, underline=False,
         line=1.0, keep=False):
    q = doc.add_paragraph()
    FRONT.append(q._p)
    q.alignment = {"center": WD_ALIGN_PARAGRAPH.CENTER, "left": WD_ALIGN_PARAGRAPH.LEFT,
                   "justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    pf = q.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), line
    pf.keep_with_next = keep
    if text:
        r = q.add_run(text)
        _serif(r, size, bold, italic, color, underline)
    return q


def _serif(r, size, bold=False, italic=False, color=None, underline=False):
    r.font.name = SERIF
    rpr = r._r.get_or_add_rPr()
    f = rpr.find(qn("w:rFonts"))
    if f is None:
        f = OxmlElement("w:rFonts")
        rpr.insert(0, f)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        f.set(qn(a), SERIF)
    r.font.size = Pt(size)
    r.bold, r.italic, r.underline = bold, italic, underline
    if color is not None:
        r.font.color.rgb = color


def fbreak():
    q = doc.add_paragraph()
    FRONT.append(q._p)
    q.paragraph_format.space_after = Pt(0)
    q.add_run().add_break(WD_BREAK.PAGE)


def ftable(rows, cols, widths, borders=True):
    t = doc.add_table(rows=rows, cols=cols)
    FRONT.append(t._tbl)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if borders:
        _tbl_borders(t, "404040", 6)
    else:
        tblPr = t._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "nil")
            b.append(e)
        tblPr.append(b)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    return t


def cell_text(c, text, size=11, bold=False, align="left", italic=False, color=None):
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    c.text = ""
    c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    q = c.paragraphs[0]
    q.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    q.paragraph_format.space_after = Pt(0)
    if text:
        _serif(q.add_run(text), size, bold, italic, color)
    return q


def row_height(row, cm):
    from docx.enum.table import WD_ROW_HEIGHT_RULE
    row.height = Cm(cm)
    row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST


# ---- cover
fpar("ARTIFICIAL INTELLIGENCE (843)", 20, True, color=RED, underline=True, before=10)
fpar("INVESTIGATORY PROJECT", 20, True, color=RED, underline=True, after=40)
fpar("PROJECT TITLE", 11, True, color=RGBColor(0x59, 0x59, 0x60), after=4)
fpar("MARKETCAST", 22, True, color=RGBColor(0x1E, 0x1E, 0x22), after=2)
fpar("A Probabilistic Scenario Engine for Indian Equities", 13, False, True, after=40)
fpar("ACADEMIC YEAR", 13, True, after=2)
fpar("2026 \u2013 2027", 13, True, after=18)
# the template's logo floats (text wraps round it); place the same picture inline and centred instead
blip = logo_el.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
rid = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
import io
lp = fpar("", after=0)
lp.add_run().add_picture(io.BytesIO(doc.part.related_parts[rid].blob), width=Cm(4.2))
fpar("DELHI PUBLIC SCHOOL", 26, True, color=GREEN_S, before=18, after=2)
fpar("NACHARAM  |  SECUNDERABAD", 12, True, after=48)
fpar("SUBMITTED BY", 11, False, True, after=6)
cov = ftable(2, 2, [5.6, 8.4])
for i, (lab, val) in enumerate((("NAME OF THE TEAM", PEOPLE["team_name"]), ("CLASS", PEOPLE["class"]))):
    cell_text(cov.rows[i].cells[0], lab, 10.5, True)
    cell_text(cov.rows[i].cells[1], val, 11)
    row_height(cov.rows[i], 1.15)
fbreak()

# ---- certificate
fpar("CERTIFICATE", 20, True, underline=True, before=40, after=40)
cert = fpar("", 12.5, align="justify", line=2.0, after=0)
_serif(cert.add_run("This is to certify that "), 12.5)
_serif(cert.add_run(PEOPLE["team_name"]), 12.5, True)
_serif(cert.add_run(f" ({', '.join(PEOPLE['members'][:-1])} and {PEOPLE['members'][-1]}) of class {PEOPLE['class']} have "
                    "completed the Artificial Intelligence investigatory project titled "), 12.5)
_serif(cert.add_run("\u201cMarketCast: A Probabilistic Scenario Engine for Indian Equities\u201d"), 12.5, True)
_serif(cert.add_run(" prescribed by the CBSE under the AISSCE practical course in the Computer Lab of this school "
                    "during the academic year 2026\u201327."), 12.5)
fpar("", after=70)
sig = ftable(2, 2, [7.3, 7.3], borders=False)
for i, (left, right) in enumerate((("Signature of the Teacher", "Signature of the Examiner"),
                                   ("Signature of the Principal", "Signature of the Vice Principal"))):
    for j, lab in enumerate((left, right)):
        c = sig.rows[i].cells[j]
        q = cell_text(c, "________________________", 11, align="left" if j == 0 else "right")
        q2 = c.add_paragraph()
        q2.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
        q2.paragraph_format.space_before = Pt(4)
        _serif(q2.add_run(lab), 11.5, True)
    row_height(sig.rows[i], 3.4)
fbreak()

# ---- acknowledgement
fpar("ACKNOWLEDGEMENT", 18, True, underline=True, before=40, after=30)
for txt in (f"We would like to express our special thanks of gratitude to our teacher, {PEOPLE['teacher']}, PGT, as well as "
            f"our principal, {PEOPLE['principal']}, who gave us the golden opportunity to do this wonderful project on "
            "the topic \u201cMarketCast: A Probabilistic Scenario Engine for Indian Equities\u201d, which also helped "
            "us in doing a lot of research, and we came to know about so many new things. We are really thankful "
            "to them.",
            "Secondly, we would also like to thank our parents and friends, who helped us a lot in finalising this "
            "project within the limited time frame."):
    q = fpar(txt, 12.5, align="justify", line=1.8, after=12)
    q.paragraph_format.first_line_indent = Cm(1.2)
fpar("", after=40)
det = ftable(3, 3, [5.4, 0.6, 7.2], borders=False)
for i, (lab, val) in enumerate((("Name of the Team", PEOPLE["team_name"]), ("Class", PEOPLE["class"]),
                                ("Signature", "_______________________________"))):
    cell_text(det.rows[i].cells[0], lab, 12, True)
    cell_text(det.rows[i].cells[1], ":", 12, True, align="center")
    cell_text(det.rows[i].cells[2], val, 12)
    row_height(det.rows[i], 1.25)
fbreak()

_last = FRONT.pop()                                 # the section break already starts a new page
_last.getparent().remove(_last)
for el in FRONT:
    FIRST_KEEP.addprevious(el)


# ------------------------------------------------------------------ 6. clean project-details page
dk = list(body)
d0 = next(i for i, k in enumerate(dk) if k.tag == qn("w:p") and text_of(k).strip() == "AI Project Logbook")
d1 = next(i for i in range(d0, len(dk)) if dk[i].tag == qn("w:p") and dk[i].find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None)
SECT_P = dk[d1]
for k in dk[d0:d1]:
    body.remove(k)
for r in SECT_P.findall(qn("w:r")):
    SECT_P.remove(r)
ppr = SECT_P.find(qn("w:pPr"))
for tag in ("w:pBdr", "w:ind", "w:tabs"):
    for e in ppr.findall(qn(tag)):
        ppr.remove(e)
DET = []


def dpar(text="", size=11, bold=False, color=None, align="left", before=0, after=0):
    q = doc.add_paragraph()
    DET.append(q._p)
    q.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER}[align]
    q.paragraph_format.space_before, q.paragraph_format.space_after = Pt(before), Pt(after)
    if text:
        _font(q.add_run(text), size, bold, color=color)
    return q


dpar("AI PROJECT LOGBOOK", 24, True, RGBColor(0x1E, 0x1E, 0x22), "center", before=40, after=4)
dpar("Project details", 13, False, TEAL, "center", after=34)
info = [("Project name", TITLE), ("School name", "Delhi Public School, Nacharam"), ("Year / Class", f"2026\u201327  /  Class {PEOPLE['class']}"),
        ("Teacher name", PEOPLE["teacher"]), ("Teacher email", PEOPLE["teacher_email"]),
        ("Team members", f"1)  {PEOPLE['members'][0]}")] + [("", f"{k})  {m}") for k, m in enumerate(PEOPLE["members"][1:], 2)]
dt = doc.add_table(rows=len(info), cols=2)
DET.append(dt._tbl)
dt.alignment = WD_TABLE_ALIGNMENT.CENTER
_tbl_borders(dt, "C8C8CE", 4)
tb = dt._tbl.tblPr.find(qn("w:tblBorders"))
for side in ("top", "left", "right", "insideV"):
    tb.find(qn(f"w:{side}")).set(qn("w:val"), "nil")
for i, (lab, val) in enumerate(info):
    a, b = dt.rows[i].cells
    a.width, b.width = Cm(4.6), Cm(11.4)
    for c, txt, bold in ((a, lab.upper(), True), (b, val, i == 0)):
        c.text = ""
        q = c.paragraphs[0]
        q.paragraph_format.space_before = Pt(7)
        q.paragraph_format.space_after = Pt(7)
        if txt:
            _font(q.add_run(txt), 10 if c is a else 11, bold, color=GREY if c is a else INK)
    from docx.enum.table import WD_ROW_HEIGHT_RULE
    dt.rows[i].height, dt.rows[i].height_rule = Cm(1.0), WD_ROW_HEIGHT_RULE.AT_LEAST
for el in DET:
    SECT_P.addprevious(el)

doc.save(OUT)
print("saved", OUT, "figures:", FIG[0])
