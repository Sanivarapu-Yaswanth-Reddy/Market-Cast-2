"""Builds the computer science investigatory project report on MarketCast (Word file).

Layout: title page, certificate, acknowledgement, index, then the chapters, with the model's
architecture and working at the centre. Diagrams come from dev/report_diagrams.py and screenshots
from the running dashboard, all in dev/report_assets.

    python dev/build_project_report.py <output .docx>

Then dev/finish_project_report.ps1 opens it in Word, fills in the index and saves the PDF.
"""
import os
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = sys.argv[1]

# names come from the git-ignored dev/report_people.json (dev/report_people.example.json is the public stand-in)
import json
_pf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_people.json")
if not os.path.exists(_pf):
    _pf = _pf.replace("report_people.json", "report_people.example.json")
with open(_pf, encoding="utf-8") as _f:
    PEOPLE = json.load(_f)
MEMBERS = PEOPLE["members"]
BOLD = [f"**{m}**" for m in MEMBERS]          # names are bold wherever they appear
MEMBERS_TEXT = ", ".join(BOLD[:-1]) + " and " + BOLD[-1]
# optional 2nd argument: a student's name -> an individual copy (own name and class on the cover, certificate, details)
STUDENT = None
if len(sys.argv) > 2:
    STUDENT = next(x for x in PEOPLE["students"] if x["name"] == sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "report_assets")
ICON = os.path.join(A, "dps_logo.png")   # school logo

RED = RGBColor(0xC0, 0x00, 0x00)
BLUE = RGBColor(0x1F, 0x6F, 0xC1)
GREEN = RGBColor(0x0B, 0x73, 0x6B)
INK = RGBColor(0x1E, 0x1E, 0x22)
GREY = RGBColor(0x59, 0x59, 0x60)
FONT = "Arial"
YEAR = "2026-27"
TITLE = "MARKETCAST: A PROBABILISTIC SCENARIO ENGINE FOR INDIAN EQUITIES"

doc = Document()

# ------------------------------------------------------------------ page set-up
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.top_margin = sec.bottom_margin = Cm(2.3)
sec.left_margin = sec.right_margin = Cm(2.3)
sec.footer_distance = Cm(1.2)


def page_border(section):
    sp = section._sectPr
    b = OxmlElement("w:pgBorders")
    b.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "12")
        e.set(qn("w:space"), "24")
        e.set(qn("w:color"), "000000")
        b.append(e)
    sp.append(b)


def add_field(run, code):
    for kind, text in (("begin", None), (None, code), ("separate", None), (None, "1"), ("end", None)):
        if kind:
            f = OxmlElement("w:fldChar")
            f.set(qn("w:fldCharType"), kind)
            run._r.append(f)
        elif text == code:
            t = OxmlElement("w:instrText")
            t.set(qn("xml:space"), "preserve")
            t.text = code
            run._r.append(t)
        else:
            t = OxmlElement("w:t")
            t.text = text
            run._r.append(t)


page_border(sec)
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run()
r.font.name, r.font.size = FONT, Pt(10)
add_field(r, "PAGE")

# ------------------------------------------------------------------ styles
st = doc.styles["Normal"]
st.font.name, st.font.size, st.font.color.rgb = FONT, Pt(11), INK
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.2

for name, size, color in (("Heading 1", 20, RED), ("Heading 2", 13, BLUE), ("Heading 3", 11.5, BLUE)):
    h = doc.styles[name]
    h.font.name, h.font.size, h.font.bold, h.font.color.rgb = FONT, Pt(size), True, color
    h.font.italic = False
    rpr = h.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]
    h.paragraph_format.space_before = Pt(14 if name != "Heading 1" else 0)
    h.paragraph_format.space_after = Pt(8 if name == "Heading 1" else 4)
    h.paragraph_format.keep_with_next = True
doc.styles["Heading 1"].paragraph_format.page_break_before = True


def mark_division(style, side, color, size, space, fill=None):
    """Subtle marker for a division: a thin coloured rule on one side of the heading, and optionally a pale band."""
    pPr = doc.styles[style].element.get_or_add_pPr()
    b, e = OxmlElement("w:pBdr"), OxmlElement(f"w:{side}")
    for k, v in (("val", "single"), ("sz", size), ("space", space), ("color", color)):
        e.set(qn(f"w:{k}"), str(v))
    b.append(e)
    new = [b]
    if fill:
        sh = OxmlElement("w:shd")
        for k, v in (("val", "clear"), ("color", "auto"), ("fill", fill)):
            sh.set(qn(f"w:{k}"), v)
        new.append(sh)
    spacing = pPr.find(qn("w:spacing"))              # the schema wants borders and shading before spacing
    for x in new:
        spacing.addprevious(x)


mark_division("Heading 1", "bottom", "DFA3A3", 8, 4)
mark_division("Heading 2", "left", "1F6FC1", 18, 6, "F1F6FC")
for lvl in ("TOC 1", "TOC 2"):
    try:
        s = doc.styles[lvl]
    except KeyError:
        from docx.enum.style import WD_STYLE_TYPE
        s = doc.styles.add_style(lvl, WD_STYLE_TYPE.PARAGRAPH)
    s.font.name, s.font.size = FONT, Pt(10 if lvl == "TOC 1" else 9.5)
    s.font.bold = lvl == "TOC 1"
    s.paragraph_format.space_after = Pt(1 if lvl == "TOC 1" else 0)
    s.paragraph_format.line_spacing = 1.0
    s.paragraph_format.left_indent = Cm(0 if lvl == "TOC 1" else 0.6)


# ------------------------------------------------------------------ helpers
def runs(p, text, size=None, color=None, italic=False):
    """Add text with **bold** and *italic* spans."""
    for part in re.split(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*)", text):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**") and len(part) > 4
        ital = not bold and part.startswith("*") and part.endswith("*") and len(part) > 2
        r = p.add_run(part[2:-2] if bold else part[1:-1] if ital else part)
        r.bold = bold
        r.italic = italic or ital
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    return p


def P(text, align="justify", **kw):
    p = doc.add_paragraph()
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    return runs(p, text, **kw)


def H1(text):
    return doc.add_heading(text, level=1)


def H2(text):
    return doc.add_heading(text, level=2)


def H3(text):
    return doc.add_heading(text, level=3)


def bullets(items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        runs(p, it)


def numbered(items):
    for i, it in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.space_after = Pt(4)
        runs(p, f"{i}.  " + it)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), hex_fill)
    tcPr.append(s)


def table(header, rows, widths=None, size=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(size), RGBColor(0xFF, 0xFF, 0xFF)
        shade(c, "1F6FC1")
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            runs(cells[i].paragraphs[0], v, size=size)
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(0)
            if k % 2:
                shade(cells[i], "EEF4FB")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    keep_together(t)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


FIG = [0]


def keep_together(t):
    """Stop a table from breaking across pages: rows cannot split and each row keeps with the next."""
    for k, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        if k < len(t.rows) - 1:
            for c in row.cells:
                for para in c.paragraphs:
                    para.paragraph_format.keep_with_next = True


def figure(path, caption, width=15.5):
    """Centred picture with a numbered caption ("Figure n: ..."; screens pass their own "Screen n: ...")."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(width))
    if not caption.startswith("Screen"):
        FIG[0] += 1
        caption = f"Figure {FIG[0]}: {caption}"
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    runs(c, caption, size=9.5, color=GREY, italic=True)
    c.paragraph_format.space_after = Pt(10)


def cell_border(cell, **sides):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        val, sz, col = sides.get(side, ("nil", 0, "auto"))
        e.set(qn("w:val"), val)
        if val != "nil":
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), col)
        b.append(e)
    tcPr.append(b)


def callout(label, text, kind="teal"):
    """A shaded note with a coloured bar on the left: plain-language explanations and key results."""
    fill, bar, colr = {"teal": ("E3F5F2", "0D736B", GREEN), "amber": ("FFF5DB", "B87800", RGBColor(0xB8, 0x78, 0x00))}[kind]
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    c.width = Cm(16)
    shade(c, fill)
    cell_border(c, left=("single", 36, bar))
    p = c.paragraphs[0]
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(label.upper())
    r.bold, r.font.size, r.font.color.rgb = True, Pt(8.5), colr
    p2 = c.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p2.paragraph_format.space_after = Pt(4)
    runs(p2, text, size=10)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def tiles(items, per_row=3):
    """Key numbers as coloured tiles: a big figure with a short label under it."""
    fills = ["0D736B", "1F6FC1", "B87800"]
    rows = (len(items) + per_row - 1) // per_row
    t = doc.add_table(rows=rows, cols=per_row)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, (big, small) in enumerate(items):
        c = t.rows[k // per_row].cells[k % per_row]
        c.width = Cm(5.2)
        shade(c, fills[k % 3])
        cell_border(c, top=("single", 24, "FFFFFF"), bottom=("single", 24, "FFFFFF"),
                    left=("single", 24, "FFFFFF"), right=("single", 24, "FFFFFF"))
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(big)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(20), RGBColor(0xFF, 0xFF, 0xFF)
        p2 = c.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(6)
        r = p2.add_run(small)
        r.font.size, r.font.color.rgb = Pt(8.5), RGBColor(0xFF, 0xFF, 0xFF)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def gap(n=1, size=11):
    for _ in range(n):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.add_run().font.size = Pt(size)


def no_borders(t):
    tbl = t._tbl
    tblPr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "nil")
        b.append(e)
    tblPr.append(b)



# ================================================================== 1. title page
gap(2)
P("COMPUTER SCIENCE INVESTIGATORY PROJECT", "center", size=20, color=RED).runs[0].bold = True
gap(1)
p = P("TITLE: **" + TITLE + "**", "center", size=12.5)
gap(2)
p = P("**ACADEMIC YEAR**", "center", size=12)
p.paragraph_format.space_after = Pt(0)
P("**" + YEAR + "**", "center", size=12)
gap(1)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(ICON, width=Cm(3.4))
gap(1)
P("DELHI PUBLIC SCHOOL", "center", size=16, color=GREEN).runs[0].bold = True
P("**NACHARAM, SECUNDERABAD**", "center", size=10.5)
gap(3)
p = P("SUBMITTED BY", "center", size=10, italic=True)
p.paragraph_format.space_after = Pt(2)
t = doc.add_table(rows=3, cols=2)
t.style = "Table Grid"
t.alignment = WD_TABLE_ALIGNMENT.CENTER
_cover_rows = ((("NAME OF THE STUDENT", STUDENT["name"] + " (" + PEOPLE["team_name"] + ")"), ("CLASS", STUDENT["class"]),
                ("PROJECT TEAM", "\n".join(MEMBERS))) if STUDENT else
               (("NAME OF THE TEAM", PEOPLE["team_name"]), ("CLASS", PEOPLE["class"]),
                ("TEAM MEMBERS", "\n".join(MEMBERS))))
for i, (lab, val) in enumerate(_cover_rows):
    t.rows[i].cells[0].text = ""
    r = t.rows[i].cells[0].paragraphs[0].add_run(lab)
    r.bold, r.font.size = True, Pt(9.5)
    t.rows[i].cells[1].text = val
    for q in t.rows[i].cells[1].paragraphs:
        for rr in q.runs:
            rr.font.size = Pt(10)
            rr.bold = True
    t.rows[i].cells[0].width, t.rows[i].cells[1].width = Cm(5.5), Cm(8.5)
    t.rows[i].height = Cm(0.9)

# ================================================================== 2. certificate
p = doc.add_paragraph()
p.add_run().add_break(WD_BREAK.PAGE)
gap(4)
P("**CERTIFICATE**", "center", size=15).runs[0].underline = True
gap(2)
_cert_who = (("**" + STUDENT["name"] + "** of class **" + STUDENT["class"] + "**, a member of the project team **" +
              PEOPLE["team_name"] + "** (" + MEMBERS_TEXT + "), has") if STUDENT else
             ("**" + PEOPLE["team_name"] + "** (" + MEMBERS_TEXT + ") of class " + PEOPLE["class"] + " have"))
p = P("This is to certify that " + _cert_who +
      " completed the computer science investigatory project titled **“MarketCast: A "
      "Probabilistic Scenario Engine for Indian Equities”** prescribed by the CBSE under the AISSCE practical "
      "course of this school during the academic year " + YEAR + ".")
p.paragraph_format.line_spacing = 2.0
gap(4)
t = doc.add_table(rows=2, cols=2)
no_borders(t)
for (i, j), lab in zip(((0, 0), (0, 1), (1, 0), (1, 1)), ("Signature of the Teacher", "Signature of the Principal",
                                                          "Signature of the Examiner", "Signature of the Vice Principal")):
    c = t.rows[i].cells[j]
    c.text = ""
    for _ in range(3 if i else 0):
        c.add_paragraph()
    para = c.paragraphs[-1]
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
    rr = para.add_run(lab)
    rr.bold = True
    t.rows[i].height = Cm(3.2)

# ================================================================== 3. acknowledgement
p = doc.add_paragraph()
p.add_run().add_break(WD_BREAK.PAGE)
gap(4)
P("**ACKNOWLEDGEMENT**", "center", size=15)
gap(1)
for text in (
    "We would like to express our sincere gratitude to our teacher, **" + PEOPLE["teacher"] + "**, PGT Computer Science, "
    "and to our principal, **" + PEOPLE["principal"] + "**, for giving us the opportunity to work on this project, "
    "“MarketCast: A Probabilistic Scenario Engine for Indian Equities”. Working on it taught us a great "
    "deal about programming, data engineering, machine learning, statistics and the honest testing of a model, and "
    "we are truly thankful to them.",
    "We would also like to thank our parents and friends, who supported and encouraged us through the long months of "
    "collecting data, training and testing, and who helped us finish this project within the limited time frame.",
):
    p = P(text, italic=True)
    p.paragraph_format.first_line_indent = Cm(1.2)
    p.paragraph_format.line_spacing = 1.8
gap(2)
_team_nb = "; ".join(m.replace(" ", "\u00a0") for m in MEMBERS)
for lab, val in ((("Name of the Student", STUDENT["name"] + " (" + PEOPLE["team_name"] + ")"), ("Class", STUDENT["class"]),
                  ("Project Team", _team_nb), ("Signature", "")) if STUDENT else
                 (("Name of the Team", PEOPLE["team_name"]), ("Class", PEOPLE["class"]),
                  ("Team Members", _team_nb), ("Signature", ""))):
    p = P(f"**{lab}**\t: " + (f"**{val}**" if val else ""), "left")
    p.paragraph_format.tab_stops.add_tab_stop(Cm(5))
    p.paragraph_format.left_indent = Cm(5)            # hanging indent: a long value wraps under itself, not under the label
    p.paragraph_format.first_line_indent = Cm(-5)
    p.paragraph_format.space_after = Pt(14)

# ================================================================== 4. index
p = doc.add_paragraph()
p.add_run().add_break(WD_BREAK.PAGE)
p = P("INDEX", "left", size=22)
p.runs[0].underline = True
p = doc.add_paragraph()
add_field(p.add_run(), 'TOC \\o "1-2" \\h \\z \\u')

# ================================================================== project log
H1("Project Log")
P("The work was done between 2 November and 22 December 2026. The table is the team's log; the full plan, meeting "
  "minutes and communication rules are in the AI Project Logbook.")
table(["Date", "Work done", "By"], [
    ["02-11-2026 to 08-11-2026", "Readings on AI weather models and volatility research; set up the project folder, Python environments and Git", BOLD[0] + "; " + BOLD[1]],
    ["09-11-2026 to 11-11-2026", "Background reading on NSE data and SEBI rules; team meeting to choose the problem", BOLD[0]],
    ["12-11-2026 to 15-11-2026", "Users and their problems, empathy map, brainstorming of solutions", BOLD[2]],
    ["16-11-2026 to 17-11-2026", "Product spec, data contract and model architecture written", BOLD[0]],
    ["13-11-2026 to 20-11-2026", "Data collection and preparation: NSE, FRED, IIMA, RBI, NSDL; splits, bonuses, survivorship, point-in-time stamps", BOLD[1]],
    ["26-11-2026 to 02-12-2026", "Baselines, first cloud training of the graph Transformer, hybrid model for long horizons", BOLD[0] + "; " + BOLD[1]],
    ["03-12-2026 to 05-12-2026", "MarketCast-Q heads and calibration; intraday 15-minute bars from Angel One", BOLD[0] + "; " + BOLD[1]],
    ["05-12-2026 to 06-12-2026", "Pre-registered gates on folds F5–F7; review, bug fixes and the fresh-years check", BOLD[3]],
    ["06-12-2026 to 08-12-2026", "Research dashboard and the live trader’s hub", BOLD[0] + "; " + BOLD[1]],
    ["08-12-2026 to 12-12-2026", "Live hub tests (HAR-X, confidence ranges, option-implied volatility); users test the prototype; market-mood test", BOLD[3]],
    ["13-12-2026 to 14-12-2026", "Project report and logbook written", BOLD[0]],
    ["13-12-2026 to 20-12-2026", "Video script, demo recordings, narration and editing", BOLD[2] + "; " + BOLD[4]],
    ["21-12-2026 to 22-12-2026", "Final review of the report, logbook and video", BOLD[0]],
], [4.0, 9.6, 2.8], size=9)

# ================================================================== abstract
H1("Abstract")
P("Nobody can say exactly where a share price will be next month. But it is possible to say **how wide the range "
  "of likely outcomes is**, how the market as a whole might move, and which sectors would be hit hardest if things "
  "go wrong. This is the same change that weather forecasting went through: instead of one forecast (“32 "
  "degrees tomorrow”), a modern forecast gives many possible futures and the chance of each (“70% chance "
  "of rain”).")
P("This project, **MarketCast**, is a **probabilistic scenario engine for the Indian stock market**. For a "
  "chosen trading day, it reads only what was truly known at 15:30 that day, and produces **up to 1,000 coherent "
  "possible futures** (scenario paths) for about **500 of the most traded NSE stocks** at the same time, from one "
  "day up to six months ahead. From these paths it reads out each stock’s likely range and volatility, the "
  "odds that the Nifty 50 goes up, sideways or down, the chance of a large fall, and the sectors that would be most "
  "affected. It never gives buy or sell tips.")
P("The model is a **two-stage deep-learning system** inspired by Google DeepMind’s weather models "
  "(GraphCast, GenCast and WeatherNext). Stage 1 is a **17.3-million-parameter graph Transformer** that reads 60 "
  "days of history for every stock and passes messages along a **sector fabric**: market → 13 macro sectors "
  "→ 23 sectors → 27 industries → stocks. Random “market mood” noise inside the network "
  "makes each pass a different but realistic future. Stage 2, **MarketCast-Q**, splits every stock’s move "
  "into a **tide** (the whole market), a **current** (its sector) and a **swimmer** (the stock itself), calibrates "
  "the ranges, and joins all horizons with a factor t-copula.")
P("Every claim was tested the honest way: 21 years of survivorship-free NSE data (8.69 million price rows), "
  "walk-forward folds, a sealed vault, and pre-registered pass/fail gates against classical baselines such as "
  "EWMA and GARCH. The result is clear and honest: the model’s **volatility forecasts are 30–45% better** "
  "than the standard methods, also on fresh years it never saw, while its small edge on the *direction* of "
  "returns did **not** survive the fresh-years check and was withdrawn. A live **trader’s hub** now updates "
  "intraday volatility ranges from 15-minute bars and keeps a tamper-proof record of its own forecasts.")
tiles([
    ("21 years", "of survivorship-free NSE data"), ("8.69 M", "daily price rows"),
    ("~500", "stocks forecast together"), ("1,000", "scenario paths per forecast, by design"),
    ("17.3 M", "parameters in the graph trunk"), ("\u221245%", "volatility error vs GARCH (fresh years)"),
])

# ================================================================== introduction
H1("Introduction")
P("A **stock market forecast** usually means one number: a target price. Such numbers are almost always wrong, "
  "and worse, they hide how uncertain the future is. Professional risk managers care much more about the "
  "**spread of possible outcomes**: how bad could a bad month be, how likely is a 10% fall, and do my stocks fall "
  "together? Answering these questions needs a model that produces whole probability distributions, not single "
  "guesses.")
P("MarketCast began as a question: if computers can now forecast the weather of the entire planet by learning "
  "from decades of past weather, can the same ideas be used to forecast the **risk** of the whole Indian market at "
  "once? Over many versions it grew from simple statistical baselines into a full pipeline: a point-in-time data "
  "warehouse, a feature and target factory, a graph neural network trained on cloud GPUs, an evaluation harness "
  "with sealed test data, a nightly updater, a research dashboard and a live trader’s hub.")

H2("Importance of Probabilistic Market Forecasting")
numbered([
    "**Ranges are honest** – A range such as “between −8% and +9% with 80% confidence” tells a "
    "person how much they could lose, which a single target price cannot.",
    "**Risk is predictable even when direction is not** – Whether a stock goes up tomorrow is close to a coin "
    "toss, but how much it will move is strongly predictable: calm periods stay calm and storms cluster.",
    "**Stocks move together** – In a crash, almost everything falls at once. A useful model must produce "
    "futures in which stocks, sectors and the index move in a *consistent* way.",
    "**Better decisions** – Position size, stop-losses, hedging and diversification all depend on volatility "
    "and on the chance of large falls.",
    "**Learning from mistakes** – A probability forecast can be scored fairly every day, so the model can be "
    "held to account.",
])

H2("Ideas Borrowed from Weather Forecasting")
P("Modern AI weather models such as **GraphCast**, **GenCast** and **WeatherNext** treat the atmosphere as a "
  "graph of points on the globe, encode the current state, pass messages between neighbouring points, and roll the "
  "forecast forward step by step. **FGN (Functional Generative Networks)**, used in WeatherNext 2, adds a small "
  "random vector inside the network so that every run gives a different, physically consistent future, and trains "
  "with the **CRPS** score so that the spread of the runs matches reality. MarketCast copies these ideas and "
  "adapts them to markets:")
table(["Weather model", "MarketCast"], [
    ["Points on the globe", "About 500 stocks, 27 industries, 23 sectors, 13 macro sectors and 1 market node"],
    ["Neighbouring grid points", "Sector tree links, top-10 correlated peers, curated global exposures"],
    ["Temperature, wind, pressure", "~60 channels per stock: returns, volatility, volume, delivery, F&O data"],
    ["Sun position, season (forcings)", "Calendar: weekday, month, expiry week, budget day, results season"],
    ["Ensemble of 50 forecasts", "Up to 1,000 scenario paths per forecast"],
    ["CRPS training and scoring", "Fair CRPS for returns, QLIKE for volatility"],
], widths=[5.5, 10.5])

H2("Technologies Used")
bullets([
    "**Python 3** – The main language for everything: data collection, features, the model, evaluation, the "
    "nightly updater and the web pages (about 17,000 lines in 14 packages).",
    "**PyTorch** – The deep-learning library used to build and train the graph Transformer. The graph "
    "attention layer was written by hand (scatter-softmax) instead of using an extra graph library.",
    "**Parquet and DuckDB** – Column-based files and an in-process SQL engine that store and query the 8.69 "
    "million rows of daily prices quickly on an ordinary laptop.",
    "**pandas and NumPy** – Tables and fast array maths for features, targets and statistics.",
    "**LightGBM and arch** – Gradient-boosted trees and GARCH models, used as strong baselines to beat.",
    "**Google Cloud Vertex AI** – Rented NVIDIA L4 and T4 GPUs for training the large network.",
    "**Angel One SmartAPI** – 15-minute intraday price bars for 1,696 stocks since October 2016.",
    "**HTML, CSS and JavaScript** – The research dashboard and the trader’s hub, served by Python’s "
    "standard-library web server on the user’s own computer.",
    "**pytest and Git** – 260 automated tests and full version history for every change.",
])

H2("Conclusion of Introduction")
P("MarketCast is not a tip machine. It is an attempt to do for market **risk** what modern AI did for the weather: "
  "to describe the range of possible futures honestly and to be scored on it every day. It combines programming, "
  "databases, statistics and deep learning, and shows how the ideas in the CBSE syllabus (functions, modules, "
  "file handling, data handling and SQL) scale up to a real research system.")

# ================================================================== main idea
H1("MarketCast: One Scenario Engine for the Whole Market")
P("Most market models look at one stock at a time. MarketCast’s central idea is that **the whole market is "
  "one system**. A shock to crude oil moves oil companies, paint makers and airlines; a bank result moves the whole "
  "banking sector; a global sell-off moves almost everything. So instead of 500 separate models, MarketCast runs "
  "**one engine** that sees every stock, sector and global signal together and produces futures in which they all "
  "move consistently.")
figure(os.path.join(A, "fig_hub.png"), "MarketCast at the centre of its data sources and outputs", width=14.5)

H3("What the engine answers")
table(["Question", "Answer produced"], [
    ["How much could this stock move?", "Return quantiles (5%, 10% … 95%) and an 80% range at 1 day to 6 months"],
    ["How volatile will it be?", "Forecast realised volatility for each stock and the market basket"],
    ["Where is the Nifty 50 heading?", "Odds of up / sideways / down, using a ±0.5 sigma rule"],
    ["How bad could it get?", "Chance of a drawdown, Value-at-Risk and Expected Shortfall for a portfolio"],
    ["Which sectors are most exposed?", "Sectors ranked by their share of the portfolio’s tail risk"],
], widths=[5.5, 10.5])
P("All of these answers are read from **the same 1,000 paths**, so they can never contradict each other. If the "
  "index falls in a path, the banks and the portfolio fall in that same path too.")
figure(os.path.join(A, "fig_fan.png"), "How many possible futures become one honest range (an illustration with 1,000 simulated paths)")
callout("In simple words", "MarketCast does not say where a price **will** be. It imagines 1,000 believable futures and "
        "tells you how they are spread: most of them land in the dark band, a few land far out in the pale band.")

H3("Three parts: Sense, Simulate, Answer")
bullets([
    "**Sense:** collect every fact with the exact time it became known, and turn 60 days of history into one "
    "“state” for each stock and each global signal.",
    "**Simulate:** pass information around the sector fabric, add random market moods, and generate many "
    "possible futures.",
    "**Answer:** turn the futures into plain numbers (ranges, odds, risk) with ordinary, checkable code. A language "
    "layer may explain them in words, but every number in the text is checked against the code’s numbers.",
])
P("Two strict rules run through the whole project: **numbers come from code, words come from the language layer**, "
  "and **no public views on any individual stock** are published, in line with SEBI rules on research advice.")

# ================================================================== architecture
H1("Architecture of the Model")
P("This chapter explains the model layer by layer, from raw files to scenario paths. The overall design has ten "
  "layers, L0 to L9, grouped into the three parts introduced above.")
figure(os.path.join(A, "fig_architecture.png"), "The ten layers of MarketCast, grouped into Sense, Simulate and Answer", width=14.5)

H2("1. The Data Foundation and the Targets")
P("A forecasting model is only as good as its data, and the most common mistake in market research is "
  "**look-ahead bias**: accidentally using information that was not yet available on the day of the forecast. "
  "MarketCast prevents this by design.")
H3("Data collected")
table(["Source", "What it contains", "Period"], [
    ["NSE cash bhavcopy", "Daily open, high, low, close, volume, turnover; 8,686,602 rows, 4,210 securities", "2005–2026"],
    ["NSE delivery data", "Share of traded quantity actually delivered", "2005–2026"],
    ["NSE F&O bhavcopy", "Futures and options: open interest, put-call ratio, implied volatility", "2010–2026"],
    ["NSE indices", "About 150 indices including the Nifty 50 and India VIX", "2012–2026"],
    ["FRED (US Federal Reserve)", "About 40 global series: US rates, crude oil, dollar, credit spreads", "2005–2026"],
    ["IIMA, RBI, NSDL", "Indian four-factor returns, policy rates, foreign investor flows", "2005–2026"],
    ["Angel One SmartAPI", "15-minute bars for 1,696 stocks", "Oct 2016–2026"],
    ["NSE announcements", "Company filings, collected live for future news features", "2026 onward"],
], widths=[3.8, 9.2, 3], size=9)
H3("Rules that keep the data honest")
bullets([
    "**Point-in-time stamps:** every fact carries a *valid_date* and an *available_at* time. A forecast for day t "
    "may use only facts available by **15:30 IST** on day t. US data dated d is used in India only from d+1.",
    "**Survivorship-free:** companies that were delisted or merged stay in the data. Leaving them out would make the "
    "past look safer than it was.",
    "**One identity per company:** the first nine characters of the ISIN, so a change of ticker symbol does not "
    "break a company’s history.",
    "**Corporate actions:** splits and bonuses are found from price gaps and checked against known cases "
    "(for example Reliance 2017 and HDFC Bank 2019).",
    "**Raw files are never edited:** every download is kept with a hashed manifest, and all tables are rebuilt from it.",
    "**Universe:** the MC500 is MarketCast’s own list of the 500 most traded stocks by six-month traded value, "
    "rebuilt every March and September from data known at the time.",
])
H3("What the model learns to predict")
P("Raw prices are not good targets, because a 2% move means something different for a calm utility and a wild "
  "small-cap. MarketCast therefore predicts scaled quantities:")
bullets([
    "**Log return ℓ** over a horizon h, and the **standardised return z = ℓ / σ̂**, where "
    "σ̂ is an EWMA volatility (λ = 0.94). Dividing by σ̂ makes all stocks comparable.",
    "**Realised variance RV²** = overnight gap² + the Garman–Klass range estimator, and its log, "
    "which is the volatility target.",
    "**Horizons:** 1, 5, 10, 20, 63, 84, 126 and 252 trading sessions (one day up to one year).",
    "**Loss weights** grow with the square root of turnover, so large liquid stocks count more but small ones still matter.",
])

H2("2. The Temporal Encoder (Reading the Past)")
P("The first network layer turns each stock’s recent past into a single vector, its **state**. Every stock "
  "gets a 60-day window of about 60 channels: returns over several lookbacks, momentum, position in the 52-week "
  "range, drawdown, the volatility term structure, liquidity, delivery percentage, derivatives data and its beta "
  "to the market. All features are normalised with the median and MAD of the training years only and clipped at "
  "±8, so one crazy day cannot dominate.")
figure(os.path.join(A, "fig_encoder.png"), "The temporal encoder turns 60 days of history into a 256-number state")
bullets([
    "**Linear projection** to 128 numbers per day, plus a learned day-position code.",
    "**Four Transformer blocks** (4 attention heads each, pre-layer-norm) let every day look at every other day, so "
    "the network can notice patterns such as “volume rose for three days before a big move”.",
    "**Attention pooling:** one learned query reads the 60 days and summarises them into one vector.",
    "**Linear 128 → 256** gives the stock’s state h₀. The 16 global nodes (crude, dollar, US "
    "stocks, VIX and others) are encoded the same way.",
    "**Masks, not fake values:** missing days are masked. A new listing with fewer than 20 valid days borrows its "
    "industry’s state plus a learned “new listing” vector.",
])
callout("In simple words", "The encoder is like a doctor reading two months of a patient\u2019s charts and writing one "
        "short summary of their condition. Every stock gets such a summary, written in 256 numbers.")

H2("3. The Sector Fabric (How Stocks Are Connected)")
P("Stocks are not independent. The **sector fabric** is a graph that tells the model who should listen to whom. "
  "It has one market node, 13 macro sectors, 23 sectors and 27 industries above the stocks (2,399 companies "
  "classified over the years, about 500 active on any date).")
figure(os.path.join(A, "fig_fabric.png"), "A small part of the sector fabric")
bullets([
    "**Up and down edges** join each child to its parent, weighted by its share of traded value (its "
    "*significance*). A large bank matters more to the banking node than a small one.",
    "**Peer edges** join each stock to its 10 most correlated stocks over the last 120 days, refreshed monthly "
    "from past data only.",
    "**Global edges** join the 16 global nodes to the market and to the industries that depend on them, for example "
    "crude oil → oil & gas, paints and aviation.",
])
P("Attention along these edges uses a **significance prior**: α = softmax(q·k/√d + λ·log w + b). "
  "The learned part (q·k) decides what is relevant today, while log w nudges the model towards the economically "
  "important links. A **hub cap of 0.5** stops any single stock from taking more than half of a parent’s attention.")
callout("In simple words", "The sector fabric is the market\u2019s family tree and friendship network. A stock hears "
        "from its industry and sector (its family), from stocks that usually move with it (its friends) and from the "
        "world outside (crude oil, the dollar, US markets).")

H2("4. The Processor and the Market Mood Noise")
P("The **processor** is the heart of Stage 1: **8 layers** of graph Transformer with 256-number states, 8 heads "
  "and a feed-forward width of 1,024. Each layer runs four passes in order:")
figure(os.path.join(A, "fig_processor.png"), "One processor layer, steered by a shared noise draw")
numbered([
    "**UP pass** – information flows from stocks to industries, sectors, macro sectors and the market, level by "
    "level, so the market node learns what is happening underneath it.",
    "**DOWN pass** – the market and sector picture flows back down to every stock, scaled by a learned gate "
    "g = sigmoid(Linear(h)), so each stock decides how much to listen.",
    "**ACROSS pass** – each stock listens to its correlated peers, and industries listen to their global exposures.",
    "**MLP** – a small feed-forward network updates each node on its own.",
])
P("Because of the UP and DOWN passes, news about one large stock can reach the market node and come back to every "
  "other stock **inside a single layer**.")
H3("The stochastic core (FGN)")
P("To produce many futures, MarketCast uses the FGN idea. For every scenario a random vector "
  "**ε ~ N(0, I₁₆)** of 16 numbers is drawn, passed through a small MLP (16 → 128 → 128) "
  "to give a code c, and used to shift every layer through a **conditional layer norm**:")
P("CondLN(x) = LayerNorm(x) · (1 + γ(c)) + β(c)", "center")
P("Because the same 16 numbers shift every node at once, one draw acts like a **market mood** (fearful, calm, "
  "greedy) that moves all stocks together in a realistic way. The γ and β layers start at zero, so "
  "training begins from a sensible average forecast and learns the spread gradually. Later versions also add four "
  "channels of per-node noise so that individual stocks can surprise.")
callout("In simple words", "Run the same network with a different set of 16 dice rolls and you get a different, but "
        "believable, tomorrow: one gloomy, one calm, one cheerful. Roll the dice 1,000 times and you have the forecast.")

H2("5. Heads, Rollout and the Hybrid Model")
P("The processed states go to **output heads**: a return head and a volatility head for every stock, and a market "
  "head. Two ways of reaching longer horizons were built and compared:")
bullets([
    "**Rollout (days 1–20):** the model predicts one day, updates the price channels with the sampled move, "
    "keeps the slow channels fixed, and repeats, exactly like a weather model stepping forward in time.",
    "**Direct horizon heads (10–252 sessions):** separate heads predict 11 quantiles and a variance for each "
    "long horizon at once, which avoids errors piling up over 126 small steps.",
])
P("The final trunk, **p5-hybrid**, combines the generative model with the direct heads, a factor-copula "
  "dependence block and a long-context yearly summary. It has **17,349,803 parameters**: 1.71 million in the "
  "encoders, 14.85 million in the processor, 0.61 million in the heads and noise network, and 0.17 million in the "
  "hybrid block. It is trained with the **fair CRPS** loss, which rewards forecasts that are both sharp (narrow) "
  "and calibrated (the truth falls inside as often as promised).")
H3("How the model grew")
figure(os.path.join(A, "fig_journey.png"), "Each version answered one question before the next was built")
H2("6. MarketCast-Q: Tide, Current and Swimmer")
P("Long-horizon forecasts from a large network can drift. **MarketCast-Q** is the final stage that makes them "
  "stable and explainable. It runs the trunk **once per date without noise**, saves the stock, sector and market "
  "states in an **embedding cache**, and trains small heads (about **309,000 parameters**, minutes on a CPU) on top.")
figure(os.path.join(A, "fig_model_q.png"), "MarketCast-Q, from the frozen trunk to 1,000 scenario paths", width=15)
P("Think of a swimmer in a river at high tide. The swimmer’s movement is the **tide** (the whole market), plus "
  "the **current** (the sector), plus the **swimmer’s own strokes** (the stock):")
P("location = β·tide + γ·current + λ·swimmer          variance = β²σ²(M) + γ²σ²(S) + σ²(e)", "center", size=10)
bullets([
    "**Tide:** a market head kept *outside* the network: 12 small quantile regressions with sign limits, combined and "
    "shrunk towards the simple B0 forecast, with volatility from a HAR-IV model that uses India VIX.",
    "**Current:** read from each processed sector node; sector medians are forced to sum to zero so that sectors "
    "explain *differences*, not the market.",
    "**Swimmer:** read from each stock’s state; its median is multiplied by λₕ, which starts at "
    "**zero**, and is demeaned across stocks.",
    "**Loadings are estimated, not learned:** β (median 1.11) and γ (median 0.47) come from 104 weeks of "
    "returns and are shrunk towards the average (empirical Bayes). Sector correlations are measured separately for "
    "up and down markets, and the tail thickness ν is about 5–8.5.",
    "**Safe start:** an untrained Q model gives *exactly* the B0 baseline, so training can only add skill that the "
    "data supports. Quantiles are kept in order, and variance can only grow with the horizon.",
])
figure(os.path.join(A, "fig_decompose.png"), "Where a stock\u2019s risk comes from: tide, current and swimmer (illustrative stock types)")
P("The split is useful on its own: a large bank mostly rides the tide, so its range widens when the whole market is "
  "nervous, while a small company with news is mostly its own swimmer.")

H2("7. Calibration and Coherent Scenario Paths")
H3("Point-in-time calibration")
P("A model that says “80% range” must contain the truth about 80% of the time. MarketCast checks this "
  "using only the last 250 days that are already known, and widens or narrows its bands with a rolling "
  "**conformal factor kₕ**. It also matches the average correlation of the basket to recent reality.")
H3("Cross-horizon factor t-copula")
P("Finally, the separate forecasts for 10, 20, 63, 84 and 126 sessions are joined into whole **paths**. Horizons "
  "are linked like Brownian motion (correlation √(shorter/longer)), stocks are linked through the market and "
  "sector factors, and a chi-square **stress scalar** per path makes some paths stormy for everyone at once, which "
  "produces realistic fat tails. Down-market correlations are used when the tide is falling. The result is **up to 1,000 "
  "coherent paths** for about 500 stocks.")
H3("The decision layer (L9)")
P("The last layer is ordinary deterministic code. It turns paths into price ranges, portfolio returns, "
  "Value-at-Risk and Expected Shortfall, drawdown odds, Nifty trend odds and each sector’s share of the tail "
  "risk (Euler contributions). The results are written as a fixed JSON contract, and any sentence written about "
  "them is checked number by number.")

H3("Conclusion of the Architecture")
P("The architecture reads the market like a weather model reads the sky: encode each place, connect them through "
  "a graph, add shared randomness for many futures, then calibrate. The two-stage split matters: the large network "
  "learns rich states on a GPU, while the small, transparent Q heads turn them into ranges that are honest and "
  "cheap to retrain.")

# ================================================================== working
H1("Working of the Model")
P("This chapter explains how the model is trained, how it was tested without fooling ourselves, what the final "
  "model looks like and how it is run.")
figure(os.path.join(A, "fig_timeline.png"), "The rhythm of one forecast, from the closing bell to the next session")

H2("1. Training and Honest Evaluation")
H3("Walk-forward folds")
P("A model must never be tested on years it learnt from. MarketCast uses **walk-forward folds**: each fold trains "
  "on all years from 2008 up to a point, chooses settings on the next year (validation) and is scored on the year "
  "after that (test). A gap of 20 sessions (**purge**) and another 20 (**embargo**) separate them, because a "
  "20-day return target overlaps neighbouring days. The first half of 2026 is a **sealed vault**: it is still closed and may be "
  "opened only once. The period from July 2026 is the live window. Twenty named companies and a stratified 15% sample are held "
  "out of training completely.")
figure(os.path.join(A, "fig_folds.png"), "Walk-forward folds F1–F9, the sealed vault and the live window")
H3("Training recipe")
bullets([
    "**Stage 1 (trunk):** trained per fold on rented cloud GPUs (NVIDIA L4, later T4) through a script that logs "
    "every run with its config hash, data hash, git commit and seed. The cloud budget was capped at US$290.",
    "**Stage 2 (Q heads):** hidden size 64, learning rate 0.001, up to 60 epochs with early stopping after 6 "
    "without improvement, a training anchor every 21 days and 256 paths per anchor, on the CPU.",
    "**Loss:** fair CRPS on returns, QLIKE on variance (weight 1), plus smaller terms for relative and sector moves (0.5 each).",
])
H3("How forecasts are scored")
table(["Measure", "What it checks", "Better when"], [
    ["Fair CRPS", "Distance between the forecast distribution and what happened", "Lower"],
    ["QLIKE", "Quality of a variance (volatility) forecast; standard in finance", "Lower"],
    ["Coverage", "How often the truth falls inside the 80% band", "Close to 0.80"],
    ["Energy / variogram score", "Whether stocks move together realistically", "Lower"],
    ["Kupiec / Christoffersen", "Whether Value-at-Risk breaks happen at the right rate", "Pass"],
    ["Diebold–Mariano + Holm", "Whether a win over a baseline is real, not luck", "p < 0.05"],
], widths=[4, 8.5, 3.5], size=9)
P("Every comparison is decided by a **pre-registered gate**: the pass mark is written down *before* the result is "
  "seen, and cannot be moved afterwards.")

H2("2. The Final Model and Its Results")
P("The chosen model, **q10final**, uses the p5-hybrid trunk from fold F7. Its Q heads were first trained on "
  "2008–2024 with early stopping on 2025 (best at epoch 5), then refitted on 2008–2025 for 5 epochs. "
  "It forecasts 10, 20, 63, 84 and 126 sessions ahead. The fresh-years check below used the same Q design frozen at "
  "fold F7, before it had seen 2024 or 2025; q10final itself has since learnt from those years.")
figure(os.path.join(A, "fig_results.png"), "Return skill fades on fresh years, volatility skill holds (negative = better than baseline)")
table(["Test", "Returns (CRPS vs B0 / B2)", "Volatility (QLIKE)", "Verdict"], [
    ["Validation 2020–22, h = 10", "−1.49% / −1.19%", "−42.65% vs GARCH", "Gate passed"],
    ["Test 2021–23, h = 10", "−0.97% / −0.62%", "–", "Smaller"],
    ["Fresh years 2024–25 (93 dates)", "−0.61% (p 0.21) / −1.37% (p 0.087)", "−30% vs EWMA, −45% vs GARCH", "Return claim withdrawn; volatility confirmed"],
], widths=[4.2, 4.6, 3.8, 3.4], size=8.5)
bullets([
    "**Volatility edge is real:** 30% better than EWMA (p = 0.00001) and 45% better than GARCH (p = 0.001) on years "
    "never used for any choice. Ranking stocks by forecast volatility matches reality with correlation **0.74**, "
    "against 0.64 for EWMA.",
    "**Return edge is not proven:** the small gain on validation years shrank on fresh years and was not "
    "significant, so the claim was **withdrawn**. A simple trading test agreed: the top-minus-bottom decile earned "
    "about 5.3% a year before costs (Sharpe 0.50) but about **zero after 20 basis points** of costs.",
    "**Joint moves are better:** the variogram score improved by 2.6% (p = 0.004), so the paths move together more realistically.",
])
callout("Key result", "MarketCast forecasts **how much** stocks will move far better than the standard methods "
        "(30\u201345% lower QLIKE on fresh years). It does **not** reliably forecast **which way** they will move, and "
        "this claim was withdrawn after the fresh-years check.", kind="amber")
figure(os.path.join(A, "fig_final.png"), "The final model’s 80% band width and its 2025 coverage by horizon")
P("For the forecast dated 31 December 2025 the median stock’s 80% range was about 15% wide at 10 sessions and "
  "54% at 126 sessions. Coverage in 2025 was 0.82 at 10 sessions (on target) and grew to 0.91 at 126 sessions, so "
  "the longer bands are **safely wide** rather than over-confident.")

H2("3. The Live Trader’s Hub")
P("A second, faster model runs during the trading day. It uses a pooled **HAR-RV** model (Corsi, 2009), which "
  "predicts tomorrow’s volatility from yesterday’s, last week’s and last month’s realised "
  "volatility, measured from **15-minute bars** of 200 liquid stocks.")
figure(os.path.join(A, "fig_har.png"), "HAR-RV gain over the naive forecast, by horizon")
bullets([
    "**Horizons** of 1, 2, 3, 7, 14 and 20 sessions, with QLIKE gains of 17–27% for stocks and 14–24% for "
    "the basket; the 90% ranges covered 91–93% of outcomes for stocks.",
    "**HAR-IV** (adding option-implied volatility) was adopted for the basket; for single stocks it is on a live trial until about April 2027.",
    "**Confidence-based ranges** widen for stocks whose forecasts have been less reliable.",
    "**Tamper-proof ledger:** each hub forecast is written before the outcome is known and chained with SHA-256 hashes, "
    "so no past forecast can be quietly changed.",
])

H3("Conclusion of the Working")
P("The model was trained and tested as strictly as a scientific experiment. It earned one strong, repeatable "
  "result (much better volatility and risk forecasts) and honestly gave up a weaker one (direction of returns). "
  "Knowing what a model **cannot** do is as valuable as knowing what it can.")

# ================================================================== benefits
H1("Benefits to the Person")
P("MarketCast is built for an individual investor, a student of markets or a small research team who wants to "
  "understand risk rather than chase tips.")
numbered([
    "**Know the downside before investing** – an 80% range and drawdown odds show how much could be lost in a "
    "bad month, which helps a person choose a sensible position size.",
    "**Portfolio view, not stock view** – the dashboard shows the risk of a whole portfolio and which sectors "
    "carry most of it, so hidden concentration (for example, too many banks) becomes visible.",
    "**Fewer emotional decisions** – seeing that a 5% fall is within the normal range reduces panic selling.",
    "**Intraday awareness** – the trader’s hub shows the expected range for today and the next few days, "
    "updated from live 15-minute bars.",
    "**Trust through transparency** – every forecast is scored and stored in a hashed ledger, so the person can "
    "see how reliable the model has really been.",
    "**Free and private** – everything runs on the person’s own computer using free public data; no "
    "portfolio leaves the machine.",
])
P("MarketCast does not give investment advice, and its outputs are for learning and risk awareness only.", italic=True)

# ================================================================== apart
H1("What Sets the Project Apart")
P("Many apps show past charts, and many student projects try to predict tomorrow’s price. MarketCast is "
  "different in what it forecasts and in how strictly it is tested.")
table(["Feature", "Typical stock app", "Single-stock ML model", "MarketCast"], [
    ["Forecasts a full range of outcomes", "No", "No", "**Yes**"],
    ["Models all ~500 stocks together", "No", "No", "**Yes**"],
    ["Sector and global links in the model", "No", "Rarely", "**Yes**"],
    ["Coherent scenario paths (up to 1,000)", "No", "No", "**Yes**"],
    ["Survivorship-free, point-in-time data", "No", "Rarely", "**Yes**"],
    ["Sealed test data and pre-registered gates", "No", "No", "**Yes**"],
    ["Beats GARCH and EWMA on fresh years", "No", "Unknown", "**Yes** (volatility)"],
    ["Tamper-proof record of live forecasts", "No", "No", "**Yes**"],
    ["Runs on a personal laptop", "Yes", "Yes", "**Yes**"],
], widths=[6.4, 3, 3.4, 3.2], size=9)
bullets([
    "**Weather-model architecture:** the encoder, graph processor, FGN noise and CRPS training come from the newest "
    "AI weather research and are adapted here to markets.",
    "**Honesty built in:** results that failed the fresh-years check were withdrawn and reported, not hidden.",
    "**Explainable split:** tide, current and swimmer show *why* a stock’s range is wide: the market, its "
    "sector or the company itself.",
])

# ================================================================== objectives
H1("Objectives")
numbered([
    "**Build a clean history** – collect 21 years of NSE, global and intraday data with point-in-time stamps "
    "and no survivorship bias.",
    "**Forecast distributions, not points** – predict return quantiles and volatility for about 500 stocks "
    "from 1 to 126 trading sessions ahead.",
    "**Model the market as one connected system** – use a sector graph so that stocks, sectors, the index "
    "and global factors move consistently.",
    "**Generate coherent scenarios** – produce up to 1,000 joint paths per forecast and read all answers from them.",
    "**Beat strong baselines honestly** – compare with EWMA, GARCH, DCC-GARCH, LightGBM and TFT using "
    "walk-forward folds, a sealed vault and pre-registered gates.",
    "**Stay up to date automatically** – download, rebuild and check the data each evening without manual work.",
    "**Present results clearly** – a dashboard and a live hub that show ranges, risk and track record in plain terms.",
])

# ================================================================== scope
H1("Scope of the Project")
P("MarketCast covers the cash equity market of the National Stock Exchange of India and the signals that move it.")
H2("Key Scope Areas")
bullets([
    "**Universe:** the MC500 (about 500 most traded NSE stocks), plus the Nifty 50 and an equal-weight basket.",
    "**Horizons:** intraday-to-daily (1–20 sessions, HAR hub) and 10–126 sessions (MarketCast-Q).",
    "**Outputs:** return ranges, volatility, trend odds, drawdown odds, VaR/ES and sector exposure.",
    "**Inputs:** prices, volumes, delivery, derivatives, indices, global macro series, factor returns, "
    "investor flows and 15-minute bars.",
    "**Users:** an individual investor or researcher on a personal computer; forecasts stay private.",
    "**Out of scope:** buy/sell advice, order placement, high-frequency trading and stocks outside India.",
])
H2("Conclusion of Scope")
P("The scope is wide enough to model the whole market as one system, yet focused on what can be measured and "
  "tested honestly: the size and shape of future moves.")

# ================================================================== requirements
H1("Software and Hardware Requirements")
H2("1. Software Requirements")
table(["Software", "Version / detail", "Purpose"], [
    ["Windows 11", "64-bit", "Operating system of the data computer"],
    ["Python", "3.11 (conda environments)", "Main programming language"],
    ["PyTorch", "2.x, CUDA on the cloud GPU", "Deep-learning model"],
    ["pandas, NumPy, PyArrow", "Current releases", "Tables, arrays, Parquet files"],
    ["DuckDB", "1.x", "Fast SQL over Parquet files"],
    ["LightGBM, arch, scikit-learn", "Current releases", "Baseline models and statistics"],
    ["pytest", "8.x", "Automated tests"],
    ["Google Cloud SDK / Vertex AI", "–", "GPU training jobs"],
    ["Angel One SmartAPI", "REST API", "15-minute intraday bars"],
    ["Web browser", "Edge / Chrome", "Dashboard and trader’s hub"],
    ["Git", "2.x", "Version control"],
], widths=[4.6, 4.6, 6.8], size=9)
H2("2. Hardware Requirements")
table(["Machine", "Specification", "Used for"], [
    ["Data computer (minimum for users)", "Intel Core i5-10310U, 4 cores, 16 GB RAM, Intel UHD graphics, ~50 GB free disk",
     "Data, features, Q heads, nightly run, dashboard"],
    ["Cloud GPU (training only)", "Vertex AI g2-standard-8 with NVIDIA L4 (24 GB), later T4 (16 GB)", "Training the 17.3 M-parameter trunk"],
    ["Internet connection", "Broadband", "Daily downloads and live bars"],
], widths=[4.2, 6.6, 5.2], size=9)
H2("Conclusion of Requirements")
P("Apart from short GPU rentals for training, MarketCast runs completely on an ordinary laptop with free software, "
  "which makes it practical for an individual or a school lab.")

# ================================================================== system analysis
H1("System Analysis")
H2("1. Problem Definition")
P("Retail investors in India mostly see single target prices and past charts. These hide the true uncertainty, "
  "ignore that stocks fall together in a crisis, and are rarely checked against what actually happened. Research "
  "models that do forecast risk usually treat each stock alone, use data that includes look-ahead or survivorship "
  "bias, and report results only on years they were tuned on. The problem is therefore: **build a system that "
  "forecasts the joint range of outcomes for the whole Indian market, every day, and prove honestly whether it "
  "beats the standard methods.**")
H2("2. Proposed System")
P("MarketCast collects point-in-time data, encodes every stock, connects them through a sector graph, generates "
  "up to 1,000 coherent scenario paths with a calibrated two-stage model, and reads ranges and risk from them. A harness "
  "scores every version against baselines on walk-forward folds with pre-registered gates. A nightly job keeps "
  "everything current, and a dashboard and hub present the results.")
table(["Existing approach", "Limitation", "MarketCast"], [
    ["Target prices", "One number, no uncertainty", "Full distribution and ranges"],
    ["GARCH per stock", "No links between stocks", "Graph of sectors, peers and globals"],
    ["Back-tests on tuned years", "Over-optimistic", "Walk-forward folds, sealed vault, fresh years"],
    ["Separate models per question", "Answers can contradict", "All answers from the same paths"],
], widths=[4.2, 5.4, 6.4], size=9)
H2("3. Feasibility Study")
H3("Technical Feasibility")
P("All parts use mature, free tools. Handling 8.7 million rows works on a laptop thanks to Parquet and DuckDB. "
  "The large network needs a GPU only for training, which was rented on Vertex AI; inference and the Q heads run on "
  "the CPU. 260 automated tests guard the data rules and the model maths.")
H3("Operational Feasibility")
P("A Windows scheduled task starts the nightly run at 19:00 on weekdays. It locks itself, downloads new files, "
  "rebuilds the tables, checks that no past value changed (if one did, it ends with exit code 3), and writes a report. The user "
  "only opens the dashboard in a browser.")
H3("Economic Feasibility")
P("NSE archives, FRED, IIMA, RBI and NSDL data are free; the Angel One API is free for account holders; all "
  "software is open source. The only cost is cloud GPU time, kept under a hard cap of US$290 for the whole project.")
H2("Conclusion of System Analysis")
P("The analysis shows a real gap (honest, joint, probabilistic risk forecasts for Indian stocks) and shows that "
  "MarketCast can fill it with free data, open-source tools and a small cloud budget.")

# ================================================================== system design
H1("System Design")
H2("1. Flowchart")
P("The flowchart shows the nightly data run, and the steps that follow when the user asks for a forecast.")
figure(os.path.join(A, "fig_flowchart.png"), "Flowchart of the nightly data run and a forecast", width=12)
H2("2. Data Flow Diagram")
P("The Level 1 data flow diagram shows the outside sources, the five main processes, the data stores and the two "
  "kinds of user.")
figure(os.path.join(A, "fig_dfd.png"), "Level 1 data flow diagram of MarketCast")
H2("3. ER Diagram")
P("MarketCast stores its data as Parquet tables queried with DuckDB SQL. The ER diagram shows the main tables and "
  "how they are linked by company_id and run_id.")
figure(os.path.join(A, "fig_er.png"), "Entity-relationship diagram of the main tables")
H2("4. Main Database Tables")
table(["Table", "Key", "Main fields", "Size / note"], [
    ["security_master", "company_id", "ISIN, symbol, name, listing and delisting dates", "4,210 securities"],
    ["equity_daily", "date, key", "OHLC, volume, turnover, delivery %, adjustment factor", "8,686,602 rows"],
    ["sector_map", "company_id, valid_from", "Macro sector, sector, industry, source, confidence", "2,399 companies"],
    ["universe_mc500", "rebalance_date, company_id", "Rank, six-month traded value, effective dates", "Mar / Sep"],
    ["model_panel", "date, company_id", "ℓ, σ̂, z, RV², masks, held-out flag", "Targets"],
    ["loadings", "refresh, company_id", "β, γ (shrunk), R_up, R_down, ν", "From 104 weeks"],
    ["runs (registry)", "run_id", "Config hash, git commit, data hash, fold, seed, metrics", "Every run logged"],
    ["forecasts", "run_id, date, company_id, h", "11 quantiles, variance forecast, kₕ", "Per horizon"],
    ["scores / ledger", "run_id, date, h, metric", "CRPS, QLIKE, coverage, SHA-256 chain", "Live record"],
], widths=[3, 3.6, 6.2, 3.2], size=8.5)
H2("5. Modules")
table(["Module (package)", "Role"], [
    ["pit, data", "Download raw files, stamp valid_date / available_at, build the price panel and calendar"],
    ["targets, features", "Compute ℓ, σ̂, z, RV² and the ~60 feature channels with robust scaling"],
    ["graph", "Build the sector fabric, peer edges, global exposures and the loadings"],
    ["model", "Encoder, processor, FGN noise, heads, hybrid block and Q heads (PyTorch)"],
    ["train", "Training loops, embedding cache, calibration and the cloud job entry"],
    ["baselines, eval", "B0–B7 baselines, scoring rules, Diebold–Mariano and Holm tests, gate reports"],
    ["horizons, decision, readout", "Copula paths, ranges, VaR/ES, trend odds and the JSON contract"],
    ["explain", "Plain-language summaries whose every number is checked"],
    ["live, app", "HAR-RV hub, hashed ledger, dashboard and hub web pages"],
    ["nightly, cli", "Scheduled evening run and command-line commands"],
], widths=[4.4, 11.6], size=9)
H2("Conclusion of System Design")
P("The design keeps each step separate and testable: data, targets, graph, model, evaluation and presentation "
  "each live in their own module, joined by clear tables and keys. This made it possible to change the model many "
  "times without breaking the data or the honesty rules.")

# ================================================================== testing
H1("Testing")
P("MarketCast has **260 automated tests** in 35 test files, run with pytest after every change. They check both "
  "ordinary software behaviour and the special rules of honest forecasting.")
H2("Sample Test Cases")
table(["#", "Test", "Input", "Expected result", "Result"], [
    ["1", "Point-in-time cutoff", "A fact available at 16:00 on day t", "Not used for the forecast of day t", "Pass"],
    ["2", "Corporate action", "Reliance bonus 2017, HDFC Bank split 2019", "Gap found, prices adjusted", "Pass"],
    ["3", "History guard", "A past price cell changes", "Nightly run stops with exit code 3", "Pass"],
    ["4", "Untrained Q model", "Q heads at initial weights", "Forecast equals B0 exactly", "Pass"],
    ["5", "Quantile order", "Any input batch", "5% ≤ 10% ≤ … ≤ 95% quantile", "Pass"],
    ["6", "Variance by horizon", "Forecasts at h = 10 … 126", "Variance never shrinks as h grows", "Pass"],
    ["7", "Held-out companies", "Training sample list", "No held-out company appears", "Pass"],
    ["8", "Fold leakage", "Fold F5 train / val dates", "20-day purge and embargo respected", "Pass"],
    ["9", "Ledger tampering", "Edit one old forecast", "Hash chain check fails", "Pass"],
    ["10", "Number checker", "Summary text with a wrong number", "Text rejected", "Pass"],
    ["11", "Intraday survivorship", "Delisted stock in bar data", "Filled by nearest neighbour, not dropped", "Pass"],
    ["12", "DM test", "Overlapping 10-day errors", "Variance allows for the overlap", "Pass"],
], widths=[0.7, 3.2, 4.1, 5.8, 1.6], size=8.5)
P("Reviews also found and fixed real bugs: a wrong lag in the Diebold–Mariano test that made p-values too small, a tide "
  "weight that peeked at the validation year, random seeds that changed between runs, and an intraday survivorship "
  "leak that had made one result look too good (AUC 0.772 fell to an honest 0.695). Each fix was re-tested and "
  "the affected results were re-run.")

# ================================================================== screenshots
H1("Output Screenshots")
P("The screens below come from the working application on a personal computer. No personal holdings are shown: with an empty portfolio the dashboard follows the whole market.")
shots = [
    ("Research Dashboard: Portfolio Risk", None, "screen_portfolio.png",
     "portfolio range, bad-case loss and dip odds (scenario source: baseline B1, 30 June 2025)"),
    ("Market and Sectors", None, "screen_market.png",
     "Nifty trend odds and the most exposed sectors"),
    ("Volatility", None, "screen_volatility.png", "forecast volatility ranked across stocks"),
    ("Scores", None, "screen_scores.png", "the model’s track record against the baselines"),
    ("Training Runs", None, "screen_training.png", "the run registry with metrics for every training run"),
    ("Trader’s Hub (Computer)", None, "screen_hub.png", "live basket and stock volatility ranges from 15-minute bars"),
]
n = 0
for title, pref, alt, cap in shots:
    path = os.path.join(A, pref) if pref and os.path.exists(os.path.join(A, pref)) else os.path.join(A, alt)
    n += 1
    H3(title)
    figure(path, f"Screen {n}: {cap[0].upper() + cap[1:]}", width=15.2)
n += 1
H3("Trader’s Hub (Phone)")
figure(os.path.join(A, "screen_hub_phone.png"), f"Screen {n}: The trader’s hub on a phone-sized screen", width=6.2)

# ================================================================== advantages
H1("Advantages and Limitations")
H2("Advantages")
bullets([
    "**Strong volatility forecasts:** 30–45% better than EWMA and GARCH on fresh years, with calibrated ranges.",
    "**Coherent answers:** all stocks, sectors and the index come from the same paths, so nothing contradicts.",
    "**Honest by design:** point-in-time data, survivorship-free history, sealed vault and pre-registered gates.",
    "**Explainable:** tide, current and swimmer show whether risk comes from the market, the sector or the company.",
    "**Cheap to run:** daily use needs only a laptop and free data; retraining the Q heads takes minutes.",
    "**Accountable:** every live hub forecast is stored in a hash-chained ledger and scored automatically.",
])
H2("Limitations")
bullets([
    "**No proven edge on direction:** the model cannot reliably say whether a stock will go up or down.",
    "**Wide long-horizon bands:** at 84–126 sessions the 80% bands covered 90–91% in 2025, so they are "
    "safe but wider than necessary.",
    "**No news yet:** company filings and news are being collected but are not yet model inputs (layer L3).",
    "**Slow on a laptop:** a new scenario run with the trained network can take over 20 minutes on a CPU, so the "
    "dashboard screens in this report use the fast baseline B1. The dashboard offers 64 to 512 paths per run, for "
    "dates up to the end of 2025.",
    "**GPU needed for the trunk:** retraining the 17.3 M-parameter network needs rented cloud GPUs.",
    "**Data dependence:** if NSE archive formats or the Angel One API change, collectors must be updated.",
    "**Not advice:** results are for risk awareness and learning, not for trading decisions.",
])

# ================================================================== conclusion
H1("Conclusion")
P("MarketCast shows that the ideas behind modern AI weather forecasting can be carried over to a stock market. "
  "A graph Transformer that reads every stock together, steered by shared random market moods and calibrated by a "
  "transparent tide-current-swimmer stage, produces up to 1,000 coherent futures for about 500 Indian "
  "stocks. Tested strictly, it forecasts **risk and volatility far better** than the standard methods, while the "
  "fresh-years check showed that it has **no reliable edge on direction**, a result that was reported openly.")
P("The project also taught the most important lesson in data science: the hardest and most valuable part is not "
  "building a big model, but making sure the test is fair. Point-in-time data, sealed years and pre-registered "
  "gates turned an exciting but uncertain model into one whose strengths and limits are clearly known.")
H2("Source Code")
callout("Complete code on GitHub", "**https://github.com/Sanivarapu-Yaswanth-Reddy/Market-Cast-2**. All of the code "
        "(about 17,000 lines of Python in 14 packages), the 260 automated tests, the configuration files, the design "
        "documents and the instructions to run the project. The data, the trained model files and account keys are "
        "not included.")
H2("Future Scope")
bullets([
    "**News and events (layer L3):** turn the company filings now being collected, and later news sentiment, into "
    "event tokens that the model can read.",
    "**World-data model:** add demand, industry and economic data so the model can understand *why* sectors move.",
    "**Price fans:** show each stock’s range as a fan chart that widens day by day.",
    "**Richer sector web:** finer NSE industry levels and supplier–customer links between companies.",
    "**Live verdict on HAR-IV:** decide in about April 2027, from the ledger, whether option-implied volatility helps single stocks.",
    "**Mobile app:** a phone version of the hub with alerts when a range is broken.",
])

# ================================================================== bibliography
H1("Bibliography / References")
numbered([
    "Lam, R. et al. (2023). *Learning skillful medium-range global weather forecasting* (GraphCast). Science, 382.",
    "Price, I. et al. (2025). *Probabilistic weather forecasting with machine learning* (GenCast). Nature, 637.",
    "Alet, F. et al. (2025). *Skillful joint probabilistic weather forecasting from marginals* (FGN, WeatherNext 2). arXiv:2506.10772.",
    "Lang, S. et al. (2024). *AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on "
    "the Continuous Ranked Probability Score*. arXiv:2412.15832.",
    "Corsi, F. (2009). *A simple approximate long-memory model of realized volatility* (HAR). Journal of Financial Econometrics, 7(2).",
    "Patton, A. J. (2011). *Volatility forecast comparison using imperfect volatility proxies* (QLIKE). Journal of Econometrics, 160(1).",
    "Bollerslev, T., Patton, A. J. and Quaedvlieg, R. (2016). *Exploiting the errors: A simple approach for improved "
    "volatility forecasting*. Journal of Econometrics, 192(1).",
    "Hansen, P. R., Lunde, A. and Nason, J. M. (2011). *The model confidence set*. Econometrica, 79(2).",
    "Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018). *HAR inference: Recommendations for practice*. "
    "Journal of Business & Economic Statistics, 36(4).",
    "Schulz, B. and Lerch, S. (2022). *Machine learning methods for postprocessing ensemble forecasts of wind gusts*. arXiv:2204.02291.",
    "Rapach, D., Strauss, J. and Zhou, G. (2010). *Out-of-sample equity premium prediction: Combination forecasts*. "
    "Review of Financial Studies, 23(2).",
    "Campbell, J. Y. and Thompson, S. B. (2008). *Predicting excess stock returns out of sample*. Review of Financial Studies, 21(4).",
    "Agarwalla, S. K., Jacob, J. and Varma, J. R. (2013). *Four factor model in Indian equities market*. IIM Ahmedabad Working Paper.",
    "Lim, B. et al. (2021). *Temporal Fusion Transformers for interpretable multi-horizon time series forecasting*. "
    "International Journal of Forecasting, 37(4).",
    "National Stock Exchange of India – historical archives (bhavcopy, delivery, F&O, indices): www.nseindia.com",
    "Federal Reserve Bank of St. Louis – FRED economic data: fred.stlouisfed.org",
    "PyTorch documentation: pytorch.org/docs; DuckDB documentation: duckdb.org/docs",
    "Angel One SmartAPI documentation: smartapi.angelbroking.com/docs",
    "MarketCast source code (2026). GitHub repository: https://github.com/Sanivarapu-Yaswanth-Reddy/Market-Cast-2.",
])

doc.save(OUT)
print("saved", OUT)
