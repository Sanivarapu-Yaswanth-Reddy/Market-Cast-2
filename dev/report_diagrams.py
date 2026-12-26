"""Draw the diagrams and charts for the MarketCast investigatory project report.

    conda run -n marketcast-data python dev/report_diagrams.py

Writes PNG files to dev/report_assets/. Colours follow the report format guide:
teal = processes / the centre, blue = people and outside sources, amber = decisions and warnings, grey = the rest.
Every number in the charts is copied from a report in reports/ (named next to each chart).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Same fix as marketcast/__init__.py: without `conda activate` the MKL DLLs are not on PATH (silent native crash).
_lib = Path(sys.prefix) / "Library" / "bin"
if _lib.is_dir():
    os.environ["PATH"] = str(_lib) + os.pathsep + os.environ.get("PATH", "")
    os.add_dll_directory(str(_lib))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Ellipse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dev" / "report_assets"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
plt.rcParams["font.size"] = 8.5
# a calm, consistent chart style: hairline grid behind the data, no box, soft axis colours, titles on the left
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#A8A8AE", "axes.linewidth": 0.7,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E8E8EC", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": "#59596 0".replace(" ", ""), "ytick.color": "#595960", "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 8.6, "axes.titlecolor": "#1E1E22",
    "legend.frameon": False,
})

TEAL, TEAL_BG = "#0D736B", "#E3F5F2"
BLUE, BLUE_BG = "#005CB8", "#E6F0FF"
AMBER, AMBER_BG = "#B87800", "#FFF5DB"
GREY, GREY_BG = "#6B6B70", "#F1F1F3"
INK = "#1E1E22"
STYLE = {
    "proc": (TEAL_BG, TEAL, INK),
    "centre": (TEAL, TEAL, "white"),
    "ent": (BLUE_BG, BLUE, INK),
    "dec": (AMBER_BG, AMBER, INK),
    "grey": (GREY_BG, GREY, INK),
}


def canvas(w_in, h_in, xmax=100, ymax=None):
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ymax = ymax or xmax * h_in / w_in
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, kind="proc", fs=8.5, bold=False, round_=True, lw=1.1, align="center"):
    fc, ec, tc = STYLE[kind]
    style = "round,pad=0,rounding_size=1.2" if round_ else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if align == "center" else x + 1.2
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25, wrap=False)
    return (x, y, w, h)


def arrow(ax, x1, y1, x2, y2, text=None, color=INK, fs=7.2, rad=0.0, lw=0.9, off=(0, 0.9), style="-|>"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                mutation_scale=9, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2 + off[0], (y1 + y2) / 2 + off[1], text, ha="center", va="bottom",
                fontsize=fs, color=GREY, style="italic")


def save(fig, name):
    fig.savefig(OUT / name, dpi=230, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    # trim empty white margins left by the fixed canvas
    from PIL import Image, ImageChops
    im = Image.open(OUT / name).convert("RGB")
    bb = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    if bb:
        pad = 18
        im.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width),
                 min(bb[3] + pad, im.height))).save(OUT / name)
    print("wrote", name)


# ---------------------------------------------------------------- 1. hub diagram
def hub():
    fig, ax = canvas(6.6, 5.6)
    cx, cy = 50, 42.4
    ax.add_patch(Ellipse((cx, cy), 30, 17, fc=TEAL, ec=TEAL))
    ax.text(cx, cy + 2.2, "MarketCast", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.text(cx, cy - 3.2, "probabilistic scenario engine\nfor Indian equities", ha="center", va="center",
            color="white", fontsize=7.6, linespacing=1.2)
    items = [
        (13, 75, "NSE daily files\nprices, delivery, F&O,\nindices (2005-2026)", "ent"),
        (50, 77, "Global and macro data\nFRED, IIMA factors,\nRBI, FPI flows", "ent"),
        (87, 75, "Angel One\n15-minute bars\n(2016-2026)", "ent"),
        (87, 46, "Company filings\nNSE announcements\n(collected live)", "ent"),
        (87, 12, "Trader's hub\nlive volatility\nand ranges", "grey"),
        (50, 7, "Research dashboard\nportfolio risk, sectors,\nscores, training", "grey"),
        (13, 12, "Forecast outputs\nvolatility, risk bands,\ntrend odds, sectors", "proc"),
        (13, 46, "Evaluation harness\nwalk-forward folds,\nbaselines, gates", "dec"),
    ]
    for x, y, t, k in items:
        w, h = 23, 11.5
        box(ax, x - w / 2, y - h / 2, w, h, t, k, fs=7.4)
        # arrow from item edge toward the ellipse edge
        dx, dy = cx - x, cy - y
        d = (dx ** 2 + dy ** 2) ** 0.5
        sx, sy = x + dx / d * 9.5, y + dy / d * 7
        ex, ey = cx - dx / d * 15.5, cy - dy / d * 8.6
        if k in ("ent",):
            arrow(ax, sx, sy, ex, ey)
        elif k == "dec":
            arrow(ax, sx, sy, ex, ey, style="<|-|>")
        else:
            arrow(ax, ex, ey, sx, sy)
    save(fig, "fig_hub.png")


# ---------------------------------------------------------------- 2. ten-layer architecture
def architecture():
    fig, ax = canvas(6.8, 8.6)
    H = 100 * 8.6 / 6.8
    parts = [
        ("SENSE: what is known at the close of day t", H - 3, [
            ("L0  Point-in-time data foundation", "every fact stamped with valid_date and available_at; raw files never edited"),
            ("L1  Market state", "60-day histories: ~500 stocks x ~60 channels, 16 global nodes, calendar forcings, masks"),
            ("L2  Temporal encoder", "Transformer (4 blocks, 4 heads) turns each node's 60 days into one state vector"),
            ("L3  Event assimilation", "news and filings as tokens (planned: filings now being collected)"),
        ]),
        ("SIMULATE: how the market could move together", H - 41, [
            ("L4  Sector fabric (graph)", "market -> 13 macro sectors -> 23 sectors -> 27 industries -> stocks, + peers, + globals"),
            ("L5  Processor", "8 graph-transformer layers: up pass, down pass, across pass, MLP"),
            ("L6  Stochastic core (FGN)", "one 16-number noise draw per scenario steers every layer: a 'market mood'"),
            ("L7  Output heads", "return and volatility per stock; direct heads for 10-126 sessions"),
            ("L8  Rollout and copula", "daily steps (1-20) or factor t-copula paths (10-126 sessions)"),
        ]),
        ("ANSWER: what it means for a person", H - 88, [
            ("L9  Decision layer", "deterministic: ranges, VaR / ES, drawdown odds, trend odds, sector exposure"),
        ]),
    ]
    for title, top, rows in parts:
        n = len(rows)
        hgt = 4.0 + n * 7.6
        ax.add_patch(FancyBboxPatch((2, top - hgt), 96, hgt, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc="white", ec=TEAL, lw=1.2, ls="--"))
        ax.text(4, top - 2.3, title, fontsize=9, fontweight="bold", color=TEAL, va="center")
        for i, (name, desc) in enumerate(rows):
            y = top - 5 - (i + 1) * 7.6 + 1.6
            kind = "dec" if name.startswith("L6") else ("ent" if name.startswith("L0") else "proc")
            box(ax, 5, y, 30, 6.0, name, kind, fs=8, bold=True)
            ax.text(37, y + 3.0, desc, fontsize=7.6, va="center", color=INK)
            if i < n - 1:
                arrow(ax, 20, y, 20, y - 1.6)
    arrow(ax, 50, H - 37.4, 50, H - 41, lw=1.3)
    arrow(ax, 50, H - 83, 50, H - 88, lw=1.3)
    save(fig, "fig_architecture.png")


# ---------------------------------------------------------------- 3. temporal encoder
def encoder():
    fig, ax = canvas(6.8, 2.6)
    steps = [
        ("60 days x\n~60 channels\n+ calendar forcings", "ent"),
        ("Linear\n-> 128 numbers\n+ day position", "proc"),
        ("4 Transformer\nblocks\n(4 heads, masked)", "proc"),
        ("Attention pooling\n(one learned\nquery)", "proc"),
        ("Linear\n128 -> 256\nstate h0", "centre"),
    ]
    w, gap = 16.5, 3.6
    x = 2
    for i, (t, k) in enumerate(steps):
        box(ax, x, 12, w, 14, t, k, fs=7.6)
        if i < len(steps) - 1:
            arrow(ax, x + w, 19, x + w + gap, 19)
        x += w + gap
    ax.text(50, 5.5, "Shared by every stock (one set of weights). Missing days are masked, never filled with fake values.\n"
            "A stock with fewer than 20 valid days borrows its industry's state plus a learned 'new listing' vector.",
            ha="center", fontsize=7.4, color=GREY, style="italic")
    save(fig, "fig_encoder.png")


# ---------------------------------------------------------------- 4. sector fabric
def fabric():
    fig, ax = canvas(6.8, 4.6)
    box(ax, 41, 58, 18, 6, "Market node", "centre", fs=8.5, bold=True)
    macros = ["Financial\nServices", "Information\nTechnology", "Energy", "Consumer"]
    xs = [8, 32, 56, 80]
    for x, m in zip(xs, macros):
        box(ax, x, 44, 15, 7, m, "proc", fs=7.4)
        arrow(ax, x + 7.5, 51, 50, 58, style="<|-|>", lw=0.7)
    # sectors under Financial Services and IT
    secs = [(2, "Banks"), (14, "Finance"), (30, "IT"), (52, "Oil & Gas"), (64, "Power"), (78, "FMCG"), (90, "Auto")]
    par = {2: 0, 14: 0, 30: 1, 52: 2, 64: 2, 78: 3, 90: 3}
    for x, s in secs:
        box(ax, x, 31, 10, 6, s, "proc", fs=7)
        px = xs[par[x]] + 7.5
        arrow(ax, x + 5, 37, px, 44, style="<|-|>", lw=0.6)
    stocks = [(1, "HDFC\nBank"), (7, "ICICI\nBank"), (14, "Bajaj\nFin"), (27, "TCS"), (33, "Infosys"),
              (50, "Reliance"), (57, "ONGC"), (64.5, "NTPC"), (76, "HUL"), (82, "ITC"), (88.5, "M&M"), (94.5, "Maruti")]
    sp = {1: 2, 7: 2, 14: 14, 27: 30, 33: 30, 50: 52, 57: 52, 64.5: 64, 76: 78, 82: 78, 88.5: 90, 94.5: 90}
    for x, s in stocks:
        box(ax, x - 0.5, 15, 5.6, 6.6, s, "grey", fs=5.8)
        arrow(ax, x + 2.3, 21.6, sp[x] + 5, 31, style="<|-|>", lw=0.5)
    # correlation peer edges
    for a, b in [(1, 7), (27, 33), (50, 57), (76, 82)]:
        ax.annotate("", xy=(b + 2.3, 15), xytext=(a + 2.3, 15),
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.0, ls="--", connectionstyle="arc3,rad=0.6"))
    # global nodes
    box(ax, 2, 57, 30, 8, "16 global nodes: Brent, USD/INR, US rates,\nUS stocks, VIX, credit, metals, flows ...", "ent", fs=6.8)
    arrow(ax, 32, 61, 41, 61)
    box(ax, 66, 57, 32, 8, "Curated global exposures, e.g.\ncrude -> oil & gas, paints, aviation", "dec", fs=6.8)
    arrow(ax, 72, 57, 59, 50.5, lw=0.7, rad=-0.2)
    ax.text(50, 6.5, "up / down edges: child <-> parent, weighted by traded-value share (significance)      "
            "dashed blue: top-10 correlation peers (120-day, refreshed monthly)\n"
            "Real tree: 1 market, 13 macro sectors, 23 sectors, 27 industries, 2,399 companies ever classified "
            "(about 500 active stocks on any date)", ha="center", fontsize=6.6, color=GREY, style="italic")
    save(fig, "fig_fabric.png")


# ---------------------------------------------------------------- 5. one processor layer
def processor():
    fig, ax = canvas(6.8, 3.6)
    stages = [
        ("UP pass", "stocks -> industries ->\nsectors -> macro ->\nmarket (+ globals)", "proc"),
        ("DOWN pass", "market -> ... -> stocks\nscaled by a learned gate\ng = sigmoid(Linear(h))", "proc"),
        ("ACROSS pass", "stock <- correlation peers\nindustry <- global\nexposures", "proc"),
        ("MLP", "node-wise feed-forward\nbehind a noise-\nconditioned norm", "proc"),
    ]
    w = 21
    for i, (t, d, k) in enumerate(stages):
        x = 3 + i * 24.5
        box(ax, x, 22, w, 6, t, "centre", fs=8.5, bold=True)
        box(ax, x, 9, w, 12, d, k, fs=7.1)
        if i < 3:
            arrow(ax, x + w, 25, x + 24.5, 25)
    box(ax, 30, 35.5, 40, 7, "noise draw  e ~ N(0, I16)  ->  MLP  ->  c", "dec", fs=8)
    for i in range(4):
        ax.annotate("", xy=(3 + i * 24.5 + 10.5, 28), xytext=(50, 35.5),
                    arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=0.7, ls="--", mutation_scale=7))
    ax.text(50, 3.2, "CondLN(x) = LayerNorm(x)(1 + gamma(c)) + beta(c): the same 16 numbers shift every node at once, so the "
            "network learns coherent market moods.\nRepeated 8 times (d = 256, 8 heads). Each pass is pre-norm with a residual "
            "connection, so one stock's news can reach the market node inside one layer.",
            ha="center", fontsize=6.8, color=GREY, style="italic")
    save(fig, "fig_processor.png")


# ---------------------------------------------------------------- 6. MarketCast-Q (final model)
def model_q():
    fig, ax = canvas(6.8, 7.0)
    H = 100 * 7.0 / 6.8
    # stage 1: trunk
    box(ax, 2, H - 14, 30, 11, "STAGE 1  Trunk (p5-hybrid)\nencoder + sector-fabric processor\n17.3 M parameters, GPU, once per fold",
        "centre", fs=7.3)
    arrow(ax, 32, H - 8.5, 38, H - 8.5)
    box(ax, 38, H - 14, 26, 11, "Embedding cache\none noise-free pass per date\nstock, sector, market states", "grey", fs=7.3)
    box(ax, 70, H - 14, 28, 11, "Estimated, not learned\nloadings beta, gamma (104 weeks,\nshrunk), sector correlations up/down, nu",
        "dec", fs=7.0)
    # three components
    y2 = H - 37
    comps = [
        (2, "TIDE (market)", "market head outside the network:\n12 sign-restricted quantile\nregressions, shrunk to B0;\nvariance from HAR-IV", "ent"),
        (33.5, "CURRENT (sector)", "read from each processed\nsector node; medians sum\nto zero across sectors", "proc"),
        (65, "SWIMMER (stock)", "read from each stock state;\nmedian x lambda_h (starts at 0),\ndemeaned across stocks", "proc"),
    ]
    for x, t, d, k in comps:
        box(ax, x, y2 + 10, 29, 5, t, k, fs=8, bold=True)
        box(ax, x, y2, 29, 10, d, k, fs=6.9)
    arrow(ax, 48, H - 14, 48, y2 + 15.2)
    arrow(ax, 51, H - 14, 79.5, y2 + 15.2, rad=0.12)
    # stage 2 assemble
    y3 = H - 58
    box(ax, 10, y3, 80, 12, "STAGE 2  Q heads (309 k parameters, trained on the CPU in minutes)\n"
        "location = beta*tide + gamma*current + lambda*swimmer      variance = beta^2 s_M^2 + gamma^2 s_S^2 + s_e^2\n"
        "11 monotone quantiles per stock and horizon (10, 20, 63, 84, 126 sessions) + realised-variance head",
        "proc", fs=7.1)
    for x in (16.5, 48, 79.5):
        arrow(ax, x, y2, max(min(x, 80), 20), y3 + 12)
    ax.plot([97, 97], [H - 14, y3 + 6], color=INK, lw=0.9)
    arrow(ax, 97, y3 + 6, 90, y3 + 6)
    # stage 3 calibration and copula
    y4 = H - 76
    box(ax, 4, y4, 42, 11, "Point-in-time calibration (D-44)\nwiden bands by a rolling conformal factor;\n"
        "match basket correlation to the last 250 days", "dec", fs=7.0)
    box(ax, 54, y4, 42, 11, "Cross-horizon factor t-copula\nBrownian links between horizons,\n"
        "chi-square stress scalar per path", "proc", fs=7.0)
    arrow(ax, 30, y3, 25, y4 + 11)
    arrow(ax, 46, y4 + 5.5, 54, y4 + 5.5)
    # outputs
    y5 = H - 96
    box(ax, 10, y5, 80, 12, "1,000 coherent scenario paths for ~500 stocks, from day 1 to day 126\n"
        "-> stock ranges and volatility, Nifty trend odds (+-0.5 sigma rule), drawdown odds,\n"
        "sector exposure (weighted sums of the same paths, so nothing contradicts)", "centre", fs=7.2)
    arrow(ax, 75, y4, 60, y5 + 12)
    save(fig, "fig_model_q.png")


# ---------------------------------------------------------------- 7. walk-forward folds
def folds():
    fig, ax = canvas(6.8, 3.6, xmax=2027.5 - 2004.5)
    ax.set_xlim(2004.5, 2027.5)
    ax.set_ylim(-1.8, 12)
    rows = [("F%d" % i, 2016 + i - 1) for i in range(1, 10)]
    for j, (name, val) in enumerate(rows):
        y = 10.4 - j
        ax.text(2004.8, y + 0.35, name, fontsize=7.5, va="center", color=INK, fontweight="bold")
        ax.add_patch(Rectangle((2005, y), 3, 0.7, fc=GREY_BG, ec="none"))
        ax.add_patch(Rectangle((2008, y), val - 2008, 0.7, fc=TEAL_BG, ec=TEAL, lw=0.6))
        ax.add_patch(Rectangle((val, y), 1, 0.7, fc=BLUE_BG, ec=BLUE, lw=0.6))
        ax.add_patch(Rectangle((val + 1, y), 1, 0.7, fc=AMBER_BG, ec=AMBER, lw=0.6))
    ax.add_patch(Rectangle((2026, 1.1), 0.5, 9.95, fc="#FDE2E2", ec="#C00000", lw=0.8))
    ax.add_patch(Rectangle((2026.5, 1.1), 0.5, 9.95, fc="#EDE7F6", ec="#5E35B1", lw=0.8))
    ax.text(2026.5, 11.5, "vault | live", fontsize=6.4, ha="center", color="#C00000")
    for yr in range(2005, 2028, 2):
        ax.text(yr, 0.1, str(yr), fontsize=6.6, ha="center", color=GREY)
    lg = [(GREY_BG, GREY, "warm-up 2005-07"), (TEAL_BG, TEAL, "training years"), (BLUE_BG, BLUE, "validation year"),
          (AMBER_BG, AMBER, "test year"), ("#FDE2E2", "#C00000", "sealed vault Jan-Jun 2026"),
          ("#EDE7F6", "#5E35B1", "live window Jul 2026 on")]
    ax.set_ylim(-2.6, 12)
    for i, (fc, ec, t) in enumerate(lg):
        x = 2006 + (i % 3) * 7.2
        yl = -1.25 - (i // 3) * 1.0
        ax.add_patch(Rectangle((x, yl - 0.25), 0.5, 0.5, fc=fc, ec=ec, lw=0.6))
        ax.text(x + 0.7, yl, t, fontsize=6.6, va="center")
    save(fig, "fig_folds.png")


# ---------------------------------------------------------------- 8. flowchart (one evening)
def flowchart():
    fig, ax = canvas(5.4, 9.8)
    H = 100 * 9.8 / 5.4
    cx = 50

    def oval(y, t):
        ax.add_patch(FancyBboxPatch((cx - 20, y), 40, 6.5, boxstyle="round,pad=0,rounding_size=3.2",
                                    fc=TEAL, ec=TEAL))
        ax.text(cx, y + 3.25, t, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    def diamond(y, t):
        ax.add_patch(Polygon([(cx, y + 13), (cx + 26, y + 6.5), (cx, y), (cx - 26, y + 6.5)], closed=True,
                             fc=AMBER_BG, ec=AMBER, lw=1.1))
        ax.text(cx, y + 6.5, t, ha="center", va="center", fontsize=7.6)

    y = H - 9
    oval(y, "Start: 19:00 on a weekday")
    steps = [
        ("p", "Take the lock; download the last 10 days of\nNSE archive files and FRED series"),
        ("p", "Top up Angel One 15-minute bars\n(resume each stock from its last bar)"),
        ("p", "Rebuild derived tables in order: panel, calendar,\nmaster, universe, sectors, derivatives, targets"),
        ("d", "Did any past\ncell change?"),
        ("p", "Write the nightly report; data is ready"),
        ("g", "When the user asks for a forecast: build features\nfor day t (facts known by 15:30 IST on t only)"),
        ("p", "Trunk pass -> Q heads -> calibration ->\nfactor t-copula: up to 1,000 paths per stock"),
        ("p", "Read outputs: ranges, volatility, trend odds,\nsector exposure"),
    ]
    yy = y
    for kind, t in steps:
        if kind in ("p", "g"):
            yy -= 11.5
            arrow(ax, cx, yy + 11.5, cx, yy + 8)
            box(ax, cx - 30, yy, 60, 8, t, "proc" if kind == "p" else "grey", fs=7.4)
        else:
            yy -= 17
            arrow(ax, cx, yy + 17, cx, yy + 13)
            diamond(yy, t)
            box(ax, 81, yy + 3.5, 17, 6, "Stop with code 3\nand report", "dec", fs=6.8)
            arrow(ax, cx + 26, yy + 6.5, 81, yy + 6.5, "yes", off=(0, 0.4))
            ax.text(cx + 2, yy - 2.2, "no", fontsize=7.2, color=GREY, style="italic")
    yy -= 12
    arrow(ax, cx, yy + 12, cx, yy + 6.5)
    oval(yy, "End: results on the dashboard")
    save(fig, "fig_flowchart.png")


# ---------------------------------------------------------------- 9. DFD level 1
def dfd():
    fig, ax = canvas(6.8, 5.0)
    # entities (left = sources, right = users)
    ents = [(1, 48, "NSE archives"), (1, 30, "FRED / IIMA /\nRBI / NSDL"), (1, 12, "Angel One API"),
            (84, 44, "Owner\n(research user)"), (84, 16, "Trader\n(hub user)")]
    for x, y, t in ents:
        box(ax, x, y, 15, 8, t, "ent", fs=7.2, round_=False)
    P = {1: (22, 28), 2: (40, 28), 3: (58, 44), 4: (58, 12), 5: (73, 28)}
    names = {1: "1.0\nCollect and\nPIT-stamp", 2: "2.0\nBuild panel,\ntargets,\nfeatures",
             3: "3.0\nTrain and\nevaluate", 4: "4.0\nForecast and\ncalibrate", 5: "5.0\nServe\ndashboard\nand hub"}
    W, Hh = 11, 12
    for k, (x, y) in P.items():
        box(ax, x, y, W, Hh, names[k], "proc", fs=6.9)

    def store(x, y, t, w=17):
        ax.plot([x, x + w], [y + 4.5, y + 4.5], color=GREY, lw=1)
        ax.plot([x, x + w], [y, y], color=GREY, lw=1)
        ax.plot([x, x], [y, y + 4.5], color=GREY, lw=1)
        ax.text(x + 1, y + 2.25, t, fontsize=6.4, va="center")

    store(18.5, 61, "D1  raw files + manifest")
    store(36.5, 3, "D2  processed tables")
    store(54.5, 61, "D3  runs + checkpoints")
    store(54.5, 0.5, "D4  forecasts / ledger")
    store(72, 61, "D5  scores and reports", w=17)
    # sources -> 1.0
    arrow(ax, 16, 52, 22, 37, "daily files", off=(3.5, -1), fs=6.4)
    arrow(ax, 16, 34, 22, 34)
    ax.text(19, 34.5, "macro", fontsize=6.0, color=GREY, style="italic", ha="center")
    arrow(ax, 16, 16, 22, 30)
    ax.text(21.5, 18, "15-min\nbars", fontsize=6.4, color=GREY, style="italic", ha="left")
    arrow(ax, 27.5, 40, 27.5, 61)
    arrow(ax, 33, 34, 40, 34, "facts", off=(0, 0.4), fs=6.4)
    arrow(ax, 45.5, 28, 45.5, 7.5)
    arrow(ax, 51, 37, 58, 48, "features", off=(-2.5, 0.6), fs=6.4)
    arrow(ax, 51, 31, 58, 18, "features", off=(-2.5, -3.2), fs=6.4)
    arrow(ax, 63.5, 56, 63.5, 61)
    arrow(ax, 63.5, 44, 63.5, 24, "trained heads", off=(4.6, -1), fs=6.4)
    arrow(ax, 63.5, 12, 63.5, 5)
    arrow(ax, 69, 52, 76, 61)
    arrow(ax, 69, 18, 75, 28)
    arrow(ax, 84, 49, 69, 51, "configs, approvals", off=(0, 0.5), fs=6.4)
    arrow(ax, 84, 38, 89, 44, "pages", off=(3, -2), fs=6.4)
    arrow(ax, 84, 30, 89, 24, "live ranges", off=(4.5, -1), fs=6.4)
    save(fig, "fig_dfd.png")


# ---------------------------------------------------------------- 10. ER diagram
def er():
    fig, ax = canvas(6.8, 6.0)
    H = 100 * 6.0 / 6.8

    def table(x, y, name, cols, w=28):
        rh = 3.3
        h = rh * (len(cols) + 1)
        ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec=TEAL, lw=1))
        ax.add_patch(Rectangle((x, y - rh), w, rh, fc=TEAL, ec=TEAL))
        ax.text(x + w / 2, y - rh / 2, name, ha="center", va="center", color="white", fontsize=7.4, fontweight="bold")
        for i, c in enumerate(cols):
            tag, col = c
            yy = y - rh * (i + 1.5)
            if tag:
                ax.text(x + 1, yy, tag, fontsize=5.8, va="center", color=AMBER if tag == "PK" else BLUE,
                        fontweight="bold")
            ax.text(x + 6.2, yy, col, fontsize=6.6, va="center", color=INK)
        return (x, y, w, h)

    a = table(2, H - 3, "security_master", [("PK", "company_id (ISIN[:9])"), ("", "isin, symbol"),
                                              ("", "listing / delisting date"), ("", "company_name")])
    b = table(36, H - 3, "equity_daily", [("PK", "date, key"), ("FK", "company_id"), ("", "open, high, low, close"),
                                           ("", "volume, turnover, deliv_pct"), ("", "adj_factor, ret_1d")])
    c = table(70, H - 3, "sector_map", [("PK", "company_id, valid_from"), ("", "macro_sector, sector"),
                                         ("", "industry, source"), ("", "confidence")])
    d = table(2, H - 30, "universe_mc500", [("PK", "rebalance_date, company_id"), ("", "rank, traded_value_6m"),
                                             ("", "effective_from / _to")])
    e = table(36, H - 30, "model_panel (targets)", [("PK", "date, company_id"), ("", "ell, sigma, z, rv2"),
                                                     ("", "target_mask, heldout"), ("", "long-window targets")])
    f = table(70, H - 30, "loadings", [("PK", "refresh_row, company_id"), ("", "beta, gamma (shrunk)"),
                                        ("", "R_up, R_down, nu")])
    g = table(2, H - 55, "runs (registry)", [("PK", "run_id"), ("", "config hash, git commit"),
                                             ("", "data hash, fold, seed"), ("", "metrics, gate override")])
    h = table(36, H - 55, "forecasts", [("PK", "run_id, date, company_id, h"), ("FK", "run_id"),
                                         ("", "11 quantiles, rv forecast"), ("", "calibration k_h")])
    i = table(70, H - 55, "scores / ledger", [("PK", "run_id, date, h, metric"), ("FK", "run_id"),
                                               ("", "crps, qlike, coverage"), ("", "sha256 chain (live)")])

    def link(x1, y1, x2, y2, l1="1", l2="N"):
        ax.plot([x1, x2], [y1, y2], color=INK, lw=0.8)
        kw = dict(fontsize=6.8, color=AMBER, fontweight="bold")
        if x1 == x2:
            ax.text(x1 + 0.8, y1 - 2.6, l1, **kw)
            ax.text(x2 + 0.8, y2 + 0.6, l2, **kw)
        else:
            ax.text(x1 + 0.8, y1 + 0.6, l1, **kw)
            ax.text(x2 - 1.6, y2 + 0.6, l2, **kw)

    link(30, H - 8, 36, H - 8)
    link(64, H - 8, 70, H - 8, "1", "N")
    link(16, H - 19.5, 16, H - 30, "1", "N")
    link(50, H - 22.8, 50, H - 30, "1", "1")
    link(84, H - 19.5, 84, H - 30, "1", "N")
    link(30, H - 55 - 6, 36, H - 55 - 6)
    link(64, H - 55 - 6, 70, H - 55 - 6)
    link(50, H - 46.5, 50, H - 55, "1", "N")
    save(fig, "fig_er.png")


# ---------------------------------------------------------------- 11. results charts
def results_charts():
    """Skill as "% better than the baseline" (positive = better). Numbers: reports/D46_gate_q10c(_ewc).md and
    reports/D47_fresh_check.md (returns: CRPS at 10 sessions; volatility: QLIKE)."""
    import numpy as np
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.05, 1]})
    rows = ["Validation 2020-22", "Test 2021-23", "Fresh years 2024-25"]
    ew, ga = [1.49, 0.97, 0.61], [1.19, 0.62, 1.37]
    ax = axs[0]
    y = np.arange(3)[::-1]
    for yy, e, g in zip(y, ew, ga):
        ax.plot([0, max(e, g)], [yy, yy], color="#D8D8DD", lw=1.2, zorder=1)
        ax.scatter([e], [yy + 0.12], s=46, color=TEAL, zorder=3)
        ax.scatter([g], [yy - 0.12], s=46, marker="D", color=BLUE, zorder=3)
        ax.text(e + 0.06, yy + 0.12, f"{e:.2f}", va="center", fontsize=6.6, color=TEAL)
        ax.text(g + 0.06, yy - 0.12, f"{g:.2f}", va="center", fontsize=6.6, color=BLUE)
    ax.set_yticks(y, rows, fontsize=7.2)
    ax.set_xlim(0, 2.1)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("% better than baseline (return CRPS, 10 sessions)", fontsize=6.8)
    ax.set_title("Returns: a small edge that faded")
    ax.text(2.05, -0.55, "not significant on fresh years: claim withdrawn", ha="right", fontsize=6.2, style="italic", color=GREY)
    ax.scatter([], [], s=30, color=TEAL, label="vs EWMA (B0)"); ax.scatter([], [], s=30, marker="D", color=BLUE, label="vs GARCH (B2)")
    ax.legend(fontsize=6.4, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=1.0)
    ax.set_ylim(-0.75, 2.85)
    ax = axs[1]
    lab = ["Validation vs GARCH", "Fresh vs EWMA", "Fresh vs GARCH"]
    val = [42.65, 29.97, 44.82]
    cols = [BLUE, TEAL, BLUE]
    yb = np.arange(3)[::-1]
    ax.barh(yb, [60] * 3, height=0.52, color="#F1F1F3", zorder=0)
    ax.barh(yb, val, height=0.52, color=cols, zorder=2)
    for yy, v in zip(yb, val):
        ax.text(v - 1.2, yy, f"{v:.0f}% better", ha="right", va="center", color="white", fontsize=7, fontweight="bold", zorder=3)
    ax.set_yticks(yb, lab, fontsize=7.2)
    ax.set_xlim(0, 60)
    ax.grid(visible=False)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.set_xticks([])
    ax.set_title("Volatility: a large edge that held")
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_results.png")

    # live hub: QLIKE gain over the naive 22-session mean (reports/live_har.md)
    hs = [1, 2, 3, 7, 14, 20]
    st = [17, 17.5, 17, 19, 23.6, 27.3]
    bk = [22.4, 18.5, 14.6, 13.7, 19.6, 23.7]
    fig, ax = plt.subplots(figsize=(6.8, 2.5))
    xx = range(6)
    ax.plot(xx, st, "-o", color=TEAL, ms=5, lw=2, mec="white", mew=1.2, label="200 stocks (pooled)")
    ax.plot(xx, bk, "-o", color=BLUE, ms=5, lw=2, mec="white", mew=1.2, label="40-stock market basket")
    ax.text(5.12, st[-1], f"{st[-1]:.0f}%", color=TEAL, va="center", fontsize=7, fontweight="bold")
    ax.text(5.12, bk[-1], f"{bk[-1]:.0f}%", color=BLUE, va="center", fontsize=7, fontweight="bold")
    ax.set_xticks(list(xx), [f"{h} day" + ("s" if h > 1 else "") for h in hs], fontsize=7)
    ax.set_ylabel("% better than the simple forecast", fontsize=7)
    ax.set_ylim(0, 32); ax.set_xlim(-0.3, 5.6)
    ax.set_title("Live hub (HAR on 15-minute bars): volatility forecast gain by horizon")
    ax.legend(fontsize=6.8, loc="lower left", ncol=2)
    fig.tight_layout()
    save(fig, "fig_har.png")


def final_forecast_chart():
    """Final model (runs/q10final-Vault-s0, reports/final_model.md): the 80 % range as a widening cone, and 2025
    coverage against the target window."""
    import numpy as np
    h = [10, 20, 63, 84, 126]
    band = [15.47, 21.11, 39.74, 44.78, 53.74]
    cov = [0.8218, 0.8478, 0.866, 0.8992, 0.9126]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axs[0]
    hx = np.r_[0, h]
    half = np.r_[0, band] / 2
    ax.fill_between(hx, -half, half, color=TEAL, alpha=0.14, lw=0)
    ax.plot(hx, half, color=TEAL, lw=1.6); ax.plot(hx, -half, color=TEAL, lw=1.6)
    ax.axhline(0, color="#B8B8BE", lw=0.8, ls=":")
    for x_, w in zip(h, band):
        ax.plot([x_, x_], [-w / 2, w / 2], color=TEAL, lw=0.8, alpha=0.6)
        ax.text(x_, w / 2 + 2, f"{w:.0f}%", ha="center", fontsize=6.8, color=TEAL, fontweight="bold")
    ax.set_xticks(h, [str(x) for x in h], fontsize=7)
    ax.set_xlabel("trading sessions ahead", fontsize=7)
    ax.set_ylabel("move of the median stock, %", fontsize=7)
    ax.set_ylim(-34, 36)
    ax.set_title("The 80% range of the median stock widens with time")
    ax = axs[1]
    ax.axhspan(0.76, 0.84, color=AMBER_BG, zorder=0)
    ax.text(4.25, 0.80, "target\n0.76-0.84", fontsize=6.2, color=AMBER, va="center", ha="right")
    ax.plot(range(5), cov, color=BLUE, lw=1.6, zorder=2)
    ax.scatter(range(5), cov, s=42, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3)
    for i, c in enumerate(cov):
        ax.text(i, c + 0.012, f"{c:.2f}", ha="center", fontsize=6.6, color=BLUE)
    ax.set_xticks(range(5), [str(x) for x in h], fontsize=7)
    ax.set_xlabel("trading sessions ahead", fontsize=7)
    ax.set_ylim(0.72, 0.95)
    ax.set_title("2025 coverage of the 80% range")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_final.png")


# ---------------------------------------------------------------- 14. a day in the life of a forecast
def timeline():
    fig, ax = canvas(6.8, 2.5)
    y = 16
    ax.plot([4, 96], [y, y], color=GREY, lw=2.2, solid_capstyle="round")
    steps = [
        (8, "15:30", "Market closes", "data cut-off:\nnothing later\nmay be used", "ent"),
        (27, "evening", "NSE files out", "archives, F&O,\nindices, FRED", "ent"),
        (46, "19:00", "Nightly run", "rebuild tables,\ncheck history", "proc"),
        (65, "later", "Forecast run", "up to 1,000 paths,\nwhen the user asks", "dec"),
        (84, "09:15", "Next session", "live hub updates;\nits forecasts are hashed", "grey"),
    ]
    for x, t, head, sub, k in steps:
        fc, ec, tc = STYLE[k]
        ax.add_patch(Circle((x, y), 3.1, fc=ec, ec="white", lw=1.5, zorder=3))
        ax.text(x, y, t, ha="center", va="center", color="white", fontsize=5.6 if len(t) > 5 else 6.6,
                fontweight="bold", zorder=4)
        ax.text(x, y + 6.2, head, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK)
        ax.text(x, y - 5, sub, ha="center", va="top", fontsize=6.6, color=GREY, linespacing=1.2)
    ax.annotate("", xy=(97.5, y), xytext=(93, y), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    ax.text(50, 0.5, "When the outcome is known, each hub forecast is scored automatically and added to the track record",
            ha="center", fontsize=6.8, style="italic", color=TEAL)
    save(fig, "fig_timeline.png")


# ---------------------------------------------------------------- 15. illustrative scenario fan
def fan():
    import numpy as np
    rng = np.random.default_rng(7)
    n, T = 1000, 63
    mood = rng.standard_t(5, size=(n, 1)) * 0.004          # shared "market mood" per path
    steps = rng.standard_t(5, size=(n, T)) * 0.0085 / np.sqrt(5 / 3) + mood / 8
    paths = 100 * np.exp(np.cumsum(steps, axis=1))
    paths = np.hstack([np.full((n, 1), 100.0), paths])
    t = np.arange(T + 1)
    q = np.percentile(paths, [5, 10, 25, 50, 75, 90, 95], axis=0)
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    for i in range(60):
        ax.plot(t, paths[i], color=BLUE, lw=0.35, alpha=0.35)
    ax.fill_between(t, q[0], q[6], color=BLUE_BG, alpha=0.9, label="90% of paths")
    ax.fill_between(t, q[1], q[5], color="#BBD3F2", alpha=0.9, label="80% range")
    ax.fill_between(t, q[2], q[4], color="#7FAEE6", alpha=0.9, label="middle half")
    ax.plot(t, q[3], color=TEAL, lw=1.6, label="middle scenario")
    for i, lab in ((6, "95%"), (5, "90%"), (1, "10%"), (0, "5%")):
        ax.text(T + 0.8, q[i, -1], lab, fontsize=6.4, va="center", color=GREY)
    ax.axhline(100, color=INK, lw=0.6, ls=":")
    ax.set_xlim(0, T + 5)
    ax.set_xlabel("trading sessions ahead", fontsize=7.4)
    ax.set_ylabel("value of 100 today", fontsize=7.4)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=6.4, frameon=False, loc="upper left", ncol=4)
    ax.set_ylim(q[0].min() - 4, q[6].max() + 8)
    fig.tight_layout()
    save(fig, "fig_fan.png")


# ---------------------------------------------------------------- 16. tide / current / swimmer split
def decompose():
    # Illustrative stock types; loadings near the medians the model estimated (beta 1.11, gamma 0.47).
    rows = [
        ("Large private bank", 1.10, 0.60, 0.9, 0.7, 0.9),
        ("IT services stock", 0.85, 0.75, 0.9, 0.8, 1.0),
        ("Mid-cap metal stock", 1.30, 0.55, 0.9, 1.1, 1.9),
        ("Small-cap with news", 0.90, 0.30, 0.9, 0.8, 3.2),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 2.35))
    for i, (name, b, g, sm, ss, se) in enumerate(rows):
        parts = [(b * sm) ** 2, (g * ss) ** 2, se ** 2]
        tot = sum(parts)
        left = 0
        for v, c, lab in zip(parts, ("#4A86D6", "#2FA090", "#D9A441"), ("tide (market)", "current (sector)", "swimmer (company)")):
            w = 100 * v / tot
            ax.barh(i, w, left=left, color=c, height=0.56, edgecolor="white", linewidth=1.6, label=lab if i == 0 else None)
            if w > 7:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
            left += w
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the stock's forecast variance, %  (illustrative numbers)", fontsize=7)
    ax.grid(visible=False)
    ax.tick_params(axis="x", labelsize=7)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "fig_decompose.png")


# ---------------------------------------------------------------- 17. how the model grew
def journey():
    fig, ax = canvas(6.8, 3.0)
    stages = [
        ("B0-B7", "baselines", "EWMA, GARCH,\nLightGBM, TFT", "grey"),
        ("p3-det", "graph helps?", "encoder +\nsector processor", "proc"),
        ("p4-gen", "many futures", "FGN noise,\nfat tails", "proc"),
        ("p5-hybrid", "long horizons", "direct heads,\n17.3 M params", "proc"),
        ("MarketCast-Q", "calibrated", "tide, current,\nswimmer", "centre"),
        ("Live hub", "accountable", "HAR-RV + hashed\nledger", "dec"),
    ]
    w, step = 14.5, 16.4
    for i, (name, tag, sub, k) in enumerate(stages):
        x, y = 1.5 + i * step, 4 + i * 4.6
        box(ax, x, y, w, 9, name, k, fs=7.8, bold=True)
        ax.text(x + w / 2, y + 10.4, tag, ha="center", fontsize=6.8, style="italic", color=TEAL)
        ax.text(x + w / 2, y - 1.3, sub, ha="center", va="top", fontsize=6.2, color=GREY, linespacing=1.2)
        if i:
            arrow(ax, x - step + w, y - 4.6 + 4.5, x, y + 4.5)
    save(fig, "fig_journey.png")


# ---------------------------------------------------------------- 18. AI project cycle (CBSE) mapped to MarketCast
def ai_cycle():
    import math
    fig, ax = canvas(6.8, 4.4)
    cx, cy, R = 50, 32, 23
    stages = [
        ("Problem\nscoping", "risk, not tips:\nranges for ~500 stocks", "ent"),
        ("Data\nacquisition", "NSE, FRED, IIMA,\nAngel One bars", "ent"),
        ("Data\nexploration", "point-in-time checks,\nsplits, survivorship", "proc"),
        ("Modelling", "graph Transformer +\nMarketCast-Q heads", "centre"),
        ("Evaluation", "walk-forward folds,\ngates, fresh years", "dec"),
        ("Deployment", "nightly run, dashboard,\nlive hub + ledger", "grey"),
    ]
    ax.add_patch(Circle((cx, cy), 9.5, fc=TEAL, ec=TEAL))
    ax.text(cx, cy, "AI project\ncycle", ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
    pts = []
    for i, (t, sub, k) in enumerate(stages):
        a = math.pi / 2 - i * 2 * math.pi / 6
        x, y = cx + R * 1.45 * math.cos(a), cy + R * math.sin(a)
        pts.append((x, y))
        fc, ec, tc = STYLE[k]
        ax.add_patch(FancyBboxPatch((x - 12, y - 6.5), 24, 13, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x, y + 2.6, t.replace("\n", " "), ha="center", va="center", fontsize=7.8, fontweight="bold", color=tc)
        ax.text(x, y - 2.0, sub, ha="center", va="center", fontsize=6.3, color=tc if k == "centre" else GREY, linespacing=1.2)
    for i in range(6):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % 6]
        dx, dy = x2 - x1, y2 - y1
        d = (dx * dx + dy * dy) ** 0.5
        arrow(ax, x1 + dx / d * 14, y1 + dy / d * 8.5, x2 - dx / d * 14, y2 - dy / d * 8.5, rad=-0.12, color=TEAL)
    save(fig, "fig_ai_cycle.png")


# ---------------------------------------------------------------- 19. steps a user takes
def user_steps():
    fig, ax = canvas(6.8, 2.2)
    steps = [("1", "Open the\ndashboard", "ent"), ("2", "Pick a portfolio,\ndate and horizon", "ent"),
             ("3", "Engine simulates\n1,000 futures", "centre"), ("4", "Read ranges, odds,\ndrawdown risk", "proc"),
             ("5", "Check the hub\nand track record", "dec")]
    w, gap = 16.5, 3.6
    for i, (n, t, k) in enumerate(steps):
        x = 1 + i * (w + gap)
        box(ax, x, 6, w, 13, t, k, fs=7.4)
        ax.add_patch(Circle((x + 1.8, 19), 2.4, fc=TEAL, ec="white", lw=1.2, zorder=3))
        ax.text(x + 1.8, 19, n, ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=4)
        if i:
            arrow(ax, x - gap + 0.2, 12.5, x - 0.2, 12.5)
    ax.text(50, 1.5, "No buy or sell calls at any step: the person sees ranges and odds and decides for themselves",
            ha="center", fontsize=6.6, style="italic", color=GREY)
    save(fig, "fig_user_steps.png")


# ---------------------------------------------------------------- 20. live hub model: what was tried (8-12 Dec 2026)
def hub_updates():
    fig, ax = canvas(6.8, 2.75)
    cards = [
        ("HAR-RV base", "8 Dec", "pooled on 15-min\nbars, 200 stocks;\nQLIKE 17-27 %\nbetter than naive", "ADOPTED", TEAL),
        ("HAR-X", "8 Dec", "jumps, leverage\nand overnight gaps\nadded: gains\ntoo small", "NOT ADOPTED", GREY),
        ("Confidence ranges", "8 Dec", "interval score\nbetter at 6 of 6\nhorizons; coverage\n90.3-91.7 %", "ADOPTED (stocks)", TEAL),
        ("HAR-IV", "8 Dec", "option-implied vol:\nbasket QLIKE\n2.5-11.4 % better;\nstocks on trial", "BASKET + TRIAL", BLUE),
        ("Market mood", "12 Dec", "last week, recent\ndays weighted more:\nhelps 1-3 days,\nhurts 7-20 days", "NOT ADOPTED", GREY),
    ]
    w, gap = 18.2, 1.8
    for i, (t, dte, sub, verdict, col) in enumerate(cards):
        x = 0.5 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 2), w, 33, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=col, lw=1.3))
        ax.add_patch(FancyBboxPatch((x, 29), w, 6, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec=col, lw=1.3))
        ax.text(x + w / 2, 32, t, ha="center", va="center", color="white", fontsize=6.9, fontweight="bold")
        ax.text(x + w / 2, 25.5, dte + " 2026", ha="center", fontsize=6.2, color=GREY, style="italic")
        ax.text(x + w / 2, 17, sub, ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.25)
        ax.add_patch(FancyBboxPatch((x + 1.2, 4), w - 2.4, 4.6, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=TEAL_BG if col == TEAL else (BLUE_BG if col == BLUE else GREY_BG), ec=col, lw=0.8))
        ax.text(x + w / 2, 6.3, verdict, ha="center", va="center", fontsize=6.0, fontweight="bold", color=col)
    ax.text(50, 37.5, "Every idea was written down with its pass mark BEFORE testing; only ideas that passed changed the live hub",
            ha="center", fontsize=6.8, color=TEAL, style="italic")
    save(fig, "fig_hub_updates.png")


# ---------------------------------------------------------------- 21. the sector fabric as a real web (latest month)
def fabric_web():
    """Radial web from the project's own graph cache: market at the centre, rings of macro sectors and sectors,
    stocks on the rim, the latest month's top-10 correlation peers bundled through the middle, global drivers outside."""
    import json
    import math
    import numpy as np
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    G = Path(os.environ.get("MARKETCAST_DATA", ROOT.parent / "data")) / "graph"
    t = json.load(open(G / "tree.json"))
    z = np.load(G / "corr.npz")
    a, b = int(z["ptr_in"][-2]), int(z["ptr_in"][-1])
    src, dst, rho = z["src_in"][a:b], z["dst_in"][a:b], z["rho_in"][a:b]
    ind_sec = np.asarray(t["industry_sector"]); sec_mac = np.asarray(t["sector_macro"])
    st_ind = np.asarray(t["stock_industry"])
    sectors, macros = t["sectors"], t["macros"]
    st_sec = ind_sec[st_ind]; st_mac = sec_mac[st_sec]
    unc = macros.index("Unclassified") if "Unclassified" in macros else -1
    recv = np.unique(dst)
    recv = recv[st_mac[recv] != unc]
    strength = {k: float(rho[dst == k].mean()) for k in recv}
    # balanced sample: every macro sector keeps a fair share of the rim (at least 7 stocks), strongest links first
    tot = len(recv)
    keep = []
    for m in sorted(set(st_mac[recv])):
        ks = sorted([k for k in recv if st_mac[k] == m], key=lambda k: -strength[k])
        keep += ks[:max(7, round(230 * len(ks) / tot))]
    keep = sorted(keep, key=lambda k: (st_mac[k], st_sec[k], -strength[k]))
    pos_i = {k: i for i, k in enumerate(keep)}
    n = len(keep)
    # angles: stocks evenly on the rim, with a small gap between macro sectors
    gaps = sum(1 for i in range(1, n) if st_mac[keep[i]] != st_mac[keep[i - 1]]) + 1
    unit = 2 * math.pi / (n + 1.5 * gaps)
    ang, cur = {}, 0.0
    for i, k in enumerate(keep):
        if i == 0 or st_mac[k] != st_mac[keep[i - 1]]:
            cur += 1.5 * unit
        ang[k] = cur
        cur += unit
    R_ST, R_SEC, R_MAC = 10.0, 6.6, 3.6
    pal = {"Commodities": "#8C6D1F", "Consumer Discretionary": "#C2410C", "Diversified": "#6B6B70",
           "Energy": "#B91C1C", "Fast Moving Consumer Goods": "#2E7D32", "Financial Services": "#1F6FC1",
           "Healthcare": "#0E9F8E", "Industrials": "#7B4FA8", "Information Technology": "#0891B2",
           "Services": "#B0306A", "Telecommunication": "#4F46E5", "Utilities": "#0D736B", "Unclassified": "#999999"}
    col = lambda m: pal.get(macros[int(m)], "#555555")
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.set_aspect("equal"); ax.axis("off")
    P = lambda r, th: (r * math.cos(th), r * math.sin(th))

    def curve(p0, p1, ctrl, c, lw, al, ls="-"):
        path = MPath([p0, ctrl, p1], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
        ax.add_patch(PathPatch(path, fc="none", ec=c, lw=lw, alpha=al, ls=ls, capstyle="round"))

    # peer edges, bundled toward the centre
    sel = np.isin(src, keep) & np.isin(dst, keep)
    for s_, d_, r_ in zip(src[sel], dst[sel], rho[sel]):
        p0, p1 = P(R_ST, ang[s_]), P(R_ST, ang[d_])
        mid = ((p0[0] + p1[0]) / 2 * 0.12, (p0[1] + p1[1]) / 2 * 0.12)
        curve(p0, p1, mid, col(st_mac[d_]), 0.32, 0.05 + 0.30 * float(r_) ** 2)
    # sector and macro positions (mean angle of their stocks)
    def mean_ang(ks):
        return math.atan2(sum(math.sin(ang[k]) for k in ks), sum(math.cos(ang[k]) for k in ks))
    sec_ang = {s: mean_ang([k for k in keep if st_sec[k] == s]) for s in sorted(set(st_sec[keep]))}
    mac_ang = {m: mean_ang([k for k in keep if st_mac[k] == m]) for m in sorted(set(st_mac[keep]))}
    for k in keep:                                       # stock -> sector
        x0, y0 = P(R_ST, ang[k]); x1, y1 = P(R_SEC, sec_ang[st_sec[k]])
        ax.plot([x0, x1], [y0, y1], color=col(st_mac[k]), lw=0.3, alpha=0.18)
    for s_, th in sec_ang.items():                       # sector -> macro
        m = sec_mac[s_]
        x0, y0 = P(R_SEC, th); x1, y1 = P(R_MAC, mac_ang[m])
        ax.plot([x0, x1], [y0, y1], color=col(m), lw=0.9, alpha=0.6)
    for m, th in mac_ang.items():                        # macro -> market
        x0, y0 = P(R_MAC, th)
        ax.plot([x0, 0], [y0, 0], color=col(m), lw=1.6, alpha=0.7)
    # global drivers outside, linked to the sectors they move
    import yaml
    exp = yaml.safe_load(open(ROOT / "configs" / "edges_global.yaml"))["exposures"]
    sec_idx = {name: i for i, name in enumerate(sectors)}
    nice = {"OIL": "Crude oil", "USDINR": "Rupee", "US_EQ": "US stocks", "ASIA_EQ": "Asian stocks", "US_RATES": "US rates",
            "USD": "Dollar", "GLOBAL_VOL": "Global VIX", "CREDIT": "Credit", "INDIA_RATES": "India rates",
            "INDIA_MACRO": "India macro", "FLOWS": "FPI flows", "METALS": "Metals", "AGRI": "Agri", "VIX_IN": "India VIX",
            "POLICY_UNC": "Policy risk"}
    g_items = []
    for gname, secs in exp.items():
        ids = [sec_idx[x] for x in secs if x in sec_idx and sec_idx[x] in sec_ang]
        if ids:
            g_items.append((gname, ids, math.atan2(sum(math.sin(sec_ang[i]) for i in ids), sum(math.cos(sec_ang[i]) for i in ids))))
    g_items.sort(key=lambda x: x[2])
    for j, (gname, ids, th) in enumerate(g_items):           # spread them evenly so labels never collide
        g_items[j] = (gname, ids, -math.pi + (j + 0.05) * 2 * math.pi / len(g_items))
    R_G = 14.6
    for gname, ids, th in g_items:
        gx, gy = P(R_G, th)
        for i in ids:
            sx, sy = P(R_SEC, sec_ang[i])
            curve((gx, gy), (sx, sy), ((gx + sx) / 2 * 0.9, (gy + sy) / 2 * 0.9), AMBER, 0.5, 0.28, ls=(0, (2, 2)))
        ax.scatter([gx], [gy], s=40, marker="D", c="white", edgecolors=AMBER, linewidths=1.1, zorder=5)
        c_, s_ = math.cos(th), math.sin(th)
        if abs(c_) > 0.45:
            lx, ly = P(R_G + 0.7, th)
            ha, va = ("left" if c_ > 0 else "right"), "center"
        else:
            lx, ly = P(R_G + 0.75, th)
            ha, va = "center", ("bottom" if s_ > 0 else "top")
        ax.text(lx, ly, nice.get(gname, gname), fontsize=6.0, color=AMBER, ha=ha, va=va, fontweight="bold")
    # nodes
    xs = [P(R_ST, ang[k])[0] for k in keep]; ys = [P(R_ST, ang[k])[1] for k in keep]
    ax.scatter(xs, ys, s=[10 + 60 * strength[k] for k in keep], c=[col(st_mac[k]) for k in keep], edgecolors="white",
               linewidths=0.3, zorder=4)
    for s_, th in sec_ang.items():
        x, y = P(R_SEC, th)
        ax.scatter([x], [y], s=34, c="white", edgecolors=col(sec_mac[s_]), linewidths=1.3, zorder=5)
    for m, th in mac_ang.items():
        x, y = P(R_MAC, th)
        ax.scatter([x], [y], s=95, c=col(m), edgecolors="white", linewidths=1.2, zorder=6)
        name = macros[m].replace("Fast Moving Consumer Goods", "FMCG").replace("Consumer Discretionary", "Consumer disc.")
        name = name.replace("Information Technology", "IT").replace("Financial Services", "Financials")
        lx, ly = P(R_ST + 0.6, th)
        rot = math.degrees(th)
        if 90 < rot % 360 < 270:
            rot += 180
        ax.text(lx, ly, name, fontsize=7.0, color=col(m), fontweight="bold", rotation=rot,
                rotation_mode="anchor", ha="left" if math.cos(th) >= 0 else "right", va="center")
    ax.scatter([0], [0], s=520, c=TEAL, edgecolors="white", linewidths=2, zorder=7)
    ax.text(0, 0, "Nifty\nmarket", ha="center", va="center", color="white", fontsize=6.4, fontweight="bold", zorder=8)
    lim = R_G + 4.6
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    print(f"  web: {n} stocks, {int(sel.sum())} peer links, {len(sec_ang)} sectors, {len(mac_ang)} macro sectors, "
          f"{len(g_items)} global drivers")
    save(fig, "fig_fabric_web.png")


if __name__ == "__main__":
    hub()
    architecture()
    encoder()
    fabric()
    processor()
    model_q()
    folds()
    flowchart()
    dfd()
    er()
    results_charts()
    final_forecast_chart()
    timeline()
    fan()
    decompose()
    journey()
    ai_cycle()
    user_steps()
    hub_updates()
    fabric_web()
