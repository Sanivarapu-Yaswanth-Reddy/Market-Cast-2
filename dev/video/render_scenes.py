"""Renders the generated (non-demo) scenes of the MarketCast video, frame by frame, into dev/video/out/clips/<id>.webm.

Each scene is an HTML page with a function render(t) (t in seconds) that draws the scene at that moment; Edge
(through Playwright) takes a JPEG of every frame at 25 fps, and the ffmpeg build that ships with Playwright
encodes the frames to VP9 WebM. Scene lengths follow the narration (dev/video/out/audio/<id>.wav) plus a short
tail. Code shown is copied from the repository at render time, so it is the real source.

    python dev/video/render_scenes.py [scene_id ...]
"""
import base64
import html
import io
import json
import os
import subprocess
import sys
import wave

from playwright.sync_api import sync_playwright
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ASSETS = os.path.join(HERE, "..", "report_assets")
OUT = os.path.join(HERE, "out", "clips")
FF = os.path.join(HERE, "bin", "ffmpeg-win64.exe")
FPS, W, H, TAIL = 25, 1920, 1080, 0.6
os.makedirs(OUT, exist_ok=True)


def dur(sid):
    w = wave.open(os.path.join(HERE, "out", "audio", sid + ".wav"))
    return w.getnframes() / w.getframerate() + TAIL


def img64(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


def src_lines(rel, a, b):
    """Lines a..b (1-based, inclusive) of a repository file, highlighted."""
    lines = open(os.path.join(ROOT, rel), encoding="utf-8").read().split("\n")[a - 1:b]
    code = "\n".join(lines)
    fmt = HtmlFormatter(nowrap=True, style="friendly")
    return highlight(code, PythonLexer(), fmt), fmt.get_style_defs(".code"), len(lines)


BASE_CSS = """
*{box-sizing:border-box} body{margin:0;width:1920px;height:1080px;overflow:hidden;background:#fff;
font-family:'Segoe UI',Arial,sans-serif;color:#1e1e22}
.brand{position:absolute;left:80px;top:46px;font:700 30px 'Segoe UI';color:#0d736b}
.bar{position:absolute;left:0;top:0;width:100%;height:10px;background:#0d736b}
.kicker{position:absolute;left:80px;top:118px;font:700 26px 'Segoe UI';color:#b87800;letter-spacing:.06em}
.title{position:absolute;left:80px;top:150px;font:700 62px 'Segoe UI'}
.fade{opacity:0}
"""


def page(body, css="", js=""):
    return f"""<!doctype html><html><head><meta charset=utf-8><style>{BASE_CSS}{css}</style></head>
<body><div class=bar></div><div class=brand>MarketCast</div>{body}
<script>
const ease=x=>x<0?0:x>1?1:1-Math.pow(1-x,3);
const at=(t,a,b)=>ease((t-a)/(b-a));
{js}
</script></body></html>"""


def editor(path_label, rel, a, b, tree, top=250, height=700, hl=()):
    """A code-editor view of real source lines with a file tree; hl = [(t0, t1, first, last)] line highlights."""
    code_html, style, n = src_lines(rel, a, b)
    rows = code_html.split("\n")
    nums = "".join(f"<div>{a + i}</div>" for i in range(n))
    code = "".join(f"<div class=ln id=l{i}>{r or ' '}</div>" for i, r in enumerate(rows))
    tree_html = "".join(f"<div class='{c}'>{html.escape(x)}</div>" for x, c in tree)
    css = style.replace(".code", ".code") + f"""
.ed{{position:absolute;left:80px;top:{top}px;width:1760px;height:{height}px;border-radius:16px;overflow:hidden;
box-shadow:0 10px 40px rgba(0,0,0,.18);border:1px solid #d8d8de;background:#fbfbfc;display:flex;flex-direction:column}}
.tabs{{height:52px;background:#f0f0f3;border-bottom:1px solid #dcdce2;display:flex;align-items:center;padding-left:20px;gap:10px}}
.dot{{width:14px;height:14px;border-radius:7px}}
.tab{{margin-left:24px;background:#fff;border:1px solid #dcdce2;border-bottom:none;padding:10px 22px;font:600 22px 'Segoe UI';color:#333;border-radius:8px 8px 0 0;margin-top:12px}}
.main{{flex:1;display:flex;min-height:0}}
.tree{{width:260px;background:#f5f5f7;border-right:1px solid #e2e2e8;padding:18px 0;font:20px 'Segoe UI';color:#555}}
.tree div{{padding:4px 22px;white-space:nowrap}} .tree .d{{color:#0d736b;font-weight:600}} .tree .on{{background:#dff1ee;color:#0d736b;font-weight:700}}
.tree .f{{padding-left:44px}}
.codewrap{{flex:1;position:relative;overflow:hidden;font:19px/32px Consolas,monospace}}
.nums{{position:absolute;left:0;top:16px;width:70px;text-align:right;color:#a0a0a8}}
.code{{position:absolute;left:96px;top:16px;right:20px;white-space:pre}}
.ln{{height:32px;border-radius:4px;transition:none}}
.code .hl{{background:rgba(13,115,107,.13);box-shadow:inset 5px 0 0 #0d736b}}
"""
    body = f"""<div class=ed><div class=tabs><div class=dot style="background:#ff5f57"></div><div class=dot style="background:#febc2e"></div>
<div class=dot style="background:#28c840"></div><div class=tab>{html.escape(path_label)}</div></div>
<div class=main><div class=tree>{tree_html}</div><div class=codewrap><div class=nums>{nums}</div><div class=code>{code}</div></div></div></div>"""
    js = "const HL=" + json.dumps(list(hl)) + f""";
function hlines(t){{for(let i=0;i<{n};i++){{const e=document.getElementById('l'+i);let on=false;
for(const h of HL){{if(t>=h[0]&&t<h[1]&&i>=h[2]&&i<=h[3])on=true}} e.classList.toggle('hl',on)}}}}"""
    return body, css, js


TREE = [("src/marketcast/", "d"), ("app", "f"), ("baselines", "f"), ("data", "f"), ("eval", "f"), ("features", "f"),
        ("graph", "f"), ("live", "f"), ("model", "f"), ("pit", "f"), ("targets", "f"), ("train", "f"), ("nightly.py", "f")]


def tree_on(name, files):
    out = []
    for x, c in TREE:
        out.append((x, c + (" on" if x == name else "")))
        if x == name:
            out += [("   " + f, "f on" if i == 0 else "f") for i, f in enumerate(files)]
    return out


# ------------------------------------------------------------------------------------------------- scenes
def s_intro(T):
    bg = img64(os.path.join(ASSETS, "screen_portfolio.png"))
    css = """
.bg{position:absolute;inset:0;background:url(BG) center/cover;filter:blur(3px) saturate(.9);transform-origin:60% 40%}
.veil{position:absolute;inset:0;background:linear-gradient(90deg,rgba(255,255,255,.97) 0%,rgba(255,255,255,.93) 52%,rgba(255,255,255,.55) 100%)}
.h1{position:absolute;left:120px;top:300px;font:800 140px 'Segoe UI';color:#1e1e22;letter-spacing:-2px}
.h2{position:absolute;left:126px;top:480px;font:400 50px 'Segoe UI';color:#555}
.rule{position:absolute;left:126px;top:580px;height:8px;background:#0d736b;width:0}
.meta{position:absolute;left:126px;top:620px;font:600 32px 'Segoe UI';color:#0d736b}
.meta2{position:absolute;left:126px;top:668px;font:400 30px 'Segoe UI';color:#777}
.chips{position:absolute;left:126px;top:760px;display:flex;gap:18px}
.chip{border:2px solid #0d736b;color:#0d736b;border-radius:40px;padding:10px 26px;font:600 28px 'Segoe UI';opacity:0}
""".replace("BG", bg)
    body = """<div class=bg id=bg></div><div class=veil></div>
<div class='h1 fade' id=a>MarketCast</div><div class='h2 fade' id=b>Forecasting the <b>risk</b> of the Indian stock market</div>
<div class=rule id=r></div><div class='meta fade' id=c>Artificial Intelligence (843) Investigatory Project</div>
<div class='meta2 fade' id=d>Delhi Public School, Nacharam &middot; 2026&ndash;27</div>
<div class=chips><div class=chip id=k0>Deep learning</div><div class=chip id=k1>Graph network</div><div class=chip id=k2>Generative AI</div><div class=chip id=k3>Live app</div></div>"""
    js = """function render(t){bg.style.transform='scale('+(1.04+0.04*t/%T%)+')';
const f=(id,a)=>{const e=document.getElementById(id);const v=at(t,a,a+.7);e.style.opacity=v;e.style.transform='translateY('+(20*(1-v))+'px)'};
f('a',.2);f('b',.8);r.style.width=(260*at(t,1.3,2.1))+'px';f('c',1.6);f('d',2.0);
for(let i=0;i<4;i++){const e=document.getElementById('k'+i);e.style.opacity=at(t,3+i*.35,3.6+i*.35)}}""".replace("%T%", str(T))
    return page(body, css, js)


def s_project(T):
    css = """
.tiles{position:absolute;left:80px;top:270px;display:flex;gap:30px}
.tile{width:400px;height:210px;border-radius:20px;border:3px solid #0d736b;display:flex;flex-direction:column;align-items:center;justify-content:center;opacity:0}
.big{font:800 76px 'Segoe UI'} .small{font:400 28px 'Segoe UI';color:#666;margin-top:4px}
.pipe{position:absolute;left:80px;top:560px;width:1760px;height:360px}
.node{position:absolute;top:110px;width:250px;height:130px;border-radius:16px;background:#e3f5f2;border:3px solid #0d736b;
display:flex;align-items:center;justify-content:center;text-align:center;font:600 27px 'Segoe UI';opacity:0}
.node.dark{background:#0d736b;color:#fff}
.node.blue{background:#e6f0ff;border-color:#1f6fc1}
.arrow{position:absolute;top:173px;height:4px;background:#1e1e22;width:0}
.clock{position:absolute;left:0;top:0;font:700 30px 'Segoe UI';color:#b87800;opacity:0}
.pulse{position:absolute;top:165px;width:20px;height:20px;border-radius:10px;background:#b87800;opacity:0}
"""
    nodes = [("NSE &middot; FRED<br>Angel One", "blue"), ("Point-in-time<br>store", ""), ("Features &amp;<br>sector graph", ""),
             ("MarketCast<br>model", "dark"), ("Dashboard<br>&amp; hub", "blue")]
    xs = [0, 375, 750, 1125, 1500]
    nh = "".join(f"<div class='node {c}' id=n{i} style='left:{x}px'>{t}</div>" for i, ((t, c), x) in enumerate(zip(nodes, xs)))
    ah = "".join(f"<div class=arrow id=a{i} style='left:{xs[i] + 255}px'></div>" for i in range(4))
    tiles = [("21 yrs", "NSE history, 2005&ndash;2026", "#0d736b"), ("8.69 M", "daily price rows", "#1f6fc1"),
             ("~500", "stocks forecast together", "#b87800"), ("260", "automated tests", "#0d736b")]
    th = "".join(f"<div class=tile id=t{i} style='border-color:{c}'><div class=big style='color:{c}' id=v{i}>{b}</div><div class=small>{s}</div></div>"
                 for i, (b, s, c) in enumerate(tiles))
    body = f"""<div class=kicker>PROJECT AT A GLANCE</div><div class=title>From raw market files to forecasts, every evening</div>
<div class=tiles>{th}</div><div class=pipe><div class=clock id=clk>&#9719; every weekday at 19:00 &mdash; a scheduled job runs the whole chain</div>{nh}{ah}<div class=pulse id=p></div></div>"""
    js = """function render(t){for(let i=0;i<4;i++){const e=document.getElementById('t'+i);const v=at(t,.2+i*.35,.9+i*.35);
e.style.opacity=v;e.style.transform='scale('+(.9+.1*v)+')'}
const c=at(t,.2,2.2);v0.textContent=Math.round(21*c)+' yrs';v1.textContent=(8.69*c).toFixed(2)+' M';v2.textContent='~'+Math.round(500*c);v3.textContent=Math.round(260*c);
for(let i=0;i<5;i++){document.getElementById('n'+i).style.opacity=at(t,3.2+i*.6,3.7+i*.6)}
for(let i=0;i<4;i++){document.getElementById('a'+i).style.width=(115*at(t,3.6+i*.6,4.1+i*.6))+'px'}
clk.style.opacity=at(t,6.6,7.2);
const q=((t-7.4)%2.4)/2.4; if(t>7.4){p.style.opacity=1;p.style.left=(120+1500*q)+'px'}}"""
    return page(body, css, js)


def s_code_data(T):
    body, css, js = editor("src/marketcast/pit/store.py", "src/marketcast/pit/store.py", 93, 107,
                           tree_on("pit", ["store.py", "lags.py", "build.py"]), top=330, height=640,
                           hl=[(2.2, 5.5, 3, 5), (5.5, 9.0, 5, 5), (5.5, 9.0, 10, 11)])
    css += """.cap{position:absolute;left:80px;top:250px;font:400 34px 'Segoe UI';color:#444;width:1760px}
.cap b{color:#0d736b} .stamp{position:absolute;right:110px;top:250px;background:#fff5db;border:3px solid #b87800;color:#8a5a00;
border-radius:14px;padding:12px 24px;font:700 30px 'Segoe UI';opacity:0;top:880px;right:120px;box-shadow:0 6px 20px rgba(0,0,0,.15)}"""
    body = f"""<div class=kicker>THE CODE &middot; NO PEEKING AT THE FUTURE</div><div class=title>About 17,000 lines of Python in 19 packages</div>
<div class=cap id=cap>Every fact is stamped with <b>available_at</b>; queries only return facts known by <b>15:30 IST</b>.</div>
<div class=stamp id=st>available_at &le; 15:30 on day t</div>{body}"""
    js += """function render(t){hlines(t);document.querySelector('.ed').style.opacity=at(t,0,.5);cap.style.opacity=at(t,.4,1);st.style.opacity=at(t,5.6,6.2)}"""
    return page(body, css, js)


def s_model(T):
    web = img64(os.path.join(ASSETS, "fig_fabric_web.png"))
    css = """
.left{position:absolute;left:80px;top:270px;width:860px}
.days{display:flex;gap:4px;align-items:flex-end;height:180px}
.day{flex:1;background:#4a86d6;border-radius:3px 3px 0 0;opacity:.25}
.lab{font:600 28px 'Segoe UI';color:#1e1e22;margin:20px 0 10px}
.blk{display:flex;gap:16px;align-items:center;margin-top:10px}
.box{border-radius:14px;padding:18px 22px;font:600 25px 'Segoe UI';border:3px solid #0d736b;background:#e3f5f2;opacity:0}
.box.dark{background:#0d736b;color:#fff}
.arr{font:700 36px 'Segoe UI';color:#555;opacity:0}
.web{position:absolute;left:990px;top:230px;width:860px;height:820px;overflow:hidden}
.web img{position:absolute;left:0;top:0;width:860px;transform-origin:50% 50%}
svg{position:absolute;left:0;top:0}
.note{position:absolute;left:80px;top:840px;width:860px;font:400 29px 'Segoe UI';color:#555;opacity:0}
.note b{color:#0d736b}
"""
    days = "".join(f"<div class=day id=d{i} style='height:{40 + int(120 * abs(__import__('math').sin(i * 0.7) * 0.8 + 0.2 * ((i * 37) % 11) / 11))}px'></div>" for i in range(60))
    body = f"""<div class=kicker>HOW THE MODEL WORKS</div><div class=title>Read the past, then connect the market</div>
<div class=left><div class=lab>1. Sixty days of one stock (~60 measurements each day)</div><div class=days>{days}</div>
<div class=blk><div class=box id=b0>Transformer<br><span style='font-weight:400'>4 blocks &middot; 4 heads</span></div><div class=arr id=r0>&rarr;</div>
<div class='box dark' id=b1>State: 256 numbers<br><span style='font-weight:400'>per stock</span></div><div class=arr id=r1>&rarr;</div>
<div class=box id=b2 style='border-color:#b87800;background:#fff5db'>Sector web<br><span style='font-weight:400'>8 graph layers</span></div></div></div>
<div class=note id=nt>2. Messages pass <b>up</b> (stock &rarr; sector &rarr; market), <b>down</b>, and <b>across</b> between peers that move together.</div>
<div class=web><img id=w src="{web}"><svg width=860 height=820 id=sv></svg></div>"""
    js = """const N=46, rnd=(s=>()=>(s=(s*9301+49297)%233280)/233280)(7); const P=[];
for(let i=0;i<N;i++){const a=rnd()*6.283;P.push([a,rnd()*0.8,rnd()<.5])}
function render(t){for(let i=0;i<60;i++){document.getElementById('d'+i).style.opacity=t*25>i*1.2?1:.18}
const f=(id,a)=>{document.getElementById(id).style.opacity=at(t,a,a+.5)};f('b0',2.6);f('r0',3.1);f('b1',3.4);f('r1',3.9);f('b2',4.2);f('nt',5.2);
const z=1+0.12*at(t,4,%T%); w.style.transform='scale('+z+')';
let s='';if(t>4.6){for(const [a,ph,up] of P){let q=((t-4.6)*0.55+ph)%1; if(!up)q=1-q; const r=330*z*(1-q);
const cx=430+r*Math.cos(a), cy=405+r*Math.sin(a); s+=`<circle cx="${cx}" cy="${cy}" r="7" fill="${up?'#b87800':'#0d736b'}" opacity="${0.9*Math.sin(q*3.14)}"/>`}}
sv.innerHTML=s;document.querySelector('.web').style.opacity=at(t,0,.8)}""".replace("%T%", str(T))
    return page(body, css, js)


def s_noise(T):
    body, css, js = editor("src/marketcast/model/fgn.py", "src/marketcast/model/fgn.py", 32, 56,
                           tree_on("model", ["fgn.py", "encoder.py", "processor.py", "q_heads.py"]), top=260, height=780,
                           hl=[(1.5, 4.5, 8, 9), (4.5, 7.5, 18, 24), (7.5, 11, 24, 24)])
    css += """.ed{width:1290px} .dice{position:absolute;left:1400px;top:260px;width:440px;height:780px;border-radius:16px;
border:3px solid #b87800;background:#fffaf0;padding:28px}
.dt{font:700 30px 'Segoe UI';color:#8a5a00} .ds{font:400 24px 'Segoe UI';color:#666;margin:6px 0 20px}
.bars{display:flex;gap:8px;height:300px;align-items:center;border-top:1px dashed #d9b46b;border-bottom:1px dashed #d9b46b}
.b{flex:1;background:#b87800;border-radius:3px}
.fut{margin-top:30px;font:600 28px 'Segoe UI';color:#1e1e22} .fut b{color:#0d736b;font-size:44px}"""
    body = f"""<div class=kicker>THE CODE &middot; MARKET MOODS</div><div class=title>16 shared random numbers make each future different</div>{body}
<div class=dice><div class=dt>&epsilon; ~ N(0, I<sub>16</sub>)</div><div class=ds>one draw per future, shared by every stock and every layer</div>
<div class=bars>{''.join(f"<div class=b id=e{i}></div>" for i in range(16))}</div>
<div class=fut>Future number<br><b id=fn>1</b> of 1,000</div></div>"""
    js += """function g(seed){let s=seed*7919+1;const r=()=>{s=(s*16807)%2147483647;return s/2147483647};
const v=[];for(let i=0;i<16;i++){const u=r(),w=r();v.push(Math.sqrt(-2*Math.log(u+1e-9))*Math.cos(6.283*w))}return v}
function render(t){hlines(t);const k=Math.floor(t*3)+1;const v=g(k);for(let i=0;i<16;i++){const e=document.getElementById('e'+i);
const h=Math.min(140,Math.abs(v[i])*60);e.style.height=h+'px';e.style.transform='translateY('+(v[i]>0?-h/2:h/2)+'px)';e.style.background=v[i]>0?'#b87800':'#0d736b'}
fn.textContent=Math.min(1000,Math.round(Math.pow(k,2.2)))}"""
    return page(body, css, js)


def s_paths(T):
    css = """canvas{position:absolute;left:80px;top:250px} .cnt{position:absolute;right:120px;top:270px;text-align:right;font:400 30px 'Segoe UI';color:#555}
.cnt b{display:block;font:800 96px 'Segoe UI';color:#1f6fc1}
.lg{position:absolute;right:120px;top:520px;width:430px;font:400 28px 'Segoe UI';color:#333;line-height:1.7;opacity:0}
.sw{display:inline-block;width:28px;height:18px;border-radius:4px;margin-right:12px;vertical-align:middle}"""
    body = """<div class=kicker>FROM FUTURES TO A FORECAST</div><div class=title>1,000 possible paths for the next 60 trading days</div>
<canvas id=c width=1280 height=780></canvas><div class=cnt>paths drawn<b id=n>0</b></div>
<div class=lg id=lg><span class=sw style='background:rgba(31,111,193,.18)'></span>90 % of paths<br>
<span class=sw style='background:rgba(31,111,193,.38)'></span>80 % range<br><span class=sw style='background:#0d736b'></span>middle path<br>
<b style='color:#b87800'>Chance of a 5 % dip</b> = share of paths that ever fall 5 %</div>"""
    js = """const ctx=c.getContext('2d');const S=61,NP=1000;let s=11;const r=()=>{s=(s*16807)%2147483647;return s/2147483647};
const nrm=()=>{return Math.sqrt(-2*Math.log(r()+1e-9))*Math.cos(6.283*r())};const P=[];
for(let p=0;p<NP;p++){const a=[100];let v=1;for(let d=1;d<S;d++){v=Math.max(.6,Math.min(2.2,v*Math.exp(.25*nrm())));a.push(a[d-1]*Math.exp(0.0004+0.011*v*nrm()/Math.sqrt(1+3/ (1+v))))}P.push(a)}
const X=d=>70+d*(1180/60),Y=v=>390-(v-100)*14;
function q(d,p){const a=P.map(x=>x[d]).sort((x,y)=>x-y);return a[Math.floor(p*(NP-1))]}
const Q={};for(const p of [.05,.1,.5,.9,.95]){Q[p]=[];for(let d=0;d<S;d++)Q[p].push(q(d,p))}
function band(lo,hi,col){ctx.beginPath();for(let d=0;d<S;d++)ctx.lineTo(X(d),Y(Q[hi][d]));for(let d=S-1;d>=0;d--)ctx.lineTo(X(d),Y(Q[lo][d]));ctx.fillStyle=col;ctx.fill()}
function render(t){ctx.clearRect(0,0,1280,780);ctx.strokeStyle='#ccc';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(70,Y(100));ctx.lineTo(1250,Y(100));ctx.stroke();
ctx.fillStyle='#888';ctx.font='22px Segoe UI';for(const v of [80,90,100,110,120]){ctx.fillText(v,20,Y(v)+7)}
const k=Math.min(NP,Math.floor(NP*Math.pow(at(t,.3,4.8),1.3)));n.textContent=k.toLocaleString('en-IN');
const fadeLines=1-0.75*at(t,5,6);ctx.lineWidth=1.2;for(let p=0;p<k;p++){ctx.strokeStyle=`rgba(31,111,193,${0.10*fadeLines+0.04})`;ctx.beginPath();for(let d=0;d<S;d++)ctx.lineTo(X(d),Y(P[p][d]));ctx.stroke()}
const b=at(t,5,6);if(b>0){ctx.globalAlpha=b;band(.05,.95,'rgba(31,111,193,.18)');band(.1,.9,'rgba(31,111,193,.30)');
ctx.strokeStyle='#0d736b';ctx.lineWidth=4;ctx.beginPath();for(let d=0;d<S;d++)ctx.lineTo(X(d),Y(Q[.5][d]));ctx.stroke();ctx.globalAlpha=1}
lg.style.opacity=at(t,5.6,6.3)}"""
    return page(body, css, js)


def s_tests(T):
    out = open(os.path.join(HERE, "out", "pytest_out.txt"), encoding="utf-8").read().strip().split("\n")
    css = """.term{position:absolute;left:80px;top:250px;width:1760px;height:760px;background:#14181c;border-radius:16px;
box-shadow:0 10px 40px rgba(0,0,0,.3);padding:30px 36px;font:26px/40px Consolas,monospace;color:#d8dee4;white-space:pre}
.p{color:#5fd7af} .ok{color:#5fd7af;font-weight:700} .cur{display:inline-block;width:14px;height:30px;background:#d8dee4;vertical-align:middle}"""
    body = f"""<div class=kicker>THE MODEL, TESTED</div><div class=title>Every change is checked automatically</div><div class=term id=tm></div>"""
    cmd = "python -m pytest tests -q"
    js = "const OUT=" + json.dumps(out) + ", CMD=" + json.dumps(cmd) + """;
function render(t){let s='<span class=p>PS C:\\\\MarketCast&gt;</span> ';const k=Math.floor(at(t,.2,1.6)*CMD.length);s+=CMD.slice(0,k);
if(t>1.9){s+='\\n';const tot=OUT.join('\\n');const m=Math.floor(Math.min(1,(t-1.9)/3.2)*tot.length);
s+=tot.slice(0,m).replace(/(\\d+ passed[^\\n]*)/,'<span class=ok>$1</span>')}
if(Math.floor(t*2)%2==0)s+='<span class=cur></span>';tm.innerHTML=s}"""
    return page(body, css, js)


def s_results(T):
    css = """.col{position:absolute;top:270px;width:850px}
.h{font:700 34px 'Segoe UI';margin-bottom:26px} .row{display:flex;align-items:center;margin:22px 0;font:400 28px 'Segoe UI'}
.lab{width:300px;color:#555} .track{flex:1;height:64px;background:#f1f1f3;border-radius:10px;position:relative;overflow:hidden}
.fill{position:absolute;left:0;top:0;bottom:0;border-radius:10px;color:#fff;font:700 28px 'Segoe UI';display:flex;align-items:center;justify-content:flex-end;padding-right:16px;width:0}
.stamp{position:absolute;left:1080px;top:640px;border:6px solid #c0392b;color:#c0392b;font:800 64px 'Segoe UI';padding:6px 30px;border-radius:12px;transform:rotate(-8deg) scale(1.6);opacity:0}
.foot{position:absolute;left:80px;top:940px;font:400 28px 'Segoe UI';color:#666;opacity:0}"""
    body = """<div class=kicker>RESULTS ON YEARS THE MODEL NEVER SAW (2024&ndash;25)</div><div class=title>Strong on volatility, honest about direction</div>
<div class=col style='left:80px'><div class=h style='color:#0d736b'>How much prices move (volatility)</div>
<div class=row><div class=lab>vs EWMA</div><div class=track><div class=fill id=f0 style='background:#0d736b'>30% better</div></div></div>
<div class=row><div class=lab>vs GARCH</div><div class=track><div class=fill id=f1 style='background:#1f6fc1'>45% better</div></div></div></div>
<div class=col style='left:1000px'><div class=h style='color:#b87800'>Which way prices move (direction)</div>
<div class=row><div class=lab>vs EWMA</div><div class=track><div class=fill id=f2 style='background:#b0b0b8'>0.6%</div></div></div>
<div class=row><div class=lab>vs GARCH</div><div class=track><div class=fill id=f3 style='background:#b0b0b8'>1.4%</div></div></div></div>
<div class=stamp id=st>CLAIM WITHDRAWN</div>
<div class=foot id=ft>Pre-registered tests &middot; p = 0.00001 (volatility) vs p = 0.21 / 0.087 (direction, not significant)</div>"""
    js = """function render(t){const w=[60,90,1.2,2.8];for(let i=0;i<4;i++){document.getElementById('f'+i).style.width=(w[i]*at(t,.6+i*.5,1.6+i*.5)*(i<2?1:12))+'%'}
const v=at(t,5.2,5.6);st.style.opacity=v;st.style.transform='rotate(-8deg) scale('+(1.6-0.6*v)+')';ft.style.opacity=at(t,6.5,7.2)}"""
    return page(body, css, js)


def s_close(T):
    css = """.c{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.a{font:800 140px 'Segoe UI';opacity:0} .b{font:400 40px 'Segoe UI';color:#666;margin-top:10px;opacity:0}
.r{height:8px;background:#0d736b;width:0;margin:40px 0 26px} .m{font:600 30px 'Segoe UI';color:#0d736b;opacity:0}"""
    body = """<div class=c><div class=a id=a>Risk, not tips.</div><div class=b id=b>MarketCast &middot; a probabilistic scenario engine for Indian equities</div>
<div class=r id=r></div><div class=m id=m>Artificial Intelligence (843) Investigatory Project &middot; DPS Nacharam &middot; 2026&ndash;27</div></div>"""
    js = """function render(t){a.style.opacity=at(t,.1,.8);b.style.opacity=at(t,.7,1.3);r.style.width=(240*at(t,1,1.8))+'px';m.style.opacity=at(t,1.4,2)}"""
    return page(body, css, js)


SCENES = {"01_intro": s_intro, "02_project": s_project, "03_code_data": s_code_data, "04_model": s_model,
          "05_noise": s_noise, "06_paths": s_paths, "07_tests": s_tests, "10_results": s_results, "11_close": s_close}


def encode(frames_path, out):
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg",
                        "-i", frames_path, "-c:v", "libvpx-vp9", "-b:v", "6M", "-pix_fmt", "yuv420p", out],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)


def main(ids):
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": W, "height": H})
        for sid in ids:
            T = dur(sid)
            tmp = os.path.join(HERE, "out", sid + ".html")
            open(tmp, "w", encoding="utf-8").write(SCENES[sid](T))
            pg.goto("file:///" + tmp.replace("\\", "/"))
            pg.wait_for_timeout(400)
            mj = os.path.join(HERE, "out", sid + ".mjpg")
            n = int(round(T * FPS))
            with open(mj, "wb") as f:
                for i in range(n):
                    pg.evaluate(f"render({i / FPS})")
                    f.write(pg.screenshot(type="jpeg", quality=90))
            encode(mj, os.path.join(OUT, sid + ".webm"))
            os.remove(mj)
            pg.screenshot(path=os.path.join(HERE, "out", sid + "_last.png"))
            print(f"{sid}: {n} frames, {T:.1f}s", flush=True)
        b.close()


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCENES))
