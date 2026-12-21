"""Visual design layer for the fairness app.

Palette "Sheet and biro" (dealt by taste-skill for an audit/advisory trade): paper, ink and one
biro-blue accent, in a light and a dark version. Charts follow editorial convention: the audited
group (women) in the accent, the comparison group (men) in graphite. Green and oxblood mean pass
and fail, nothing else.

Motion follows the skill's rules: cards lift 2px on hover, buttons step on hover and press on
click, the page header enters once, the 100-people grid fills once. Everything rests under
prefers-reduced-motion.
"""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PALETTES = {
    "light": dict(PAPER="#FFFFFF", SURFACE="#F4F4F4", INK="#111111", INK2="#3A3A3A", MUTED="#6B6B6B", LINE="#E4E4E4",
                  GRID="#EFEFEF", EMPTY="#E9E9E9", HOVER="#EAEAEA", ACCENT="#1A4BE0", GOOD="#1F6B3A", BAD="#9B1C14",
                  WARN="#A15C00", MEN="#4A4A4A", GOOD_BG="#E5EFE8", BAD_BG="#F7E7E5", INFO_BG="#E8EDFC",
                  BAD_FILL="rgba(155,28,20,0.07)", SHADOW="0 6px 18px rgba(17,17,17,.07)"),
    "dark": dict(PAPER="#111111", SURFACE="#171717", INK="#ECECEC", INK2="#C8C8C8", MUTED="#9A9A9A", LINE="#2C2C2C",
                 GRID="#222222", EMPTY="#2A2A2A", HOVER="#222222", ACCENT="#7C9BFF", GOOD="#5CB884", BAD="#F07A6A",
                 WARN="#E3A54A", MEN="#B8B8B8", GOOD_BG="rgba(92,184,132,.14)", BAD_BG="rgba(240,122,106,.14)",
                 INFO_BG="rgba(124,155,255,.14)", BAD_FILL="rgba(240,122,106,0.10)", SHADOW="0 6px 18px rgba(0,0,0,.45)"),
}
VERDICT = {"yes": "#1F6B3A", "no": "#9B1C14", "review": "#A15C00", "later": "#4A4A4A"}
SERIF = "Newsreader, Georgia, serif"
SANS = "'Hanken Grotesk', -apple-system, 'Segoe UI', sans-serif"
T = dict(PALETTES["light"])
MODE = "light"


def setup(mode="light"):
    """Pick the palette for the active theme, register the plotly template and inject the CSS."""
    global T, MODE
    MODE = mode if mode in PALETTES else "light"
    T = dict(PALETTES[MODE])
    pio.templates["audit"] = go.layout.Template(layout=dict(
        font=dict(family=SANS, color=T["INK"], size=13),
        title=dict(font=dict(family=SERIF, size=17, color=T["INK"]), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[T["MEN"], T["ACCENT"], T["GOOD"], T["BAD"], T["WARN"]],
        xaxis=dict(gridcolor=T["GRID"], zerolinecolor=T["LINE"], linecolor=T["LINE"], tickfont=dict(color=T["MUTED"])),
        yaxis=dict(gridcolor=T["GRID"], zerolinecolor=T["LINE"], linecolor=T["LINE"], tickfont=dict(color=T["MUTED"])),
        legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=T["MUTED"])),
        margin=dict(l=10, r=10, t=56, b=10), barcornerradius=2,
        hoverlabel=dict(font_family=SANS, bgcolor=T["PAPER"], bordercolor=T["LINE"], font_color=T["INK"]),
    ))
    pio.templates.default = "audit"
    st.markdown(_css(T), unsafe_allow_html=True)
    return T


def _css(t):
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap');
:root {{ --ease: cubic-bezier(.2,.7,.2,1); }}
html, body, .stApp, .stMarkdown, p, li, label, input, button, textarea, select {{ font-family: {SANS} !important; }}
.stApp {{ background: {t['PAPER']}; color: {t['INK']}; }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1200px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3, h4, h5 {{ font-family: {SERIF} !important; font-weight: 400 !important; color: {t['INK']}; letter-spacing: -0.01em; }}
code {{ color: {t['INK']}; background: {t['SURFACE']}; }}
*:focus-visible {{ outline: 2px solid {t['ACCENT']} !important; outline-offset: 2px; }}
.num, .kpi .value, .pg-head .big {{ font-variant-numeric: tabular-nums; }}

/* ---------- sidebar: the paper's margin ---------- */
section[data-testid="stSidebar"] {{ border-right: 1px solid {t['LINE']}; }}
section[data-testid="stSidebar"] hr {{ border-color: {t['LINE']}; margin: 14px 0; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
  padding: 9px 12px; border-radius: 6px; width: 100%; display: flex; box-sizing: border-box; margin: 0;
  transition: background .18s var(--ease), transform .18s var(--ease); }}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{ color: {t['INK2']}; font-size: .93rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: {t['HOVER']}; transform: translateX(2px); }}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] {{ background: {t['PAPER']};
  box-shadow: inset 2px 0 0 {t['ACCENT']}, 0 0 0 1px {t['LINE']}; transform: none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] p {{ color: {t['INK']}; font-weight: 600; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div {{ width: 100%; }}
.brand-name {{ font-family: {SERIF}; font-size: 1.45rem; color: {t['INK']}; line-height: 1.1; }}
.brand-sub {{ font-size: .78rem; color: {t['MUTED']}; margin-top: 2px; letter-spacing: .02em; }}
.side-note {{ font-size: .82rem; line-height: 1.6; color: {t['INK2']}; border-top: 1px solid {t['LINE']}; padding-top: 12px; }}
.side-note .k {{ color: {t['MUTED']}; font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; display: block; margin-bottom: 4px; }}

/* ---------- page header: enters once ---------- */
.hero {{ padding: 6px 0 22px; margin-bottom: 26px; border-bottom: 1px solid {t['INK']}; }}
.hero > * {{ animation: rise .7s var(--ease) both; }}
.hero > *:nth-child(2) {{ animation-delay: .06s; }} .hero > *:nth-child(3) {{ animation-delay: .12s; }}
.hero > *:nth-child(4) {{ animation-delay: .18s; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
.hero .eyebrow {{ font-size: .74rem; font-weight: 600; letter-spacing: .14em; color: {t['ACCENT']}; text-transform: uppercase; }}
.hero h1 {{ font-size: 2.9rem; line-height: 1.06; margin: .35rem 0 .6rem; padding: 0; letter-spacing: -.02em; }}
.hero p {{ color: {t['MUTED']}; font-size: 1.06rem; max-width: 720px; margin: 0; line-height: 1.55; }}
.chips {{ display: flex; gap: 22px; flex-wrap: wrap; margin-top: 18px; font-size: .86rem; color: {t['INK2']}; }}
.chip b {{ font-weight: 600; color: {t['INK']}; font-variant-numeric: tabular-nums; }}

/* ---------- figures: lift 2px on hover ---------- */
.kpi {{ background: {t['PAPER']}; border: 1px solid {t['LINE']}; border-radius: 8px; padding: 16px 18px; height: 100%;
  transition: transform .2s var(--ease), box-shadow .2s var(--ease), border-color .2s var(--ease); }}
.kpi:hover {{ transform: translateY(-2px); box-shadow: {t['SHADOW']}; border-color: {t['MUTED']}; }}
.kpi .label {{ font-size: .78rem; color: {t['MUTED']}; font-weight: 500; letter-spacing: .01em; }}
.kpi .value {{ font-family: {SERIF}; font-size: 2.35rem; line-height: 1.05; margin: 8px 0 10px; letter-spacing: -.02em; }}
.kpi .cap {{ font-size: .78rem; color: {t['MUTED']}; margin-top: 8px; line-height: 1.45; }}
.pill {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: .72rem; font-weight: 600; letter-spacing: .02em; }}
.pill.bad {{ background: {t['BAD_BG']}; color: {t['BAD']}; }} .pill.good {{ background: {t['GOOD_BG']}; color: {t['GOOD']}; }}
.pill.info {{ background: {t['INFO_BG']}; color: {t['ACCENT']}; }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {{
  background: {t['PAPER']}; border-radius: 8px !important; border: 1px solid {t['LINE']} !important;
  transition: box-shadow .2s var(--ease), border-color .2s var(--ease); }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]):hover {{
  box-shadow: {t['SHADOW']}; border-color: {t['MUTED']} !important; }}
.callout {{ border-left: 2px solid {t['ACCENT']}; padding: 4px 0 4px 16px; margin: 14px 0; font-size: .95rem; line-height: 1.6;
  color: {t['INK2']}; }}
.callout b {{ color: {t['INK']}; }}
.callout .k {{ display: block; font-size: .7rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase;
  color: {t['ACCENT']}; margin-bottom: 2px; }}
.callout.good {{ border-color: {t['GOOD']}; }} .callout.good .k {{ color: {t['GOOD']}; }}
.callout.bad {{ border-color: {t['BAD']}; }} .callout.bad .k {{ color: {t['BAD']}; }}
.step {{ border-top: 1px solid {t['INK']}; padding: 14px 4px 4px 0; height: 100%; transition: transform .2s var(--ease); }}
.step:hover {{ transform: translateY(-2px); }}
.step .n {{ font-family: {SERIF}; font-size: 1.9rem; line-height: 1; margin-bottom: 10px; color: {t['INK']}; }}
.step:hover .n {{ color: {t['ACCENT']}; }}
.step h4 {{ margin: 0 0 6px; font-size: 1.12rem; }}
.step p {{ margin: 0; color: {t['MUTED']}; font-size: .9rem; line-height: 1.55; }}
.section-title {{ font-family: {SERIF}; font-size: 1.55rem; color: {t['INK']}; margin: 34px 0 2px; letter-spacing: -.01em; }}
.section-sub {{ color: {t['MUTED']}; font-size: .92rem; margin-bottom: 14px; }}
.card-title {{ font-family: {SERIF}; font-size: 1.15rem; margin-bottom: 8px; color: {t['INK']}; }}
.card-title span {{ font-family: {SANS}; font-size: .8rem; color: {t['MUTED']}; margin-left: 6px; }}

/* ---------- 100-people grid: fills once, dot by dot ---------- */
.pg {{ display: grid; grid-template-columns: repeat(20, 1fr); gap: 4px; margin: 8px 0 4px; }}
.pg span {{ aspect-ratio: 1; border-radius: 50%; background: {t['EMPTY']}; display: block; }}
.pg span.on {{ animation: pop .45s var(--ease) both; }}
@keyframes pop {{ from {{ transform: scale(.2); opacity: 0; }} to {{ transform: none; opacity: 1; }} }}
.pg-row {{ margin-bottom: 16px; }}
.pg-head {{ display: flex; justify-content: space-between; align-items: baseline; font-size: .9rem; color: {t['INK2']}; }}
.pg-head .big {{ font-family: {SERIF}; font-size: 1.7rem; }}

/* ---------- verdict ---------- */
.verdict {{ border-radius: 8px; padding: 22px 22px 20px; color: #fff; height: 100%; animation: rise .5s var(--ease) both;
  transition: transform .2s var(--ease); }}
.verdict:hover {{ transform: translateY(-2px); }}
.verdict .tag {{ font-size: .72rem; letter-spacing: .12em; font-weight: 600; opacity: .85; text-transform: uppercase; }}
.verdict .big {{ font-family: {SERIF}; font-size: 2.2rem; margin: 6px 0 4px; }}
.verdict .meta {{ opacity: .88; font-size: .9rem; }}
.gauge {{ position: relative; height: 6px; background: rgba(255,255,255,.25); border-radius: 3px; margin: 18px 0 6px; }}
.gauge .fill {{ position: absolute; left: 0; top: 0; bottom: 0; background: #fff; border-radius: 3px;
  animation: grow .9s var(--ease) both; transform-origin: left; }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: none; }} }}
.gauge .cut {{ position: absolute; top: -6px; bottom: -6px; width: 2px; background: #fff; opacity: .9; }}
.check {{ display: flex; align-items: center; gap: 10px; padding: 9px 0; border-bottom: 1px solid {t['GRID']};
  font-size: .92rem; color: {t['INK2']}; }}
.check b {{ color: {t['INK']}; }}
.check .dot {{ width: 20px; height: 20px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  color: #fff; font-weight: 700; font-size: .7rem; flex-shrink: 0; }}

/* ---------- buttons: step on hover, press on click ---------- */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{ border-radius: 6px; font-weight: 600;
  transition: transform .15s var(--ease), box-shadow .15s var(--ease), background .15s var(--ease); }}
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {{ transform: translateY(-1px);
  box-shadow: {t['SHADOW']}; }}
.stButton button:active, .stDownloadButton button:active, .stFormSubmitButton button:active {{ transform: translateY(1px);
  box-shadow: none; }}
div[data-testid="stDataFrame"] {{ border-radius: 6px; overflow: hidden; }}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>
"""


def hero(eyebrow, title, subtitle, chips=()):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p>'
                f'{f"<div class=chips>{chip_html}</div>" if chips else ""}</div>', unsafe_allow_html=True)


def kpi(label, value, status=None, ok=None, caption="", color=None):
    color = color or T["INK"]
    pill = ""
    if status:
        cls = "info" if ok is None else ("good" if ok else "bad")
        pill = f'<span class="pill {cls}">{status}</span>'
    st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value" style="color:{color}">{value}</div>'
                f'{pill}<div class="cap">{caption}</div></div>', unsafe_allow_html=True)


def callout(text, kind="info"):
    label = {"good": "Finding", "bad": "Problem", "info": "Note"}[kind]
    st.markdown(f'<div class="callout {kind}"><span class="k">{label}</span>{text}</div>', unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="section-title">{title}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def card_title(title, sub=""):
    st.markdown(f'<div class="card-title">{title}{f"<span>{sub}</span>" if sub else ""}</div>', unsafe_allow_html=True)


def step_card(n, title, body, color=None):
    num = f"{n:02d}" if isinstance(n, int) else n
    st.markdown(f'<div class="step"><div class="n">{num}</div><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def people(label, filled, color, total=100, delay=0.0):
    dots = "".join(f'<span class="on" style="background:{color};animation-delay:{delay + i * 0.012:.3f}s"></span>'
                   if i < filled else "<span></span>" for i in range(total))
    return (f'<div class="pg-row"><div class="pg-head"><span>{label}</span><span class="big" style="color:{color}">{filled}'
            f'<span style="font-size:.85rem;color:{T["MUTED"]};font-family:{SANS}"> of {total}</span></span></div>'
            f'<div class="pg">{dots}</div></div>')


def verdict(tag, big, meta, kind, score_pct=None, cut_pct=None):
    gauge = ""
    if score_pct is not None:
        gauge = (f'<div class="gauge"><div class="fill" style="width:{score_pct * 100:.0f}%"></div>'
                 f'<div class="cut" style="left:{cut_pct * 100:.0f}%"></div></div>'
                 f'<div class="meta" style="font-size:.78rem">Rank among all applicants · tick = interview cut-off</div>')
    st.markdown(f'<div class="verdict" style="background:{VERDICT[kind]}"><div class="tag">{tag}</div><div class="big">{big}</div>'
                f'<div class="meta">{meta}</div>{gauge}</div>', unsafe_allow_html=True)


def check(text, ok, target=""):
    c, sym = (T["GOOD"], "✓") if ok else (T["BAD"], "✕")
    st.markdown(f'<div class="check"><div class="dot" style="background:{c}">{sym}</div><div><b>{text}</b>'
                f'<span style="color:{T["MUTED"]}"> &nbsp;{target}</span></div></div>', unsafe_allow_html=True)


def graphviz_flow():
    t = T
    return f"""
digraph {{ rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica",
 fontcolor="{t['INK']}", fillcolor="{t['PAPER']}", color="{t['INK']}", penwidth=1, margin="0.25,0.12"];
 edge [color="{t['MUTED']}", penwidth=1.2, arrowsize=0.7];
 A [label="Application\\n(anonymised)"]; M [label="Fair model\\nscore", fillcolor="{t['ACCENT']}", color="{t['ACCENT']}", fontcolor="{t['PAPER']}"];
 H [label="High: shortlist", color="{t['GOOD']}", fontcolor="{t['GOOD']}"]; R [label="Middle: human review", color="{t['WARN']}", fontcolor="{t['WARN']}"];
 L [label="Low: second look\\n(never auto-reject)", color="{t['MUTED']}"]; I [label="Structured\\ninterview"];
 D [label="Decision + reason\\nlogged", fillcolor="{t['INK']}", fontcolor="{t['PAPER']}"];
 A -> M; M -> H; M -> R; M -> L; H -> I; R -> I; L -> I; I -> D; }}"""
