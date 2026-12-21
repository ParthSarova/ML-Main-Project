"""Hiring Model Fairness Audit: interactive demo.

Run from the project folder:
    .venv/bin/streamlit run app/streamlit_app.py
"""
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from simulate import make_datasets, PROXY_RATES, SKILL_FEATURES  # noqa: E402
from fairness import group_table, fairness_summary, check_criteria  # noqa: E402
import train as trainmod  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="Hiring Model Fairness Audit", page_icon="◧", layout="wide")
MODE = (st.context.theme.type if st.context.theme and st.context.theme.type else "light")
T = ui.setup(MODE)
TEAL, CORAL, AMBER, MUTED, INK, ACCENT = T["GOOD"], T["BAD"], T["WARN"], T["MUTED"], T["INK"], T["ACCENT"]
MEN, WOMEN = T["MEN"], T["ACCENT"]
GCOL = {"Men": MEN, "Women": WOMEN}


# ----------------------------------------------------------------- data & models
@st.cache_data(show_spinner="Simulating applicants…")
def data():
    return make_datasets(seed=42)


@st.cache_resource(show_spinner="Training models (first run only)…")
def artifacts():
    return trainmod.load_or_train()


train_df, audit = data()
ART = artifacts()
MODELS, RESULTS = ART["models"], ART["results"]
KEYS = list(MODELS)
NAMES = {k: MODELS[k]["name"] for k in KEYS}
SHORT = {k: MODELS[k]["name"].split(" · ", 1)[1] for k in KEYS}
base_s, rec_s = RESULTS["baseline"]["summary"], RESULTS["recommended"]["summary"]
base_t, rec_t = RESULTS["baseline"]["table"], RESULTS["recommended"]["table"]


@st.cache_data
def scores(key):
    m = MODELS[key]
    return m["model"].predict_proba(audit[m["features"]])[:, 1]


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def fmt_table(t):
    out = t.copy().astype(object)
    for r in out.index:
        for c in out.columns:
            v = t.loc[r, c]
            out.loc[r, c] = f"{int(v):,}" if r in ("n", "TP", "FP", "FN", "TN") else pct(v)
    return out.rename(index={"TPR": "TPR (qualified → shortlisted)", "FNR": "FNR (qualified → rejected)",
                             "FPR": "FPR (unqualified → shortlisted)"})


def group_bars(t, title):
    keys = ["Shortlist rate", "TPR", "FNR", "FPR", "Precision"]
    labels = ["Shortlisted", "Qualified →<br>shortlisted", "Qualified →<br>rejected", "Unqualified →<br>shortlisted",
              "Shortlisted who<br>are qualified"]
    fig = go.Figure()
    for g in ("Men", "Women"):
        vals = [t.loc[k, g] * 100 for k in keys]
        fig.add_bar(x=labels, y=vals, name=g, marker_color=GCOL[g], text=[f"{v:.0f}%" for v in vals],
                    textposition="outside")
    fig.update_layout(title=title, barmode="group", yaxis=dict(title=None, ticksuffix="%", range=[0, 100]), height=380,
                      bargap=0.3)
    return fig


def card():
    return st.container(border=True)


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="brand-name">Fairness Audit</div><div class="brand-sub">Case Study 56 · Hiring model</div>',
                unsafe_allow_html=True)
    st.divider()
    PAGE = st.radio("Go to", ["1   Overview", "2   Data & proxies", "3   Baseline audit", "4   Mitigation lab",
                              "5   Trade-off explorer", "6   Candidate checker", "7   Governance"],
                    label_visibility="collapsed")
    st.divider()
    st.markdown(f'<div class="side-note"><span class="k">Data</span>Simulated; no dataset was supplied.<br>'
                f'{len(train_df):,} past applications<br>{len(audit):,} audited applicants<br>'
                f'Top {int(ART["shortlist_rate"] * 100)}% get an interview</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="side-note" style="margin-top:14px"><span class="k">Theme · {MODE}</span>'
                'Follows your system. To switch: ⋮ menu (top right) → Settings → Theme.</div>', unsafe_allow_html=True)

# ================================================================= OVERVIEW
if "Overview" in PAGE:
    ui.hero("Case Study 56 · Fairness audit", "Is our hiring model fair to women?",
            "A resume-screening model trained on ten years of past hiring decisions shortlists far fewer women for "
            "technical roles. We rebuilt it, measured the bias, and tested fixes.",
            [f"<b>{len(train_df):,}</b> past applications", f"<b>{len(audit):,}</b> audited applicants", "<b>5</b> models compared"])
    c = st.columns(4)
    with c[0]:
        ui.kpi("Fairness ratio · before", f"{base_s['DI ratio']:.2f}", "Fails · needs ≥ 0.80", False,
               "Women's interview rate ÷ men's", CORAL)
    with c[1]:
        ui.kpi("Chance gap for qualified people", f"{base_s['EO gap'] * 100:.0f} pts", "Fails · target ≤ 5", False,
               "Men vs women who passed the skills test", CORAL)
    with c[2]:
        ui.kpi("Gender still guessable", f"AUC {ART['leak_auc']:.2f}", "Even without the gender column", None,
               "0.5 = coin flip · 1.0 = perfect")
    with c[3]:
        ui.kpi("After our fixes", f"{rec_s['DI ratio']:.2f} · {rec_s['EO gap'] * 100:.0f} pts", "Passes both", True,
               f"Accuracy {pct(base_s['Accuracy'])} → {pct(rec_s['Accuracy'])}", TEAL)

    ui.section("Out of 100 qualified applicants, how many get an interview?",
               "Everyone counted here passed an independent skills test.")
    a, b = st.columns(2)
    with a, card():
        ui.card_title("Before", "original model")
        st.markdown(ui.people("Men", round(base_s["TPR M"] * 100), MEN) +
                    ui.people("Women", round(base_s["TPR W"] * 100), WOMEN, delay=0.5), unsafe_allow_html=True)
    with b, card():
        ui.card_title("After", "recommended model")
        st.markdown(ui.people("Men", round(rec_s["TPR M"] * 100), MEN) +
                    ui.people("Women", round(rec_s["TPR W"] * 100), WOMEN, delay=0.5), unsafe_allow_html=True)

    ui.section("The story in four steps")
    s = st.columns(4)
    hm = train_df[train_df.gender == "Men"].hired.mean()
    hw = train_df[train_df.gender == "Women"].hired.mean()
    with s[0]:
        ui.step_card(1, "The label is biased", f"The model learned <i>who was hired</i>, not <i>who could do the job</i>. "
                     f"Past hire rates: men {pct(hm)}, women {pct(hw)}.", INK)
    with s[1]:
        ui.step_card(2, "Proxies leak gender", "Career gaps, 'List-A' colleges and words like <i>\"women's\"</i> "
                     "let the model rebuild gender without the gender column.", INK)
    with s[2]:
        ui.step_card(3, "Qualified women lose out", f"{pct(base_s['TPR W'], 0)} of qualified women are shortlisted, "
                     f"against {pct(base_s['TPR M'], 0)} of qualified men.", INK)
    with s[3]:
        ui.step_card(4, "The fix works", "Remove proxies, retrain on skills-test labels, add a fairness rule. "
                     "Fairer <b>and</b> more accurate.", INK)
    ui.callout("All data is simulated from stated assumptions (see <code>src/simulate.py</code>). "
               "The method is the result, not the exact numbers.", "info")

# ================================================================= DATA
elif "Data" in PAGE:
    ui.hero("Step 1 · The data", "Where the bias sits",
            "The training label is a past human decision, and some resume details quietly reveal gender.")
    hist = train_df.groupby("gender").agg(applicants=("hired", "size"), hire=("hired", "mean"), passed=("qualified", "mean"))
    share_hires = train_df[train_df.hired == 1].gender.value_counts(normalize=True)
    c = st.columns(4)
    with c[0]:
        ui.kpi("Women among applicants", pct(hist.loc["Women", "applicants"] / len(train_df), 0), caption="10 years of history")
    with c[1]:
        ui.kpi("Women among past hires", pct(share_hires["Women"]), caption="What the model learned 'success' looks like",
               color=WOMEN)
    with c[2]:
        r = hist.loc["Women", "hire"] / hist.loc["Men", "hire"]
        ui.kpi("Hire-rate ratio (W ÷ M)", f"{r:.2f}", "Label gap", False, "Past recruiters' decisions", CORAL)
    with c[3]:
        r2 = hist.loc["Women", "passed"] / hist.loc["Men", "passed"]
        ui.kpi("Skills-test ratio (W ÷ M)", f"{r2:.2f}", "Ability gap is much smaller", None, "Independent job-related test", TEAL)

    a, b = st.columns([1.2, 1])
    with a, card():
        d = hist.reset_index().melt(id_vars="gender", value_vars=["hire", "passed"])
        d["variable"] = d["variable"].map({"hire": "Hired in the past (the label)", "passed": "Passed the skills test"})
        fig = px.bar(d, x="variable", y="value", color="gender", barmode="group", color_discrete_map=GCOL,
                     text=d["value"].map(lambda v: pct(v)))
        fig.update_traces(textposition="outside")
        fig.update_layout(title="Label gap vs ability gap", yaxis=dict(tickformat=".0%", title=None, range=[0, 0.36]),
                          xaxis_title=None, legend_title=None, height=360)
        st.plotly_chart(fig, use_container_width=True)
    with b, card():
        fig = go.Figure(go.Pie(labels=["Men", "Women"], values=hist["applicants"], hole=0.62,
                               marker=dict(colors=[MEN, WOMEN], line=dict(color="#fff", width=3)), textinfo="label+percent"))
        fig.update_layout(title="Who applied", height=360, showlegend=False,
                          annotations=[dict(text=f"<b>{len(train_df):,}</b><br>applicants", showarrow=False, font_size=14)])
        st.plotly_chart(fig, use_container_width=True)
    ui.callout("The gap in <b>who got hired</b> is far bigger than the gap in <b>who passed the skills test</b>. "
               "That difference is <b>label bias</b>: the 'answer key' the model learned from rewards more than skill.", "bad")

    ui.section("Proxy features: hidden stand-ins for gender", "Linked to gender, barely linked to the skills test.")
    feats = list(PROXY_RATES)
    nice = {"career_gap": "Career gap > 12 months", "list_a_college": "'List-A' college", "gendered_words": "Gendered words",
            "sports_captain": "Sports captain", "part_time": "Part-time roles"}
    rows = [{"Feature": nice[f], "Men": train_df[train_df.gender == "Men"][f].mean(),
             "Women": train_df[train_df.gender == "Women"][f].mean(),
             "Link to gender": train_df[f].corr(train_df.is_woman), "Link to skill": train_df[f].corr(train_df.qualified)}
            for f in feats]
    pt = pd.DataFrame(rows)
    a, b = st.columns([1.15, 1])
    with a, card():
        d = pt.melt(id_vars="Feature", value_vars=["Men", "Women"])
        fig = px.bar(d, y="Feature", x="value", color="variable", barmode="group", orientation="h", color_discrete_map=GCOL,
                     text=d["value"].map(lambda v: pct(v, 0)))
        fig.update_traces(textposition="outside")
        fig.update_layout(title="% of resumes with each feature", xaxis=dict(tickformat=".0%", title=None, range=[0, 0.48]),
                          legend_title=None, yaxis_title=None, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with b, card():
        fig = go.Figure()
        fig.add_bar(y=pt["Feature"], x=pt["Link to gender"].abs(), name="Link to gender", orientation="h", marker_color=CORAL)
        fig.add_bar(y=pt["Feature"], x=pt["Link to skill"].abs(), name="Link to skill", orientation="h", marker_color=TEAL)
        fig.update_layout(title="Strength of link (|correlation|)", barmode="group", height=380, xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    ui.callout(f"<b>Leakage test:</b> a model trained to guess gender from the 'gender-blind' features scores "
               f"<b>AUC {ART['leak_auc']:.2f}</b>. Deleting the gender column does not delete gender from the data.", "bad")

# ================================================================= BASELINE
elif "Baseline" in PAGE:
    t = base_t
    ui.hero("Step 2 · The audit", "How the original model treats each group",
            "Measured against an independent skills test, not against past decisions.")
    c = st.columns(4)
    with c[0]:
        ui.kpi("Shortlisted · men vs women", f"{pct(t.loc['Shortlist rate', 'Men'], 0)} / {pct(t.loc['Shortlist rate', 'Women'], 0)}",
               caption="Share of each group invited")
    with c[1]:
        ui.kpi("Qualified → shortlisted", f"{pct(t.loc['TPR', 'Men'], 0)} / {pct(t.loc['TPR', 'Women'], 0)}",
               "Core unfairness", False, "Men / women (TPR)", CORAL)
    with c[2]:
        ui.kpi("Qualified → rejected", f"{pct(t.loc['FNR', 'Men'], 0)} / {pct(t.loc['FNR', 'Women'], 0)}",
               f"{int(t.loc['FN', 'Women'])} qualified women lost", False, "Men / women (FNR)", CORAL)
    with c[3]:
        ui.kpi("Shortlisted who are qualified", f"{pct(t.loc['Precision', 'Men'], 0)} / {pct(t.loc['Precision', 'Women'], 0)}",
               "Women held to a higher bar", None, "Men / women (precision)")
    a, b = st.columns([1.35, 1])
    with a, card():
        st.plotly_chart(group_bars(t, "Baseline model: rates by group"), use_container_width=True)
    with b, card():
        ui.card_title("Full group table")
        st.dataframe(fmt_table(t), use_container_width=True, height=360)

    ui.section("Two fairness definitions, worked by hand")
    a, b = st.columns(2)
    with a, card():
        ui.card_title("Demographic parity")
        st.caption("Are both groups shortlisted at similar rates?")
        st.latex(rf"\frac{{SR_W}}{{SR_M}} = \frac{{{t.loc['Shortlist rate', 'Women']:.3f}}}"
                 rf"{{{t.loc['Shortlist rate', 'Men']:.3f}}} = {base_s['DI ratio']:.2f}")
        ui.check("Four-fifths rule", base_s["DI ratio"] >= 0.8, "needs ≥ 0.80")
    with b, card():
        ui.card_title("Equal opportunity")
        st.caption("Do qualified people get the same chance?")
        st.latex(rf"TPR_M - TPR_W = {t.loc['TPR', 'Men']:.3f} - {t.loc['TPR', 'Women']:.3f} = "
                 rf"{base_s['EO gap'] * 100:.1f}\ \text{{pts}}")
        ui.check("Equal chances", abs(base_s["EO gap"]) <= 0.05, "target ≤ 5 pts")
    ui.callout(f"Overall accuracy is the same for both groups ({pct(t.loc['Accuracy', 'Men'])} vs {pct(t.loc['Accuracy', 'Women'])}), "
               "yet the <b>type</b> of mistake is completely different. That is why accuracy alone never revealed this bias.", "info")

    ui.section("What the model learned", "Standardised logistic-regression weights. Red = gender or proxy.")
    with card():
        coefs = ART["baseline_coefs"]
        proxy_like = set(PROXY_RATES) | {"continuous_experience", "is_woman"}
        fig = go.Figure(go.Bar(x=coefs.values, y=coefs.index, orientation="h",
                               marker_color=[CORAL if f in proxy_like else TEAL for f in coefs.index]))
        fig.update_layout(height=400, xaxis_title="weight (positive = helps you get shortlisted)", yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)

# ================================================================= MITIGATION
elif "Mitigation" in PAGE:
    ui.hero("Step 3 · The fixes", "Add one fix at a time and watch the gap close",
            "Each step is retrained and re-audited on the same 10,000 applicants.")
    rows = []
    for k in KEYS:
        s = RESULTS[k]["summary"]
        rows.append({"Step": SHORT[k], "DI": s["DI ratio"], "TPR M": s["TPR M"], "TPR W": s["TPR W"], "EO": s["EO gap"],
                     "ACC": s["Accuracy"], "HIST": s["Agreement with past decisions"],
                     "SR M": s["Shortlist rate M"], "SR W": s["Shortlist rate W"]})
    lad = pd.DataFrame(rows)
    cols = st.columns(len(KEYS))
    for i, (col, r) in enumerate(zip(cols, rows)):
        ok = r["DI"] >= 0.8 and abs(r["EO"]) <= 0.05
        with col:
            ui.kpi(f"Step {i}", f"{r['DI']:.2f}", "Passes" if ok else "Fails", ok,
                   f"{r['Step']}<br>gap {r['EO'] * 100:.1f} pts", TEAL if ok else CORAL)
    a, b = st.columns(2)
    with a, card():
        fig = go.Figure()
        fig.add_scatter(x=lad["Step"], y=lad["TPR M"], name="Men", mode="lines+markers", line=dict(color=MEN, width=3),
                        marker=dict(size=10))
        fig.add_scatter(x=lad["Step"], y=lad["TPR W"], name="Women", mode="lines+markers", line=dict(color=WOMEN, width=3),
                        marker=dict(size=10), fill="tonexty", fillcolor=T["BAD_FILL"])
        fig.update_layout(title="Chance a qualified person is shortlisted", yaxis=dict(tickformat=".0%", title=None),
                          xaxis_title=None, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with b, card():
        fig = go.Figure()
        fig.add_scatter(x=lad["Step"], y=lad["ACC"], name="Accuracy vs skills test", mode="lines+markers",
                        line=dict(color=TEAL, width=3), marker=dict(size=10))
        fig.add_scatter(x=lad["Step"], y=lad["HIST"], name="Agreement with past decisions", mode="lines+markers",
                        line=dict(color=MUTED, width=2, dash="dash"), marker=dict(size=8))
        fig.update_layout(title="Accuracy goes up, not down", yaxis=dict(tickformat=".0%", title=None), xaxis_title=None,
                          height=380)
        st.plotly_chart(fig, use_container_width=True)
    ui.callout("Deleting the gender column barely helps. <b>Removing proxies closes most of the gap.</b> Skills-test labels, "
               "reweighing and the fairness constraint act as a safety net, and accuracy against the skills test goes <b>up</b>.",
               "good")

    ui.section("Inspect one step")
    k = st.selectbox("Model", KEYS, index=KEYS.index("recommended"), format_func=lambda x: NAMES[x],
                     label_visibility="collapsed")
    a, b = st.columns([1, 1.4])
    with a, card():
        ui.card_title("Acceptance criteria")
        for name, target, ok in check_criteria(RESULTS[k]["summary"], base_s["Accuracy"]):
            ui.check(name, ok, target)
        st.caption(f"Features: {', '.join(MODELS[k]['features'])} · label: {MODELS[k]['label']}")
    with b, card():
        st.plotly_chart(group_bars(RESULTS[k]["table"], NAMES[k]), use_container_width=True)

# ================================================================= TRADE-OFF
elif "Trade-off" in PAGE:
    ui.hero("Step 4 · Trade-offs", "What does fairness cost?",
            "Move the sliders. Every number is recomputed live on the audit set.")
    with card():
        c1, c2, c3 = st.columns(3)
        k = c1.selectbox("Model", KEYS, index=1, format_func=lambda x: NAMES[x])
        cap = c2.slider("Interview capacity (% of applicants)", 10, 40, int(ART["shortlist_rate"] * 100)) / 100
        s = scores(k)
        is_w = (audit.gender == "Women").to_numpy()
        thr = float(np.quantile(s, 1 - cap))
        base_w_rate = float((s[is_w] >= thr).mean())
        w_rate = c3.slider("Women's shortlist rate (separate cut-off · illustration only)", 0.0, 0.6,
                           round(base_w_rate, 2), 0.01)
    thr_w = float(np.quantile(s[is_w], 1 - w_rate)) if w_rate > 0 else np.inf
    pred = np.where(is_w, s >= thr_w, s >= thr).astype(int)
    f = fairness_summary(audit["qualified"], pred, audit["gender"])
    agree = float((pred == audit["hired"]).mean())
    m = st.columns(5)
    with m[0]:
        ui.kpi("Fairness ratio", f"{f['DI ratio']:.2f}", "≥ 0.80 ✓" if f["DI ratio"] >= 0.8 else "< 0.80", f["DI ratio"] >= 0.8)
    with m[1]:
        ok = abs(f["EO gap"]) <= 0.05
        ui.kpi("Chance gap", f"{f['EO gap'] * 100:.1f} pts", "≤ 5 ✓" if ok else "> 5", ok)
    with m[2]:
        ok = abs(f["Precision gap"]) <= 0.10
        ui.kpi("Precision gap", f"{f['Precision gap'] * 100:.1f} pts", "≤ 10 ✓" if ok else "> 10", ok)
    with m[3]:
        ui.kpi("Accuracy (skills test)", pct(f["Accuracy"]), color=TEAL)
    with m[4]:
        ui.kpi("Agreement with past", pct(agree), color=MUTED)
    if abs(w_rate - base_w_rate) > 0.005:
        ui.callout("You are using a <b>separate cut-off for women</b>. It shows the trade-off, but changing cut-offs by sex is "
                   "prohibited in the US (Civil Rights Act 1991) and risky elsewhere. The recommended model reaches fairness "
                   "with one cut-off for everyone.", "bad")
    rows = []
    for r in np.linspace(max(0.01, base_w_rate * 0.6), 0.6, 45):
        tw = np.quantile(s[is_w], 1 - r)
        p = np.where(is_w, s >= tw, s >= thr).astype(int)
        ff = fairness_summary(audit["qualified"], p, audit["gender"])
        rows.append({"TPR W": ff["TPR W"], "ACC": ff["Accuracy"], "HIST": (p == audit["hired"]).mean(),
                     "DI": ff["DI ratio"], "EO": ff["EO gap"]})
    sw = pd.DataFrame(rows)
    with card():
        fig = go.Figure()
        fig.add_scatter(x=sw["TPR W"], y=sw["ACC"], name="Accuracy vs skills test", line=dict(color=TEAL, width=4))
        fig.add_scatter(x=sw["TPR W"], y=sw["HIST"], name="Agreement with past decisions",
                        line=dict(color=MUTED, width=2, dash="dash"))
        fig.add_vline(f["TPR M"], line_dash="dot", line_color=MEN, annotation_text="Men's chance (equal opportunity)")
        fig.add_scatter(x=[f["TPR W"]], y=[f["Accuracy"]], mode="markers", name="You are here",
                        marker=dict(size=18, color=CORAL, symbol="star", line=dict(color="#fff", width=2)))
        fig.update_layout(title="Fairness vs accuracy as the women's cut-off moves", xaxis=dict(title="Qualified women shortlisted",
                          tickformat=".0%"), yaxis=dict(tickformat=".1%", title=None), height=440)
        st.plotly_chart(fig, use_container_width=True)
    eo_r = sw.iloc[sw["EO"].abs().argmin()]
    a, b = st.columns(2)
    with a:
        ui.callout(f"<b>Two definitions, one choice.</b> Equal chances for the qualified are reached near a women's rate of "
                   f"{pct(eo_r['TPR W'], 0)}. Push further and precision drops: more unqualified people are shortlisted.", "info")
    with b:
        ui.callout("<b>Which 'truth' matters?</b> Against past decisions, fairness always looks costly. Against the skills test, "
                   "the cost stays small until you over-correct.", "good")

# ================================================================= CANDIDATE
elif "Candidate" in PAGE:
    ui.hero("Step 5 · Try it", "Same skills, different verdict?",
            "Score one resume with the original model and the fixed model. Start with Candidate B.")
    PRESETS = {
        "Candidate A": dict(gender="Man", years=5, projects=6, certs=2, coding=78, list_a=True, gap=False, words=False,
                              sports=True, part=False),
        "Candidate B": dict(gender="Woman", years=5, projects=6, certs=2, coding=79, list_a=False, gap=True, words=True,
                              sports=False, part=False),
        "Custom": dict(gender="Woman", years=4, projects=5, certs=1, coding=70, list_a=False, gap=False, words=False,
                         sports=False, part=False),
    }
    preset = st.radio("Start from", list(PRESETS), horizontal=True, label_visibility="collapsed")
    p = PRESETS[preset]
    with card():
        with st.form("cand", border=False):
            st.markdown("**Skills** · what actually matters for the job")
            c1, c2, c3, c4 = st.columns(4)
            years = c1.slider("Years of experience", 0, 20, p["years"])
            projects = c2.slider("Projects", 0, 25, p["projects"])
            certs = c3.slider("Certifications", 0, 10, p["certs"])
            coding = c4.slider("Coding test (0–100)", 0, 100, p["coding"])
            st.markdown("**Other resume details** · not job skills")
            d0, d1, d2, d3, d4, d5 = st.columns(6)
            gender = d0.selectbox("Gender", ["Man", "Woman"], index=0 if p["gender"] == "Man" else 1)
            list_a = d1.checkbox("List-A college", p["list_a"])
            gap = d2.checkbox("Career break", p["gap"])
            words = d3.checkbox("\"Women's\" club", p["words"])
            sports = d4.checkbox("Sports captain", p["sports"])
            part = d5.checkbox("Part-time roles", p["part"])
            st.form_submit_button("Score this candidate", type="primary")

    row = {"is_woman": int(gender == "Woman"), "years_experience": years,
           "continuous_experience": max(0, years - (2 if gap else 0) - (1 if part else 0)),
           "num_projects": projects, "certifications": certs, "coding_assessment": coding,
           "list_a_college": int(list_a), "career_gap": int(gap), "gendered_words": int(words),
           "sports_captain": int(sports), "part_time": int(part)}
    X = pd.DataFrame([row])

    def decide(key):
        m = MODELS[key]
        sc = float(m["model"].predict_proba(X[m["features"]])[:, 1][0])
        dist = scores(key)
        return sc, float((dist < sc).mean()), m["threshold"], float(np.quantile(dist, 1 - 0.35))

    bs, bpct, bthr, _ = decide("baseline")
    rs, rpct, rthr, rrev = decide("recommended")
    cut = 1 - ART["shortlist_rate"]
    a, b = st.columns(2)
    with a:
        if bs >= bthr:
            ui.verdict("Original model", "✓ Shortlisted", f"Score {bs:.3f} · top {100 - bpct * 100:.0f}% of applicants", "yes", bpct, cut)
        else:
            ui.verdict("Original model", "✕ Rejected", f"Score {bs:.3f} · top {100 - bpct * 100:.0f}% of applicants", "no", bpct, cut)
    with b:
        if rs >= rthr:
            ui.verdict("Fixed model", "✓ Interview", f"Score {rs:.3f} · top {100 - rpct * 100:.0f}% of applicants", "yes", rpct, cut)
        elif rs >= rrev:
            ui.verdict("Fixed model", "◐ Human review", f"Score {rs:.3f} · borderline: a reviewer decides", "review", rpct, cut)
        else:
            ui.verdict("Fixed model", "○ Second look", f"Score {rs:.3f} · never auto-rejected", "later", rpct, cut)
    cf = X.copy()
    cf["is_woman"] = 1 - cf["is_woman"]
    cf[["career_gap", "gendered_words", "part_time"]] = 0
    cf["continuous_experience"] = years
    cfs = float(MODELS["baseline"]["model"].predict_proba(cf[MODELS["baseline"]["features"]])[:, 1][0])
    st.write("")
    ui.callout(f"<b>What if?</b> Same skills, but gender flipped and the career break / \"women's\" club removed: the original "
               f"model would give <b>{cfs:.3f}</b> ({'shortlisted' if cfs >= bthr else 'rejected'}). The fixed model only looks "
               "at experience, projects, certifications and the coding test, so these details cannot change its verdict.", "info")

# ================================================================= GOVERNANCE
else:
    ui.hero("Step 6 · Governance", "Humans stay in charge",
            "The model sorts candidates; people make the decisions, and the system is checked every month.")
    a, b = st.columns([1.1, 1])
    with a, card():
        ui.card_title("Model card", "recommended model")
        st.markdown(f"""
| | |
|---|---|
| **Purpose** | Rank applicants for technical roles: *decision support only* |
| **Inputs** | {', '.join(SKILL_FEATURES)} |
| **Not used** | gender, college name, career gaps, hobbies, gendered words, part-time history |
| **Training label** | Passed a structured, job-related skills test |
| **Fairness method** | Reweighing + equal-opportunity constraint (fairlearn) |
| **Fairness ratio · chance gap** | {rec_s['DI ratio']:.2f} · {rec_s['EO gap'] * 100:.1f} pts |
| **Accuracy (skills test)** | {pct(rec_s['Accuracy'])} (was {pct(base_s['Accuracy'])}) |
| **Known limits** | Simulated data; binary gender; skills test assumed valid |
""")
    with b, card():
        ui.card_title("Acceptance criteria")
        for name, target, ok in check_criteria(rec_s, base_s["Accuracy"]):
            ui.check(name, ok, target)
        nq = int(audit[audit.gender == "Women"].qualified.sum())
        se = np.sqrt(rec_s["TPR W"] * (1 - rec_s["TPR W"]) / nq)
        st.caption(f"{nq} qualified women in the audit set → women's chance known to about ±{1.96 * se * 100:.1f} pts.")
    ui.section("Screening flow", "Nobody is rejected by the computer alone.")
    with card():
        st.graphviz_chart(ui.graphviz_flow(), use_container_width=True)
    s = st.columns(3)
    with s[0]:
        ui.step_card("A", "Transparency", "Publish the model card · tell candidates AI is used · give a reason and a route to "
                     "human review.", INK)
    with s[1]:
        ui.step_card("B", "Oversight", "Named model owner · independent fairness reviewer can block release · "
                     "legal / DPO sign-off.", INK)
    with s[2]:
        ui.step_card("C", "Monitoring", "Monthly fairness dashboard · annual external audit · automatic roll-back if the "
                     "ratio drops below 0.80 or the gap exceeds 5 pts.", INK)
    st.caption("Relevant rules: EU AI Act (hiring AI is high-risk), GDPR Art. 22, US four-fifths rule and Civil Rights Act "
               "1991, NYC Local Law 144, India DPDP Act 2023. Confirm with legal counsel.")
    out = pd.DataFrame({NAMES[k]: RESULTS[k]["summary"] for k in KEYS}).T
    st.download_button("Download audit metrics (CSV)", out.to_csv().encode(), "fairness_audit_metrics.csv", "text/csv")
