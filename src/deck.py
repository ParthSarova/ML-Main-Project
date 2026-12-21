"""Builds deliverables/Presentation.pptx: 12 slides for a non-technical audience, with speaker notes."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image as PILImage

from data import (summary, sweep_rows, CAND, PROXIES, PROXY_TEST_AUC, LADDER, RW, TRAIN, AUDIT, N_AUDIT,
                  N_TRAIN)

ROOT = os.path.join(os.path.dirname(__file__), "..")
A = lambda f: os.path.join(ROOT, "assets", f)
NAVY, TEAL, CORAL, GREY, LIGHT, WHITE, AMBER, INK = (RGBColor.from_string(c) for c in
    ("1F2A44", "1A8C8C", "E0645A", "5B6577", "EEF2F6", "FFFFFF", "E9A23B", "222222"))
MEN, WOMEN = RGBColor.from_string("4A6FA5"), RGBColor.from_string("D9822B")
FONT = "Arial"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = prs.slide_width

base = summary("Baseline (single threshold)"); rec = summary("Recommended package")
bm, bw = base["gm"]["Men"], base["gm"]["Women"]
rm, rw = rec["gm"]["Men"], rec["gm"]["Women"]
blind = summary("Gender column removed only")
P = lambda x, d=0: f"{x * 100:.{d}f}%"
SW = sweep_rows(); EO = next(r for r in SW if r["label"] == "eo"); OVER = next(r for r in SW if r["label"] == "over")
QM, QW = AUDIT["Men"]["qualified"] / AUDIT["Men"]["n"], AUDIT["Women"]["qualified"] / AUDIT["Women"]["n"]
HM = TRAIN["Men"]["hired"] / TRAIN["Men"]["applicants"]; HW = TRAIN["Women"]["hired"] / TRAIN["Women"]["applicants"]
WSH = TRAIN["Women"]["hired"] / (TRAIN["Men"]["hired"] + TRAIN["Women"]["hired"])
PX = {p[0].split(" (")[0].split(":")[0]: p for p in PROXIES}
CI_W = 1.96 * (rw["TPR"] * (1 - rw["TPR"]) / AUDIT["Women"]["qualified"]) ** 0.5
GAPS = [L["EO"] for L in LADDER]


def rect(s, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None):
    r = s.shapes.add_shape(shape, x, y, w, h)
    r.fill.solid(); r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
    r.shadow.inherit = False
    return r


def text(s, x, y, w, h, runs, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.1):
    """runs: str, or list of paragraphs; each paragraph str or list of (text, {opts})."""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.02)
    paras = [runs] if isinstance(runs, str) else runs
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align; para.line_spacing = spacing
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run(); r.text = t
            f = r.font; f.name = FONT; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False); f.color.rgb = o.get("color", color)
        para.space_after = Pt(o.get("after", 6) if paras else 6)
    return tb


def header(s, title, kicker=None, n=None):
    rect(s, 0, 0, W, Inches(0.12), TEAL)
    if kicker:
        text(s, Inches(0.6), Inches(0.35), Inches(10), Inches(0.35), kicker.upper(), size=12, color=TEAL, bold=True)
    text(s, Inches(0.6), Inches(0.65), Inches(12.1), Inches(0.9), title, size=30, color=NAVY, bold=True)
    if n:
        text(s, Inches(12.2), Inches(7.0), Inches(0.8), Inches(0.3), str(n), size=11, color=GREY, align=PP_ALIGN.RIGHT)
    text(s, Inches(0.6), Inches(7.0), Inches(8), Inches(0.3),
         "Case Study 56 · Hiring Model Fairness Audit · simulated data", size=10, color=GREY)


def picture(s, name, x, y, w=None, h=None):
    iw, ih = PILImage.open(A(name)).size
    if w and not h:
        h = int(w * ih / iw)
    elif h and not w:
        w = int(h * iw / ih)
    return s.shapes.add_picture(A(name), x, y, w, h)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def card(s, x, y, w, h, big, label, color, fill=LIGHT, big_size=40):
    rect(s, x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
    text(s, x, y + Inches(0.18), w, Inches(0.9), big, size=big_size, color=color, bold=True, align=PP_ALIGN.CENTER)
    text(s, x + Inches(0.15), y + Inches(1.1), w - Inches(0.3), h - Inches(1.15), label, size=14, color=INK,
         align=PP_ALIGN.CENTER)


def table(s, x, y, w, rows, col_w, size=13, row_h=0.42, hl=()):
    shp = s.shapes.add_table(len(rows), len(rows[0]), x, y, w, Inches(row_h * len(rows)))
    tbl = shp.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j); c.text = ""
            c.margin_left = c.margin_right = Inches(0.08); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]; r = p.add_run(); r.text = str(val)
            r.font.name = FONT; r.font.size = Pt(size)
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = NAVY; r.font.bold = True; r.font.color.rgb = WHITE
            else:
                c.fill.fore_color.rgb = RGBColor.from_string("E3F2F1") if i in hl else (LIGHT if i % 2 == 0 else WHITE)
                r.font.color.rgb = INK; r.font.bold = i in hl
    return tbl


# ============================================================ 1 Title
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, prs.slide_height, NAVY)
rect(s, Inches(0.6), Inches(2.2), Inches(0.12), Inches(2.3), TEAL)
text(s, Inches(0.95), Inches(1.5), Inches(11), Inches(0.5), "MACHINE LEARNING FUNDAMENTALS · CASE STUDY 56",
     size=14, color=RGBColor.from_string("9FD3D3"), bold=True)
text(s, Inches(0.95), Inches(2.15), Inches(11.5), Inches(1.8), "Is our hiring model fair to women?",
     size=48, color=WHITE, bold=True)
text(s, Inches(0.95), Inches(3.55), Inches(11), Inches(1), "A fairness audit of a resume-screening model, and what we should change",
     size=22, color=RGBColor.from_string("DDE3EA"))
text(s, Inches(0.95), Inches(5.6), Inches(11), Inches(0.9),
     [[("Presented by: Parth Sarova · Roll no. 150096725019", {})], [("B.Tech CSE 2025–29 · Semester III", {"size": 14, "color": RGBColor.from_string("9AA5B5")})]],
     size=16, color=WHITE)
notes(s, "Open with the question in plain words. Today we look at a resume-screening model that shortlists far fewer women for "
         "technical roles. I'll show why it happens, how we measured it, and what we recommend. One honesty point: no dataset was "
         "provided, so I simulated one from clearly stated assumptions and trained real models on it. Every number comes from those models.")

# ============================================================ 2 The problem
s = prs.slides.add_slide(BLANK)
header(s, f"{P(bw['FNR'])} of qualified women are rejected", "The problem", 2)
card(s, Inches(0.6), Inches(1.8), Inches(3.8), Inches(2.4), f"{P(bm['SR'])} vs {P(bw['SR'])}", "of men vs women shortlisted", CORAL)
card(s, Inches(4.75), Inches(1.8), Inches(3.8), Inches(2.4), f"{P(bm['TPR'])} vs {P(bw['TPR'])}",
     "of skills-test passers shortlisted: men vs women", CORAL)
card(s, Inches(8.9), Inches(1.8), Inches(3.8), Inches(2.4), f"{P(bm['PPV'])} vs {P(bw['PPV'])}",
     "of shortlisted men vs women actually qualified: women held to a higher bar", TEAL)
text(s, Inches(0.6), Inches(4.6), Inches(12.1), Inches(2.2), [
    [("What this tells us: ", {"bold": True, "color": NAVY}),
     (f"the gap is not explained by skill. We checked {N_AUDIT:,} recent applicants against an independent skills test. "
      f"The women who do get through are, if anything, stronger, yet {bw['FN']} of {bw['q']} qualified women were turned away.", {})],
    [("Why it matters: ", {"bold": True, "color": NAVY}),
     ("lost talent, legal risk (hiring AI is 'high-risk' under the EU AI Act), and damage to trust in the platform.", {})]],
    size=18)
notes(s, f"Three numbers tell the story. {P(bm['SR'])} of men are shortlisted but only {P(bw['SR'])} of women. That alone might be explained by "
         f"qualifications, so we used an independent skills test. Among people who PASSED it, {P(bm['TPR'])} of men but only {P(bw['TPR'])} of women "
         f"were shortlisted. And the women who do get shortlisted are MORE often qualified ({P(bw['PPV'])} vs {P(bm['PPV'])}). So the model is holding "
         "women to a higher bar.")

# ============================================================ 3 Assumptions
s = prs.slides.add_slide(BLANK)
header(s, "No data was supplied, so we simulated it", "Assumptions", 3)
rows = [["What", "Assumed value"],
        ["Training data (10 years)", f"{N_TRAIN:,} applications · 82% men, 18% women"],
        ["Past hire rate (the model's 'answer key')", f"Men {P(HM, 1)} · Women {P(HW, 1)}"],
        ["Audit sample", f"{N_AUDIT:,} recent applicants ({AUDIT['Men']['n']:,} men, {AUDIT['Women']['n']:,} women)"],
        ["Independent 'qualified' check", f"Structured skills test · {P(QM)} of men, {P(QW)} of women pass"],
        ["Shortlist rule", "Top 22% by score, same cut-off for everyone"]]
table(s, Inches(0.6), Inches(1.8), Inches(7.6), rows, [3.4, 4.2], size=15, row_h=0.62)
rect(s, Inches(8.7), Inches(1.8), Inches(4.0), Inches(3.72), LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.05
text(s, Inches(8.95), Inches(2.0), Inches(3.55), Inches(3.4), [
    [("Why a skills test?", {"bold": True, "color": TEAL, "size": 18})],
    "The model learned from past hiring decisions. If those were biased, judging the model against them would hide the problem.",
    "A job-related test gives a second, more neutral yardstick.",
    [("Pass rates are set slightly unequal on purpose,", {"bold": True}), (" to show our conclusions still hold.", {})]], size=15)
notes(s, f"Because there is no dataset, we state assumptions up front. The key idea is the independent skills test: it lets us "
         "ask 'was this person actually able to do the job?' instead of 'would a past recruiter have hired them?'. I set the "
         "pass rates slightly different ({P(QM)} vs {P(QW)}) on purpose, because that makes the fairness trade-offs visible later.")

# ============================================================ 4 Where bias comes from
s = prs.slides.add_slide(BLANK)
header(s, "Bias can enter at five points, and then feed on itself", "How bias gets in", 4)
picture(s, "pipeline.png", Inches(0.6), Inches(1.65), w=Inches(12.1))
text(s, Inches(0.6), Inches(5.75), Inches(12.1), Inches(1.1), [
    [("Key point: ", {"bold": True, "color": CORAL}),
     ("the model was taught to copy past decisions, not to find good engineers. A model that copies the past well also copies its gaps. "
      f"Women were 18% of applicants but only {P(WSH, 1)} of past hires the model learned from.", {})]], size=17)
notes(s, "Walk left to right. Fewer women apply. The label is 'was hired', which is a past human judgement, not a measure of "
         "ability. Resumes contain features linked to gender. The model optimises overall accuracy, so the majority group "
         "dominates. One cut-off is tuned for everyone. And the loop at the bottom: fewer women hired today means even fewer "
         "positive examples next time the model is retrained.")

# ============================================================ 5 Proxies
s = prs.slides.add_slide(BLANK)
header(s, "Deleting the 'gender' column doesn't fix it", "Proxy features", 5)
rows = [["", "Candidate A", "Candidate B"],
        ["Coding assessment", "78", "79"],
        ["Experience", "5 years", "5 years + 14-month break"],
        ["College", "'List-A' college", "Other accredited college"],
        ["Extras", "Football captain", "Women's coding society"],
        ["Gender column", "removed", "removed"],
        ["Model score", f"{CAND['no_gender'][0]:.2f} → shortlisted", f"{CAND['no_gender'][1]:.2f} → rejected"]]
table(s, Inches(0.6), Inches(1.75), Inches(7.2), rows, [2.0, 2.4, 2.8], size=14, row_h=0.56, hl=(6,))
text(s, Inches(8.2), Inches(1.75), Inches(4.6), Inches(4.8), [
    [("Hidden stand-ins for gender", {"bold": True, "color": NAVY, "size": 19})],
    [("• Career gaps: ", {"bold": True}), (f"{PX['Career gap > 12 months'][2]:.0f}% of women vs {PX['Career gap > 12 months'][1]:.0f}% of men", {})],
    [("• 'List-A' colleges: ", {"bold": True}), (f"{PX['Attended \'List-A\' colleges'][1]:.0f}% of men vs {PX['Attended \'List-A\' colleges'][2]:.0f}% of women", {})],
    [("• Words like \"women's\": ", {"bold": True}), (f"{PX['Gendered words'][2]:.0f}% vs {PX['Gendered words'][1]}%", {})],
    [("• Hobbies, part-time roles", {"bold": True})],
    [("Test: ", {"bold": True, "color": CORAL}),
     (f"a model can still guess gender from the 'gender-blind' resume with AUC {PROXY_TEST_AUC} (0.5 = coin flip).", {})],
    [("Result: ", {"bold": True, "color": CORAL}), (f"removing the column moves the fairness ratio only from {base['DI']:.2f} to {blind['DI']:.2f}.", {})]],
    size=16)
notes(s, f"Two candidates with the same skills. B is slightly stronger (scores {CAND['no_gender'][1]:.2f} vs {CAND['no_gender'][0]:.2f}), but has a career break, a non-List-A college and a "
         "'women's' society on the resume. Each of those costs a few points, and together they push B under the cut-off, "
         "although the model never saw gender. These are called proxy variables. We tested this: a simple model can predict "
         f"gender from the supposedly blind features with an AUC of {PROXY_TEST_AUC}.")

# ============================================================ 6 Scorecard
s = prs.slides.add_slide(BLANK)
header(s, "The scorecard: where the model goes wrong", "Rates by group (baseline)", 6)
rows = [["", "Men", "Women", "Plain meaning"],
        ["Shortlisted", P(bm["SR"], 1), P(bw["SR"], 1), "Women shortlisted less than half as often"],
        ["Qualified → shortlisted", P(bm["TPR"]), P(bw["TPR"]), "The core unfairness"],
        ["Qualified → rejected", P(bm["FNR"]), P(bw["FNR"]), f"Lost talent: {bw['FN']} of {bw['q']} qualified women"],
        ["Unqualified → shortlisted", P(bm["FPR"], 1), P(bw["FPR"], 1), "Women held to a higher bar"],
        ["Shortlisted who are qualified", P(bm["PPV"]), P(bw["PPV"]), "Women who pass are stronger"],
        ["Overall accuracy", P(bm["ACC"]), P(bw["ACC"]), "Same accuracy hides the problem"]]
table(s, Inches(0.6), Inches(1.75), Inches(12.1), rows, [3.6, 1.6, 1.6, 5.3], size=16, row_h=0.6, hl=(2, 3))
text(s, Inches(0.6), Inches(6.15), Inches(12.1), Inches(0.7),
     [[("Takeaway: ", {"bold": True, "color": NAVY}),
       ("the problem is not who gets in, it's who gets left out.", {})]], size=18)
notes(s, f"This is the group-wise table the brief asks for. Read the highlighted rows: of qualified people, {P(bm['TPR'])} of men but {P(bw['TPR'])} "
         f"of women are shortlisted. The flip side: {P(bw['FNR'])} of qualified women are rejected. Meanwhile the model lets fewer "
         f"unqualified women through ({P(bw['FPR'], 1)} vs {P(bm['FPR'], 1)}), meaning it is stricter with women. And look at accuracy: "
         "it is the same for both groups, which is why accuracy alone never revealed this bias.")

# ============================================================ 7 Two definitions
s = prs.slides.add_slide(BLANK)
header(s, "Three ways to define 'fair', and you can't have them all", "Fairness definitions", 7)
for i, (ttl, q, calc, res, col) in enumerate([
        ("Equal shortlist rates", "\"Is each group shortlisted about as often?\"  (demographic parity)",
         f"{P(bw['SR'])} ÷ {P(bm['SR'])} = {base['DI']:.2f}", "Legal rule of thumb: at least 0.80.  FAILS", CORAL),
        ("Equal chances for the qualified", "\"Do qualified people have the same chance?\"  (equal opportunity)",
         f"{P(bm['TPR'])} − {P(bw['TPR'])} = {base['EO_gap'] * 100:.0f} points", "Target: gap of 5 points or less.  FAILS", CORAL)]):
    x = Inches(0.6 + i * 6.15)
    rect(s, x, Inches(1.75), Inches(5.95), Inches(2.6), LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.06
    text(s, x + Inches(0.25), Inches(1.9), Inches(5.5), Inches(2.4), [
        [(ttl, {"bold": True, "color": NAVY, "size": 21})], [(q, {"italic": True, "size": 15, "color": GREY})],
        [(calc, {"bold": True, "size": 28, "color": col})], [(res, {"size": 15, "bold": True})]], size=15)
text(s, Inches(0.6), Inches(4.6), Inches(12.1), Inches(2.3), [
    [("The catch: ", {"bold": True, "color": NAVY}),
     ("forcing fairness by moving the cut-off breaks a third measure: whether a shortlist means the same for both groups.", {})],
    [(f"• Equal chances for the qualified ({P(EO['TPR'])} vs {P(EO['TPR_M'])}) → shortlist ratio {EO['DI']:.2f}: both definitions met", {})],
    [(f"• But only {P(EO['PPV'])} of shortlisted women are then qualified, vs {P(EO['PPV_M'])} of men. You can't satisfy all three at once", {})],
    [("We choose ", {}), ("equal chances for the qualified", {"bold": True}),
     (" as the main goal, with the 0.80 rule as a safety check.", {})]], size=17)
notes(s, f"Demographic parity asks: are both groups shortlisted at similar rates? {P(bw['SR'])} divided by {P(bm['SR'])} is {base['DI']:.2f}, well below the 0.8 "
         f"four-fifths rule. Equal opportunity asks: do qualified people get the same chance? {P(bm['TPR'])} minus {P(bw['TPR'])} is a {base['EO_gap'] * 100:.0f}-point gap. "
         "When the groups' qualified rates differ, you cannot satisfy every definition at once: moving the cut-off to fix these two breaks precision parity. This is a known result in fairness research "
         "(the impossibility theorem). We pick equal opportunity because hiring should treat equally qualified people equally, "
         "and we keep the 0.8 rule as a guard-rail.")

# ============================================================ 8 Trade-off
s = prs.slides.add_slide(BLANK)
header(s, "Fairer doesn't have to mean less accurate", "Fairness vs accuracy", 8)
picture(s, "tradeoff.png", Inches(0.5), Inches(1.75), w=Inches(8.4))
text(s, Inches(9.1), Inches(1.75), Inches(3.8), Inches(5.0), [
    [("Grey line", {"bold": True, "color": GREY}), (f": compared with past decisions, every fairness step looks like lost accuracy ({P(SW[0]['HIST'], 1)} → {P(EO['HIST'], 1)}).", {})],
    [("Teal line", {"bold": True, "color": TEAL}), (f": compared with the skills test, moving the cut-off barely changes accuracy ({P(SW[0]['ACC'], 1)} → {P(EO['ACC'], 1)}).", {})],
    [("Push too far", {"bold": True, "color": CORAL}), (f" and accuracy falls ({P(OVER['ACC'], 1)}), because half the women shortlisted are then unqualified.", {})],
    [("Lesson: ", {"bold": True, "color": NAVY}), (f"fixing the model itself (next slides) raises accuracy to {P(rec['ACC'], 1)}.", {})]],
    size=15)
notes(s, "We lowered the women's cut-off step by step. The grey line measures accuracy against past decisions: it always goes "
         "down, because we're asking the model to stop copying the past. The teal line measures against the skills test: it is "
         "almost flat until we over-correct. So the cost of fairness is far smaller than the old metric suggests, and when we "
         "fix the data and model instead of the cut-off, accuracy actually goes up.")

# ============================================================ 9 Options
s = prs.slides.add_slide(BLANK)
header(s, "Options we considered", "Mitigation and trade-offs", 9)
rows = [["Fix", "What it means", "Upside", "Downside"],
        ["Better labels (data)", "Train on 'passed skills test', not 'was hired'", "Fixes the root cause", "Test must be fair itself"],
        ["Rebalance (data)", f"Count under-represented examples more (×{RW[('Women', 1)]:.2f})", "Simple, explainable", "Doesn't fix proxies"],
        ["Remove proxies (data)", "Drop gaps, hobbies, gendered words", "Stops hidden leaks", "Some proxies partly relevant"],
        ["Fairness rule in training (model)", "Penalise unequal chances while learning", "One cut-off for all", "Small accuracy cost"],
        ["Separate cut-offs (threshold)", "Lower bar for women", "Fast, effective on paper", "Illegal in the US; risky elsewhere"],
        ["Human review", "People check borderline & low scores", "Catches errors, accountable", "Cost; reviewer bias"]]
table(s, Inches(0.6), Inches(1.7), Inches(12.1), rows, [2.9, 3.9, 2.5, 2.8], size=14, row_h=0.62)
text(s, Inches(0.6), Inches(6.2), Inches(12.1), Inches(0.6),
     [[("Step-by-step test: ", {"bold": True, "color": NAVY}),
       (f"deleting gender closes {(GAPS[0] - GAPS[1]) * 100:.0f} of {GAPS[0] * 100:.0f} points; removing proxies {(GAPS[1] - GAPS[2]) * 100:.0f} more; "
        "labels and the fairness rule then act as a safety net.", {})]], size=16)
notes(s, "There is no single magic fix. Data fixes address the root cause. A fairness rule during training keeps one cut-off "
         "for everyone. Separate cut-offs by gender look great on paper but are explicitly prohibited in the US by the Civil "
         "Rights Act 1991 and risky elsewhere, so we reject them. We also tested the fixes one at a time: removing proxies "
         "accounts for most of the gap. That's evidence, not proof, about causes.")

# ============================================================ 10 Recommendation
s = prs.slides.add_slide(BLANK)
header(s, "Our recommendation: combine four fixes", "Recommendation", 10)
picture(s, "compare.png", Inches(0.5), Inches(1.6), w=Inches(8.4))
steps = ["Retrain on skills-test labels, with rebalancing", "Remove or mask proxy features",
         "Add an equal-chances rule in training", "Never auto-reject: humans review borderline & low scores"]
for i, st in enumerate(steps):
    y = Inches(1.7 + i * 0.95)
    rect(s, Inches(9.15), y, Inches(0.55), Inches(0.55), TEAL, MSO_SHAPE.OVAL)
    text(s, Inches(9.15), y + Inches(0.08), Inches(0.55), Inches(0.4), str(i + 1), size=17, color=WHITE, bold=True,
         align=PP_ALIGN.CENTER)
    text(s, Inches(9.85), y, Inches(3.2), Inches(0.9), st, size=15, color=INK)
text(s, Inches(0.6), Inches(5.0), Inches(8.3), Inches(1.9), [
    [("Result on the audit sample: ", {"bold": True, "color": NAVY}),
     (f"shortlist rates {rm['SR'] * 100:.0f}% vs {rw['SR'] * 100:.0f}% (ratio {rec['DI']:.2f}); qualified chances "
      f"{rm['TPR'] * 100:.0f}% vs {rw['TPR'] * 100:.0f}%; accuracy {base['ACC'] * 100:.1f}% → {rec['ACC'] * 100:.1f}%.", {})],
    [("Caveat: ", {"bold": True, "color": CORAL}),
     (f"the margin of error on women's chances is ±{CI_W * 100:.1f} points, so the result must be confirmed on real data.", {})]], size=16)
notes(s, f"The recommended package combines four fixes. On the audit set the fairness ratio goes from {base['DI']:.2f} to {rec['DI']:.2f} (passes "
         f"the 0.8 rule), the equal-opportunity gap from {base['EO_gap'] * 100:.0f} points to {rec['EO_gap'] * 100:.0f}, and accuracy against the skills test rises "
         f"from {P(base['ACC'], 1)} to {P(rec['ACC'], 1)}. Deleting the gender column alone barely moves anything. Caveat: the data is simulated, "
         "so the method must be rerun on real data before going live.")

# ============================================================ 11 Oversight
s = prs.slides.add_slide(BLANK)
header(s, "Humans stay in charge: transparency and oversight", "Governance", 11)
picture(s, "governance.png", Inches(1.2), Inches(1.5), h=Inches(3.85))
cols = [("Transparency", "Publish a model card · tell candidates AI is used · give a reason and a route to human review"),
        ("Oversight", "Model owner accountable · independent fairness reviewer can block release · legal/DPO sign-off"),
        ("Monitoring", "Monthly fairness dashboard · annual external audit · auto roll-back if ratio < 0.80 or gap > 5 pts")]
for i, (t, d) in enumerate(cols):
    x = Inches(0.6 + i * 4.1)
    rect(s, x, Inches(5.5), Inches(3.9), Inches(1.4), LIGHT, MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
    text(s, x + Inches(0.18), Inches(5.58), Inches(3.55), Inches(1.3),
         [[(t, {"bold": True, "color": TEAL, "size": 16})], d], size=13)
notes(s, "The model becomes decision support, not decision maker. High scores go to the shortlist, the middle band goes to a "
         "human reviewer, and low scores get a second look; nobody is rejected by the machine alone. This matches EU AI Act "
         "human-oversight duties and GDPR Article 22. Around it: a published model card, candidate notice, a named owner, an "
         "independent reviewer with veto power, monthly monitoring and an annual external audit.")

# ============================================================ 12 Next steps
s = prs.slides.add_slide(BLANK)
header(s, "Next steps, and what we can (and can't) claim", "Decision", 12)
for i, (wk, d) in enumerate([("Weeks 0–4", "Collect real skills-test data (400+ qualified women); retrain; rerun acceptance tests"),
                             ("Weeks 5–12", "Shadow mode: new model scores, humans decide; compare outcomes by group"),
                             ("Week 13+", "Go live with the review band; monthly monitoring; annual independent audit")]):
    y = Inches(1.75 + i * 1.05)
    rect(s, Inches(0.6), y, Inches(1.9), Inches(0.85), NAVY, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, Inches(0.6), y + Inches(0.22), Inches(1.9), Inches(0.5), wk, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    text(s, Inches(2.7), y + Inches(0.1), Inches(4.3), Inches(0.85), d, size=14)
rect(s, Inches(7.4), Inches(1.75), Inches(5.3), Inches(1.95), RGBColor.from_string("E3F2F1"), MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.06
text(s, Inches(7.6), Inches(1.85), Inches(4.95), Inches(1.8), [
    [("We CAN say", {"bold": True, "color": TEAL, "size": 16})],
    f"• It rejects {P(bw['FNR'])} of qualified women vs {P(bm['FNR'])} of men", "• Gender leaks through proxy features",
    "• Our fixes close most of the gap on this sample"], size=13.5)
rect(s, Inches(7.4), Inches(3.85), Inches(5.3), Inches(1.95), RGBColor.from_string("FBE9E7"), MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.06
text(s, Inches(7.6), Inches(3.95), Inches(4.95), Inches(1.8), [
    [("We CANNOT say", {"bold": True, "color": CORAL, "size": 16})],
    "• That anyone intended to discriminate", "• That we found every cause",
    "• That it stays fair without monitoring"], size=13.5)
rect(s, Inches(0.6), Inches(6.0), Inches(12.1), Inches(0.8), NAVY, MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, Inches(0.8), Inches(6.12), Inches(11.7), Inches(0.6),
     "Decision requested: approve the four-part fix, the human review band and the monitoring plan.",
     size=17, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Close with the plan and the honesty check. Three phases: build a bigger audit set, run in shadow mode, then go live "
         "with monitoring. Be clear about what the evidence supports (the gap, the proxies, that our fixes close most of it) and "
         "what it doesn't (intent, completeness of causes, permanence). End with the decision we're asking for.")

out = os.path.join(ROOT, "deliverables", "Presentation.pptx")
prs.save(out)
print("wrote", out, len(prs.slides), "slides")
