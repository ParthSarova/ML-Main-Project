"""Builds deliverables/Solution_Report.pdf (target: 8-10 A4 pages)."""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from data import (summary, sweep_rows, TRAIN, AUDIT, PROXIES, PROXY_TEST_AUC, COUNTERFACTUAL_FLIP,
                  COUNTERFACTUAL_SHIFT, N_WORDS_WOMEN, N_TRAIN, N_AUDIT, SHORTLIST_RATE, LADDER, RW, P_W, P_Q,
                  P_WQ, P_MQ, CAND, pct)

ROOT = os.path.join(os.path.dirname(__file__), "..")
A = lambda f: os.path.join(ROOT, "assets", f)
F = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Arial", F + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-B", F + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Arial-I", F + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BI", F + "Arial Bold Italic.ttf"))
from reportlab.lib.fonts import addMapping
addMapping("Arial", 0, 0, "Arial"); addMapping("Arial", 1, 0, "Arial-B")
addMapping("Arial", 0, 1, "Arial-I"); addMapping("Arial", 1, 1, "Arial-BI")

NAVY = colors.HexColor("#1F2A44"); TEAL = colors.HexColor("#1A8C8C")
CORAL = colors.HexColor("#E0645A"); LIGHT = colors.HexColor("#EEF2F6")
GREY = colors.HexColor("#5B6577"); PALE_T = colors.HexColor("#E3F2F1"); PALE_C = colors.HexColor("#FBE9E7")

body = ParagraphStyle("b", fontName="Arial", fontSize=9.6, leading=13.4, textColor=colors.HexColor("#222222"),
                      spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8.3, leading=10.6, spaceAfter=0)
smallc = ParagraphStyle("sc", parent=small, alignment=TA_CENTER)
cap = ParagraphStyle("c", parent=body, fontSize=8.2, leading=10.5, textColor=GREY, alignment=TA_CENTER,
                     spaceBefore=2, spaceAfter=8, fontName="Arial-I")
h1 = ParagraphStyle("h1", fontName="Arial-B", fontSize=14.5, leading=18, textColor=NAVY, spaceBefore=10,
                    spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Arial-B", fontSize=11, leading=14, textColor=TEAL, spaceBefore=7,
                    spaceAfter=3, keepWithNext=1)
bullet = ParagraphStyle("bl", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
boxs = ParagraphStyle("bx", parent=body, fontSize=9.2, leading=12.6, spaceAfter=0)


def P(t, s=body): return Paragraph(t, s)
def B(items): return [Paragraph(i, bullet, bulletText="•") for i in items]


def table(rows, widths, header=True, zebra=True, font=8.3, hl_rows=(), hl=PALE_T):
    data = [[c if not isinstance(c, str) else Paragraph(c, small if r else
             ParagraphStyle("th", parent=small, fontName="Arial-B", textColor=colors.white))
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5DBE3"))]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for r in range(1, len(rows)):
            if r % 2 == 0:
                st.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    for r in hl_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), hl))
    t.setStyle(TableStyle(st))
    return t


def callout(text, bg=PALE_T, edge=TEAL):
    t = Table([[Paragraph(text, boxs)]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [t, Spacer(1, 6)]


def img(name, width_mm, caption=None):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(A(name)).getSize()
    w = width_mm * mm
    out = [Image(A(name), width=w, height=w * ih / iw)]
    if caption:
        out.append(Paragraph(caption, cap))
    return out


def on_page(c, doc):
    c.saveState()
    if doc.page > 1:
        c.setFillColor(NAVY); c.rect(0, A4[1] - 9 * mm, A4[0], 9 * mm, stroke=0, fill=1)
        c.setFillColor(colors.white); c.setFont("Arial-B", 8)
        c.drawString(18 * mm, A4[1] - 6 * mm, "Case Study 56 · Hiring Model Fairness Audit")
        c.setFont("Arial", 8)
        c.drawRightString(A4[0] - 18 * mm, A4[1] - 6 * mm, "Machine Learning Fundamentals · Semester III")
    c.setFillColor(GREY); c.setFont("Arial", 7.5)
    c.drawString(18 * mm, 10 * mm, "All data is simulated from stated assumptions — no dataset was supplied.")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    c.restoreState()


# ------------------------------------------------------------------ numbers
base = summary("Baseline (single threshold)")
blind = summary("Gender column removed only")
rec = summary("Recommended package")
bm, bw = base["gm"]["Men"], base["gm"]["Women"]
lm, lw = blind["gm"]["Men"], blind["gm"]["Women"]
rm, rw = rec["gm"]["Men"], rec["gm"]["Women"]
sw = sweep_rows()
tr_m = TRAIN["Men"]["hired"] / TRAIN["Men"]["applicants"]
tr_w = TRAIN["Women"]["hired"] / TRAIN["Women"]["applicants"]
pp = lambda x: f"{x * 100:.0f} pp"
pp1 = lambda x: f"{x * 100:.1f} pp"
n = lambda x: f"{x:,}"
qm, qw = AUDIT["Men"]["qualified"], AUDIT["Women"]["qualified"]
nm, nw = AUDIT["Men"]["n"], AUDIT["Women"]["n"]
q_rate_m, q_rate_w = qm / nm, qw / nw
women_share_hires = TRAIN["Women"]["hired"] / (TRAIN["Women"]["hired"] + TRAIN["Men"]["hired"])
eo_row = next(r for r in sw if r["label"] == "eo")
dp_row = next(r for r in sw if r["label"] == "dp")
over_row = next(r for r in sw if r["label"] == "over")
base_row = sw[0]
se_w = (rw["TPR"] * (1 - rw["TPR"]) / qw) ** 0.5
se_m = (rm["TPR"] * (1 - rm["TPR"]) / qm) ** 0.5
ci_w, ci_m = 1.96 * se_w, 1.96 * se_m
ci_gap = 1.96 * (se_w ** 2 + se_m ** 2) ** 0.5
cand_a, cand_b = CAND["no_gender"]
cand_ra, cand_rb = CAND["recommended"]
fail = lambda ok: "Passes" if ok else "Fails"

story = []

# ======================================================== PAGE 1: title + summary
title_bar = Table([[Paragraph("<font size=9 color='#BFD9D9'>MACHINE LEARNING FUNDAMENTALS · CASE STUDY NO. 56 · SOLUTION REPORT</font><br/><br/>"
                              "<font size=21 color='white'><b>Hiring Model Fairness Audit</b></font><br/><br/>"
                              "<font size=11.5 color='#DDE3EA'>Bias and fairness review of a resume-screening model for technical roles</font>",
                              ParagraphStyle("t", fontName="Arial", leading=16))]],
                  colWidths=[174 * mm])
title_bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 14),
                               ("TOPPADDING", (0, 0), (-1, -1), 16), ("BOTTOMPADDING", (0, 0), (-1, -1), 16)]))
story += [title_bar, Spacer(1, 6),
          P("<font color='#5B6577' size=8.5>B.Tech CSE 2025–29 · Semester III · Prepared by: ____________________ · Roll no.: __________</font>"),
          Spacer(1, 4)]

story.append(P("Executive summary", h1))
story += [P(f"A recruitment platform's resume-screening model shortlists <b>{pct(bm['SR'], 0)} of men but only {pct(bw['SR'], 0)} of women</b> for technical roles. "
            f"We rebuilt the model on a simulated dataset of {n(N_TRAIN)} past applications and audited it on {n(N_AUDIT)} recent applicants "
            f"who also took an independent, job-related skills test. Among applicants who <i>passed</i> that test, the model shortlisted "
            f"<b>{pct(bm['TPR'], 0)} of the men but only {pct(bw['TPR'], 0)} of the women</b>. The gap is not explained by qualification: "
            f"{pct(bw['FNR'], 0)} of qualified women are rejected, against {pct(bm['FNR'], 0)} of qualified men.")]
kpi = Table([[P(f"<para alignment='center'><font size=20 color='#E0645A'><b>{base['DI']:.2f}</b></font><br/>"
                f"<font size=8>Disparate-impact ratio<br/>(legal rule of thumb: ≥ 0.80)</font></para>", small),
              P(f"<para alignment='center'><font size=20 color='#E0645A'><b>{pp(base['EO_gap'])}</b></font><br/>"
                f"<font size=8>Equal-opportunity gap<br/>(qualified men vs women)</font></para>", small),
              P(f"<para alignment='center'><font size=20 color='#1F2A44'><b>{PROXY_TEST_AUC:.2f}</b></font><br/>"
                f"<font size=8>AUC for guessing gender from<br/>'gender-blind' resume features</font></para>", small),
              P(f"<para alignment='center'><font size=20 color='#1A8C8C'><b>{rec['DI']:.2f} / {pp(rec['EO_gap'])}</b></font><br/>"
                f"<font size=8>After recommended package<br/>(accuracy {pct(base['ACC'])} → {pct(rec['ACC'])})</font></para>", small)]],
            colWidths=[43.5 * mm] * 4)
kpi.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0.4, colors.white),
                         ("INNERGRID", (0, 0), (-1, -1), 2, colors.white), ("TOPPADDING", (0, 0), (-1, -1), 8),
                         ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
story += [kpi, Spacer(1, 8)]
story += [P("<b>Main findings.</b>")] + B([
    "The model learned from ten years of past hiring <i>decisions</i>. Those decisions are the label, and they already show a gap "
    f"(men hired {pct(tr_m)}, women {pct(tr_w)}). A model that copies past decisions well will copy the gap too.",
    f"Deleting the gender column barely helps (disparate impact {base['DI']:.2f} → {blind['DI']:.2f}). Other features carry the same signal: 'List-A' "
    "colleges, career gaps, gendered words such as \"women's chess club\", hobbies and part-time history.",
    "Two common fairness definitions disagree with a third. Forcing equal shortlisting rates or equal chances for the qualified by moving "
    f"the women's cut-off drops women's precision to about {pct(eo_row['PPV'], 0)} against men's {pct(eo_row['PPV_M'], 0)}, so a shortlist no longer means the same thing for both groups.",
    f"Fairness and accuracy are not simply opposites. Fixing the data and the model raised accuracy against the skills test from {pct(base['ACC'])} to "
    f"{pct(rec['ACC'])} while passing every fairness test. Only moving the threshold alone trades accuracy for fairness.",
])
story += [P("<b>Recommendation.</b> Do not just delete the gender column, and do not set separate cut-offs by gender (legally risky in many "
            "places). Instead: (1) remove or mask proxy features, (2) retrain on skills-based labels with reweighing, (3) add an "
            "equal-opportunity constraint during training as a safety net, (4) never auto-reject: borderline and low scores go to human review, "
            "(5) publish a model card, notify candidates, monitor the metrics monthly and commission an independent audit every year.")]
story += callout("<b>Scope and honesty note.</b> No dataset was supplied, so we <b>simulated</b> one from stated assumptions (§2) and trained real "
                 "models on it (logistic regression in scikit-learn; fairness constraint from fairlearn). Every number in this report comes from those "
                 "models. The accompanying notebook and Streamlit app reproduce them. We describe what the numbers <i>show</i>, and where a cause is "
                 "suggested we say what test supports it. The method, not the exact figures, is the result.",
                 PALE_C, CORAL)
story.append(PageBreak())

# ======================================================== 1. Problem understanding
story.append(P("1. Problem understanding", h1))
story += [P("The platform scores incoming resumes and shortlists the top ones for interview. The score comes from a supervised "
            f"model trained on {n(N_TRAIN)} past applications for technical roles from the last ten years. The label for each one is "
            "\"was this person hired?\" Recruiters have noticed that far fewer women reach the shortlist. The company must answer four questions:")]
story.append(table([["Question", "What we must produce", "Section"],
                    ["<b>Data</b>: is the training data biased?", "Analysis of historical bias, representation gaps and proxy variables", "§3"],
                    ["<b>Model</b>: how does bias get in?", "How bias enters through data, labels and the model; why removing 'gender' is not enough", "§4"],
                    ["<b>Evaluation</b>: how unfair is it, and by which measure?", "Group-wise rates and errors; demographic parity versus equal opportunity; trade-off with accuracy", "§5"],
                    ["<b>Decision</b>: what should change?", "Mitigation options with trade-offs; governance, transparency and human oversight", "§6–7"]],
                   [52 * mm, 104 * mm, 18 * mm]))
story += [Spacer(1, 6), P("<b>Why it matters.</b> The decision is high-stakes for candidates because it decides who gets an interview. "
            "It is regulated: hiring AI is classed as <i>high-risk</i> under the EU AI Act, and US anti-discrimination law applies the "
            "'four-fifths' rule of thumb. It also matters to the company, since a biased screen loses qualified talent. A similar "
            "resume tool at a large technology company was widely reported in 2018 to have been scrapped after it penalised the word "
            "\"women's\", which shows this is a real, known risk.")]

# ======================================================== 2. Assumptions
story.append(P("2. Assumptions and set-up", h1))
story.append(P("Since no data was supplied, we simulated one (<font face='Courier'>src/simulate.py</font>, fixed random seed). "
               "These are the assumptions, and the counts the simulation produced:"))
story.append(table([["#", "Assumption", "Value", "Why this is reasonable"],
                    ["A1", "Training data: past applications, technical roles, 10 years", f"{n(N_TRAIN)} ({n(TRAIN['Men']['applicants'])} men · {n(TRAIN['Women']['applicants'])} women)", "Women are a minority of tech applicants in most markets"],
                    ["A2", "Historical hires (the training label)", f"Men {n(TRAIN['Men']['hired'])} ({pct(tr_m)}) · Women {n(TRAIN['Women']['hired'])} ({pct(tr_w)})", "A gap in past decisions is what the case describes"],
                    ["A3", "Past recruiters' decisions = perceived skill + proxy habits", "List-A college +, sports captain +, career gap −, part-time −, gendered words −", "This is how historical bias gets into the label"],
                    ["A4", "Audit set of recent applicants", f"{n(N_AUDIT)} ({n(nm)} men · {n(nw)} women)", "Large enough for stable group rates"],
                    ["A5", "Independent 'qualified' label from a structured, job-related skills test", f"Men {n(qm)} ({pct(q_rate_m)}) · Women {n(qw)} ({pct(q_rate_w)})", "A label less tied to past human bias. Rates set slightly unequal on purpose to test robustness"],
                    ["A6", "Shortlist = top 22% by model score (one cut-off for all)", f"About {n(int(N_AUDIT * SHORTLIST_RATE))} of {n(N_AUDIT)} shortlisted", "Interview capacity is fixed in practice"],
                    ["A7", "Model: logistic regression; fairness constraint: fairlearn", "Standardised features, 5 variants", "Interpretable weights; widely used"],
                    ["A8", "Gender recorded only for auditing, by self-declaration", "Binary groups used for simplicity", "Non-binary candidates must be covered in the real audit (§8)"]],
                   [9 * mm, 58 * mm, 50 * mm, 57 * mm]))

# ======================================================== 3. Data & feature analysis
story.append(P("3. Data and feature analysis: where the bias sits", h1))
story.append(P("3.1 Historical bias and representation gaps", h2))
story += img("history.png", 118, "Figure 1. Training data: who applied, and how often each group was hired in the past.")
story += [P(f"<b>Representation gap.</b> Women make up 18% of the applicants but only <b>{pct(women_share_hires)}</b> of the "
            f"positive (hired) examples, so the model sees about {TRAIN['Men']['hired'] / TRAIN['Women']['hired']:.1f} hired men for every hired woman. "
            "With so few examples, the patterns that predict success for women are learned less well.")]
story += [P(f"<b>Historical (label) bias.</b> The label is a past human decision, not job performance. Past hire rates were {pct(tr_m)} for men and "
            f"{pct(tr_w)} for women, a ratio of {tr_w / tr_m:.2f}. Skills-test pass rates are much closer ({pct(q_rate_m)} vs {pct(q_rate_w)}, a ratio of "
            f"{q_rate_w / q_rate_m:.2f}). The gap in the label is bigger than the gap in ability. That alone does not prove past recruiters were biased, but "
            "combined with the audit in §5 it is strong evidence that the label rewards something beyond skill.")]
story.append(P("3.2 Proxy variables", h2))
story.append(P("A <b>proxy</b> is a feature that is not gender but is strongly linked to gender. We flagged a feature when its rate differs a lot "
               "between groups <i>and</i> it is weakly linked to the skills test (r = correlation with passing):"))
rows = [["Feature found in resumes", "Men", "Women", "Link to job skill", "Action"]]
for f, m, w, link, act in PROXIES:
    unit = " yrs" if "continuous" in f else "%"
    rows.append([f, f"{m}{unit}", f"{w}{unit}", link, act])
story.append(table(rows, [62 * mm, 15 * mm, 15 * mm, 40 * mm, 42 * mm]))
story += [Spacer(1, 5), P(f"<b>Leakage test.</b> We trained a model to predict gender from the 'gender-blind' features. It reached an "
            f"<b>AUC of {PROXY_TEST_AUC}</b> (0.5 = random guessing, 1.0 = perfect). So gender can still be read from the resume after the column is deleted. "
            f"<b>Counterfactual test:</b> removing only the gendered words from the {N_WORDS_WOMEN} affected women's resumes raised their score "
            f"(+{COUNTERFACTUAL_SHIFT:.3f} on average) and flipped <b>{COUNTERFACTUAL_FLIP}%</b> of them from rejected to shortlisted.")]

story.append(P("3.3 Worked example: why removing the gender column is not enough", h2))
story.append(table([["", "Candidate A", "Candidate B"],
                    ["Coding assessment", "78 / 100", "79 / 100"],
                    ["Experience · projects · certifications", "5 years · 6 · 2", "5 years (incl. a career break) · 6 · 2"],
                    ["College", "List-A college", "Other accredited college"],
                    ["Extras on resume", "Football team captain", "Women's coding society lead"],
                    ["Gender column", "removed", "removed"],
                    [f"Gender-removed model (cut-off {CAND['threshold']:.3f})", f"<b>{cand_a:.3f} → shortlisted</b> (top {100 - CAND['pct'][0] * 100:.0f}%)",
                     f"<b>{cand_b:.3f} → rejected</b> (top {100 - CAND['pct'][1] * 100:.0f}%)"],
                    ["Recommended model", f"{cand_ra:.3f} → shortlisted", f"{cand_rb:.3f} → shortlisted"]],
                   [50 * mm, 55 * mm, 69 * mm], hl_rows=(6,), hl=PALE_C))
story += [Spacer(1, 4), P(f"The model never saw 'gender', yet B, whose skills are slightly <i>stronger</i>, scores {cand_a / cand_b:.0f}× lower than A. "
            "The career gap, non-List-A college and \"women's\" keyword each carry negative weight learned from past decisions. "
            "This is <b>fairness through unawareness</b>, and it fails whenever proxies exist. Removing the column also takes away "
            "the information we need to <i>measure</i> the bias, so we keep self-declared gender in a separate, access-controlled audit "
            "table and never give it to the model as an input.")]

# ======================================================== 4. Model reasoning
story.append(P("4. Model reasoning: how bias enters, and what to do about it", h1))
story += img("pipeline.png", 174, "Figure 2. Five points where bias enters the screening pipeline, plus the feedback loop that makes it worse over time.")
story.append(table([["Stage", "How bias enters", "Evidence in this audit"],
                    ["Data (who is in it)", f"Women are 18% of applicants and {pct(women_share_hires)} of positives, so the model has less to learn from", "§3.1"],
                    ["Label (what 'good' means)", "'Was hired' copies past judgements, including any bias in them", f"Qualified women shortlisted at {pct(bw['TPR'], 0)} vs {pct(bm['TPR'], 0)} for men"],
                    ["Features", "Proxies carry gender even without the gender column", f"Leakage AUC {PROXY_TEST_AUC}; counterfactual flips {COUNTERFACTUAL_FLIP}%"],
                    ["Model / objective", "Minimising overall error lets errors pile up on the minority as one type of error", f"Same accuracy ({pct(bm['ACC'])} vs {pct(bw['ACC'])}) hides FNR {pct(bm['FNR'], 0)} vs {pct(bw['FNR'], 0)}"],
                    ["Threshold", "One cut-off on scores that are biased against women", f"Women's FPR only {pct(bw['FPR'])} vs {pct(bm['FPR'])}: a higher bar"],
                    ["Feedback loop", "Fewer women hired now means fewer positive examples next year", "Risk of a gap that grows over retraining cycles"]],
                   [32 * mm, 82 * mm, 60 * mm]))
story.append(P("4.1 Mitigation options and trade-offs", h2))
story.append(table([["Level", "Option", "What it does", "Pros", "Cons / risks"],
                    ["Data", "Relabel with skills-test outcomes", "Train on 'passed a job-related test' instead of 'was hired'", "Removes label bias at its source", "Test must itself be validated for fairness; costs money"],
                    ["Data", "Reweighing", f"Gives under-represented group-label pairs more weight (qualified women × {RW[('Women', 1)]:.2f})", "Simple, keeps all data, easy to explain", "Does not fix proxies; big weights can add noise"],
                    ["Data", "Remove or mask proxies", "Drop gaps, hobbies, gendered words; replace college with skills evidence", "Fixes the leakage directly", "Some proxies are partly job-related; leakage never reaches zero"],
                    ["Model", "Fairness-constrained training", "Penalise the TPR gap during training (equal-opportunity constraint)", "One model and one cut-off; legally cleaner", "Small accuracy cost; needs the audit attribute while training"],
                    ["Threshold", "Separate cut-offs by gender", "Lower the women's threshold until the TPRs match", "Quick and very effective on paper", "Explicit group-based treatment; US law forbids changing cut-offs by sex (Civil Rights Act 1991)"],
                    ["Human", "Review band + never auto-reject", "Borderline and low scores go to a trained reviewer", "Catches model errors; meets oversight duties", "Reviewer cost; reviewers can be biased too, so use structured rubrics"]],
                   [19 * mm, 31 * mm, 43 * mm, 37 * mm, 44 * mm]))
story += [Spacer(1, 5), P("<b>Hand-worked reweighing.</b> Weight = P(group) × P(label) ÷ P(group, label). For qualified women: "
            f"{P_W:.3f} × {P_Q:.3f} ÷ {P_WQ:.4f} = <b>{RW[('Women', 1)]:.2f}</b>. For qualified men: {1 - P_W:.3f} × {P_Q:.3f} ÷ {P_MQ:.4f} = "
            f"<b>{RW[('Men', 1)]:.2f}</b>. Each qualified woman counts about {RW[('Women', 1)] / RW[('Men', 1)]:.2f} times as much as each qualified man, "
            "so gender and the label become statistically independent in the weighted training data.")]
story.append(P("4.2 Which change actually closes the gap? (step-by-step test)", h2))
story.append(P(f"We added one change at a time, retrained, and re-measured the women's TPR (men's stays at about {pct(bm['TPR'], 0)}). "
               "This shows how much of the gap is <i>linked</i> to each source. It is evidence for a cause, not proof of one, but stronger than guessing:"))
lrows = [["Step", "Change added", "Women's TPR", "Gap to men", "Gap closed by this step"]]
prev = None
for i, L in enumerate(LADDER):
    closed = "—" if prev is None else (pp1(prev - L["EO"]) if prev - L["EO"] > 0.005 else "≈ 0 (within noise)")
    lrows.append([str(i), L["name"].replace("+ ", "+ "), pct(L["TPR W"]), pp1(L["EO"]), closed])
    prev = L["EO"]
story.append(table(lrows, [12 * mm, 70 * mm, 28 * mm, 28 * mm, 36 * mm], hl_rows=(3,)))
story += [Spacer(1, 4), P("In this simulation, <b>removing proxies</b> closes most of the gap: proxies were the main channel for bias. The later steps "
            "change little here, but we keep them. Skills-test labels stop the next retrain from re-learning old habits, and the constraint guarantees the "
            "gap stays bounded if the data drifts.")]

# ======================================================== 5. Evaluation
story.append(P("5. Evaluation: measuring fairness by group", h1))
story.append(P("5.1 Shortlisting and error rates by group (baseline model)", h2))
grp = [["Metric (audit set, top-22% cut-off)", f"Men (n = {n(nm)})", f"Women (n = {n(nw)})", "Gap", "What it means"],
       ["Qualified (passed skills test)", f"{n(qm)} ({pct(q_rate_m, 0)})", f"{n(qw)} ({pct(q_rate_w, 0)})", pp(q_rate_m - q_rate_w), "Base rates differ a little"],
       ["Shortlisted", n(bm['shortlisted']), n(bw['shortlisted']), "—", ""],
       ["<b>Shortlist rate</b>", f"<b>{pct(bm['SR'])}</b>", f"<b>{pct(bw['SR'])}</b>", pp1(base["DP_gap"]), "Demographic-parity gap"],
       ["True-positive rate (qualified → shortlisted)", pct(bm["TPR"]), pct(bw["TPR"]), pp1(base["EO_gap"]), "Equal-opportunity gap"],
       ["False-negative rate (qualified → rejected)", pct(bm["FNR"]), pct(bw["FNR"]), pp1(-base["EO_gap"]), "Qualified women rejected far more often"],
       ["False-positive rate (unqualified → shortlisted)", pct(bm["FPR"]), pct(bw["FPR"]), pp1(base["FPR_gap"]), "Model is stricter with women"],
       ["Precision (shortlisted who are qualified)", pct(bm["PPV"]), pct(bw["PPV"]), pp1(base["PPV_gap"]), "Shortlisted women are <i>more</i> often qualified"],
       ["Accuracy", pct(bm["ACC"]), pct(bw["ACC"]), pp1(bm["ACC"] - bw["ACC"]), "Equal accuracy hides unequal error types"],
       ["Confusion counts TP / FP / FN / TN", f"{n(bm['TP'])} / {bm['FP']} / {n(bm['FN'])} / {n(bm['TN'])}",
        f"{bw['TP']} / {bw['FP']} / {bw['FN']} / {n(bw['TN'])}", "", "Basis for every rate above"]]
story.append(table(grp, [55 * mm, 26 * mm, 26 * mm, 16 * mm, 51 * mm], hl_rows=(3, 4)))
story += [Spacer(1, 4)] + img("baseline_groups.png", 112, f"Figure 3. Baseline group rates. The main problem is the {pct(bw['FNR'], 0)} false-negative rate for qualified women.")
story += [P(f"<b>Interpretation.</b> {n(bw['FN'])} of {qw} qualified women are rejected ({pct(bw['FNR'], 0)}), compared with {n(bm['FN'])} of {n(qm)} "
            f"qualified men ({pct(bm['FNR'], 0)}). Women's precision is <i>higher</i> ({pct(bw['PPV'], 0)} vs {pct(bm['PPV'], 0)}) and their false-positive rate "
            f"lower ({pct(bw['FPR'])} vs {pct(bm['FPR'])}): the women who get through are, if anything, stronger than the men. The model holds women to a "
            "<b>higher bar</b>. Overall accuracy is almost identical for both groups, which is exactly why accuracy alone cannot detect this bias.")]

story.append(P("5.2 Two fairness definitions, worked by hand", h2))
story.append(table([["Definition", "Plain-English meaning", "Formula", "Baseline", "Verdict"],
                    ["<b>Demographic parity</b> (and the four-fifths rule)", "Each group is shortlisted at a similar rate, whatever its qualifications",
                     "SR<sub>W</sub> ÷ SR<sub>M</sub> ≥ 0.80", f"{bw['shortlisted']}/{n(nw)} ÷ {n(bm['shortlisted'])}/{n(nm)} = {bw['SR']:.3f} ÷ {bm['SR']:.3f} = <b>{base['DI']:.2f}</b>", fail(base['DI'] >= 0.8)],
                    ["<b>Equal opportunity</b>", "Qualified people have the same chance of being shortlisted, whatever their group",
                     "|TPR<sub>M</sub> − TPR<sub>W</sub>| ≤ 5 pp", f"{n(bm['TP'])}/{n(qm)} − {bw['TP']}/{qw} = {bm['TPR']:.3f} − {bw['TPR']:.3f} = <b>{pp1(base['EO_gap'])}</b>", fail(abs(base['EO_gap']) <= 0.05)],
                    ["Equalised odds (stricter)", "Equal TPR <i>and</i> equal FPR", "both gaps ≤ 5 pp", f"TPR {pp1(base['EO_gap'])}, FPR {pp1(base['FPR_gap'])}", fail(False)],
                    ["Predictive parity", "A shortlist means the same thing for both groups", "|PPV<sub>M</sub> − PPV<sub>W</sub>| ≤ 10 pp", f"{pct(bm['PPV'], 0)} vs {pct(bw['PPV'], 0)} = {pp1(abs(base['PPV_gap']))}", fail(abs(base['PPV_gap']) <= 0.10)]],
                   [33 * mm, 50 * mm, 30 * mm, 45 * mm, 16 * mm]))

story.append(P("5.3 The definitions conflict with each other", h2))
story += [P("Suppose we take the gender-removed model and lower only the women's cut-off (for illustration only; see §4.1). Watch precision:")]
rows = [["Women's cut-off", "Women shortlisted (TP / FP)", "Shortlist rate", "DI ratio", "Women's TPR", "Women's precision", "Accuracy (skills label)", "Agreement with past decisions"]]
tags = {"baseline": " (baseline)", "eo": " <b>EO met</b>", "dp": " <b>DP met</b>", "over": " (over)"}
for r in sw:
    rows.append([f"{r['t']:.3f}{tags.get(r['label'], '')}", f"{r['shortlisted']} ({r['TP']} / {r['FP']})", pct(r["SR"], 0), f"{r['DI']:.2f}",
                 pct(r["TPR"], 0), pct(r["PPV"], 0), pct(r["ACC"]), pct(r["HIST"])])
story.append(table(rows, [24 * mm, 26 * mm, 18 * mm, 15 * mm, 18 * mm, 21 * mm, 25 * mm, 27 * mm], hl_rows=(3, 4)))
story += [Spacer(1, 5)] + B([
    f"<b>At the equal-opportunity point ({eo_row['t']:.3f})</b>, the TPRs match ({pct(eo_row['TPR'], 0)} vs men's {pct(eo_row['TPR_M'], 0)}) and the DI ratio is "
    f"{eo_row['DI']:.2f}. But women's precision falls to <b>{pct(eo_row['PPV'], 0)}</b> against men's {pct(eo_row['PPV_M'], 0)}, so predictive parity breaks.",
    f"<b>At the demographic-parity point ({dp_row['t']:.3f})</b>, shortlist rates match (DI {dp_row['DI']:.2f}), the TPR gap is {pp1(dp_row['EO'])}, and precision is still "
    f"{pct(dp_row['PPV'], 0)} vs {pct(dp_row['PPV_M'], 0)}. Here the two points almost coincide. With bigger base-rate differences they move further apart.",
    "This is the known <b>impossibility result</b>: when base rates differ, an imperfect model cannot meet demographic parity, equal opportunity and "
    "predictive parity all at once. The company has to <b>choose</b>, and explain why (§6.1).",
])
story.append(P("5.4 The trade-off between fairness and accuracy", h2))
story += img("tradeoff.png", 125, "Figure 4. The answer depends on which label we call 'truth'.")
story += [P(f"Judged against <b>past decisions</b> (grey line), every step towards fairness looks like lost accuracy ({pct(base_row['HIST'])} → "
            f"{pct(eo_row['HIST'])} at EO → {pct(over_row['HIST'])} when over-corrected). That is expected, because the model is being asked to <i>stop</i> copying "
            f"those decisions. Judged against the <b>skills test</b> (teal line), moving the threshold costs very little ({pct(base_row['ACC'])} → "
            f"{pct(eo_row['ACC'])} at EO) until we over-correct ({pct(over_row['ACC'])}, where half the women shortlisted are unqualified). The real cost of "
            f"threshold-moving is precision, not accuracy. <b>Fixing the model itself is better:</b> the recommended package reaches the same fairness with one "
            f"cut-off and <i>raises</i> accuracy to {pct(rec['ACC'])}.")]
story.append(P("5.5 Statistical caution", h2))
story.append(P(f"With {qw} qualified women, the women's TPR under the recommended model has a standard error of √({rw['TPR']:.3f} × {1 - rw['TPR']:.3f} ÷ {qw}) ≈ "
               f"{se_w:.3f}, so a 95% interval of about <b>±{ci_w * 100:.1f} pp</b> (±{ci_m * 100:.1f} pp for men). The baseline gap of {pp1(base['EO_gap'])} is clearly real. "
               f"The post-fix gap of {pp1(rec['EO_gap'])} meets the 5 pp target, but its own interval (±{ci_gap * 100:.1f} pp) overlaps the limit. "
               "So the result is promising but not settled, and monthly monitoring with pooled data is required."))

# ======================================================== 5.6 acceptance + 6 recommendation
story.append(P("5.6 Evaluation plan and acceptance criteria", h2))
story.append(table([["Metric (per group, on a fresh skills-labelled audit set)", "Acceptance threshold", "Why this choice", "Why not the alternative"],
                    ["Disparate-impact ratio", "≥ 0.80 (aim ≥ 0.90)", "Widely used regulatory rule of thumb; easy for HR to read", "Exact parity (1.00) would ignore real base-rate differences"],
                    ["<b>Equal-opportunity gap (primary)</b>", "≤ 5 pp", "Fair to the individual: qualified people get the same chance", "Equalised odds is stricter and costs more accuracy for a small FPR benefit"],
                    ["FPR gap", "≤ 3 pp", "Stops either group being held to a different bar", "—"],
                    ["Precision gap", "≤ 10 pp", "A shortlist should mean the same thing for both groups", "Requiring exact equality conflicts with EO (§5.3)"],
                    ["Overall accuracy (skills label)", "No more than 1 pp below baseline", "Protects business value", "Accuracy against past decisions just rewards copying old bias"],
                    ["Counterfactual flip rate", "≤ 1%", "Tests directly whether gendered words change outcomes", "—"],
                    ["Sample size", f"≥ 400 qualified per group (this audit: {qw} women)", "Gives about ±4.5 pp confidence", "Smaller samples give fragile conclusions"],
                    ["Intersectional slices", "Same thresholds where n allows", "Gender × age, region, disability can hide gaps", "Single-axis checks miss subgroup harm"]],
                   [46 * mm, 32 * mm, 50 * mm, 46 * mm], hl_rows=(2,)))

story.append(P("6. Recommendation", h1))
story += img("compare.png", 160, "Figure 5. Baseline vs 'delete the gender column' vs the recommended package, on the acceptance criteria.")
story.append(table([["", "Baseline", "Gender removed only", "Recommended package"],
                    ["Shortlist rate M / W", f"{pct(bm['SR'])} / {pct(bw['SR'])}", f"{pct(lm['SR'])} / {pct(lw['SR'])}", f"{pct(rm['SR'])} / {pct(rw['SR'])}"],
                    ["TPR M / W", f"{pct(bm['TPR'], 0)} / {pct(bw['TPR'], 0)}", f"{pct(lm['TPR'], 0)} / {pct(lw['TPR'], 0)}", f"{pct(rm['TPR'], 0)} / {pct(rw['TPR'], 0)}"],
                    ["FPR M / W", f"{pct(bm['FPR'])} / {pct(bw['FPR'])}", f"{pct(lm['FPR'])} / {pct(lw['FPR'])}", f"{pct(rm['FPR'])} / {pct(rw['FPR'])}"],
                    ["Precision M / W", f"{pct(bm['PPV'], 0)} / {pct(bw['PPV'], 0)}", f"{pct(lm['PPV'], 0)} / {pct(lw['PPV'], 0)}", f"{pct(rm['PPV'], 0)} / {pct(rw['PPV'], 0)}"],
                    ["DI ratio · EO gap", f"{base['DI']:.2f} · {pp1(base['EO_gap'])}", f"{blind['DI']:.2f} · {pp1(blind['EO_gap'])}", f"<b>{rec['DI']:.2f} · {pp1(rec['EO_gap'])}</b>"],
                    ["Overall accuracy (skills label)", pct(base["ACC"]), pct(blind["ACC"]), f"<b>{pct(rec['ACC'])}</b>"],
                    ["Agreement with past decisions", pct(base["HIST"]), pct(blind["HIST"]), pct(rec["HIST"])],
                    ["Meets all acceptance criteria?", "No", "No", "<b>Yes</b> (monitor: see §5.5)"]],
                   [52 * mm, 36 * mm, 40 * mm, 46 * mm]))

story.append(P("6.1 Decision justification: why this choice, and why not the alternatives?", h2))
story.append(table([["Decision", "Our choice", "Why this choice?", "Why not the alternatives?"],
                    ["Data", "Proxy removal + skills-test labels + reweighing", "Tackles leakage and label bias at the source; proxy removal alone closed most of the gap (§4.2)", "Collecting more data alone keeps the biased label; synthetic resumes are hard to make realistic"],
                    ["Model", "Logistic regression with an equal-opportunity constraint", "One score and one cut-off for everyone; interpretable weights; accuracy rose", "Adversarial debiasing or deep models are harder to explain and audit"],
                    ["Metric", "Equal opportunity as primary, DI ≥ 0.8 as guard-rail", "Hiring should give equally qualified people equal chances; DI matches the legal test",
                     f"Forcing exact parity via cut-offs drops women's precision to {pct(dp_row['PPV'], 0)} (§5.3)"],
                    ["Threshold", "Single cut-off (top 22%) + human review band (next 13%)", "No explicit group-based treatment; humans look at borderline cases", "Gender-specific cut-offs work on paper but are illegal in the US and risky elsewhere"],
                    ["Human oversight", "Never auto-reject; structured reviewer rubric", "Keeps a human accountable for every rejection; meets EU AI Act and GDPR Art. 22 duties", "Full automation is fast but unaccountable; fully manual screening brings back human bias"]],
                   [20 * mm, 40 * mm, 58 * mm, 56 * mm]))

# ======================================================== 7. Decision & risk plan
story.append(P("7. Decision and risk plan: governance and human oversight", h1))
story += img("governance.png", 172, "Figure 6. Proposed screening flow. The model sorts candidates into bands; it never makes the final rejection.")
story.append(P("7.1 Legal and ethical governance", h2))
story += B([
    "<b>Laws to check (confirm with legal counsel for each country):</b> EU AI Act (hiring AI = high-risk: risk management, data governance, logging, "
    "human oversight, transparency); GDPR Art. 22 (right not to face a solely automated decision); US EEOC four-fifths rule and the Civil Rights Act 1991 "
    "ban on adjusting scores by sex; NYC Local Law 144 (annual independent bias audit plus candidate notice); India's DPDP Act 2023 (consent and purpose "
    "limits for personal data, including the gender field used for auditing).",
    "<b>Roles:</b> a model owner (accountable), an independent fairness reviewer (can block release), HR process owner, legal/DPO sign-off, and an "
    "ethics board that meets quarterly.",
    "<b>Transparency:</b> publish a model card (purpose, data, metrics by group, limits); tell candidates AI is used and how to ask for human review; "
    "give rejected candidates a short reason; log the score, band, reviewer and final decision for every application.",
])
story.append(P("7.2 Risk register", h2))
story.append(table([["Risk", "Likelihood", "Impact", "Mitigation", "Owner"],
                    ["Bias comes back after retraining (feedback loop)", "Medium", "High", "Monthly dashboard; retrain only on skills labels; release gate on acceptance criteria", "Model owner"],
                    ["The skills test is itself biased", "Medium", "High", "Validate the test by group (pass rates, item analysis); review test content with diverse panel", "HR + I/O psychologist"],
                    ["Reviewers rubber-stamp the model (automation bias)", "High", "Medium", "Blind reviewers to score in the review band; audit 5% of decisions; track reviewer overrides by group", "HR lead"],
                    ["Legal challenge or regulator inquiry", "Low–Med", "High", "Annual independent audit; documented choices (this report); no group-specific cut-offs", "Legal / DPO"],
                    ["Gender data misused or leaked", "Low", "High", "Stored separately, access-controlled, used only for audits, consent-based", "DPO"],
                    ["Small-sample false comfort", "High", "Medium", "Minimum n rule; confidence intervals on every dashboard metric", "Fairness reviewer"],
                    ["Other groups harmed (age, disability, region)", "Medium", "High", "Intersectional slices in every audit", "Fairness reviewer"]],
                   [44 * mm, 18 * mm, 15 * mm, 70 * mm, 27 * mm]))
story.append(P("7.3 Rollout and monitoring", h2))
story += B(["<b>Weeks 0–4:</b> collect real skills-test results (≥ 400 qualified women), retrain on real data, rerun every acceptance test.",
            "<b>Weeks 5–12:</b> shadow mode. The new model scores candidates but humans decide; compare outcomes by group.",
            "<b>Week 13+:</b> go live with the review band. Monthly fairness dashboard, quarterly internal review, annual external audit. Automatic "
            "roll-back if the DI ratio falls below 0.80 or the EO gap exceeds 5 pp for two months in a row."])

# ======================================================== 8. Limits
story.append(P("8. What we can and cannot claim", h1))
story.append(table([["We <b>can</b> say (supported)", "We <b>cannot</b> say (not supported)"],
                    [f"The model shortlists qualified women at {pct(bw['TPR'], 0)} vs {pct(bm['TPR'], 0)} for qualified men in the audit set",
                     "That any recruiter intended to discriminate"],
                    [f"Gender can be predicted from 'gender-blind' features (AUC {PROXY_TEST_AUC})", "That every proxy feature has no job relevance at all"],
                    ["Removing proxies is <i>linked</i> to closing most of the gap (step-by-step test)", "That these are the only causes; unmeasured factors may exist"],
                    ["The recommended package meets the acceptance criteria on this audit set", "That it will stay fair after deployment without monitoring"]],
                   [87 * mm, 87 * mm], zebra=True))
story += [Spacer(1, 6), P("<b>Limitations.</b> The data is simulated, so the results depend on the assumptions in §2, and real data must be used before any "
            "decision. Binary gender groups were used for simplicity; the real audit must include non-binary candidates and intersectional groups. "
            "The skills test is assumed valid and must be verified. The method, not the exact numbers, is the deliverable.")]
story += callout("<b>Final recommendation in one sentence:</b> keep the model as a <i>decision-support</i> tool, retrain it on skills-based labels "
                 "with proxies removed and an equal-opportunity constraint, route every borderline or low score to a trained human, and prove it "
                 "stays fair with monthly monitoring and an annual independent audit.")


def build():
    out = os.path.join(ROOT, "deliverables", "Solution_Report.pdf")
    doc = BaseDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                          bottomMargin=16 * mm, title="Hiring Model Fairness Audit — Solution Report",
                          author="B.Tech CSE · Machine Learning Fundamentals")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])
    doc.build(story)
    print("wrote", out)


if __name__ == "__main__":
    build()
