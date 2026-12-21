"""Charts and diagrams (PNG) used by both the report and the deck."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from data import summary, sweep_rows, full_sweep, TRAIN, VARIANTS

OUT = os.path.join(os.path.dirname(__file__), "..", "assets")
NAVY, TEAL, CORAL, GREY, LIGHT, AMBER = "#1F2A44", "#1A8C8C", "#E0645A", "#8A94A6", "#EEF2F6", "#E9A23B"
MEN, WOMEN = "#4A6FA5", "#D9822B"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#B8C0CC", "axes.labelcolor": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "axes.titleweight": "bold",
    "axes.titlecolor": NAVY, "axes.titlesize": 13,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bar_pair(ax, labels, men, women, fmt="{:.0f}%"):
    x = range(len(labels))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], men, w, color=MEN, label="Men")
    b2 = ax.bar([i + w / 2 for i in x], women, w, color=WOMEN, label="Women")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, fmt.format(b.get_height()),
                    ha="center", va="bottom", fontsize=10, color=NAVY)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.legend(frameon=False, loc="upper left", ncol=2)


def chart_baseline():
    gm = summary("Baseline (single threshold)")["gm"]
    m, w = gm["Men"], gm["Women"]
    keys = [("SR", "Shortlist\nrate"), ("TPR", "Qualified people\nshortlisted (TPR)"),
            ("FNR", "Qualified people\nrejected (FNR)"), ("PPV", "Shortlisted who\nare qualified")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bar_pair(ax, [k[1] for k in keys], [m[k] * 100 for k, _ in keys], [w[k] * 100 for k, _ in keys])
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("Baseline model on 10,000 audited applicants")
    save(fig, "baseline_groups.png")


def chart_history():
    rates = [TRAIN[g]["hired"] / TRAIN[g]["applicants"] * 100 for g in ("Men", "Women")]
    shares = [TRAIN[g]["applicants"] for g in ("Men", "Women")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.3))
    a1.pie(shares, labels=["Men 82%", "Women 18%"], colors=[MEN, WOMEN], startangle=90,
           wedgeprops={"width": 0.42, "edgecolor": "white"}, textprops={"color": NAVY})
    a1.set_title("Who applied (10 yrs, 50,000)")
    bars = a2.bar(["Men", "Women"], rates, color=[MEN, WOMEN], width=0.5)
    for b in bars:
        a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.1f}%",
                ha="center", color=NAVY)
    a2.set_ylim(0, 11)
    a2.set_title("Historical hire rate (the label)")
    save(fig, "history.png")


def chart_tradeoff():
    pts = full_sweep(60)
    rows = sweep_rows()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([p["TPR"] * 100 for p in pts], [p["ACC"] * 100 for p in pts], "-", color=TEAL, lw=2.6,
            label="Accuracy vs skills-test label")
    ax.plot([p["TPR"] * 100 for p in pts], [p["HIST"] * 100 for p in pts], "--", color=GREY, lw=2,
            label="Agreement with past decisions")
    notes = {"baseline": ("Baseline", (0, 10)), "eo": ("Equal opportunity\n≈ equal shortlist rates", (0, 12)),
             "over": ("Over-\ncorrected", (-6, 12))}
    for r in rows:
        if r["label"] in notes:
            txt, off = notes[r["label"]]
            ax.plot(r["TPR"] * 100, r["ACC"] * 100, "o", color=TEAL, ms=7)
            ax.annotate(txt, (r["TPR"] * 100, r["ACC"] * 100), textcoords="offset points", xytext=off,
                        ha="center", fontsize=9, color=NAVY)
    men_tpr = pts[0]["TPR_M"] * 100
    ax.axvline(men_tpr, color=MEN, ls=":", lw=1.4)
    ax.text(men_tpr + 0.6, 73.4, f"Men's TPR = {men_tpr:.0f}%", color=MEN, fontsize=9)
    ax.set_xlabel("Share of qualified women shortlisted (women's TPR, %)  — threshold lowered left → right")
    ax.set_ylabel("Overall %")
    ax.set_ylim(73, 82.5)
    ax.set_title("Fairness vs accuracy as the women's threshold is lowered")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, "tradeoff.png")


def chart_compare():
    names = ["Baseline", "Gender column\nremoved only", "Recommended\npackage"]
    vs = list(VARIANTS)
    s = [summary(v) for v in vs]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    specs = [("DI", "Disparate impact ratio\n(women SR ÷ men SR)", 0.8, "≥ 0.80 target", 1.0),
             ("EO_gap", "Equal-opportunity gap\n(men TPR − women TPR)", 0.05, "≤ 5 pp target", 0.4),
             ("ACC", "Overall accuracy\n(skills-test label)", summary(list(VARIANTS)[0])["ACC"] - 0.01, "≥ baseline − 1 pp", 1.0)]
    for ax, (k, title, line, lbl, top) in zip(axes, specs):
        vals = [x[k] for x in s]
        cols = [CORAL, CORAL, TEAL] if k != "ACC" else [GREY, GREY, TEAL]
        bars = ax.bar(names, vals, color=cols, width=0.6)
        for b, v in zip(bars, vals):
            txt = f"{v:.2f}" if k == "DI" else f"{v * 100:.0f} pp" if k == "EO_gap" else f"{v * 100:.1f}%"
            off = 0.002 if k == "ACC" else top * 0.02
            ax.text(b.get_x() + b.get_width() / 2, v + off, txt, ha="center", fontsize=9.5, color=NAVY)
        ax.axhline(line, color=NAVY, ls="--", lw=1)
        ax.text(-0.4, line + (0.002 if k == "ACC" else top * 0.015), lbl, ha="left", fontsize=8, color=NAVY)
        ax.set_ylim(0.8 if k == "ACC" else 0, 0.9 if k == "ACC" else top * 1.12)
        if k == "ACC":
            ax.set_ylim(0.75, 0.85)
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    save(fig, "compare.png")


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, fc, tc="white", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
            fontweight="bold", wrap=True)


def arrow(ax, p, q, color=NAVY, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, color=color, lw=1.6,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def diagram_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
    stages = [("Past society\n& pipeline", "Fewer women apply\n(18% of pool)"),
              ("Historical\ndecisions", "Label = 'was hired'\nnot 'could do the job'"),
              ("Resume\nfeatures", "Proxies: colleges,\ngaps, hobbies, words"),
              ("Model\ntraining", "Learns past patterns;\nfew women examples"),
              ("Threshold\n& shortlist", "One cut-off tuned\non majority group")]
    xs = [0.2, 2.35, 4.5, 6.65, 8.8]
    for i, ((t, sub), x) in enumerate(zip(stages, xs)):
        box(ax, x, 1.85, 1.75, 1.2, t, NAVY if i != 4 else CORAL, fs=10.5)
        ax.text(x + 0.875, 1.45, sub, ha="center", va="center", fontsize=8.8, color=NAVY)
        if i < 4:
            arrow(ax, (x + 1.78, 2.45), (xs[i + 1] - 0.03, 2.45))
    tags = ["Historical &\nrepresentation bias", "Label bias", "Proxy / measurement bias",
            "Learning bias", "Deployment bias"]
    for x, t in zip(xs, tags):
        ax.text(x + 0.875, 3.3, t, ha="center", fontsize=8.5, color=CORAL, fontweight="bold")
    arrow(ax, (9.8, 0.85), (1.2, 0.85), color=AMBER, ls="--", rad=0.0)
    ax.text(5.5, 0.45, "Feedback loop: fewer women hired today → even fewer positive examples in tomorrow's training data",
            ha="center", fontsize=9, color=AMBER, fontweight="bold")
    save(fig, "pipeline.png")


def diagram_governance():
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.0); ax.axis("off")
    box(ax, 0.1, 1.5, 1.7, 1.0, "Application\n(anonymised)", NAVY)
    box(ax, 2.3, 1.5, 1.8, 1.0, "Fairness-\nconstrained\nmodel score", TEAL)
    box(ax, 4.7, 2.85, 2.2, 0.9, "High score →\nshortlist", "#2E7D5B")
    box(ax, 4.7, 1.55, 2.2, 0.9, "Middle band →\nhuman review", AMBER)
    box(ax, 4.7, 0.25, 2.2, 0.9, "Low score →\nsecond human look\n(never auto-reject)", CORAL, fs=9)
    box(ax, 7.6, 1.5, 1.6, 1.0, "Structured\ninterview", NAVY)
    box(ax, 9.5, 1.5, 1.4, 1.0, "Decision\n+ reason\nlogged", NAVY, fs=9)
    arrow(ax, (1.82, 2.0), (2.28, 2.0))
    for y in (3.3, 2.0, 0.7):
        arrow(ax, (4.12, 2.0), (4.68, y))
        arrow(ax, (6.92, y), (7.58, 2.0))
    arrow(ax, (9.22, 2.0), (9.48, 2.0))
    ax.text(5.5, 3.92, "Monthly fairness dashboard · quarterly independent audit · candidate notice & right to request human review",
            ha="center", fontsize=9, color=NAVY, style="italic")
    save(fig, "governance.png")


if __name__ == "__main__":
    chart_baseline(); chart_history(); chart_tradeoff(); chart_compare()
    diagram_pipeline(); diagram_governance()
    print(sorted(os.listdir(OUT)))
