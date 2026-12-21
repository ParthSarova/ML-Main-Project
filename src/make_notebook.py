"""Generates and executes notebooks/Hiring_Fairness_Audit.ipynb."""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "notebooks", "Hiring_Fairness_Audit.ipynb")

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Hiring Model Fairness Audit (Case Study 56)
**Machine Learning Fundamentals · Semester III**

This notebook builds the resume-screening model described in the case study, audits it for gender bias, and tests the mitigations recommended in the Solution Report.

**No dataset was supplied**, so we **simulate** one (`src/simulate.py`). Every assumption is a named constant there:
* 50,000 past applications for technical roles (18% women): the **training data**
* the training label `hired` = what past recruiters decided (partly influenced by proxies)
* an independent, job-related **skills test** → `qualified`, used as the fairer yardstick
* 10,000 recent applicants form the **audit set**

| Step | What we do |
|---|---|
| 1 | Explore the data: historical bias, representation, proxies |
| 2 | Train the baseline model on past decisions |
| 3 | Audit it: shortlist and error rates by group, demographic parity, equal opportunity |
| 4 | Show why removing `gender` is not enough (leakage + counterfactual tests) |
| 5 | Apply mitigations one at a time and measure each |
| 6 | Fairness vs accuracy trade-off, and the conflict between the definitions |
| 7 | Check acceptance criteria, then conclude |
""")

code("""
import sys, os, warnings
sys.path.insert(0, os.path.abspath("../src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from simulate import make_datasets, FEATURES_ALL, PROXY_FEATURES, SKILL_FEATURES, PROXY_RATES
from fairness import group_table, fairness_summary, reweighing_weights, check_criteria
pd.options.display.float_format = "{:.3f}".format
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
MEN, WOMEN = "#4A6FA5", "#D9822B"
""")

md("## 1. Explore the data")
code("""
train, audit = make_datasets(seed=42)
print("training rows:", len(train), "| audit rows:", len(audit))
train.head()
""")
md("### 1.1 Historical bias and representation")
code("""
hist = train.groupby("gender").agg(applicants=("hired", "size"), hire_rate=("hired", "mean"),
                                   qualified_rate=("qualified", "mean"))
hist["share_of_applicants"] = hist["applicants"] / len(train)
hist["share_of_hires"] = train[train.hired == 1].gender.value_counts(normalize=True)
display(hist)
print(f"Historical ratio of hire rates (women ÷ men): {hist.loc['Women','hire_rate'] / hist.loc['Men','hire_rate']:.2f}")
print(f"Ratio of skills-test pass rates (women ÷ men): {hist.loc['Women','qualified_rate'] / hist.loc['Men','qualified_rate']:.2f}")
""")
md("""
**Reading:** women are 18% of applicants but only about 11% of past hires. The skills-test pass rates are much closer together than the hire rates. So the gap in the **label** (`hired`) is bigger than the gap in **ability** (`qualified`), which is the first sign of label bias.
""")
md("### 1.2 Proxy features")
code("""
proxy = train.groupby("gender")[list(PROXY_RATES) + ["continuous_experience", "years_experience"]].mean().T
proxy["women ÷ men"] = proxy["Women"] / proxy["Men"]
# link to the job: correlation with the skills test, and with gender
proxy["corr with gender"] = [train[f].corr(train.is_woman) for f in proxy.index]
proxy["corr with qualified"] = [train[f].corr(train.qualified) for f in proxy.index]
proxy.round(3)
""")
code("""
fig, ax = plt.subplots(figsize=(8, 3.2))
p = proxy.loc[list(PROXY_RATES), ["Men", "Women"]] * 100
p.plot.barh(ax=ax, color=[MEN, WOMEN]); ax.set_xlabel("% of resumes"); ax.set_title("Proxy features by group")
plt.tight_layout(); plt.show()
""")
md("""
Career gaps, gendered words ("women's chess club") and part-time roles are far more common on women's resumes. List-A colleges and sports captaincy are more common on men's. All of them are strongly linked to gender but only weakly to the skills test. That makes them **proxies**: features that carry gender into the model without being gender.
""")

md("## 2. Train the baseline model (what the company built)")
code("""
def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

SHORTLIST_RATE = 0.22          # interview capacity: top 22% of applicants, same cut-off for everyone

def evaluate(model, features, name):
    s = model.predict_proba(audit[features])[:, 1]
    thr = np.quantile(s, 1 - SHORTLIST_RATE)
    pred = (s >= thr).astype(int)
    summ = fairness_summary(audit["qualified"], pred, audit["gender"])
    summ["Agreement with past decisions"] = (pred == audit["hired"]).mean()
    return {"name": name, "scores": s, "threshold": thr, "pred": pred, "summary": summ}

baseline = lr().fit(train[FEATURES_ALL], train["hired"])
res = {"baseline": evaluate(baseline, FEATURES_ALL, "0 · Baseline")}
print("Features used:", FEATURES_ALL)
""")
code("""
coefs = pd.Series(baseline.named_steps["logisticregression"].coef_[0], index=FEATURES_ALL).sort_values()
fig, ax = plt.subplots(figsize=(7, 4))
coefs.plot.barh(ax=ax, color=["#E0645A" if f in PROXY_FEATURES + ["is_woman"] else "#1A8C8C" for f in coefs.index])
ax.axvline(0, color="k", lw=0.8); ax.set_title("Baseline model weights (standardised)  ·  red = gender or proxy")
plt.tight_layout(); plt.show()
""")
md("The model has learned large weights on proxies (List-A college +, career gap −, gendered words −), because past recruiters rewarded or punished them. The model copies the past.")

md("## 3. Audit the baseline: rates and errors by group")
code("""
t = group_table(audit["qualified"], res["baseline"]["pred"], audit["gender"])
t
""")
code("""
s = res["baseline"]["summary"]
m, w = t["Men"], t["Women"]
print("DEMOGRAPHIC PARITY  (are both groups shortlisted at similar rates?)")
print(f"  shortlist rate women ÷ men = {w['Shortlist rate']:.3f} ÷ {m['Shortlist rate']:.3f} = {s['DI ratio']:.2f}   (four-fifths rule needs ≥ 0.80)")
print("EQUAL OPPORTUNITY   (do QUALIFIED people get the same chance?)")
print(f"  TPR men − TPR women = {m['TPR']:.3f} − {w['TPR']:.3f} = {s['EO gap']*100:.1f} pp   (target ≤ 5 pp)")
print(f"FPR men {m['FPR']:.3f} vs women {w['FPR']:.3f}  ·  precision men {m['Precision']:.3f} vs women {w['Precision']:.3f}")
""")
code("""
fig, ax = plt.subplots(figsize=(8, 3.5))
keys = ["Shortlist rate", "TPR", "FNR", "Precision"]
x = np.arange(len(keys))
ax.bar(x - 0.18, t.loc[keys, "Men"] * 100, 0.36, color=MEN, label="Men")
ax.bar(x + 0.18, t.loc[keys, "Women"] * 100, 0.36, color=WOMEN, label="Women")
ax.set_xticks(x, ["Shortlist rate", "Qualified → shortlisted", "Qualified → rejected", "Shortlisted who are qualified"])
ax.set_ylabel("%"); ax.legend(); ax.set_title("Baseline model on the audit set"); plt.tight_layout(); plt.show()
""")
md("""
**Interpretation.** Qualified women are shortlisted far less often than qualified men (a big equal-opportunity gap), and the shortlist rate fails the four-fifths rule. Precision for women is *not* lower, so the women who get through are just as qualified. The model is effectively holding women to a higher bar.
""")

md("## 4. Why removing the `gender` column is not enough")
code("""
NO_GENDER = [f for f in FEATURES_ALL if f != "is_woman"]
no_gender = lr().fit(train[NO_GENDER], train["hired"])
res["no_gender"] = evaluate(no_gender, NO_GENDER, "1 · Gender column removed")
print(f"DI ratio: {res['baseline']['summary']['DI ratio']:.2f} → {res['no_gender']['summary']['DI ratio']:.2f}")
print(f"EO gap  : {res['baseline']['summary']['EO gap']*100:.1f} pp → {res['no_gender']['summary']['EO gap']*100:.1f} pp")
""")
md("### 4.1 Leakage test: can a model guess gender from the 'gender-blind' features?")
code("""
leak = lr().fit(train[NO_GENDER], train["is_woman"])
auc = roc_auc_score(audit["is_woman"], leak.predict_proba(audit[NO_GENDER])[:, 1])
print(f"AUC for predicting gender without the gender column: {auc:.3f}   (0.5 = coin flip, 1.0 = perfect)")
""")
md("### 4.2 Counterfactual test: remove the gendered words from women's resumes")
code("""
women = audit[audit.gender == "Women"]
affected = women[women.gendered_words == 1]
cf = affected.copy(); cf["gendered_words"] = 0
s0 = no_gender.predict_proba(affected[NO_GENDER])[:, 1]
s1 = no_gender.predict_proba(cf[NO_GENDER])[:, 1]
thr = res["no_gender"]["threshold"]
print(f"Women with gendered words: {len(affected)}")
print(f"Average score change when the words are removed: {np.mean(s1 - s0):+.4f}")
print(f"Decisions that flip from rejected to shortlisted: {np.mean((s0 < thr) & (s1 >= thr))*100:.1f}%")
""")
md("""
**Conclusion:** the model never sees gender, yet gender is still readable from the resume, and changing a gendered word alone changes outcomes. This is why "fairness through unawareness" fails.
""")

md("## 5. Mitigations, added one at a time")
code("""
# Step 2: remove proxy features, keep only job-relevant skill evidence
m2 = lr().fit(train[SKILL_FEATURES], train["hired"])
res["no_proxies"] = evaluate(m2, SKILL_FEATURES, "2 · + proxies removed")

# Step 3: train on skills-test labels, with reweighing  w = P(g)·P(y) / P(g, y)
w, table = reweighing_weights(train["gender"], train["qualified"])
print("Reweighing weights:", {k: round(v, 3) for k, v in table.items()})
m3 = lr().fit(train[SKILL_FEATURES], train["qualified"], logisticregression__sample_weight=w)
res["relabel"] = evaluate(m3, SKILL_FEATURES, "3 · + skills-test labels & reweighing")
""")
code("""
# Step 4: add an equal-opportunity (true-positive-rate parity) constraint during training (fairlearn)
from train import ConstrainedModel
m4 = ConstrainedModel(SKILL_FEATURES).fit(train[SKILL_FEATURES], train["qualified"], train["gender"], w)
res["recommended"] = evaluate(m4, SKILL_FEATURES, "4 · + equal-opportunity constraint")

ladder = pd.DataFrame({r["name"]: r["summary"] for r in res.values()}).T
ladder[["Shortlist rate M", "Shortlist rate W", "DI ratio", "TPR M", "TPR W", "EO gap", "FPR gap",
        "Precision gap", "Accuracy", "Agreement with past decisions"]]
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
names = [r.split(" · ")[1] for r in ladder.index]
for ax, (col, title, line) in zip(axes, [("DI ratio", "Disparate-impact ratio (target ≥ 0.80)", 0.8),
                                         ("EO gap", "Equal-opportunity gap (target ≤ 0.05)", 0.05),
                                         ("Accuracy", "Accuracy vs skills test", None)]):
    ax.bar(range(len(ladder)), ladder[col], color=["#E0645A"] * 2 + ["#1A8C8C"] * 3)
    if line: ax.axhline(line, ls="--", color="k", lw=1)
    ax.set_xticks(range(len(ladder)), names, rotation=30, ha="right", fontsize=8); ax.set_title(title, fontsize=10)
    if col == "Accuracy": ax.set_ylim(0.7, 0.9)
plt.tight_layout(); plt.show()
""")
md("""
**What the step-by-step test shows (evidence, not proof, about causes):**
* Deleting `gender` closes very little of the gap.
* Removing proxy features closes most of it. In this simulation, proxies were the main way bias got in.
* Skills-test labels with reweighing, and then the equal-opportunity constraint, close the rest and act as a safety net.
* Accuracy measured against the skills test **rises**. Agreement with past decisions **falls**, because the model stops copying them.
""")

md("## 6. Trade-offs: fairness vs accuracy, and definition vs definition")
md("We take the gender-removed model and lower **only the women's cut-off** (for illustration only: separate cut-offs by gender are legally risky). Then we watch what happens.")
code("""
s = res["no_gender"]["scores"]; thr_m = res["no_gender"]["threshold"]
is_w = (audit.gender == "Women").to_numpy()
rows = []
sw_scores = s[is_w]
for target in np.linspace((sw_scores >= thr_m).mean(), 0.40, 40):   # women's shortlist rate from baseline up to 40%
    thr_w = np.quantile(sw_scores, 1 - target)
    pred = np.where(is_w, s >= thr_w, s >= thr_m).astype(int)
    f = fairness_summary(audit["qualified"], pred, audit["gender"])
    rows.append({"women's cut-off": thr_w, "TPR W": f["TPR W"], "DI ratio": f["DI ratio"],
                 "EO gap": f["EO gap"], "Accuracy": f["Accuracy"],
                 "Agreement with past": (pred == audit["hired"]).mean(),
                 "Precision W": group_table(audit["qualified"], pred, audit["gender"]).loc["Precision", "Women"]})
sweep = pd.DataFrame(rows)
eo = sweep.iloc[(sweep["EO gap"]).abs().argmin()]
dp = sweep.iloc[(sweep["DI ratio"] - 1).abs().argmin()]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(sweep["TPR W"] * 100, sweep["Accuracy"] * 100, "-o", color="#1A8C8C", label="Accuracy vs skills test")
ax.plot(sweep["TPR W"] * 100, sweep["Agreement with past"] * 100, "--s", color="grey", label="Agreement with past decisions")
ax.axvline(eo["TPR W"] * 100, color=MEN, ls=":", label="Equal-opportunity point")
ax.axvline(dp["TPR W"] * 100, color=WOMEN, ls=":", label="Demographic-parity point")
ax.set_xlabel("Women's TPR (%)"); ax.set_ylabel("%"); ax.legend(fontsize=8); ax.set_title("Fairness vs accuracy")
plt.tight_layout(); plt.show()
pd.DataFrame([eo, dp], index=["Equal-opportunity point", "Demographic-parity point"]).round(3)
""")
md("""
* Against **past decisions** (grey), every fairness step looks like lost accuracy, a steep fall. That is the number the original team would have reported.
* Against the **skills test** (teal), accuracy barely moves (under 1 pp across the whole range) and only falls once we over-correct. The real cost of fairness is far smaller than the grey line suggests.
* The **equal-opportunity** and **demographic-parity** points are close but not identical: matching TPRs does not exactly match shortlist rates, because the groups' pass rates differ. The bigger that difference, the further apart the two points are (the impossibility result). We choose equal opportunity as primary, with DI ≥ 0.80 as a guard-rail.
* This sweep uses separate cut-offs by gender **for illustration only**. Our recommended model reaches a similar fairness level with **one** cut-off for everyone (section 5).
""")

md("## 7. Acceptance criteria and statistical caution")
code("""
base_acc = res["baseline"]["summary"]["Accuracy"]
crit = pd.DataFrame({r["name"]: {f"{n} ({t})": ("PASS" if ok else "FAIL") for n, t, ok in check_criteria(r["summary"], base_acc)}
                     for r in res.values()})
crit
""")
code("""
nq = int(audit[(audit.gender == "Women")].qualified.sum())
tpr = res["recommended"]["summary"]["TPR W"]
se = np.sqrt(tpr * (1 - tpr) / nq)
print(f"Qualified women in audit set: {nq}  →  95% interval on women's TPR ≈ ±{1.96*se*100:.1f} pp")
""")
md("""
## Conclusion
1. The baseline copies past decisions and rejects qualified women far more often than qualified men.
2. Deleting the gender column does not fix it, because proxies leak gender (shown by the leakage AUC and the counterfactual flips).
3. Removing proxies, training on skills-test labels with reweighing, and adding an equal-opportunity constraint meets the acceptance criteria. Accuracy against the skills test goes **up**.
4. In deployment: never auto-reject, send borderline and low scores to human review, publish a model card, and monitor these metrics monthly.

*All data is simulated. The method, not the exact numbers, is the result.*
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": os.path.dirname(OUT)}})
nbf.write(nb, OUT)
print("wrote", OUT)
