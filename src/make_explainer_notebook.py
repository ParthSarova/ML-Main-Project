"""Generates and executes notebooks/Explained_Step_by_Step.ipynb.

    python src/make_explainer_notebook.py           -> local version (reads ../src and ../models)
    python src/make_explainer_notebook.py --colab   -> Explained_Step_by_Step_Colab.ipynb, self-contained:
                                                       it writes its own helper files and trains every model itself

A plain-language companion to Hiring_Fairness_Audit.ipynb, written to be walked through
in front of a panel. Every section ends with a "Say:" line you can read out.
"""
import os
import sys
import tempfile
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLAB = "--colab" in sys.argv
OUT = os.path.join(ROOT, "notebooks", "Explained_Step_by_Step_Colab.ipynb" if COLAB else "Explained_Step_by_Step.ipynb")

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ------------------------------------------------------------------ intro
md("""
# Hiring Model Fairness Audit, explained step by step
**Case Study 56 · Machine Learning Fundamentals**

**The story in one line:** a company built a model to pick who gets a job interview. It learned from old, unfair hiring decisions, so it became unfair too. We prove it, find out why, and fix it.

**How to use this notebook:** run the cells top to bottom. Each part ends with a **Say:** box, a line you can read out to the panel.

| Part | What it shows |
|---|---|
| 1 | The applicants, and the two "answers" we have for each person |
| 2 | The old recruiters were unfair |
| 3 | How the model learns (it's a points system) |
| 4 | How it predicts, with two example applicants |
| 5 | Checking whether it's fair |
| 6 | Why deleting the gender column doesn't fix it |
| 7 | The fixes (same algorithm, better inputs) |
| 8 | Did fixing it make the model worse? |
""")

if COLAB:
    md("""
### Setup (Colab only)
The next few cells install one library (`fairlearn`) and create the three small project files this notebook uses: the data simulator, the fairness counters, and the training code. Just run them; there's nothing to explain.
""")
    code("""
import importlib.util, subprocess, sys
if importlib.util.find_spec("fairlearn") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fairlearn"], check=True)
print("fairlearn ready")
""")
    for name in ("simulate.py", "fairness.py", "train.py"):
        with open(os.path.join(ROOT, "src", name)) as fh:
            cells.append(nbf.v4.new_code_cell(f"%%writefile {name}\n" + fh.read().rstrip()))

code("""
# Just loading tools and our project code. Nothing to explain here.
import sys, os, warnings
sys.path.insert(0, os.path.abspath(""" + ('"."' if COLAB else '"../src"') + """))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from simulate import make_datasets, FEATURES_ALL, SKILL_FEATURES
from fairness import fairness_summary, reweighing_weights

pd.options.display.float_format = "{:.2f}".format
pd.options.display.width = 200
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
MEN, WOMEN, GOOD, BAD = "#4A4A4A", "#1A4BE0", "#1F6B3A", "#9B1C14"

# Friendly names for every column, so tables read like English
NAMES = {
    "is_woman": "Is a woman", "years_experience": "Years of experience",
    "continuous_experience": "Years without a break", "num_projects": "Projects",
    "certifications": "Certificates", "coding_assessment": "Coding test score",
    "list_a_college": "Fancy (list-A) college", "career_gap": "Career break",
    "gendered_words": "Word \\"women's\\" on CV", "sports_captain": "Sports captain",
    "part_time": "Part-time work",
}
SKILLS = ["Years of experience", "Projects", "Certificates", "Coding test score"]
""")

# ------------------------------------------------------------------ part 1
md("""
## Part 1 · Meet the applicants

No dataset came with the case study, so we **made up 60,000 pretend applicants** with simple rules (`src/simulate.py`). Because we wrote the rules, we know the truth about every person, so we can prove where unfairness comes from.

- **50,000** are used to **teach** the model (training set).
- **10,000** are kept aside to **test** it on people it has never seen (audit set).
""")
code("""
train, audit = make_datasets(seed=42)
print(f"People to learn from: {len(train):,}")
print(f"People to test on:    {len(audit):,}")
print(f"Share of women:       {train.is_woman.mean():.0%}")

show = train[["gender"] + FEATURES_ALL[1:] + ["hired", "qualified"]].head(6).rename(columns=NAMES)
show
""")
md("""
Every person has two "answers" at the end of the row:

| Column | Meaning | Fair? |
|---|---|---|
| **hired** | Did the **old recruiters** pick this person? (a past decision) | No, the recruiters had habits that hurt women |
| **qualified** | Did this person **pass an independent skills test**? | Yes, it measures actual ability |

> **Say:** "Each applicant has skills, some other CV details, and two labels: what the old recruiters decided, and whether they passed a skills test. The first is biased; the second is our honest yardstick."
""")

# ------------------------------------------------------------------ part 2
md("""
## Part 2 · The old recruiters were unfair

If the recruiters were fair, the share of men and women they **hired** should look similar to the share who **passed the skills test**.
""")
code("""
t = train.groupby("gender").agg(hired=("hired", "mean"), passed_test=("qualified", "mean"))
t.columns = ["Hired by old recruiters", "Passed the skills test"]
(t * 100).round(1).astype(str) + "%"
""")
md("""
Women pass the skills test a little less often than men, but were **hired far less often**. The gap in hiring is much bigger than the gap in skill, so most of it comes from the recruiters' decisions, not from ability.

Why? Some CV details that have **nothing to do with skill** are more common for one gender, and the old recruiters rewarded or punished them:
""")
code("""
details = ["career_gap", "gendered_words", "part_time", "list_a_college", "sports_captain"]
p = (train.groupby("gender")[details].mean().T * 100).rename(index=NAMES)
ax = p.plot.barh(color=[MEN, WOMEN], figsize=(7, 3))
ax.set_xlabel("% of CVs that have it"); ax.set_title("Non-skill CV details, by gender"); ax.legend(title="")
plt.tight_layout(); plt.show()
""")
md("""
These details are called **proxies**: they stand in for gender without saying "gender".

> **Say:** "The old recruiters marked people down for a career break or the word 'women's', and up for a fancy college or sports captaincy. None of those are skills, but they're tied to gender. So the 'hired' label carries that bias."
""")

# ------------------------------------------------------------------ part 3
md("""
## Part 3 · How the model learns (a points system)

The algorithm is **logistic regression**. In plain words:

1. Every CV detail gets some **points** (plus or minus).
2. Add up a person's points.
3. Squash the total into a **score between 0 and 1** using the *sigmoid* curve below.

More points give a score closer to 1.
""")
code("""
z = np.linspace(-6, 6, 200)
plt.figure(figsize=(6, 2.6))
plt.plot(z, 1 / (1 + np.exp(-z)), color=WOMEN, lw=2.5)
plt.xlabel("Total points"); plt.ylabel("Score (0 to 1)"); plt.title("The sigmoid: turns points into a score")
plt.axhline(0.5, color="grey", ls=":", lw=1); plt.tight_layout(); plt.show()
""")
md("""
### Where do the points come from? Training.

Training means: **start with every detail at 0 points, guess, check the guesses against the answer key, nudge the points to be less wrong, and repeat.**

Below we do it **by hand** with just two details (coding score and career break), so you can watch the points move. The answer key here is **hired**, the old recruiters' decisions.
""")
code("""
cols = ["coding_assessment", "career_gap"]
X = train[cols].to_numpy(float)
X = (X - X.mean(0)) / X.std(0)                       # put both details on the same scale
y = train["hired"].to_numpy()

points, bias, step_size = np.zeros(2), 0.0, 0.5
history = []
for step in range(301):
    score = 1 / (1 + np.exp(-(X @ points + bias)))  # 1. guess a score for everyone
    error = score - y                                # 2. compare with the answer key
    if step in (0, 1, 5, 20, 100, 300):
        history.append({"Round": step, "Coding test points": points[0], "Career break points": points[1],
                        "How wrong (lower is better)": -np.mean(y * np.log(score) + (1 - y) * np.log(1 - score))})
    points -= step_size * X.T @ error / len(y)       # 3. nudge the points to be less wrong
    bias -= step_size * error.mean()

pd.DataFrame(history).set_index("Round")
""")
md("""
Watch the two columns: **coding test** climbs to plus points, and **career break** drops to **minus** points. Nobody told the model to punish career breaks. It learned that from the old recruiters' decisions.

That loop is exactly what scikit-learn does in one line. Now we train the **real** model on every column:
""")
code("""
def make_model():
    # StandardScaler puts every detail on the same scale; then logistic regression learns the points
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

original = make_model().fit(train[FEATURES_ALL], train["hired"])   # learns from the OLD decisions

pts = pd.Series(original.named_steps["logisticregression"].coef_[0], index=FEATURES_ALL).rename(NAMES).sort_values()
ax = pts.plot.barh(color=[GOOD if n in SKILLS else BAD for n in pts.index], figsize=(7, 3.8))
ax.axvline(0, color="k", lw=0.8); ax.set_title("Points the original model learned  ·  green = real skill, red = not a skill")
plt.tight_layout(); plt.show()
""")
md("""
> **Say:** "Logistic regression is a points system. Training means adjusting the points until the model matches the answer key. Our answer key was the old hiring decisions, so it learned their habits: plus points for a fancy college, minus points for a career break or the word 'women's'."
""")

# ------------------------------------------------------------------ part 4
md("""
## Part 4 · How it predicts: two example applicants

The same two people as in the website's *Candidate checker*. Their **skills are almost identical**; B is even 1 mark better on the coding test.
""")
code("""
def person(woman, years, projects, certs, coding, college, gap, womens_word, captain, part):
    return {"is_woman": woman, "years_experience": years,
            "continuous_experience": max(0, years - 2 * gap - part), "num_projects": projects,
            "certifications": certs, "coding_assessment": coding, "list_a_college": college,
            "career_gap": gap, "gendered_words": womens_word, "sports_captain": captain, "part_time": part}

people = pd.DataFrame([
    person(0, 5, 6, 2, 78, college=1, gap=0, womens_word=0, captain=1, part=0),
    person(1, 5, 6, 2, 79, college=0, gap=1, womens_word=1, captain=0, part=0),
], index=["Candidate A (man)", "Candidate B (woman)"])
people.rename(columns=NAMES).T
""")
md("Now we look inside the points system: how many points does each detail give each person?")
code("""
def points_breakdown(model, features, who):
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    scaled = (who[features].to_numpy(float) - scaler.mean_) / scaler.scale_
    table = pd.DataFrame(scaled * lr.coef_[0], columns=features, index=who.index).T.rename(index=NAMES)
    table.loc["Starting points (same for all)"] = lr.intercept_[0]
    table.loc["TOTAL POINTS"] = table.sum()
    table.loc["SCORE (0 to 1)"] = 1 / (1 + np.exp(-table.loc["TOTAL POINTS"]))
    return table

points_breakdown(original, FEATURES_ALL, people)
""")
md("""
Numbers near 0 mean that detail barely matters. Same skills, but A collects bonus points for the college and the captaincy, while B loses points for the career break and the word "women's".

**Turning scores into decisions:** the company only has interview slots for **22%** of applicants. So we score all 10,000 test people, sort them, and the **top 22% get an interview**. Everyone uses the same cut-off.
""")
code("""
SHORTLIST = 0.22

def cutoff(model, features):
    return np.quantile(model.predict_proba(audit[features])[:, 1], 1 - SHORTLIST)

def verdicts(model, features):
    cut = cutoff(model, features)
    s = model.predict_proba(people[features])[:, 1]
    return pd.DataFrame({"Score": s.round(3), "Cut-off for top 22%": round(cut, 3),
                         "Decision": np.where(s >= cut, "Interview", "Rejected")}, index=people.index)

verdicts(original, FEATURES_ALL)
""")
md("""
> **Say:** "Two people with the same skills. The model adds up points, gets a score, and the top 22% get an interview. The man is invited, the woman is rejected, only because of CV details that aren't skills."
""")

# ------------------------------------------------------------------ part 5
md("""
## Part 5 · Checking whether it's fair

We test on the 10,000 people the model never saw, and ask one question:

> **Of the people who actually passed the skills test, how many got an interview?**

If the model is fair, the answer should be about the same for men and women.
""")
code("""
def audit_model(model, features, name):
    s = model.predict_proba(audit[features])[:, 1]
    picked = (s >= np.quantile(s, 1 - SHORTLIST)).astype(int)
    f = fairness_summary(audit["qualified"], picked, audit["gender"])
    return {"Model": name,
            "Qualified men invited (%)": f["TPR M"] * 100, "Qualified women invited (%)": f["TPR W"] * 100,
            "Gap (points)": f["EO gap"] * 100, "Fairness ratio": f["DI ratio"],
            "Accuracy vs skills test (%)": f["Accuracy"] * 100}

def of100(pct):                       # 32.5 -> "33", rounded the way people expect
    return f"{int(pct + 0.5)}"

r = audit_model(original, FEATURES_ALL, "Original")
print(f"Out of 100 qualified MEN,   {of100(r['Qualified men invited (%)'])} get an interview")
print(f"Out of 100 qualified WOMEN, {of100(r['Qualified women invited (%)'])} get an interview")
print(f"Gap: {r['Gap (points)']:.1f} points   (our target: 5 or less)")
print(f"Fairness ratio (women's interview rate / men's): {r['Fairness ratio']:.2f}   (rule of thumb: at least 0.80)")
""")
code("""
fig, ax = plt.subplots(figsize=(5, 2.4))
vals = [r["Qualified women invited (%)"], r["Qualified men invited (%)"]]
ax.barh(["Women", "Men"], vals, color=[WOMEN, MEN])
for i, v in enumerate(vals):
    ax.text(v + 1, i, f"{of100(v)} of 100", va="center")
ax.set_xlim(0, 100); ax.set_title("Qualified people who get an interview (original model)")
plt.tight_layout(); plt.show()
""")
md("""
**Two ways to define "fair"** (the panel may ask):
- **Equal opportunity:** qualified men and women get interviews at the same rate. This is the gap above, and **the one we chose**, because it protects skilled people.
- **Demographic parity:** men and women overall get interviews at the same rate. That's the fairness ratio. It ignores who is qualified, so forcing it can mean inviting less-skilled people just to balance numbers.

When the groups have different pass rates, you mathematically can't hit both perfectly, so you have to choose.

> **Say:** "Out of 100 qualified men, about 58 get an interview. Out of 100 qualified women, about 32. Two in three qualified women are rejected."
""")

# ------------------------------------------------------------------ part 6
md("""
## Part 6 · "Just delete the gender column": does that work?

Same algorithm, same answer key, we just hide the gender column.
""")
code("""
NO_GENDER = [c for c in FEATURES_ALL if c != "is_woman"]
no_gender = make_model().fit(train[NO_GENDER], train["hired"])

pd.DataFrame([audit_model(original, FEATURES_ALL, "Original"),
              audit_model(no_gender, NO_GENDER, "Gender column deleted")]).set_index("Model")
""")
md("Barely any change. Why? Let's test whether the **other** details give gender away. We train a separate model whose only job is to **guess gender** without seeing it:")
code("""
guesser = make_model().fit(train[NO_GENDER], train["is_woman"])
auc = roc_auc_score(audit["is_woman"], guesser.predict_proba(audit[NO_GENDER])[:, 1])
print(f"How well the other details reveal gender (AUC): {auc:.2f}")
print("   0.50 = pure guessing   ·   1.00 = perfect")
""")
md("""
> **Say:** "Deleting gender barely helped, because a career break or the word 'women's' gives gender away. We proved it: a model can guess gender from the other details with an AUC of about 0.77. Removing the column doesn't make the model gender-blind."
""")

# ------------------------------------------------------------------ part 7
md("""
## Part 7 · The fixes

**Important:** the algorithm is **never replaced** and we don't train "more". Every version below is the **same logistic regression**, trained from scratch on the **same 50,000 people**. We only change **what we feed it**:

1. **which columns** it is allowed to see, and
2. **which answer key** it learns from.

Think of a student: same student, same way of studying, but a better textbook and a correct answer key.
""")
code("""
def build(columns, answer_key, reweigh=False):
    weights = reweighing_weights(train["gender"], train[answer_key])[0] if reweigh else None
    return make_model().fit(train[columns], train[answer_key], logisticregression__sample_weight=weights)

steps = [
    ("0 · Original",                         FEATURES_ALL, "hired",     False),
    ("1 · Delete gender",                    NO_GENDER,    "hired",     False),
    ("2 · Delete the proxies too",           SKILL_FEATURES, "hired",   False),
    ("3 · Learn from skills test + reweigh", SKILL_FEATURES, "qualified", True),
]
models, rows = {}, []
for name, cols, key, rw in steps:
    models[name] = (build(cols, key, rw), cols)
    rows.append({**audit_model(models[name][0], cols, name),
                 "Columns it sees": len(cols), "Answer key": key, "Reweighing": "yes" if rw else "no"})
pd.DataFrame(rows).set_index("Model")
""")
md("""
- **Step 2 is the big one.** With only skills to look at, the model has nothing left to give minus points for. Look at its points now:
""")
code("""
m2 = models["2 · Delete the proxies too"][0]
pd.Series(m2.named_steps["logisticregression"].coef_[0], index=SKILL_FEATURES).rename(NAMES).to_frame("Points per detail")
""")
md("""
- **Step 3** swaps the answer key from *hired* (old recruiters) to *qualified* (skills test), so the model learns "who is actually good", not "who the recruiters liked".
- **Reweighing** makes rare combinations count a bit more while learning. Qualified women are rare in the data, so their mistakes would otherwise barely matter to the model:
""")
code("""
w, table = reweighing_weights(train["gender"], train["qualified"])
pd.Series({f"{g}, {'passed' if y else 'failed'}": v for (g, y), v in table.items()}).to_frame("Counts this much")
""")
md("""
### Step 4 · A fairness rule during training

This uses **Exponentiated Gradient** from the `fairlearn` library. It still uses logistic regression inside, but trains it **several times**. After each round it checks the gap between qualified men and women; if it's too big, it makes the people treated badly count more and trains again. At the end it **blends** those versions into one model.

""" + ("""It trains in a few seconds.""" if COLAB else
       """Here we load the copy our training script already saved (`src/train.py`, the same one the website uses).""") + """
""")
if COLAB:
    code("""
from train import ConstrainedModel
final_cols = SKILL_FEATURES
w, _ = reweighing_weights(train["gender"], train["qualified"])
final = ConstrainedModel(final_cols).fit(train[final_cols], train["qualified"], train["gender"], w)

rows.append({**audit_model(final, final_cols, "4 · + fairness rule (final)"),
             "Columns it sees": len(final_cols), "Answer key": "qualified", "Reweighing": "yes"})
ladder = pd.DataFrame(rows).set_index("Model")
ladder
""")
else:
  code("""
import train as train_script                     # needed so the saved model can be loaded
saved = joblib.load("../models/artifacts.joblib")["models"]["recommended"]
final, final_cols = saved["model"], saved["features"]

class Wrap:                                       # tiny adapter so audit_model() works the same way
    def __init__(self, m): self.m = m
    def predict_proba(self, X): return self.m.predict_proba(X)

rows.append({**audit_model(Wrap(final), final_cols, "4 · + fairness rule (final)"),
             "Columns it sees": len(final_cols), "Answer key": "qualified", "Reweighing": "yes"})
ladder = pd.DataFrame(rows).set_index("Model")
ladder
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
labels = [m.split(" · ")[1] for m in ladder.index]
colours = [GOOD if ok else BAD for ok in (ladder["Fairness ratio"] >= 0.8) & (ladder["Gap (points)"] <= 5)]
axes[0].bar(labels, ladder["Fairness ratio"], color=colours); axes[0].axhline(0.8, ls="--", color="k", lw=1)
axes[0].set_title("Fairness ratio (needs 0.80 or more)")
axes[1].bar(labels, ladder["Gap (points)"], color=colours); axes[1].axhline(5, ls="--", color="k", lw=1)
axes[1].set_title("Gap for qualified people (needs 5 or less)")
for ax in axes: ax.tick_params(axis="x", rotation=25, labelsize=8)
plt.tight_layout(); plt.show()
""")
md("And our two applicants, scored by the final model:")
code("""
cut = np.quantile(final.predict_proba(audit[final_cols])[:, 1], 1 - SHORTLIST)
s = final.predict_proba(people[final_cols])[:, 1]
pd.DataFrame({"Original model": verdicts(original, FEATURES_ALL)["Decision"],
              "Final score": s.round(3), "Final cut-off": round(cut, 3),
              "Final model": np.where(s >= cut, "Interview", "Rejected")}, index=people.index)
""")
md("""
> **Say:** "We never changed the algorithm. We changed what it learns from: we removed the columns that leak gender, switched the answer key to the skills test, made rare groups count more, and added a fairness check during training. The fairness ratio went from 0.44 to 0.86 and the gap from 25 points to about 4."
""")

# ------------------------------------------------------------------ part 8
md("""
## Part 8 · Did fixing it make the model worse?

We measure accuracy against the **skills test**, the honest answer.
""")
code("""
acc = ladder["Accuracy vs skills test (%)"]
ax = acc.plot.bar(color=[BAD, BAD, GOOD, GOOD, GOOD], figsize=(7, 3))
ax.set_ylim(75, 85); ax.set_ylabel("% correct"); ax.set_xticklabels([m.split(" · ")[1] for m in acc.index], rotation=25, fontsize=8)
for i, v in enumerate(acc): ax.text(i, v + 0.2, f"{v:.1f}%", ha="center")
ax.set_title("Accuracy against the skills test"); plt.tight_layout(); plt.show()
""")
md("""
Accuracy went **up**. The old model was busy copying biased decisions; the new one looks only at skill, so it's better at finding skilled people.

> **Say:** "Fairness didn't cost us accuracy here. It improved it, because the old model was learning the wrong thing."

---

## The whole project in four sentences

1. The model copied unfair past decisions: about 32 of 100 qualified women got an interview, vs 58 of 100 men.
2. Deleting the gender column didn't fix it, because other CV details gave gender away.
3. Removing those details, learning from a skills test instead of old decisions, and adding a fairness rule fixed it, with the **same algorithm** (logistic regression).
4. In real use, humans make the final decision on borderline cases, and the model is re-checked every few months.

*All data here is simulated from stated assumptions; no dataset was supplied with the case study.*
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
# the Colab version runs in an empty folder, exactly like a fresh Colab session
run_dir = tempfile.mkdtemp() if COLAB else os.path.dirname(OUT)
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": run_dir}})
nbf.write(nb, OUT)
print("wrote", OUT)
