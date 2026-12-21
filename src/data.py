"""Single source of truth for every number in the report and deck.

All figures come from the trained models (src/train.py) and the simulated data
(src/simulate.py), so the report, deck, notebook and Streamlit app agree.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import make_datasets, PROXY_RATES  # noqa: E402
from fairness import fairness_summary, group_table, reweighing_weights  # noqa: E402
import train as trainmod  # noqa: E402

_TRAIN_DF, _AUDIT_DF = make_datasets(seed=42)
_ART = trainmod.load_or_train()
_M, _R = _ART["models"], _ART["results"]

# ---------------------------------------------------------------- training data
TRAIN = {g: {"applicants": int((_TRAIN_DF.gender == g).sum()),
             "hired": int(_TRAIN_DF[_TRAIN_DF.gender == g].hired.sum())} for g in ("Men", "Women")}
N_TRAIN = len(_TRAIN_DF)

# ---------------------------------------------------------------- audit set
AUDIT = {g: {"n": int((_AUDIT_DF.gender == g).sum()),
             "qualified": int(_AUDIT_DF[_AUDIT_DF.gender == g].qualified.sum())} for g in ("Men", "Women")}
N_AUDIT = len(_AUDIT_DF)
SHORTLIST_RATE = _ART["shortlist_rate"]

KEYMAP = {"Baseline (single threshold)": "baseline", "Gender column removed only": "no_gender",
          "Recommended package": "recommended"}
VARIANTS = {name: {g: (int(_R[k]["table"].loc["TP", g]), int(_R[k]["table"].loc["FP", g])) for g in ("Men", "Women")}
            for name, k in KEYMAP.items()}
HIST_AGREE = {name: _R[k]["summary"]["Agreement with past decisions"] for name, k in KEYMAP.items()}

LADDER = []
for k in _M:
    s = _R[k]["summary"]
    LADDER.append({"name": _M[k]["name"].split(" · ", 1)[1], "TPR M": s["TPR M"], "TPR W": s["TPR W"],
                   "EO": s["EO gap"], "DI": s["DI ratio"], "ACC": s["Accuracy"]})

# ---------------------------------------------------------------- proxies
def _corr(f):
    return _TRAIN_DF[f].corr(_TRAIN_DF.qualified)


_link = lambda c: "None (r = %+.2f)" % c if abs(c) < 0.05 else ("Weak (r = %+.2f)" % c if abs(c) < 0.2 else "Partly (r = %+.2f)" % c)
_rate = lambda f, g: _TRAIN_DF[_TRAIN_DF.gender == g][f].mean()
PROXIES = [
    ("Attended 'List-A' colleges (most hired-from)", "list_a_college", "Replace with skills evidence"),
    ("Career gap > 12 months", "career_gap", "Remove; ask about skill recency"),
    ("Gendered words ('women's chess club', 'sorority')", "gendered_words", "Mask in text features"),
    ("Hobbies: team sports captain", "sports_captain", "Drop hobbies section"),
    ("Years of *continuous* experience", "continuous_experience", "Use total relevant experience"),
    ("Part-time roles listed", "part_time", "Remove"),
]
PROXIES = [(label, round(_rate(f, "Men") * (1 if f == "continuous_experience" else 100), 1),
            round(_rate(f, "Women") * (1 if f == "continuous_experience" else 100), 1), _link(_corr(f)), act)
           for label, f, act in PROXIES]

PROXY_TEST_AUC = round(_ART["leak_auc"], 2)
COUNTERFACTUAL_FLIP = round(_ART["counterfactual"]["flip_rate_affected"] * 100, 1)
COUNTERFACTUAL_SHIFT = _ART["counterfactual"]["mean_shift_affected"]
N_WORDS_WOMEN = int(_AUDIT_DF[(_AUDIT_DF.gender == "Women")].gendered_words.sum())

# ---------------------------------------------------------------- reweighing (qualified label)
_, RW = reweighing_weights(_TRAIN_DF["gender"], _TRAIN_DF["qualified"])
P_W = (_TRAIN_DF.gender == "Women").mean()
P_Q = _TRAIN_DF.qualified.mean()
P_WQ = ((_TRAIN_DF.gender == "Women") & (_TRAIN_DF.qualified == 1)).mean()
P_MQ = ((_TRAIN_DF.gender == "Men") & (_TRAIN_DF.qualified == 1)).mean()

# ---------------------------------------------------------------- candidate example (gender-removed model)
def _cand(gap, list_a, words, sports, coding):
    return {"is_woman": 0, "years_experience": 5, "continuous_experience": 5 - (2 if gap else 0), "num_projects": 6,
            "certifications": 2, "coding_assessment": coding, "list_a_college": int(list_a), "career_gap": int(gap),
            "gendered_words": int(words), "sports_captain": int(sports), "part_time": 0}


_X = pd.DataFrame([_cand(False, True, False, True, 78), _cand(True, False, True, False, 79)])
_ng = _M["no_gender"]
CAND = {"no_gender": _ng["model"].predict_proba(_X[_ng["features"]])[:, 1],
        "threshold": _ng["threshold"],
        "recommended": _M["recommended"]["model"].predict_proba(_X[_M["recommended"]["features"]])[:, 1]}
# rank: share of audit applicants scoring below
_ng_scores = _ng["model"].predict_proba(_AUDIT_DF[_ng["features"]])[:, 1]
CAND["pct"] = [(_ng_scores < s).mean() for s in CAND["no_gender"]]


def metrics(n, q, tp, fp):
    fn, tn = q - tp, (n - q) - fp
    sel = tp + fp
    return {"n": n, "q": q, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "shortlisted": sel,
            "SR": sel / n, "TPR": tp / q, "FNR": fn / q, "FPR": fp / (n - q),
            "PPV": tp / sel if sel else 0.0, "ACC": (tp + tn) / n}


def group_metrics(variant):
    return {g: metrics(AUDIT[g]["n"], AUDIT[g]["qualified"], *VARIANTS[variant][g]) for g in ("Men", "Women")}


def overall_acc(gm):
    return sum(m["TP"] + m["TN"] for m in gm.values()) / sum(m["n"] for m in gm.values())


def summary(variant):
    gm = group_metrics(variant)
    m, w = gm["Men"], gm["Women"]
    return {"gm": gm, "DI": w["SR"] / m["SR"], "DP_gap": m["SR"] - w["SR"], "EO_gap": m["TPR"] - w["TPR"],
            "FPR_gap": m["FPR"] - w["FPR"], "PPV_gap": m["PPV"] - w["PPV"], "ACC": overall_acc(gm),
            "HIST": HIST_AGREE[variant]}


# ---------------------------------------------------------------- threshold sweep (women's cut-off only)
def _sweep_point(thr_w):
    is_w = (_AUDIT_DF.gender == "Women").to_numpy()
    pred = np.where(is_w, _ng_scores >= thr_w, _ng_scores >= _ng["threshold"]).astype(int)
    t = group_table(_AUDIT_DF["qualified"], pred, _AUDIT_DF["gender"])
    f = fairness_summary(_AUDIT_DF["qualified"], pred, _AUDIT_DF["gender"])
    w = t["Women"]
    return {"t": thr_w, "TP": int(w["TP"]), "FP": int(w["FP"]), "shortlisted": int(w["TP"] + w["FP"]),
            "SR": w["Shortlist rate"], "TPR": w["TPR"], "PPV": w["Precision"], "FPR": w["FPR"],
            "DI": f["DI ratio"], "EO": f["EO gap"], "ACC": f["Accuracy"],
            "HIST": float((pred == _AUDIT_DF["hired"]).mean()), "PPV_M": t["Men"]["Precision"], "TPR_M": f["TPR M"]}


def full_sweep(n=60):
    sw = _ng_scores[(_AUDIT_DF.gender == "Women").to_numpy()]
    base_rate = (sw >= _ng["threshold"]).mean()
    return [_sweep_point(np.quantile(sw, 1 - r)) for r in np.linspace(base_rate, 0.45, n)]


def sweep_rows():
    """Six labelled rows: baseline, midway, EO point, DP point, two over-corrected."""
    pts = full_sweep(80)
    eo = min(range(len(pts)), key=lambda i: abs(pts[i]["EO"]))
    dp = min(range(len(pts)), key=lambda i: abs(pts[i]["DI"] - 1))
    lo, hi = sorted([eo, dp])
    idx = [0, lo // 2, eo, dp, (hi + len(pts) - 1) // 2, len(pts) - 1]
    rows = [dict(pts[i]) for i in idx]
    labels = ["baseline", "", "eo", "dp", "", "over"]
    for r, l in zip(rows, labels):
        r["label"] = l
    return rows


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


if __name__ == "__main__":
    print(TRAIN, AUDIT)
    for v in VARIANTS:
        s = summary(v)
        print(v, {k: round(val, 3) for k, val in s.items() if k != "gm"})
        for g, m in s["gm"].items():
            print("  ", g, {k: round(val, 3) if isinstance(val, float) else val for k, val in m.items()})
    for r in sweep_rows():
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(LADDER)
    print(PROXIES)
    print("RW", {k: round(v, 3) for k, v in RW.items()}, P_W, P_Q, P_WQ, P_MQ)
    print("CAND", CAND)
    print("AUC", PROXY_TEST_AUC, COUNTERFACTUAL_FLIP, COUNTERFACTUAL_SHIFT, N_WORDS_WOMEN)
