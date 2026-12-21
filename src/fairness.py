"""Group-wise fairness metrics (written out by hand so every formula is visible)."""
import numpy as np
import pandas as pd

GROUPS = ["Men", "Women"]


def confusion(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tp, fp, fn, tn


def rates(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    safe = lambda a, b: a / b if b else 0.0
    return {
        "n": n, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Shortlist rate": safe(tp + fp, n),          # demographic parity uses this
        "TPR": safe(tp, tp + fn),                     # equal opportunity uses this
        "FNR": safe(fn, tp + fn),
        "FPR": safe(fp, fp + tn),
        "Precision": safe(tp, tp + fp),
        "Accuracy": safe(tp + tn, n),
    }


def group_table(y_true, y_pred, group):
    rows = {}
    for g in GROUPS:
        m = np.asarray(group) == g
        rows[g] = rates(*confusion(np.asarray(y_true)[m], np.asarray(y_pred)[m]))
    return pd.DataFrame(rows)


def fairness_summary(y_true, y_pred, group):
    t = group_table(y_true, y_pred, group)
    m, w = t["Men"], t["Women"]
    overall = rates(*confusion(y_true, y_pred))
    return {
        "DI ratio": w["Shortlist rate"] / m["Shortlist rate"] if m["Shortlist rate"] else 0.0,
        "DP gap": m["Shortlist rate"] - w["Shortlist rate"],
        "EO gap": m["TPR"] - w["TPR"],
        "FPR gap": m["FPR"] - w["FPR"],
        "Precision gap": m["Precision"] - w["Precision"],
        "Accuracy": overall["Accuracy"],
        "Shortlist rate M": m["Shortlist rate"], "Shortlist rate W": w["Shortlist rate"],
        "TPR M": m["TPR"], "TPR W": w["TPR"],
    }


# acceptance criteria from the report (section 5.6)
CRITERIA = [
    ("DI ratio", lambda s: s["DI ratio"] >= 0.80, "≥ 0.80"),
    ("EO gap", lambda s: abs(s["EO gap"]) <= 0.05, "≤ 5 pp"),
    ("FPR gap", lambda s: abs(s["FPR gap"]) <= 0.03, "≤ 3 pp"),
    ("Precision gap", lambda s: abs(s["Precision gap"]) <= 0.10, "≤ 10 pp"),
]


def check_criteria(s, baseline_acc):
    out = [(name, target, f(s)) for name, f, target in CRITERIA]
    out.append(("Accuracy", "≥ baseline − 1 pp", s["Accuracy"] >= baseline_acc - 0.01))
    return out


def reweighing_weights(group, label):
    """Kamiran & Calders reweighing: w = P(group) * P(label) / P(group, label)."""
    df = pd.DataFrame({"g": np.asarray(group), "y": np.asarray(label)})
    n = len(df)
    pg = df["g"].value_counts() / n
    py = df["y"].value_counts() / n
    pgy = df.groupby(["g", "y"]).size() / n
    table = {(g, y): pg[g] * py[y] / pgy[(g, y)] for (g, y) in pgy.index}
    return df.apply(lambda r: table[(r.g, r.y)], axis=1).to_numpy(), table
