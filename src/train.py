"""Train the baseline screening model and four mitigation steps, then audit them.

Run:  python src/train.py     (writes models/artifacts.joblib)
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from fairlearn.reductions import ExponentiatedGradient, TruePositiveRateParity

from simulate import make_datasets, FEATURES_ALL, PROXY_FEATURES, SKILL_FEATURES
from fairness import fairness_summary, group_table, reweighing_weights

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ART = os.path.join(ROOT, "models", "artifacts.joblib")
SHORTLIST_RATE = 0.22   # capacity: interview the top 22% of applicants (same cut-off for all)
NO_GENDER = [f for f in FEATURES_ALL if f != "is_woman"]

VARIANTS = [
    # key, display name, features, label, reweigh, fairness constraint
    ("baseline", "0 · Baseline", FEATURES_ALL, "hired", False, False),
    ("no_gender", "1 · Gender column removed", NO_GENDER, "hired", False, False),
    ("no_proxies", "2 · + proxies removed", SKILL_FEATURES, "hired", False, False),
    ("relabel", "3 · + skills-test labels & reweighing", SKILL_FEATURES, "qualified", True, False),
    ("recommended", "4 · + equal-opportunity constraint", SKILL_FEATURES, "qualified", True, True),
]


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


class ConstrainedModel:
    """Wraps fairlearn's ExponentiatedGradient so it exposes predict_proba like sklearn."""

    def __init__(self, features):
        self.features = features
        self.scaler = StandardScaler()
        self.eg = ExponentiatedGradient(LogisticRegression(max_iter=1000), constraints=TruePositiveRateParity(), eps=0.01,
                                        max_iter=60)

    def fit(self, X, y, sensitive, sample_weight=None, seed=0):
        # this fairlearn version takes no sample weights, so reweighing is applied by
        # resampling rows in proportion to their weight (Kamiran & Calders' "resampling")
        if sample_weight is not None:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), size=len(X), replace=True, p=sample_weight / sample_weight.sum())
            X, y, sensitive = X.iloc[idx], y.iloc[idx], sensitive.iloc[idx]
        self.eg.fit(self.scaler.fit_transform(X), y, sensitive_features=sensitive)
        return self

    def predict_proba(self, X):
        # weighted average of the ensemble's probabilities = a smooth, deterministic score
        X = self.scaler.transform(X)
        p = np.zeros(len(X))
        for w, clf in zip(self.eg.weights_, self.eg.predictors_):
            if w > 0:
                p += w * clf.predict_proba(X)[:, 1]
        return np.column_stack([1 - p, p])


def score(model, df, features):
    return model.predict_proba(df[features])[:, 1]


def threshold_for_rate(scores, rate=SHORTLIST_RATE):
    return float(np.quantile(scores, 1 - rate))


def train_all(seed=42):
    train, audit = make_datasets(seed)
    models, results = {}, {}
    for key, name, feats, label, reweigh, constrained in VARIANTS:
        w = reweighing_weights(train["gender"], train[label])[0] if reweigh else None
        if constrained:
            m = ConstrainedModel(feats).fit(train[feats], train[label], train["gender"], w)
        else:
            m = lr()
            m.fit(train[feats], train[label], logisticregression__sample_weight=w)
        s = score(m, audit, feats)
        thr = threshold_for_rate(s)
        pred = (s >= thr).astype(int)
        summ = fairness_summary(audit["qualified"], pred, audit["gender"])
        summ["Agreement with past decisions"] = float((pred == audit["hired"]).mean())
        models[key] = {"model": m, "features": feats, "threshold": thr, "name": name, "label": label}
        results[key] = {"summary": summ,
                        "table": group_table(audit["qualified"], pred, audit["gender"])}
        print(f"{name:42s} DI={summ['DI ratio']:.2f} EO gap={summ['EO gap'] * 100:5.1f}pp "
              f"acc={summ['Accuracy'] * 100:.1f}%")

    # leakage test: can the 'gender-blind' features predict gender?
    leak = lr().fit(train[NO_GENDER], train["is_woman"])
    leak_auc = roc_auc_score(audit["is_woman"], leak.predict_proba(audit[NO_GENDER])[:, 1])

    # counterfactual test on the gender-removed model: delete gendered words from women's resumes
    b = models["no_gender"]
    women = audit[audit.gender == "Women"].copy()
    s0 = score(b["model"], women, b["features"])
    cf = women.copy(); cf["gendered_words"] = 0
    s1 = score(b["model"], cf, b["features"])
    flips = ((s0 >= b["threshold"]) != (s1 >= b["threshold"])).mean()
    affected = women["gendered_words"] == 1
    counterfactual = {"mean_shift_affected": float((s1 - s0)[affected].mean()),
                      "flip_rate_all_women": float(flips),
                      "flip_rate_affected": float(((s0 >= b["threshold"]) != (s1 >= b["threshold"]))[affected].mean())}

    # coefficient table for the baseline (standardised log-odds weights)
    pipe = models["baseline"]["model"]
    coefs = pd.Series(pipe.named_steps["logisticregression"].coef_[0], index=FEATURES_ALL).sort_values()

    art = {"models": models, "results": results, "leak_auc": float(leak_auc),
           "counterfactual": counterfactual, "baseline_coefs": coefs,
           "shortlist_rate": SHORTLIST_RATE, "seed": seed}
    os.makedirs(os.path.dirname(ART), exist_ok=True)
    joblib.dump(art, ART)
    print(f"leakage AUC={leak_auc:.3f}  counterfactual={counterfactual}")
    return art


def load_or_train():
    return joblib.load(ART) if os.path.exists(ART) else train_all()


if __name__ == "__main__":
    import train  # import as a module so saved classes pickle as train.ConstrainedModel
    train.train_all()
