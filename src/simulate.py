"""Simulated applicant data for the hiring-fairness case study.

No dataset was supplied, so we SIMULATE one whose structure matches the case:
  * ten years of past applications for technical roles (mostly men),
  * a historical label "hired" made by past recruiters, which partly rewards
    proxies (List-A college, no career gap, sports captain...) as well as skill,
  * an independent, job-related skills test ("qualified"), the fairer yardstick.

Every assumption is a named constant below so it can be explained and changed.
"""
import numpy as np
import pandas as pd

# ---- population assumptions -------------------------------------------------
P_WOMEN = 0.18                 # share of women among applicants
SKILL_SHIFT_WOMEN = -0.15      # small shift so qualified rates differ (~30% vs ~25%)
PASS_CUTOFF = 0.575            # skills-test score needed to count as "qualified"

# share of resumes with each proxy feature, by group (men, women)
PROXY_RATES = {
    "career_gap":     (0.06, 0.22),
    "list_a_college": (0.38, 0.14),
    "gendered_words": (0.005, 0.18),
    "sports_captain": (0.15, 0.03),
    "part_time":      (0.04, 0.15),
}

# how past recruiters decided (log-odds weights). Skill matters most, but
# proxies and a direct gender penalty also crept into decisions.
HIST_WEIGHTS = {
    "intercept": -3.40,
    "skill_signal": 1.25,
    "list_a_college": 0.70,
    "career_gap": -0.75,
    "gendered_words": -0.55,
    "sports_captain": 0.35,
    "part_time": -0.40,
    "is_woman": -0.05,
}

FEATURES_ALL = ["is_woman", "years_experience", "continuous_experience", "num_projects",
                "certifications", "coding_assessment", "list_a_college", "career_gap",
                "gendered_words", "sports_captain", "part_time"]
PROXY_FEATURES = ["continuous_experience", "list_a_college", "career_gap", "gendered_words",
                  "sports_captain", "part_time"]
SKILL_FEATURES = ["years_experience", "num_projects", "certifications", "coding_assessment"]


def simulate(n, seed=0):
    rng = np.random.default_rng(seed)
    woman = rng.random(n) < P_WOMEN
    skill = rng.normal(0, 1, n) + SKILL_SHIFT_WOMEN * woman

    df = pd.DataFrame({"is_woman": woman.astype(int)})
    df["gender"] = np.where(woman, "Women", "Men")

    # proxies: depend on gender (and list-A college weakly on skill)
    for f, (pm, pw) in PROXY_RATES.items():
        p = np.where(woman, pw, pm)
        if f == "list_a_college":
            p = np.clip(p * np.exp(0.25 * skill) / np.exp(0.03), 0, 0.95)
        df[f] = (rng.random(n) < p).astype(int)

    # job-relevant resume signals: depend on skill, not gender
    df["years_experience"] = np.clip(np.round(rng.normal(5 + 1.2 * skill, 2.0)), 0, 20)
    gap_years = df["career_gap"] * rng.uniform(1.0, 2.5, n)
    df["continuous_experience"] = np.clip(np.round(df["years_experience"] - gap_years - 1.5 * df["part_time"]), 0, 20)
    df["num_projects"] = np.clip(rng.poisson(np.exp(1.2 + 0.35 * skill)), 0, 25)
    df["certifications"] = np.clip(rng.poisson(np.exp(0.3 + 0.3 * skill)), 0, 10)
    df["coding_assessment"] = np.clip(np.round(60 + 12 * skill + rng.normal(0, 8, n)), 0, 100)

    # independent structured skills test -> "qualified" (the fairer label)
    test = skill + rng.normal(0, 0.45, n)
    df["skills_test_score"] = np.round(50 + 20 * test).clip(0, 100)
    df["qualified"] = (test > PASS_CUTOFF).astype(int)

    # historical recruiter decision -> "hired" (the biased label)
    w = HIST_WEIGHTS
    signal = skill + rng.normal(0, 0.6, n)        # what recruiters perceived of skill
    logit = (w["intercept"] + w["skill_signal"] * signal + w["list_a_college"] * df["list_a_college"]
             + w["career_gap"] * df["career_gap"] + w["gendered_words"] * df["gendered_words"]
             + w["sports_captain"] * df["sports_captain"] + w["part_time"] * df["part_time"]
             + w["is_woman"] * woman)
    df["hired"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def make_datasets(seed=42):
    """train = 10 years of history (50k); audit = recent applicants with skills test (10k)."""
    return simulate(50_000, seed), simulate(10_000, seed + 1)


if __name__ == "__main__":
    tr, au = make_datasets()
    print(tr.groupby("gender")[["hired", "qualified"] + list(PROXY_RATES)].mean().round(3))
    print(au.groupby("gender")[["qualified"]].mean().round(3))
    print("women share of hires:", round(tr.loc[tr.hired == 1, "is_woman"].mean(), 3))
