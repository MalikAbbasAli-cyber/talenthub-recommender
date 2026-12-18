"""Generate reproducible sample recruitment data for TalentHub.

All data is synthetic. Run:  python src/generate_data.py --seed 42
Outputs (CSV) go to ./data : candidates.csv, roles.csv, applications.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

N_CANDIDATES, N_ROLES, N_APPLICATIONS = 300, 120, 4000
CUTOFF = pd.Timestamp("2026-07-01")          # train < cutoff <= test
START, END = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-12-01")

# Skill families give realistic overlaps: people and roles draw mostly from one family.
SKILL_FAMILIES = {
    "data":     ["python", "sql", "pandas", "machine learning", "statistics", "tableau", "spark"],
    "software": ["python", "java", "javascript", "react", "docker", "git", "rest apis"],
    "finance":  ["excel", "accounting", "financial modelling", "sql", "auditing", "tax"],
    "marketing":["seo", "content writing", "google analytics", "social media", "copywriting", "excel"],
    "hr":       ["recruitment", "onboarding", "payroll", "communication", "labour law", "excel"],
}
LOCATIONS = ["Islamabad", "Rawalpindi", "Lahore", "Karachi", "Peshawar", "Remote"]
LOC_WEIGHTS = [0.22, 0.16, 0.24, 0.22, 0.08, 0.08]
SENIORITY = ["junior", "mid", "senior", "lead"]
SEN_WEIGHTS = [0.35, 0.35, 0.22, 0.08]
TITLES = {"data": "Data Analyst", "software": "Software Engineer", "finance": "Finance Officer",
          "marketing": "Marketing Executive", "hr": "HR Coordinator"}


def pick_skills(rng, family, k_range=(3, 6)):
    own = SKILL_FAMILIES[family]
    k = rng.integers(*k_range)
    chosen = set(rng.choice(own, size=min(k, len(own)), replace=False))
    if rng.random() < 0.3:                      # occasional cross-family skill
        other = rng.choice([f for f in SKILL_FAMILIES if f != family])
        chosen.add(rng.choice(SKILL_FAMILIES[other]))
    return sorted(chosen)


def make_candidates(rng):
    fams = rng.choice(list(SKILL_FAMILIES), size=N_CANDIDATES)
    return pd.DataFrame({
        "candidate_id": [f"C{i:04d}" for i in range(1, N_CANDIDATES + 1)],
        "family": fams,
        "skills": ["|".join(pick_skills(rng, f)) for f in fams],
        "location": rng.choice(LOCATIONS, size=N_CANDIDATES, p=LOC_WEIGHTS),
        "seniority": rng.choice(SENIORITY, size=N_CANDIDATES, p=SEN_WEIGHTS),
        "years_experience": rng.integers(0, 15, size=N_CANDIDATES),
    })


def make_roles(rng):
    fams = rng.choice(list(SKILL_FAMILIES), size=N_ROLES)
    sen = rng.choice(SENIORITY, size=N_ROLES, p=SEN_WEIGHTS)
    posted = START + pd.to_timedelta(rng.integers(0, 300, size=N_ROLES), unit="D")
    return pd.DataFrame({
        "role_id": [f"R{i:03d}" for i in range(1, N_ROLES + 1)],
        "title": [f"{s.capitalize()} {TITLES[f]}" for s, f in zip(sen, fams)],
        "family": fams,
        "required_skills": ["|".join(pick_skills(rng, f, (3, 5))) for f in fams],
        "location": rng.choice(LOCATIONS, size=N_ROLES, p=LOC_WEIGHTS),
        "seniority": sen,
        "posted_date": posted.date,
        # a few roles are much more visible than others -> popularity signal
        "visibility": rng.pareto(2.0, size=N_ROLES) + 1,
    })


def fit_score(c, r):
    cs, rs = set(c["skills"].split("|")), set(r["required_skills"].split("|"))
    skill = len(cs & rs) / len(rs)
    loc = 1.0 if (c["location"] == r["location"] or r["location"] == "Remote") else 0.0
    gap = abs(SENIORITY.index(c["seniority"]) - SENIORITY.index(r["seniority"]))
    sen = 1.0 if gap == 0 else 0.5 if gap == 1 else 0.0
    return 0.6 * skill + 0.2 * loc + 0.2 * sen


def make_applications(rng, cands, roles):
    cand_rows = cands.to_dict("records")
    role_rows = roles.to_dict("records")
    vis = roles["visibility"].to_numpy()
    rows, seen = [], set()
    while len(rows) < N_APPLICATIONS:
        c = cand_rows[rng.integers(N_CANDIDATES)]
        # candidates mostly apply to roles in their family, weighted by role visibility
        w = np.array([(3.0 if r["family"] == c["family"] else 0.25) * v
                      for r, v in zip(role_rows, vis)])
        r = role_rows[rng.choice(N_ROLES, p=w / w.sum())]
        if (c["candidate_id"], r["role_id"]) in seen:
            continue
        posted = pd.Timestamp(r["posted_date"])
        lo = max(posted, START)
        date = lo + pd.Timedelta(days=int(rng.integers(0, max((END - lo).days, 1))))
        fit = fit_score(c, r)
        p_hire = np.clip(0.02 + 0.5 * fit ** 2, 0, 0.6)   # better fit -> more likely hired
        seen.add((c["candidate_id"], r["role_id"]))
        rows.append({"candidate_id": c["candidate_id"], "role_id": r["role_id"],
                     "applied_date": date.date(), "hired": int(rng.random() < p_hire)})
    apps = pd.DataFrame(rows).sort_values("applied_date").reset_index(drop=True)
    apps.insert(0, "application_id", [f"A{i:05d}" for i in range(1, len(apps) + 1)])
    apps["split"] = np.where(pd.to_datetime(apps["applied_date"]) < CUTOFF, "train", "test")
    return apps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cands, roles = make_candidates(rng), make_roles(rng)
    apps = make_applications(rng, cands, roles)
    out = Path(a.out); out.mkdir(exist_ok=True)
    cands.drop(columns="family").to_csv(out / "candidates.csv", index=False)
    roles.drop(columns=["family", "visibility"]).to_csv(out / "roles.csv", index=False)
    apps.to_csv(out / "applications.csv", index=False)
    print(f"candidates={len(cands)} roles={len(roles)} applications={len(apps)}")
    print(apps.groupby("split")["hired"].agg(["count", "sum", "mean"]).round(3))


if __name__ == "__main__":
    main()
