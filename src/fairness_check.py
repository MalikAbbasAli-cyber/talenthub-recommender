"""Simple group check for the saved model (not a fairness audit).

For the test period it reports, by candidate location and candidate seniority:
  - how many candidates were scored, precision@5 and recall@10, a bootstrap 95% interval for recall@10
  - the gap to the overall recall@10
and, for all candidates' top-5 lists, how exposure is spread over roles (by role location and seniority,
compared with their share of the open roles) and how concentrated it is.

Groups with fewer than 30 scored candidates are flagged: their numbers are too noisy to read.
Run: python src/fairness_check.py   (writes docs/fairness_check.csv and docs/exposure_check.csv)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import precision_at_k, recall_at_k
from model_store import load_model

ROOT = Path(__file__).resolve().parents[1]
MIN_GROUP = 30


def main():
    model, meta = load_model()
    apps = pd.read_csv(ROOT / "data" / "applications.csv")
    cands = pd.read_csv(ROOT / "data" / "candidates.csv").set_index("candidate_id")
    roles = pd.read_csv(ROOT / "data" / "roles.csv").set_index("role_id")
    test = apps[apps.split == "test"]
    rel = test[test.hired == 1].groupby("candidate_id")["role_id"].apply(list).to_dict()
    recs = model.recommend(k=10)
    rows = []
    per = pd.DataFrame([{"candidate_id": c, "p5": precision_at_k(recs[c], r, 5), "r10": recall_at_k(recs[c], r, 10),
                         "location": cands.loc[c, "location"], "seniority": cands.loc[c, "seniority"]} for c, r in rel.items()])
    overall = per.r10.mean()
    rng = np.random.default_rng(0)

    def row(dim, name, d):
        boots = [rng.choice(d.r10.to_numpy(), size=len(d)).mean() for _ in range(1000)]
        return {"dimension": dim, "group": name, "candidates_scored": len(d), "precision@5": round(d.p5.mean(), 3),
                "recall@10": round(d.r10.mean(), 3), "recall@10_ci95_low": round(np.percentile(boots, 2.5), 3),
                "recall@10_ci95_high": round(np.percentile(boots, 97.5), 3),
                "gap_vs_all": round(d.r10.mean() - overall, 3), "too_small_to_read": len(d) < MIN_GROUP}

    rows.append(row("all", "all candidates", per))
    for dim in ("location", "seniority"):
        for g, d in per.groupby(dim):
            rows.append(row(f"candidate {dim}", g, d))
    out = pd.DataFrame(rows); out.to_csv(ROOT / "docs" / "fairness_check.csv", index=False)

    top5 = pd.Series([r for c in model.cands for r in recs[c][:5]])
    exp = []
    for dim in ("location", "seniority"):
        share_roles = roles[dim].value_counts(normalize=True)
        share_slots = roles.loc[top5, dim].value_counts(normalize=True)
        for g in share_roles.index:
            exp.append({"dimension": f"role {dim}", "group": g, "share_of_open_roles": round(share_roles[g], 3),
                        "share_of_top5_slots": round(share_slots.get(g, 0), 3)})
    counts = top5.value_counts()
    exp.append({"dimension": "concentration", "group": "distinct roles shown in any top-5 / all roles",
                "share_of_open_roles": 1.0, "share_of_top5_slots": round(counts.size / len(roles), 3)})
    exp.append({"dimension": "concentration", "group": "share of top-5 slots taken by the 10 most shown roles",
                "share_of_open_roles": round(10 / len(roles), 3), "share_of_top5_slots": round(counts.head(10).sum() / counts.sum(), 3)})
    pd.DataFrame(exp).to_csv(ROOT / "docs" / "exposure_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False)); print(); print(pd.DataFrame(exp).to_string(index=False))


if __name__ == "__main__":
    main()
