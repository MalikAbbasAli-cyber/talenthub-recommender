"""Task 3 evaluation: content features and cold start.

Protocol (so the test period is never used to choose anything):
 1. Weights are chosen on a VALIDATION window inside the training period:
    fit on applications before 2026-04-01, validate on 2026-04-01 .. 2026-06-30.
 2. The model is refit on all training applications with the locked weights.
 3. The TEST period is scored once per model.
Selection rule (fixed in advance): highest mean of precision@5 and recall@10 on validation.

Run: python src/evaluate_task3.py            (seed 42 data in data/)
     python src/evaluate_task3.py --robust   (repeat on data seeds 1..5)
"""
import argparse, itertools, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import evaluate
from hybrid import Hybrid
from recommenders import popularity_recs
from features import content_matrices

VAL_START = pd.Timestamp("2026-04-01")
GRID = [0, 0.5, 1, 2, 4]
FEATURES = ["skill", "location", "seniority"]
MODELS = {                     # name -> (use cf, active content features)
    "cf_only": (True, []),
    "cf+skill": (True, ["skill"]),
    "cf+skill+location": (True, ["skill", "location"]),
    "cf+skill+seniority": (True, ["skill", "seniority"]),
    "cf+skill+location+seniority": (True, FEATURES),
    "content_only": (False, FEATURES),
}


def load(data_dir):
    d = Path(data_dir)
    apps = pd.read_csv(d / "applications.csv"); apps["d"] = pd.to_datetime(apps.applied_date)
    return apps, pd.read_csv(d / "roles.csv"), pd.read_csv(d / "candidates.csv")


def relevant(df):
    return df[df.hired == 1].groupby("candidate_id")["role_id"].apply(list).to_dict()


def tune(name, fit_part, relv, roles, cdf, content):
    use_cf, active = MODELS[name]
    best = None
    for combo in itertools.product(GRID, repeat=len(active)):
        if not use_cf and not any(combo):
            continue
        w = {"cf": 1.0 if use_cf else 0.0, **dict(zip(active, combo))}
        m = evaluate(Hybrid(w).fit(fit_part, roles, cdf, content).recommend(), relv)
        score = (m["precision@5"] + m["recall@10"]) / 2
        if best is None or score > best[0]:
            best = (score, w)
    return best


def run(data_dir, cold_draws=5, cold_share=0.3, verbose=True):
    apps, roles, cdf = load(data_dir)
    train, test = apps[apps.split == "train"], apps[apps.split == "test"]
    fit_part, val = train[train.d < VAL_START], train[train.d >= VAL_START]
    relv, relt = relevant(val), relevant(test)
    content = content_matrices(cdf, roles)
    rows, locked = [], {}
    for name in MODELS:
        vscore, w = tune(name, fit_part, relv, roles, cdf, content)     # validation only
        locked[name] = w
        h = Hybrid(w).fit(train, roles, cdf, content)                   # refit on all train
        m = evaluate(h.recommend(), relt)                               # test, scored once
        rows.append({"model": name, "weights": {k: v for k, v in w.items() if v},
                     "val_score": round(vscore, 3), "precision@5": m["precision@5"],
                     "recall@10": m["recall@10"], "n": m["n_candidates"]})
    pop = Hybrid({"cf": 0.0}).fit(train, roles, cdf, content)           # popularity only (used for cold start)
    m = evaluate(popularity_recs(train, roles, list(cdf.candidate_id)), relt)   # same baseline as Task 2
    rows.insert(0, {"model": "popularity", "weights": {}, "val_score": None,
                    "precision@5": m["precision@5"], "recall@10": m["recall@10"], "n": m["n_candidates"]})
    table = pd.DataFrame(rows)

    # Cold start: hide the training history of a random share of test candidates
    cold = {k: [] for k in ["popularity", "cf_only (popularity fallback)", "content_only", "hybrid"]}
    systems = {"popularity": pop,
               "cf_only (popularity fallback)": Hybrid(locked["cf_only"]).fit(train, roles, cdf, content),
               "content_only": Hybrid(locked["content_only"]).fit(train, roles, cdf, content),
               "hybrid": Hybrid(locked["cf+skill+location+seniority"]).fit(train, roles, cdf, content)}
    ids = sorted(relt)
    for draw in range(cold_draws):
        rng = np.random.default_rng(draw)
        hidden = list(rng.choice(ids, size=int(len(ids) * cold_share), replace=False))
        rel_h = {c: relt[c] for c in hidden}
        for name, h in systems.items():
            m = evaluate(h.recommend(hide_history=hidden), rel_h)
            cold[name].append((m["precision@5"], m["recall@10"], m["n_candidates"]))
    cold_tbl = pd.DataFrame([{"model": k, "precision@5": np.mean([x[0] for x in v]),
                              "recall@10": np.mean([x[1] for x in v]), "hidden_per_draw": v[0][2]}
                             for k, v in cold.items()])
    return table, cold_tbl, systems["hybrid"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--robust", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
    t, c, h = run("data")
    print("TEST period (weights chosen on validation window only):"); print(t.round(3).to_string(index=False))
    print("\nCOLD START (history hidden for 30% of test candidates, mean of 5 draws):"); print(c.round(3).to_string(index=False))
    print("\nNew profile with no history:")
    prof = {"skills": ["python", "sql", "pandas", "machine learning"], "location": "Lahore", "seniority": "junior"}
    print(prof, "->", h.recommend_profile(prof, 5))
    print("Empty profile ->", h.recommend_profile({}, 5))
    if a.robust:
        print("\nRobustness (hybrid vs cf_only vs popularity, test precision@5 / recall@10):")
        for seed in (1, 2, 3, 4, 5):
            with tempfile.TemporaryDirectory() as d:
                subprocess.run([sys.executable, "src/generate_data.py", "--seed", str(seed), "--out", d], check=True, capture_output=True)
                tt, cc, _ = run(d, cold_draws=3)
                g = tt.set_index("model")
                print(f" seed {seed}: pop {g.loc['popularity','precision@5']:.3f}/{g.loc['popularity','recall@10']:.3f} | cf {g.loc['cf_only','precision@5']:.3f}/{g.loc['cf_only','recall@10']:.3f} | hybrid {g.loc['cf+skill+location+seniority','precision@5']:.3f}/{g.loc['cf+skill+location+seniority','recall@10']:.3f}")
