"""Task 4: tuning with cross-validation inside the training period, alternatives, final model.

Folds (expanding window, all inside the training period, test period never touched):
    fold 1: fit before 2026-04-01, validate April 2026
    fold 2: fit before 2026-05-01, validate May 2026
    fold 3: fit before 2026-06-01, validate June 2026

Settings searched (small grid fixed in advance, 48 combinations):
    min_support in {1, 2, 3}, skill weight in {1, 2, 4, 8}, location+seniority weight in {0, 0.5, 1, 2}
    (location and seniority share one weight to keep the search small).

Score of a setting = mean over folds of (precision@5 + recall@10) / 2.

Selection rule (written before running): take the best mean, then choose the SIMPLEST setting
whose mean is within one standard error of the best. Simplest = fewest content features, then
smaller location/seniority weight, then smaller skill weight, then min_support closest to 2.
The same rule is repeated with recall@10 alone as a sensitivity check.

The test period is scored once, after the settings are locked, and never used to choose anything.
Run: python src/tune.py
"""
import itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import evaluate
from hybrid import Hybrid
from rule_based import RuleBased
from features import content_matrices
from model_store import save_model

ROOT = Path(__file__).resolve().parents[1]
FOLDS = [("2026-04-01", "2026-05-01", "apr"), ("2026-05-01", "2026-06-01", "may"), ("2026-06-01", "2026-07-01", "jun")]
GRID = {"min_support": [1, 2, 3], "skill": [1, 2, 4, 8], "locsen": [0, 0.5, 1, 2]}


def relevant(df):
    return df[df.hired == 1].groupby("candidate_id")["role_id"].apply(list).to_dict()


def fold_data(train, roles):
    out = []
    for fit_end, val_end, name in FOLDS:
        fit = train[train.d < pd.Timestamp(fit_end)]
        val = train[(train.d >= pd.Timestamp(fit_end)) & (train.d < pd.Timestamp(val_end))]
        out.append((name, fit, relevant(val)))
    return out


def run_folds(make_model, folds, roles, cdf, content):
    p5, r10 = [], []
    for name, fit, rel in folds:
        m = make_model()
        m = m.fit(fit, roles, cdf, content) if isinstance(m, Hybrid) else m.fit(fit, roles, cdf)
        res = evaluate(m.recommend(), rel)
        p5.append(res["precision@5"]); r10.append(res["recall@10"])
    return np.array(p5), np.array(r10)


def simplest_within_1se(df, score_cols, mean_col):
    """df has one row per setting. Returns index of the chosen row."""
    best = df[mean_col].idxmax()
    se = df.loc[best, score_cols].std(ddof=1) / np.sqrt(len(score_cols))
    ok = df[df[mean_col] >= df.loc[best, mean_col] - se].copy()
    ok["n_feat"] = 1 + (ok.locsen_weight > 0).astype(int) * 1   # skill always on; location+seniority count as one block
    ok["dist2"] = (ok.min_support - 2).abs()
    ok = ok.sort_values(["n_feat", "locsen_weight", "skill_weight", "dist2"])
    return ok.index[0], best, se


def main():
    d = ROOT / "data"
    apps = pd.read_csv(d / "applications.csv"); apps["d"] = pd.to_datetime(apps.applied_date)
    roles, cdf = pd.read_csv(d / "roles.csv"), pd.read_csv(d / "candidates.csv")
    train, test = apps[apps.split == "train"], apps[apps.split == "test"]
    folds, content = fold_data(train, roles), content_matrices(cdf, roles)
    print("Validation candidates with a hire per fold:", {n: len(r) for n, _, r in folds})

    # ---------- 1. tuning log: every setting, every fold ----------
    rows = []
    for i, (ms, sk, ls) in enumerate(itertools.product(GRID["min_support"], GRID["skill"], GRID["locsen"]), 1):
        w = {"cf": 1.0, "skill": sk, "location": ls, "seniority": ls}
        p5, r10 = run_folds(lambda: Hybrid(w, min_support=ms), folds, roles, cdf, content)
        comb = (p5 + r10) / 2
        rows.append({"setting_id": i, "min_support": ms, "skill_weight": sk, "locsen_weight": ls,
                     "fold_apr": comb[0], "fold_may": comb[1], "fold_jun": comb[2], "mean": comb.mean(),
                     "std": comb.std(ddof=1), "p5_mean": p5.mean(), "r10_mean": r10.mean(),
                     "r10_apr": r10[0], "r10_may": r10[1], "r10_jun": r10[2]})
    log = pd.DataFrame(rows)
    fc = ["fold_apr", "fold_may", "fold_jun"]
    idx, best_i, se = simplest_within_1se(log, fc, "mean")
    log["within_1se_of_best"] = log["mean"] >= log.loc[best_i, "mean"] - se
    log["best_mean"] = False; log.loc[best_i, "best_mean"] = True
    log["chosen"] = False; log.loc[idx, "chosen"] = True
    rc = ["r10_apr", "r10_may", "r10_jun"]
    idx_r, best_r, _ = simplest_within_1se(log, rc, "r10_mean")
    log["chosen_if_recall10_only"] = False; log.loc[idx_r, "chosen_if_recall10_only"] = True
    log = log.drop(columns="best_mean")
    log.round(6).to_csv(ROOT / "docs" / "tuning_log.csv", index=False)
    ch = log.loc[idx]
    print(f"\nBest mean setting: id {log.loc[best_i,'setting_id']} mean {log.loc[best_i,'mean']:.3f} (SE {se:.3f})")
    print("CHOSEN (simplest within 1 SE):", ch[["setting_id", "min_support", "skill_weight", "locsen_weight", "mean", "std"]].to_dict())
    print("Chosen if selecting on recall@10 alone:", log.loc[idx_r, ["setting_id", "min_support", "skill_weight", "locsen_weight", "r10_mean"]].to_dict())
    print("\nHow much each setting matters (best mean over all other settings):")
    for col in ["min_support", "skill_weight", "locsen_weight"]:
        print(" ", col, log.groupby(col)["mean"].max().round(3).to_dict())

    # ---------- 2. alternatives on the same folds ----------
    cw = {"cf": 1.0, "skill": ch.skill_weight, "location": ch.locsen_weight, "seniority": ch.locsen_weight}
    alt = []
    for mo in (0.0, 0.25, 0.5):
        p5, r10 = run_folds(lambda: RuleBased(mo), folds, roles, cdf, content)
        alt.append({"approach": "rule_based", "setting": f"min_overlap={mo}", "mean": ((p5 + r10) / 2).mean(), "std": ((p5 + r10) / 2).std(ddof=1)})
    for nc in (5, 10, 20, 40):
        p5, r10 = run_folds(lambda: Hybrid(cw, int(ch.min_support), cf_model="svd", n_components=nc), folds, roles, cdf, content)
        alt.append({"approach": "svd_hybrid", "setting": f"n_components={nc}", "mean": ((p5 + r10) / 2).mean(), "std": ((p5 + r10) / 2).std(ddof=1)})
    p5, r10 = run_folds(lambda: Hybrid(cw, int(ch.min_support)), folds, roles, cdf, content)
    alt.append({"approach": "item_knn_hybrid (chosen)", "setting": "chosen settings", "mean": ((p5 + r10) / 2).mean(), "std": ((p5 + r10) / 2).std(ddof=1)})
    altlog = pd.DataFrame(alt); altlog.round(6).to_csv(ROOT / "docs" / "alternatives_log.csv", index=False)
    print("\nAlternatives, cross-validation score (same folds):"); print(altlog.round(3).to_string(index=False))

    # ---------- 3. lock settings, refit on all training data, score test ONCE ----------
    relt = relevant(test)
    best_rb = altlog[altlog.approach == "rule_based"].sort_values("mean").iloc[-1]
    best_svd = altlog[altlog.approach == "svd_hybrid"].sort_values("mean").iloc[-1]
    mo = float(best_rb.setting.split("=")[1]); nc = int(best_svd.setting.split("=")[1])
    systems = {
        "item_knn_hybrid (chosen)": lambda: Hybrid(cw, int(ch.min_support)),
        "task3_settings (min_support 2, skill 4, loc/sen 1)": lambda: Hybrid({"cf": 1, "skill": 4, "location": 1, "seniority": 1}, 2),
        f"svd_hybrid ({best_svd.setting})": lambda: Hybrid(cw, int(ch.min_support), cf_model="svd", n_components=nc),
        f"rule_based ({best_rb.setting})": lambda: RuleBased(mo),
        "cf_only (Task 2)": lambda: Hybrid({"cf": 1.0}, 2),
    }
    final_rows, model = [], None
    for name, make in systems.items():
        m = make(); t0 = time.perf_counter()
        m = m.fit(train, roles, cdf)          # timed with feature building included, for a fair cost comparison
        fit_s = time.perf_counter() - t0; t0 = time.perf_counter()
        res = evaluate(m.recommend(), relt); rec_s = time.perf_counter() - t0
        final_rows.append({"approach": name, "test_precision@5": res["precision@5"], "test_recall@10": res["recall@10"],
                           "candidates": res["n_candidates"], "fit_seconds": fit_s, "recommend_all_seconds": rec_s})
        if name.startswith("item_knn_hybrid"):
            model, chosen_res = m, res
    rr = log.loc[idx_r]                      # information only: NOT used to choose the final model
    wr = {"cf": 1.0, "skill": rr.skill_weight, "location": rr.locsen_weight, "seniority": rr.locsen_weight}
    mr = Hybrid(wr, int(rr.min_support)).fit(train, roles, cdf, content); sr = evaluate(mr.recommend(), relt)
    final_rows.append({"approach": f"sensitivity: recall@10-only choice (min_support {int(rr.min_support)}, skill {rr.skill_weight:g}, loc/sen {rr.locsen_weight:g})",
                       "test_precision@5": sr["precision@5"], "test_recall@10": sr["recall@10"], "candidates": sr["n_candidates"],
                       "fit_seconds": float("nan"), "recommend_all_seconds": float("nan")})
    t3 = log[(log.min_support == 2) & (log.skill_weight == 4) & (log.locsen_weight == 1)].iloc[0]
    print(f"\nTask 3 hand-picked settings inside this grid: setting_id {int(t3.setting_id)}, CV mean {t3['mean']:.3f}, rank {int((log['mean'] > t3['mean']).sum()) + 1} of {len(log)}")
    final = pd.DataFrame(final_rows); final.round(6).to_csv(ROOT / "docs" / "final_comparison.csv", index=False)
    print("\nTEST period (scored once, after locking settings):"); print(final.round(3).to_string(index=False))

    # ---------- 4. save the final model with settings and data version ----------
    meta = save_model(model, {"min_support": int(ch.min_support), "weights": {k: float(v) for k, v in cw.items()},
                              "location_and_seniority_share_one_weight": True},
                      {"cv_mean_score": round(float(ch["mean"]), 4), "cv_std": round(float(ch["std"]), 4),
                       "test_precision@5": round(chosen_res["precision@5"], 4), "test_recall@10": round(chosen_res["recall@10"], 4),
                       "test_candidates": chosen_res["n_candidates"]},
                      d, ROOT / "models", extra={"tuning_log": "docs/tuning_log.csv", "selection_rule": "simplest setting within 1 SE of best CV mean"})
    print("\nSaved models/hybrid_v1.joblib; data version", meta["data_version"]["id"])


if __name__ == "__main__":
    main()
