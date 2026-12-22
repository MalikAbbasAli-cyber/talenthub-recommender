"""Offline evaluation: popularity baseline vs item-item collaborative filtering.
Run: python src/evaluate_models.py            (uses data/)
     python src/evaluate_models.py --robust   (also repeats on other data seeds)"""
import argparse, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
from metrics import evaluate
from recommenders import popularity_recs, ItemKNN


def run(data_dir):
    apps = pd.read_csv(Path(data_dir) / "applications.csv")
    roles = pd.read_csv(Path(data_dir) / "roles.csv")
    train, test = apps[apps.split == "train"], apps[apps.split == "test"]
    cands = sorted(apps.candidate_id.unique())
    rel = test[test.hired == 1].groupby("candidate_id")["role_id"].apply(list).to_dict()
    out = {"popularity": evaluate(popularity_recs(train, roles, cands), rel),
           "cf_support1": evaluate(ItemKNN(min_support=1).fit(train, roles, cands).recommend(), rel),
           "cf_support2": evaluate(ItemKNN(min_support=2).fit(train, roles, cands).recommend(), rel)}
    return out


def show(title, res):
    print(title)
    for name, m in res.items():
        print(f"  {name:12s} precision@5={m['precision@5']:.3f}  recall@10={m['recall@10']:.3f}  n={m['n_candidates']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--robust", action="store_true")
    a = ap.parse_args()
    show("Seed 42 (data/):", run("data"))
    if a.robust:
        for seed in (1, 2, 3, 4, 5):
            with tempfile.TemporaryDirectory() as d:
                subprocess.run([sys.executable, "src/generate_data.py", "--seed", str(seed), "--out", d],
                               check=True, capture_output=True)
                show(f"Seed {seed}:", run(d))
