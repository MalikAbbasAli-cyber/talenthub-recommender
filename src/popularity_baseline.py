"""Popularity baseline: rank roles by number of TRAIN applications; same list for everyone.
Roles a candidate already applied to in the training period are skipped.
Run: python src/popularity_baseline.py"""
import pandas as pd
from metrics import evaluate

apps = pd.read_csv("data/applications.csv")
roles = pd.read_csv("data/roles.csv")
train, test = apps[apps.split == "train"], apps[apps.split == "test"]

pop = train.groupby("role_id").size().sort_values(ascending=False)
ranked = list(pop.index) + [r for r in roles.role_id if r not in pop.index]
seen = train.groupby("candidate_id")["role_id"].apply(set).to_dict()
recs = {c: [r for r in ranked if r not in seen.get(c, set())][:10] for c in apps.candidate_id.unique()}
rel = test[test.hired == 1].groupby("candidate_id")["role_id"].apply(list).to_dict()
print("Popularity baseline:", evaluate(recs, rel))
