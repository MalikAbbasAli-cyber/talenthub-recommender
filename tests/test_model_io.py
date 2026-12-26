"""Saved-model checks. Run: python tests/test_model_io.py  (after python src/tune.py)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model_store import load_model, data_version

model, meta = load_model()
# 1. settings and data version are recorded
assert meta["settings"]["min_support"] >= 1 and "skill" in meta["settings"]["weights"], meta["settings"]
assert meta["data_version"]["id"] and len(meta["data_version"]["files"]) == 3
# 2. the saved model was trained on the data that is in the repo now
assert data_version(ROOT / "data")["id"] == meta["data_version"]["id"], "data changed since the model was saved"
# 3. the loaded model works: known candidate, new profile, empty profile
cid = model.cands[0]
for recs in (model.recommend_one(cid, k=5), model.recommend_one("C9999", {"skills": "python|sql", "location": "Lahore", "seniority": "junior"}, k=5),
             model.recommend_one(None, None, k=5)):
    assert len(recs) == 5 and len(set(recs)) == 5, recs
print("model", meta["model_file"], "| settings", meta["settings"]["weights"], "min_support", meta["settings"]["min_support"])
print("data version", meta["data_version"]["id"], "| test", meta["metrics"]["test_precision@5"], meta["metrics"]["test_recall@10"])
print("Saved-model checks passed")
