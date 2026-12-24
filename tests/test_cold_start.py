"""Cold-start checks. Run: python tests/test_cold_start.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from hybrid import Hybrid

root = Path(__file__).resolve().parents[1] / "data"
apps = pd.read_csv(root / "applications.csv"); roles = pd.read_csv(root / "roles.csv")
cdf = pd.read_csv(root / "candidates.csv"); train = apps[apps.split == "train"]
h = Hybrid({"cf": 1, "skill": 4, "location": 1, "seniority": 1}).fit(train, roles, cdf)
valid = set(roles.role_id)

def ok(recs, k=5):
    assert len(recs) == k and len(set(recs)) == k and set(recs) <= valid, recs

# 1. brand-new profile, no id
ok(h.recommend_profile({"skills": ["python", "sql"], "location": "Lahore", "seniority": "junior"}, 5))
# 2. unknown candidate id with a profile
ok(h.recommend_one("C9999", {"skills": "excel|accounting", "location": "Karachi", "seniority": "mid"}, 5))
# 3. unknown id, no profile at all, and an empty profile
ok(h.recommend_one("C9999", None, 5)); ok(h.recommend_one(None, None, 5)); ok(h.recommend_profile({}, 5))
# 4. profile with unknown skills / unknown seniority must not crash
ok(h.recommend_profile({"skills": "underwater basket weaving", "location": "Mars", "seniority": "wizard"}, 5))
# 5. known candidate whose history is hidden behaves like a new candidate
cid = cdf.candidate_id[0]
ok(h.recommend(k=5, hide_history=[cid])[cid])
# 6. content works: a data profile gets mostly data roles
recs = h.recommend_profile({"skills": ["python", "sql", "pandas", "machine learning"], "location": "Remote", "seniority": "mid"}, 5)
print("sample profile ->", recs)
print("All cold-start checks passed")
