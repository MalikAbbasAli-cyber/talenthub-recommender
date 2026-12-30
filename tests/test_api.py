"""API checks. Run: python tests/test_api.py   (needs models/ from python src/tune.py)"""
import sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient
from api import main

client = TestClient(main.app)
S = main.state


def fresh():
    main.cache.clear(); main.cache.hits = main.cache.misses = 0


# 1. health check
fresh(); h = client.get("/health").json()
assert h["status"] == "ok" and h["model_version"] and h["data_version"] and h["candidates"] == 300 and h["roles"] == 120, h
assert h["data_matches_model"] is True

# 2. ranked jobs for a known candidate; same ids as the model's own ranking, scores sorted high to low
r = client.get("/recommend/C0001?k=5"); body = r.json()
assert r.status_code == 200 and len(body["recommendations"]) == 5 and [x["rank"] for x in body["recommendations"]] == [1, 2, 3, 4, 5]
scores = [x["score"] for x in body["recommendations"]]; assert scores == sorted(scores, reverse=True)
assert [x["role_id"] for x in body["recommendations"]] == S.model.recommend_one("C0001", k=5)
assert all(x["title"] and x["location"] and "why" in x for x in body["recommendations"])

# 3. cache: second identical request is a HIT, a different k is its own entry
fresh()
a = client.get("/recommend/C0002?k=5"); b = client.get("/recommend/C0002?k=5"); c = client.get("/recommend/C0002?k=3")
assert (a.headers["x-cache"], b.headers["x-cache"], c.headers["x-cache"]) == ("MISS", "HIT", "MISS")
assert b.json()["cached"] is True and a.json()["cached"] is False
assert a.json()["recommendations"] == b.json()["recommendations"]
assert main.cache.stats()["hits"] == 1 and main.cache.stats()["size"] == 2

# 4. a new model or data version can never be answered from an old cache entry
fresh(); client.get("/recommend/C0003?k=5")
old_model, old_data = S.model_version, S.data_version
S.model_version = "newmodel0001"
assert client.get("/recommend/C0003?k=5").headers["x-cache"] == "MISS"
S.model_version = old_model; S.data_version = "newdata00001"
assert client.get("/recommend/C0003?k=5").headers["x-cache"] == "MISS"
S.data_version = old_data
assert client.get("/recommend/C0003?k=5").headers["x-cache"] == "HIT"      # original entry still valid

# 5. entries expire after the TTL
clock = {"t": 0.0}; ttl_cache = main.TTLCache(ttl=10, maxsize=2, clock=lambda: clock["t"])
ttl_cache.set("a", 1); clock["t"] = 5; assert ttl_cache.get("a") == 1
clock["t"] = 16; assert ttl_cache.get("a") is None
ttl_cache.set("x", 1); ttl_cache.set("y", 2); ttl_cache.set("z", 3); assert ttl_cache.get("x") is None and ttl_cache.get("z") == 3   # max size

# 6. clear errors for bad input
e = client.get("/recommend/C9999"); assert e.status_code == 404 and e.json()["error"] == "unknown_candidate" and "profile" in e.json()["hint"]
e = client.get("/recommend/abc"); assert e.status_code == 422 and e.json()["problems"][0]["field"] == "candidate_id"
e = client.get("/recommend/C0001?k=0"); assert e.status_code == 422 and e.json()["problems"][0]["field"] == "k"
e = client.get("/recommend/C0001?k=51"); assert e.status_code == 422
e = client.get("/recommend/C0001?k=abc"); assert e.status_code == 422
e = client.post("/recommend/profile", json={"skills": ["python"], "location": "Lahore", "seniority": "wizard"})
assert e.status_code == 422 and e.json()["problems"][0]["field"] == "seniority", e.json()
e = client.post("/recommend/profile", json={"skills": [], "location": "Lahore", "seniority": "mid"}); assert e.status_code == 422
e = client.post("/recommend/profile", content="not json", headers={"content-type": "application/json"}); assert e.status_code == 422
assert client.get("/nothing-here").status_code == 404

# 7. a profile with no history gets a ranked list; odd values give warnings, not errors
p = client.post("/recommend/profile", json={"skills": ["Python", " SQL "], "location": "lahore", "seniority": "junior", "k": 4}).json()
assert len(p["recommendations"]) == 4 and p["warnings"] == []
p = client.post("/recommend/profile", json={"skills": ["basket weaving"], "location": "Mars", "seniority": "mid"})
assert p.status_code == 200 and len(p.json()["warnings"]) == 2 and len(p.json()["recommendations"]) == 5

# 8. admin reload is off without a token, and clears the cache when allowed
import os
os.environ.pop("ADMIN_TOKEN", None); assert client.post("/admin/reload").status_code == 403
os.environ["ADMIN_TOKEN"] = "secret"
assert client.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401
fresh(); client.get("/recommend/C0004?k=5"); assert main.cache.stats()["size"] == 1
ok = client.post("/admin/reload", headers={"X-Admin-Token": "secret"}); assert ok.status_code == 200 and main.cache.stats()["size"] == 0
os.environ.pop("ADMIN_TOKEN")

# 9. review fixes: skill length limit, security header, log lines cannot be forged, token compare
e = client.post("/recommend/profile", json={"skills": ["x" * 41], "location": "Lahore", "seniority": "mid"})
assert e.status_code == 422 and e.json()["problems"][0]["field"] == "skills", e.json()
assert client.get("/health").headers["x-content-type-options"] == "nosniff"
import asyncio, logging
class Catch(logging.Handler):
    def __init__(self): super().__init__(); self.lines = []
    def emit(self, record): self.lines.append(record.getMessage())
catch = Catch(); main.logger.addHandler(catch)
async def raw_get(path):                       # call the app directly so the path reaches the log untouched
    scope = {"type": "http", "method": "GET", "path": path, "raw_path": path.encode(), "query_string": b"", "headers": [],
             "server": ("t", 80), "client": ("1.2.3.4", 1), "scheme": "http", "http_version": "1.1", "root_path": ""}
    async def receive(): return {"type": "http.request", "body": b"", "more_body": False}
    async def send(message): pass
    await main.app(scope, receive, send)
asyncio.run(raw_get("/a\x1b[31mRED"));  asyncio.run(raw_get("/a\u202eevil"))
main.logger.removeHandler(catch)
assert len(catch.lines) == 2 and all("\x1b" not in l and "\u202e" not in l for l in catch.lines), catch.lines   # no raw control characters
assert "\\x1b" in catch.lines[0] and "\\u202e" in catch.lines[1], catch.lines                              # they are escaped instead
os.environ["ADMIN_TOKEN"] = "secret"
assert client.post("/admin/reload", headers={"X-Admin-Token": "secret-but-longer"}).status_code == 401
assert client.post("/admin/reload").status_code == 401
os.environ.pop("ADMIN_TOKEN")

# 10. the consultant page is served
assert client.get("/").status_code == 200 and "Candidate" in client.get("/").text
print("All API checks passed")
