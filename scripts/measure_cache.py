"""Timing note for the cache: first request (MISS) vs repeat request (HIT) for the same candidate.
In process (no network):  python scripts/measure_cache.py
Against a running server:  python scripts/measure_cache.py --url https://your-service.onrender.com
Each of 100 different candidates is requested twice; times are as the client sees them."""
import argparse, statistics as st, sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import httpx, logging
logging.getLogger("talenthub.api").setLevel(logging.WARNING)   # keep the output short

ap = argparse.ArgumentParser(); ap.add_argument("--url"); ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()
if a.url:
    client, base = httpx.Client(base_url=a.url, timeout=60), ""
else:
    from fastapi.testclient import TestClient
    from api import main
    client, base = TestClient(main.app), ""
miss, hit, miss_srv, hit_srv = [], [], [], []
ids = [f"C{i:04d}" for i in range(1, a.n + 1)]
client.get("/health")                                   # wake the server first
for cid in ids:
    for bucket, srv in ((miss, miss_srv), (hit, hit_srv)):
        t0 = time.perf_counter(); r = client.get(f"/recommend/{cid}?k=5"); ms = (time.perf_counter() - t0) * 1000
        bucket.append(ms); srv.append(float(r.headers["x-process-time-ms"]))
        assert r.headers["x-cache"] == ("MISS" if bucket is miss else "HIT"), (cid, r.headers["x-cache"])
def row(name, xs): return f"{name:22s} median {st.median(xs):7.2f} ms   p95 {sorted(xs)[int(0.95*len(xs))-1]:7.2f} ms"
print(f"{len(ids)} candidates, each requested twice ({'live: ' + a.url if a.url else 'in process'})")
print(row("MISS (client)", miss)); print(row("HIT  (client)", hit))
print(row("MISS (server-side)", miss_srv)); print(row("HIT  (server-side)", hit_srv))
print(f"server-side speed-up at the median: {st.median(miss_srv)/st.median(hit_srv):.1f}x")
