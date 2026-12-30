"""One-command check of the whole handover path on a clean checkout.

    python scripts/smoke_test.py

It copies the repository to a temporary folder (so your files are never changed) and there it:
  1. regenerates the sample data and checks it is identical to the committed CSVs
  2. runs the popularity baseline and the model comparison
  3. trains and saves the model (src/tune.py)
  4. runs the three test files
  5. starts the API, asks it for a ranked list, a 404 and a 422, then stops it
It takes a few seconds to a minute and prints PASS or FAIL for each step. Exit code 0 means everything passed.
"""
import hashlib, shutil, subprocess, sys, tempfile, time, urllib.request, urllib.error, json, socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
results = []


def step(name, fn):
    t0 = time.time()
    try:
        fn(); results.append((name, True, "")); print(f"PASS  {name}  ({time.time() - t0:.1f}s)")
    except Exception as e:                                   # noqa: BLE001
        results.append((name, False, str(e))); print(f"FAIL  {name}: {e}")


def run(args, cwd):
    p = subprocess.run([PY, *args], cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} exited with {p.returncode}\n{(p.stdout + p.stderr)[-600:]}")
    return p.stdout


def norm_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    work = Path(tempfile.mkdtemp(prefix="talenthub_smoke_")) / "repo"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", ".venv", "logs", "__pycache__", ".ipynb_checkpoints"))
    print(f"Working in a temporary copy: {work}\n")

    def data():
        fresh = work / "fresh_data"
        run(["src/generate_data.py", "--seed", "42", "--out", str(fresh)], work)
        for f in ("candidates.csv", "roles.csv", "applications.csv"):
            if norm_hash(fresh / f) != norm_hash(ROOT / "data" / f):
                raise RuntimeError(f"{f} differs from the committed data")
    def evaluate():
        out = run(["src/popularity_baseline.py"], work)
        if "0.0178" not in out or "0.1953" not in out:
            raise RuntimeError("baseline numbers changed: " + out[-200:])
        run(["src/evaluate_models.py"], work)
    def train():
        out = run(["src/tune.py"], work)
        if "CHOSEN" not in out or not (work / "models" / "hybrid_v1.joblib").exists():
            raise RuntimeError("training did not produce a model")
    def tests():
        for t in ("tests/test_model_io.py", "tests/test_cold_start.py", "tests/test_api.py"):
            run([t], work)
    def api():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        proc = subprocess.Popen([PY, "-m", "uvicorn", "api.main:app", "--port", str(port)], cwd=work,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            base = f"http://127.0.0.1:{port}"
            for _ in range(60):
                try:
                    code, body = get(base + "/health")
                    if code == 200: break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("API did not start within 30 seconds")
            assert body["status"] == "ok" and body["data_matches_model"] is True, body
            code, body = get(base + "/recommend/C0001?k=5")
            assert code == 200 and len(body["recommendations"]) == 5, (code, body)
            assert get(base + "/recommend/C9999")[0] == 404
            assert get(base + "/recommend/C0001?k=0")[0] == 422
        finally:
            proc.terminate(); proc.wait(timeout=10)

    step("regenerate data and match the committed CSVs", data)
    step("popularity baseline and model comparison", evaluate)
    step("train and save the model", train)
    step("model, cold-start and API tests", tests)
    step("start the API and query it", api)
    shutil.rmtree(work.parent, ignore_errors=True)
    failed = [r for r in results if not r[1]]
    print("\n" + ("ALL STEPS PASSED" if not failed else f"{len(failed)} STEP(S) FAILED"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
