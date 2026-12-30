# TalentHub Job Recommender

A job recommender for **TalentHub Recruiters**: for a candidate it returns a ranked shortlist of open roles, so a consultant starts from a list instead of a blank page. It combines collaborative filtering (who applied where) with skill, location and seniority matching, and falls back to profile matching for candidates with no history.

> **Prototype on generated sample data only.** No real candidates, employers or jobs are used, and it must not be used for real hiring decisions. Read the [model card](docs/MODEL_CARD.md) before relying on any number here.

**Live demo:** https://talenthub-recommender-api.onrender.com (free Render service; the first request after a pause can take about a minute). Enter a candidate id from `C0001` to `C0300`, or try `/health` and `/docs`.
**Project page:** https://talenthub-recommender.onrender.com

| Read | |
|---|---|
| [Model card](docs/MODEL_CARD.md) | data, results next to the baseline, limitations, fairness risks |
| [Review note](docs/REVIEW.md) | checks run, fixes made, gaps left open |
| [Architecture decision](docs/adr/0001-hybrid-recommender.md) | chosen approach, alternatives, trade-offs |
| [Tuning log](docs/tuning_log.csv) | every setting tried, every fold, chosen row marked |
| [Metrics note](docs/metrics_note.md) | how recommendations are judged |

## Results at a glance
Same test period (applications from 2026-07-01), same 157 candidates. A role counts as correct only if the candidate applied in the test period and was hired. **precision@5** is the share of the top 5 that are correct; **recall@10** is the share of a candidate's hires found in the top 10.

| Model | precision@5 | recall@10 |
|---|---|---|
| **Baseline: popularity** (same list for everyone) | 0.018 | 0.195 |
| Collaborative filtering only | 0.089 | 0.484 |
| Rule-based matcher | 0.087 | 0.370 |
| SVD in place of item-item similarity | 0.103 | 0.629 |
| **Final model: hybrid, tuned** | **0.110** | **0.648** |

- Across 6 generated datasets (hybrid with my earlier hand-picked settings) the averages were 0.109 / 0.609 for the hybrid against 0.033 / 0.187 for popularity, about 3.3 times on both metrics, and the hybrid beat the baseline on every seed. Seed 42 shown above has the weakest baseline of the six, so its ratio looks larger than typical.
- For new candidates (history hidden for 30% of test candidates): popularity 0.013 / 0.159, hybrid 0.100 / 0.569.
- **Tuning did not produce a measurable gain** over my earlier hand-picked settings (0.122 / 0.649); the difference is within noise and settings were not changed after seeing test results.
- Hiring in the generated data depends on skill, location and seniority by construction, so real-world results will be lower. The model card lists all limits.

## Quick start from a clean checkout
Needs Python 3.12 or newer and Git.

```bash
git clone https://github.com/MalikAbbasAli-cyber/talenthub-recommender.git
cd talenthub-recommender

python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1      (if scripts are blocked: Set-ExecutionPolicy -Scope Process RemoteSigned)
# macOS or Linux:      source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py --seed 42     # 1. regenerate the sample data (identical every time)
python src/tune.py                        # 2. cross-validate, choose settings, train and save models/hybrid_v1.joblib
python tests/test_model_io.py             # 3. checks: model, cold start, API
python tests/test_cold_start.py
python tests/test_api.py
uvicorn api.main:app                      # 4. start the API, then open http://127.0.0.1:8000
```

**Or check everything in one command:** `python scripts/smoke_test.py` copies the repository to a temporary folder, regenerates the data, trains, runs the tests, starts the API and queries it (a few seconds), then prints PASS or FAIL per step. It never changes your files.

Notes
- The repository already contains the generated data and a trained model, so you can start the API (step 4) without steps 1 and 2.
- `python src/tune.py` overwrites `models/` and the timing columns of `docs/final_comparison.csv`. These differ between machines. Run `git checkout -- models docs` to discard them unless you mean to publish a new model.
- Try it from a terminal once the API is running:
```bash
curl "http://127.0.0.1:8000/recommend/C0001?k=5"
curl -X POST http://127.0.0.1:8000/recommend/profile -H "Content-Type: application/json" \
     -d '{"skills": ["python", "sql"], "location": "Lahore", "seniority": "junior", "k": 5}'
```

## Reading the results yourself
| Command | What it shows |
|---|---|
| `python src/popularity_baseline.py` | the baseline to beat (0.018 / 0.195) |
| `python src/evaluate_models.py` | popularity vs collaborative filtering (`--robust` repeats on 5 other data seeds) |
| `python src/evaluate_task3.py` | content features with and without, cold-start simulation (`--robust` for other seeds) |
| `python src/tune.py` | the tuning table and the final test comparison (also written to `docs/*.csv`) |
| `python src/fairness_check.py` | recall by candidate group and exposure by role group (`docs/fairness_check.csv`, `docs/exposure_check.csv`) |
| `python scripts/measure_cache.py` | first request vs repeat request timing (`--url <live url>` for the deployed service) |

Notebooks (`notebooks/`, open in VS Code or Jupyter with `pip install jupyter`): `02_baseline_vs_cf.ipynb`, `03_content_and_cold_start.ipynb`, `04_tuning_and_decision.ipynb`. They read the logs and show the tables.

## Data
Generated by `src/generate_data.py` with a fixed seed. Fields used: candidate skills, location and seniority; role required skills, location and seniority; application candidate, role, date and hired (0 or 1).

| Table | Rows |
|---|---|
| `data/candidates.csv` | 300 |
| `data/roles.csv` | 120 |
| `data/applications.csv` | 4,000 (about 13% hired) |

Applications are split by date: before 2026-07-01 is **training** (2,222) and later is **test** (1,778). The test period is never used to fit or choose anything; settings are chosen by cross-validation inside the training period.

## API
| Endpoint | What it does |
|---|---|
| `GET /` | page where a consultant enters a candidate id and sees ranked roles with the reason for each, a cache badge and timing |
| `GET /recommend/{candidate_id}?k=5` | ranked roles (k from 1 to 50) with title, location, seniority, score and a breakdown (skills, location, level, collaborative) |
| `POST /recommend/profile` | ranked roles for a new person with no id: skills, location, seniority and optional k |
| `GET /health` | status, model version, data version, whether the data still matches the model, cache hits and misses, uptime |
| `POST /admin/reload` | reload the model and clear the cache; disabled unless the `ADMIN_TOKEN` environment variable is set |

**Errors are JSON** with `error`, `message` and often a `hint`: unknown candidate (`C9999`) gives **404** and points to the profile endpoint; a malformed id, `k` outside 1 to 50, empty or over-long skills or an unknown seniority gives **422** naming the field. Unusual but valid values (a skill no role asks for, an unknown location) return 200 with a `warnings` list.

**Cache.** In memory, keyed by (model version, data version, candidate id, k), expiring after 5 minutes (`CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES`). Because both versions are in the key, a new model or new data can never be answered from an old entry. Responses carry `X-Cache` (HIT, MISS or BYPASS) and `X-Process-Time-ms`; open `/health` to see the live hit and miss counts.

**Logging.** One line per request on the console and in `logs/api.log`: method, path, status, latency and cache result.
```
GET /recommend/C0010?k=3 status=200 latency_ms=1.93 cache=MISS
GET /recommend/C0010?k=3 status=200 latency_ms=0.62 cache=HIT
GET /recommend/C9999 status=404 latency_ms=0.47 cache=-
```
**Timing note** (deployed service, 100 candidates each requested twice): server-side median 1.43 ms for the first request and 0.82 ms for the repeat (1.7 times faster). From a laptop the repeat took a median of 279 ms, almost all network time. The saving is small because the model is small.

**Last checked on the live service:** 2026-12-30. The `/health` endpoint returned `status: ok` and `data_matches_model: true`. The service reported 300 candidates, 120 roles, and cache hits and misses of 0 each at the time of checking. Cache counters reset whenever the free host restarts.

## Deploying
**Render (free web service, used for the live demo).** Build command `pip install -r requirements.txt && python src/tune.py` (rebuilds the model on the host so it matches the host's package versions), start command `uvicorn api.main:app --host 0.0.0.0 --port $PORT`, instance type Free. The free tier sleeps when idle. Optional environment variable `ADMIN_TOKEN` enables `/admin/reload`.
**Docker / Hugging Face Spaces.** The `Dockerfile` builds the same service on port 7860 (`deploy/hf_space_README.md` is the Space front page). A free Space can be paused by its CPU quota.

## Repository map
```
api/            FastAPI app (main.py) and the consultant page (static/index.html)
data/           generated CSVs
docs/           model card, review note, ADR, metrics note, tuning and fairness logs
models/         saved model and its settings, data version and package versions
notebooks/      02, 03 and 04: results with outputs
scripts/        smoke_test.py, measure_cache.py
src/            data generator, metrics, recommenders, features, hybrid model, tuning, fairness check
tests/          cold start, saved model, API
```

## How the project was built
| Task | Done |
|---|---|
| 1. Sample data and ranking metric | `src/generate_data.py`, `docs/metrics_note.md` |
| 2. Baseline and collaborative filtering | `src/recommenders.py`, notebook 02 |
| 3. Content features and cold start | `src/features.py`, `src/hybrid.py`, notebook 03 |
| 4. Tuning and architecture decision | `src/tune.py`, `docs/adr`, notebook 04, saved model |
| 5. Cached API with logging | `api/main.py`, `tests/test_api.py`, live on Render |
| 6. Model card, review and handover | `docs/MODEL_CARD.md`, `docs/REVIEW.md`, this README |

## Main limits (details in the model card)
Generated data where hiring follows the same features the model uses; a small test set; roles are not checked for being still open; exact-word skill matching; no learning from consultant feedback; location and seniority could act as stand-ins for protected traits on real data; the free host sleeps and the API has no login or rate limit.

## Author
Malik Abbas Ali, Machine Learning internship project for TalentHub Recruiters (Ezitech).
