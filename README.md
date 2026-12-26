# TalentHub Job Recommender

An end-to-end job recommender for **TalentHub Recruiters**. It ranks open roles for a candidate profile, so consultants start from a ranked shortlist instead of a blank page.

> All data in this project is **generated sample data**. No real candidates, employers or jobs are used.

## How to run the data generator

```bash
git clone https://github.com/MalikAbbasAli-cyber/talenthub-recommender.git
cd talenthub-recommender

python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py --seed 42     # regenerates data/*.csv identically
python src/popularity_baseline.py         # prints the baseline metrics
python src/evaluate_models.py             # popularity vs collaborative filtering
python src/evaluate_task3.py              # content features + cold start (Task 3)
python tests/test_cold_start.py           # a candidate with no history still gets a list
python src/tune.py                        # Task 4: tuning log, alternatives, saved model
python tests/test_model_io.py             # saved model loads and matches the data version
```

`src/generate_data.py` uses a fixed seed (default 42), so running it twice produces identical files in `data/`.

To open the notebook: `pip install jupyter` and open `notebooks/02_baseline_vs_cf.ipynb`.

## Project status

| # | Task | Status |
|---|------|--------|
| 1 | Sample data generator and ranking metrics | Done |
| 2 | Popularity baseline and collaborative filtering | Done |
| 3 | Content features and cold-start candidates | Done |
| 4 | Tuning and architecture decision record | Done |
| 5 | Cached FastAPI service with logging | Planned |
| 6 | Model card, quality review and handover | Planned |

## Repository structure

```
talenthub-recommender/
├── data/                          # generated CSVs
│   ├── candidates.csv
│   ├── roles.csv
│   └── applications.csv
├── docs/
│   ├── metrics_note.md            # how recommendations are judged
│   ├── tuning_log.csv             # every setting tried, every fold, chosen row marked
│   ├── alternatives_log.csv       # rule-based and SVD alternatives
│   ├── final_comparison.csv       # test period, scored once
│   └── adr/0001-hybrid-recommender.md   # architecture decision record
├── models/
│   ├── hybrid_v1.joblib           # final model
│   └── hybrid_v1_meta.json        # settings, data version, metrics, package versions
├── notebooks/
│   ├── 02_baseline_vs_cf.ipynb    # baseline vs collaborative filtering
│   ├── 03_content_and_cold_start.ipynb  # content features and cold start
│   └── 04_tuning_and_decision.ipynb     # tuning table, alternatives, saved model
├── src/
│   ├── generate_data.py           # seeded sample data generator
│   ├── metrics.py                 # precision@k, recall@k
│   ├── popularity_baseline.py     # baseline to beat
│   ├── recommenders.py            # popularity + item-item collaborative filtering
│   ├── evaluate_models.py         # popularity vs collaborative filtering
│   ├── features.py                # skill, location, seniority match scores
│   ├── hybrid.py                  # CF + content hybrid, cold-start entry points
│   ├── rule_based.py              # alternative: rule-based matcher
│   ├── tune.py                    # cross-validation, tuning log, final model
│   ├── model_store.py             # save/load model with settings and data version
│   └── evaluate_task3.py          # validation-based weights, test comparison, cold start
├── tests/
│   ├── test_cold_start.py         # no-history candidates get a ranked list
│   └── test_model_io.py           # saved model loads and matches the data version
├── index.html                     # project landing page
├── requirements.txt
└── README.md
```

## Data

| Table | Rows | Fields |
|-------|------|--------|
| `candidates.csv` | 300 | `candidate_id`, `skills` (pipe-separated), `location`, `seniority`, `years_experience` |
| `roles.csv` | 120 | `role_id`, `title`, `required_skills`, `location`, `seniority`, `posted_date` |
| `applications.csv` | 4,000 | `application_id`, `candidate_id`, `role_id`, `applied_date`, `hired` (0/1), `split` (train/test) |

- Skills come from five families (data, software, finance, marketing, HR) with shared and cross-family skills.
- Candidates mostly apply within their own family, and some roles are far more visible than others.
- The chance of being hired rises with fit: skill overlap (60%), location (20%), seniority (20%).
- Applications are split by date: before 2026-07-01 is **train** (2,222 applications), on or after is **test** (1,778 applications).

## Evaluation

A role is **relevant** for a candidate if they applied in the test period and were hired. Metrics: **precision@5** and **recall@10**. Full definitions are in [`docs/metrics_note.md`](docs/metrics_note.md).

## Results (Task 2)

Both models are scored on the same test period (applications on or after 2026-07-01), on the same 157 candidates who were hired into at least one role in that period. A role counts as correct only if the candidate was hired into it.

| Model | precision@5 | recall@10 | Candidates scored |
|-------|-------------|-----------|-------------------|
| Popularity baseline | 0.018 | 0.195 | 157 |
| Item-item collaborative filtering (min_support = 2) | 0.089 | 0.484 | 157 |

**Measured gain (seed 42):** the collaborative filtering recommender puts about 5 times more correct roles in the top 5 (0.089 vs 0.018) and finds about 2.5 times more of a candidate's hires in the top 10 (0.484 vs 0.195). Seed 42 is the weakest baseline of the six seeds tested, so the typical gain is smaller: averaged over 6 seeds it is about 2.6 times on precision@5 and 2.5 times on recall@10 (see "How stable is the gain" below). It beat the baseline on every seed (`python src/evaluate_models.py --robust`).

### How the recommender works
- The popularity baseline ranks roles by the number of training applications and shows the same list to everyone.
- Collaborative filtering: two roles are similar if the same candidates applied to them (cosine similarity on the candidate x role matrix). A candidate's score for a role is the sum of its similarity to the roles they already applied to. Roles already applied to are not recommended again.
- Similarity is built from the **2,222 train applications only**. The 1,778 test applications are never used to fit the model; they only score the recommendations.
- Role pairs with fewer than 2 common candidates get similarity 0 (`min_support = 2`), because cosine from one shared candidate is unreliable on sparse data (train matrix density 6.2%; 49% of role pairs share no candidate and 26% share exactly one).

### Surprises and limits
- Extra weight on "hired" did not help, because hires are rare (about 13% of applications). Applications are the signal.
- Shrinkage did not improve results. A minimum support of 2 keeps accuracy about the same while removing unreliable pairs; higher thresholds lowered recall.
- Hires are sparse, so each number is noisy. Compare models, not absolute values.
- The data is generated, so the gain shows the method works, not what TalentHub will see with real candidates.
- A candidate with no applications cannot get collaborative filtering recommendations (cold start). Task 3 below handles this with content features.

## Results (Task 3): content features and cold start

**Protocol.** Blend weights are chosen on a validation window inside the training period (fit before 2026-04-01, validate 2026-04-01 to 2026-06-30) by a rule fixed in advance: highest mean of precision@5 and recall@10. The model is then refit on all training data and the test period is scored once. The test period is never used to choose weights.

**Content features** (use only the candidate and role tables, so they work with no history): skill overlap (share of the role's required skills the candidate has), location match (same city or Remote) and seniority match (same level 1, one level apart 0.5).

Same test period, same 157 candidates. Each row uses weights chosen on validation:

| Model | Weights (cf / skill / location / seniority) | precision@5 | recall@10 |
|-------|------|-------------|-----------|
| Popularity baseline | n/a | 0.018 | 0.195 |
| Collaborative filtering only (Task 2) | 1 / 0 / 0 / 0 | 0.089 | 0.484 |
| CF + skill | 1 / 2 / 0 / 0 | 0.106 | 0.609 |
| CF + skill + location | 1 / 4 / 0.5 / 0 | 0.098 | 0.599 |
| CF + skill + seniority | 1 / 4 / 0 / 1 | 0.116 | 0.624 |
| **CF + skill + location + seniority** | 1 / 4 / 1 / 1 | **0.122** | **0.649** |
| Content features only (no CF) | 0 / 4 / 0.5 / 1 | 0.107 | 0.602 |

**Measured gain over Task 2 CF:** precision@5 0.089 to 0.122 and recall@10 0.484 to 0.649 (about 1.4x and 1.3x). All three features raised the validation score, so all three are kept. Skill overlap gives the biggest jump. Differences of about 0.01 are noise with 157 candidates (for example, adding location to skill looks slightly lower on test but higher on validation).

**Cold start.** The sample has no candidate without history, so it is simulated: the training history of a random 30% of test candidates is hidden (5 draws, mean shown).

| Model | precision@5 | recall@10 |
|-------|-------------|-----------|
| Popularity (also what CF falls back to with no history) | 0.013 | 0.159 |
| Content features only | 0.101 | 0.546 |
| Hybrid (CF + content) | 0.100 | 0.569 |

A candidate or profile with no history gets a ranked list from content matching, with popularity as a tie-breaker. `Hybrid.recommend_one(candidate_id, profile)` never raises for an unknown id, a missing profile or an empty profile (`python tests/test_cold_start.py`). A worked example is in `notebooks/03_content_and_cold_start.ipynb`.

**Robustness.** On 5 other data seeds (`python src/evaluate_task3.py --robust`) the hybrid beat CF-only on recall@10 every time and on precision@5 in 4 of 5 (seed 2: 0.085 vs 0.089).

**Limits.** The data is generated and hiring depends on skill, location and seniority fit by construction, so content features are expected to help here. The size of the gain says little about real TalentHub data. Validation has only about 100 hired candidates, so weights are noisy (a wider grid chose the same weights). Skill carries the largest weight, so a strong skill match can outrank a location match.

## How stable is the gain? (multi-seed check)

One data seed can flatter or hurt a model, so the whole comparison was repeated on 6 generated datasets. Each seed produces different candidates, roles and applications. For every seed the blend weights are chosen again on that seed's validation window, and the test period is scored once.

Run it yourself (takes about 30 seconds): `python src/evaluate_task3.py --robust` (Task 3 models) or `python src/evaluate_models.py --robust` (Task 2 models).

| Seed | Candidates scored | Popularity P@5 / R@10 | CF only P@5 / R@10 | Hybrid P@5 / R@10 |
|------|-------------------|-----------------------|--------------------|-------------------|
| 42 (main) | 157 | 0.018 / 0.195 | 0.089 / 0.484 | 0.122 / 0.649 |
| 1 | 165 | 0.032 / 0.176 | 0.068 / 0.400 | 0.113 / 0.669 |
| 2 | 167 | 0.037 / 0.170 | 0.089 / 0.428 | 0.085 / 0.529 |
| 3 | 171 | 0.046 / 0.219 | 0.090 / 0.498 | 0.111 / 0.613 |
| 4 | 165 | 0.030 / 0.155 | 0.086 / 0.497 | 0.113 / 0.645 |
| 5 | 149 | 0.036 / 0.206 | 0.087 / 0.457 | 0.107 / 0.548 |
| **Mean** | | **0.033 / 0.187** | **0.085 / 0.461** | **0.109 / 0.609** |
| Range (min to max) | | 0.018-0.046 / 0.155-0.219 | 0.068-0.090 / 0.400-0.498 | 0.085-0.122 / 0.529-0.669 |

How to read it:
- Collaborative filtering beats popularity on every seed, on both metrics. The gain is about 2.6 times on precision@5 and 2.5 times on recall@10 on average. Seed 42 looks better than typical because its popularity baseline is the lowest of the six.
- The hybrid beats CF-only on recall@10 on every seed. On precision@5 it wins on 5 of 6 seeds; on seed 2 it is slightly lower (0.085 vs 0.089), which is within noise at about 165 candidates.
- The size of the gain moves a lot from seed to seed (for example hybrid recall@10 ranges from 0.529 to 0.669), so quote the mean and range rather than a single number. Gains of about 0.01 in precision@5 should not be read as real differences.
- The data is generated, so this measures stability of the method across samples, not performance on real TalentHub candidates.

## Tuning and architecture decision (Task 4)

**Cross-validation.** Three expanding-window folds inside the training period (fit before April, May, June 2026; validate on that month; 45, 33 and 36 hired candidates). The test period is never used for tuning. 48 settings were tried: `min_support` {1, 2, 3}, skill weight {1, 2, 4, 8}, location and seniority weight {0, 0.5, 1, 2}. The score is the mean over folds of (precision@5 + recall@10) / 2. The selection rule was fixed before running: the simplest setting within one standard error of the best.

**Tuning log:** [`docs/tuning_log.csv`](docs/tuning_log.csv) has every setting with its three fold scores, mean, standard deviation, and the chosen row marked (`chosen = True`). The same log is shown in `notebooks/04_tuning_and_decision.ipynb`.

| Setting | Best CV mean over the other settings |
|---------|------|
| Skill weight 1 / 2 / 4 / 8 | 0.318 / 0.332 / 0.350 / 0.343 |
| Location and seniority weight 0 / 0.5 / 1 / 2 | 0.321 / 0.346 / 0.350 / 0.331 |
| min_support 1 / 2 / 3 | 0.350 / 0.342 / 0.346 |

Gains flatten at skill weight 4 and a small location and seniority weight; `min_support` makes no real difference.

**Chosen settings:** `min_support = 3`, skill weight 4, location and seniority weight 0.5 (CV mean 0.346, std 0.039; the best mean was 0.350 with a standard error of 0.008, and 4 of 48 settings were within one standard error).

| Approach | CV score | Test precision@5 | Test recall@10 |
|----------|----------|------------------|----------------|
| **Hybrid CF + content (chosen)** | 0.346 | 0.110 | 0.648 |
| Task 3 hand-picked settings | 0.339 (rank 7 of 48) | 0.122 | 0.649 |
| SVD instead of item-item CF | 0.337 | 0.103 | 0.629 |
| Rule-based matcher | 0.214 | 0.087 | 0.370 |

**Honest result:** tuning did not produce a measurable gain. The chosen settings and the Task 3 settings are within noise of each other on 157 test candidates (precision@5 0.110 vs 0.122, recall@10 0.648 vs 0.649), and the settings were not changed after seeing the test result. Selecting on recall@10 alone would pick a different setting (skill weight 8, no location or seniority), so the choice depends on the metric.

**Architecture decision record:** [`docs/adr/0001-hybrid-recommender.md`](docs/adr/0001-hybrid-recommender.md) compares the hybrid with a rule-based matcher and an SVD model on cost, accuracy and maintenance.

**Saved model:** `models/hybrid_v1.joblib` with `models/hybrid_v1_meta.json`, which records the settings, the data version (sha256 of the three CSV files, id `aad9d2cec6e6`), the training cutoff, CV and test metrics, package versions and the git commit. Load it with:

```python
import sys; sys.path.insert(0, "src")
from model_store import load_model
model, meta = load_model()
model.recommend_one("C0001", k=5)                       # known candidate
model.recommend_one(None, {"skills": "python|sql", "location": "Lahore", "seniority": "junior"}, k=5)   # new profile
```

To rebuild the model with your own Python and package versions (the results are deterministic), run `python src/tune.py`. `python tests/test_model_io.py` checks that the saved model loads and that the data has not changed since it was saved.

## Roadmap

1. FastAPI service with caching, health check and request logging
2. Model card, quality review and handover documentation

## Author

Malik Abbas Ali, Machine Learning internship project for TalentHub Recruiters (Ezitech).
