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
```

`src/generate_data.py` uses a fixed seed (default 42), so running it twice produces identical files in `data/`.

To open the notebook: `pip install jupyter` and open `notebooks/02_baseline_vs_cf.ipynb`.

## Project status

| # | Task | Status |
|---|------|--------|
| 1 | Sample data generator and ranking metrics | Done |
| 2 | Popularity baseline and collaborative filtering | Done |
| 3 | Content features and cold-start candidates | Planned |
| 4 | Tuning and architecture decision record | Planned |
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
│   └── metrics_note.md            # how recommendations are judged
├── notebooks/
│   └── 02_baseline_vs_cf.ipynb    # baseline vs collaborative filtering
├── src/
│   ├── generate_data.py           # seeded sample data generator
│   ├── metrics.py                 # precision@k, recall@k
│   ├── popularity_baseline.py     # baseline to beat
│   ├── recommenders.py            # popularity + item-item collaborative filtering
│   └── evaluate_models.py         # side-by-side evaluation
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

**Measured gain (seed 42):** the collaborative filtering recommender puts about 5 times more correct roles in the top 5 (0.089 vs 0.018) and finds about 2.5 times more of a candidate's hires in the top 10 (0.484 vs 0.195). It also beat the baseline on 5 other data seeds (`python src/evaluate_models.py --robust`).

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
- A candidate with no applications cannot get collaborative filtering recommendations (cold start). That is Task 3.

## Roadmap

1. Content features (skills, location, seniority) and cold-start handling
2. Tuning and an architecture decision record
3. FastAPI service with caching, health check and request logging
4. Model card and handover documentation

## Author

Malik Abbas Ali, Machine Learning internship project for TalentHub Recruiters (Ezitech).
