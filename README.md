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
```

`src/generate_data.py` uses a fixed seed (default 42), so running it twice produces identical files in `data/`.

## Project status

| # | Task | Status |
|---|------|--------|
| 1 | Sample data generator and ranking metrics | Done |
| 2 | Popularity baseline and collaborative filtering | Planned |
| 3 | Content features and cold-start candidates | Planned |
| 4 | Tuning and architecture decision record | Planned |
| 5 | Cached FastAPI service with logging | Planned |
| 6 | Model card, quality review and handover | Planned |

## Repository structure

```
talenthub-recommender/
├── data/                       # generated CSVs
│   ├── candidates.csv
│   ├── roles.csv
│   └── applications.csv
├── docs/
│   └── metrics_note.md         # how recommendations are judged
├── src/
│   ├── generate_data.py        # seeded sample data generator
│   ├── metrics.py              # precision@k, recall@k
│   └── popularity_baseline.py  # baseline to beat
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
- Applications are split by date: before 2026-07-01 is **train**, on or after is **test**.

## Evaluation

A role is **relevant** for a candidate if they applied in the test period and were hired. Metrics: **precision@5** and **recall@10**. Full definitions are in [`docs/metrics_note.md`](docs/metrics_note.md).

| Model | precision@5 | recall@10 | Candidates scored |
|-------|-------------|-----------|-------------------|
| Popularity baseline (seed 42) | 0.018 | 0.195 | 157 |

The popularity baseline ranks roles by training applications and shows the same list to everyone. A recommender must beat it.

## Author

Malik Abbas Ali, Machine Learning internship project for TalentHub Recruiters (Ezitech).
'@ | Set-Content -Path README.md -Encoding UTF8
