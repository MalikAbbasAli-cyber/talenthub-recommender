# TalentHub Job Recommender

Ranks open roles for a candidate profile. All data is **generated sample data**; no real people or employers.
Project status: **Task 1 of 6** (data and metric definition) done.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py --seed 42     # regenerates data/*.csv identically
python src/popularity_baseline.py         # prints baseline precision@5 / recall@10
```

## Contents
| Path | Purpose |
|---|---|
| `src/generate_data.py` | Seeded generator: 300 candidates, 120 roles, 4,000 applications |
| `src/metrics.py` | precision@k and recall@k |
| `src/popularity_baseline.py` | Baseline to beat |
| `data/` | `candidates.csv`, `roles.csv`, `applications.csv` |
| `docs/metrics_note.md` | How recommendations are judged |

## Data fields
- **candidates:** `candidate_id, skills (pipe-separated), location, seniority, years_experience`
- **roles:** `role_id, title, required_skills, location, seniority, posted_date`
- **applications:** `application_id, candidate_id, role_id, applied_date, hired (0/1), split (train/test)`

## How the data is made realistic
- Skills come from five families (data, software, finance, marketing, HR) with some shared skills (e.g. SQL, Excel) and occasional cross-family skills.
- Candidates mostly apply within their own family, and some roles are far more visible than others, which creates a popularity signal.
- Hire probability rises with fit (skill overlap 60%, location 20%, seniority 20%).
- Train/test split is by date (cutoff 2026-07-01).

## Roadmap
1. Data and metric (this task) 2. Baseline + collaborative filtering 3. Content features and cold start 4. Tuning and ADR 5. Cached FastAPI with logging 6. Model card and handover
