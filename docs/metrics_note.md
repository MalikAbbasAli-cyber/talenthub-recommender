# Metrics note: how recommendations will be judged

**Audience:** TalentHub consultants. **Data:** generated sample data only.

## What a good recommendation means
A consultant opens a candidate profile and sees a ranked shortlist of open roles. The list is
good if the roles the candidate would actually be **hired into** appear near the top, because
consultants read the first few items and rarely scroll further.

## Evaluation setup
- Applications before **2026-07-01** are the **training period**; applications on or after are the **test period**.
- A role is **relevant** for a candidate if they applied to it in the test period and `hired = 1`.
- Roles the candidate already applied to in training are not recommended again.
- Only candidates with at least one relevant test role are scored (157 candidates in the current sample).
- The test period is never used to build rankings, which prevents leakage.

## Metrics
| Metric | Definition | Why it matters |
|---|---|---|
| **precision@5** | relevant roles in the top 5 / 5 | Is the first screen of the shortlist useful? |
| **recall@10** | relevant roles in the top 10 / all relevant roles | Does the shortlist miss roles the candidate would be hired into? |

Both are averaged across scored candidates. Code: `src/metrics.py`.

Precision@5 is expected to be low in absolute terms: most candidates have only one or two hires in
the test period, so even a perfect list scores at most (hires / 5). Compare models to each
other and to the baseline, not to 1.0.

## Popularity baseline (the number to beat)
Rank roles by the number of **training-period applications** they received and show the same
list to every candidate (minus roles they already applied to). It needs no candidate
information, so it is what a consultant could do without any tool. A recommender is only worth
deploying if it clearly beats it for the same candidates and the same test period.

**Current baseline (seed 42):** precision@5 = 0.018, recall@10 = 0.195 (`python src/popularity_baseline.py`).

## Known limitations
- Hires are sparse (about 13% of applications), so results are noisy; report the number of candidates scored.
- Sample data is generated, so scores indicate method quality, not real-world performance.
