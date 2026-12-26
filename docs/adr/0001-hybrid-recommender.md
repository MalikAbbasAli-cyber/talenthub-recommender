# ADR 0001: Hybrid item-item collaborative filtering with content matching

**Status:** accepted, 2026-12-26 · **Data:** generated sample data, version `aad9d2cec6e6` · **Model:** `models/hybrid_v1.joblib`

## Context
TalentHub consultants need a ranked shortlist of open roles for a candidate, including candidates who have no application history yet. We have 300 candidates, 120 roles and 2,222 training applications (hires are about 13% of applications), so the data is small and sparse.

## Decision
Score every role as `1.0 * CF + 4 * skill overlap + 0.5 * location match + 0.5 * seniority match`, where CF is item-item cosine similarity on the training applications (role pairs with fewer than 3 common candidates are ignored). A candidate with no history gets CF = 0, so content matching ranks the roles. Settings were chosen by 3-fold expanding-window cross-validation inside the training period (`docs/tuning_log.csv`), using the rule "simplest setting within one standard error of the best". The test period was scored once after the settings were locked.

## Alternatives considered (same folds, same test period)

| Approach | CV score (mean, std) | Test precision@5 | Test recall@10 | Settings |
|---|---|---|---|---|
| **Hybrid item-item CF + content (chosen)** | **0.346 (0.039)** | **0.110** | **0.648** | 3 weights + min_support |
| SVD (matrix factorisation) in place of item-item CF | 0.337 (0.022) | 0.103 | 0.629 | n_components + the same weights |
| Rule-based matcher (location and seniority filters, rank by skill overlap) | 0.214 (0.036) | 0.087 | 0.370 | 1 threshold |

## Trade-offs
- **Cost.** All three are cheap: fitting takes about 0.05 s (mostly building the match features), scoring all 300 candidates 0.003 s, and the saved model is 1.6 MB. Cost does not separate them at this size. The item-item similarity matrix grows with the square of the number of roles, so at tens of thousands of roles an approximate or factorised method would be needed.
- **Accuracy.** Hybrid recall@10 is 0.648 against 0.370 for the rule-based matcher, because the rules cannot learn which roles candidates like us end up hired into. SVD is close to the hybrid (0.629) but not better, and its CV score is within noise of it.
- **Maintenance.** The rule-based matcher is the easiest to explain and edit by hand and needs no retraining, but its accuracy is much lower. The hybrid has to be refit when new applications arrive and has about four numbers to re-tune. It is explainable (each role's score splits into CF and three match parts) and handles cold start. SVD adds a dependency on scikit-learn at training time and a factor count that is harder to explain to consultants.

## Consequences and limits
- **Tuning gains are small.** The best CV score (0.350) and the chosen one (0.346) differ by less than one standard error, and the Task 3 hand-picked settings scored 0.339 (rank 7 of 48). On the test period the chosen settings gave precision@5 0.110 and recall@10 0.648 against 0.122 and 0.649 for the Task 3 settings, a difference within noise with 157 candidates. We kept the pre-declared selection rule and did not switch after seeing the test result.
- **The choice depends on the metric.** Selecting on recall@10 alone would pick min_support 3, skill weight 8 and no location or seniority (test 0.112 / 0.621). Skill overlap is the stable signal; location and seniority add a little.
- **Folds are small** (33 to 45 hired candidates each), and the data is generated with hiring tied to skill, location and seniority, so weights will not transfer to real TalentHub data.
- **Revisit** when real applications are available, when the number of roles grows by orders of magnitude, or when consultants ask for hard filters (for example strict location), which the rule-based matcher already supports.
