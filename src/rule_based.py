"""Alternative for the architecture decision: a simple rule-based matcher (no learning).

A role is eligible if the location matches (same city or Remote), the seniority is the same
or one level apart, and skill overlap is at least `min_overlap`. Eligible roles are ranked by
skill overlap, then seniority match, then popularity. Roles the candidate already applied to
are skipped. It needs no training data except the popularity tie-break.
"""
import numpy as np
from features import content_matrices


class RuleBased:
    def __init__(self, min_overlap=0.25):
        self.min_overlap = min_overlap

    def fit(self, train, roles, candidates_df):
        self.roles = list(roles.role_id)
        self.cands = list(candidates_df.candidate_id)
        c = content_matrices(candidates_df.reset_index(drop=True), roles)
        ci = {x: i for i, x in enumerate(self.cands)}; ri = {r: i for i, r in enumerate(self.roles)}
        seen = np.zeros((len(self.cands), len(self.roles)), bool)
        for a, b in zip(train.candidate_id, train.role_id):
            seen[ci[a], ri[b]] = True
        pop = train.groupby("role_id").size().reindex(self.roles).fillna(0).to_numpy()
        pop = pop / pop.max() if pop.max() > 0 else pop
        eligible = (c["location"] == 1) & (c["seniority"] >= 0.5) & (c["skill"] >= self.min_overlap)
        # lexicographic rank folded into one number: skill, then seniority, then popularity
        self.S = np.where(eligible, 1 + c["skill"] + 0.01 * c["seniority"] + 1e-4 * pop, 1e-4 * pop)
        self.S[seen] = -1e9
        self.ci = ci
        return self

    def recommend(self, k=10):
        return {c: [self.roles[j] for j in np.argsort(-self.S[i], kind="stable")[:k]]
                for i, c in enumerate(self.cands)}
