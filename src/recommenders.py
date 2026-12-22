"""Recommenders for TalentHub: popularity baseline and item-item collaborative filtering.

Both take the TRAIN applications only and return, for every candidate, a ranked
list of role_ids (top-k), skipping roles the candidate already applied to in training.
"""
import numpy as np
import pandas as pd


def _seen(train):
    return train.groupby("candidate_id")["role_id"].apply(set).to_dict()


def popularity_recs(train, roles, candidates, k=10):
    """Same list for everyone: roles ranked by number of training applications."""
    pop = train.groupby("role_id").size().sort_values(ascending=False)
    ranked = list(pop.index) + [r for r in roles.role_id if r not in pop.index]
    seen = _seen(train)
    return {c: [r for r in ranked if r not in seen.get(c, set())][:k] for c in candidates}


class ItemKNN:
    """Item-item collaborative filtering with cosine similarity.

    Roles are similar if the same candidates applied to them. A candidate's score for a
    role is the sum of its similarity to the roles the candidate already applied to.

    Similarity is built from the TRAIN applications only (never the test period).
    min_support: role pairs with fewer common candidates than this get similarity 0,
    because cosine built from one shared candidate is unreliable on sparse data.
    min_support=2 keeps accuracy about the same while dropping coincidence pairs.
    """

    def __init__(self, min_support=2):
        self.min_support = min_support

    def fit(self, train, roles, candidates):
        self.roles = list(roles.role_id)
        self.candidates = list(candidates)
        ci = {c: i for i, c in enumerate(self.candidates)}
        ri = {r: i for i, r in enumerate(self.roles)}
        M = np.zeros((len(self.candidates), len(self.roles)))
        for c, r in zip(train.candidate_id, train.role_id):
            M[ci[c], ri[r]] = 1.0                      # implicit feedback: applied = 1
        norm = np.linalg.norm(M, axis=0, keepdims=True) + 1e-9
        co = M.T @ M                                   # common candidates per role pair
        sim = (M / norm).T @ (M / norm)                # role x role cosine similarity
        sim[co < self.min_support] = 0.0               # minimum support threshold
        np.fill_diagonal(sim, 0.0)
        self.M, self.sim, self.ci = M, sim, ci
        return self

    def recommend(self, k=10):
        scores = self.M @ self.sim
        scores[self.M > 0] = -1e9                      # never re-recommend applied roles
        return {c: [self.roles[j] for j in np.argsort(-scores[self.ci[c]], kind="stable")[:k]]
                for c in self.candidates}
