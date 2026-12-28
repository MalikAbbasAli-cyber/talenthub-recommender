"""Hybrid recommender: collaborative filtering + content matching + popularity fallback.

score = w_cf * CF + w_skill * skill + w_location * location + w_seniority * seniority
- CF score is scaled to 0..1 per candidate (divided by the candidate's best CF score).
- A candidate with no application history gets CF = 0, so content features rank the roles.
- A tiny popularity term breaks ties, so even an empty profile gets a ranked list.
"""
import numpy as np
import pandas as pd
from features import content_matrices
from recommenders import ItemKNN


class Hybrid:
    def __init__(self, weights, min_support=2, cf_model="knn", n_components=10):
        self.w = dict(cf=1.0, skill=0.0, location=0.0, seniority=0.0)
        self.w.update(weights)
        self.min_support = min_support
        self.cf_model = cf_model            # "knn" (item-item, default) or "svd" (alternative)
        self.n_components = n_components

    def fit(self, train, roles, candidates_df, content=None):
        self.roles = list(roles.role_id)
        self.roles_df = roles
        self.cands = list(candidates_df.candidate_id)
        self.cdf = candidates_df.reset_index(drop=True)
        self.knn = ItemKNN(self.min_support).fit(train, roles, self.cands)
        if self.cf_model == "svd":
            from sklearn.decomposition import TruncatedSVD
            k = min(self.n_components, min(self.knn.M.shape) - 1)
            svd = TruncatedSVD(n_components=k, random_state=0).fit(self.knn.M)
            cf = np.clip(svd.inverse_transform(svd.transform(self.knn.M)), 0, None)
        else:
            cf = self.knn.M @ self.knn.sim
        top = cf.max(axis=1, keepdims=True)
        self.cf = np.divide(cf, top, out=np.zeros_like(cf), where=top > 0)  # 0..1, 0 if no history
        self.content = content if content is not None else content_matrices(self.cdf, roles)
        pop = train.groupby("role_id").size().reindex(self.roles).fillna(0).to_numpy()
        self.pop = pop / pop.max() if pop.max() > 0 else pop
        return self

    def _combine(self, cf, content):
        s = self.w["cf"] * cf + 1e-6 * self.pop
        for k in ("skill", "location", "seniority"):
            s = s + self.w[k] * content[k]
        return s

    def scores(self, hide_history=()):
        """Score matrix (candidates x roles). hide_history: candidate ids treated as new."""
        cf, M = self.cf.copy(), self.knn.M.copy()
        for c in hide_history:
            i = self.knn.ci[c]; cf[i] = 0.0; M[i] = 0.0
        S = self._combine(cf, self.content)
        S[M > 0] = -1e9                       # never re-recommend roles already applied to
        return S

    def recommend(self, k=10, hide_history=()):
        S = self.scores(hide_history)
        return {c: [self.roles[j] for j in np.argsort(-S[i], kind="stable")[:k]]
                for i, c in enumerate(self.cands)}

    def recommend_profile(self, profile, k=10):
        """Ranked roles for a brand-new profile (no id, no history). Never raises on missing fields."""
        p = pd.DataFrame([{"skills": profile.get("skills", ""), "location": profile.get("location", ""),
                           "seniority": profile.get("seniority", "")}])
        if isinstance(p.loc[0, "skills"], (list, tuple, set)):
            p.loc[0, "skills"] = "|".join(p.loc[0, "skills"])
        content = {key: m[0] for key, m in content_matrices(p, self.roles_df).items()}
        s = self._combine(np.zeros(len(self.roles)), content)
        return [self.roles[j] for j in np.argsort(-s, kind="stable")[:k]]

    def recommend_one(self, candidate_id=None, profile=None, k=10):
        """Single entry point used by the API later.
        - known candidate id  -> hybrid ranking from their history plus their profile
        - unknown / missing id -> ranking from the given profile (content + popularity)
        - nothing at all       -> popularity list
        Always returns a ranked list of role ids and never raises for missing history."""
        if candidate_id is not None and candidate_id in self.knn.ci:
            i = self.knn.ci[candidate_id]
            return [self.roles[j] for j in np.argsort(-self.scores()[i], kind="stable")[:k]]
        return self.recommend_profile(profile or {}, k)

    def explain_rank(self, candidate_id=None, profile=None, k=10):
        """Top-k roles with the score and its parts (collaborative, skill, location, seniority).
        Known candidate id -> uses their history and profile. Otherwise uses the given profile
        (content features only). Used by the API so consultants can see why a role was ranked."""
        if candidate_id is not None and candidate_id in self.knn.ci:
            i = self.knn.ci[candidate_id]
            cf = self.cf[i]
            content = {key: m[i] for key, m in self.content.items()}
            s = self._combine(cf, content)
            s[self.knn.M[i] > 0] = -1e9
        else:
            p = pd.DataFrame([{"skills": (profile or {}).get("skills", ""), "location": (profile or {}).get("location", ""),
                               "seniority": (profile or {}).get("seniority", "")}])
            if isinstance(p.loc[0, "skills"], (list, tuple, set)):
                p.loc[0, "skills"] = "|".join(p.loc[0, "skills"])
            cf = np.zeros(len(self.roles))
            content = {key: m[0] for key, m in content_matrices(p, self.roles_df).items()}
            s = self._combine(cf, content)
        out = []
        for j in np.argsort(-s, kind="stable")[:k]:
            out.append({"role_id": self.roles[j], "score": float(s[j]), "collaborative": float(cf[j]),
                        "skill_overlap": float(content["skill"][j]), "location_match": float(content["location"][j]),
                        "seniority_match": float(content["seniority"][j])})
        return out
