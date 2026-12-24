"""Content features: how well does a candidate profile match a role?

All three scores are computed from candidates.csv and roles.csv only, so they work for
a candidate with no application history (and for a brand-new profile).
"""
import numpy as np

SENIORITY = ["junior", "mid", "senior", "lead"]


def _skills(s):
    return set(str(s).split("|")) if isinstance(s, str) and s else set()


def skill_overlap(cand_skills, role_skills):
    """Share of the role's required skills that the candidate has (0 to 1)."""
    req = _skills(role_skills)
    return len(_skills(cand_skills) & req) / len(req) if req else 0.0


def location_match(cand_loc, role_loc):
    """1 if same city or the role is Remote, else 0."""
    return 1.0 if (cand_loc == role_loc or role_loc == "Remote") else 0.0


def seniority_match(cand_sen, role_sen):
    """1 for the same level, 0.5 for one level apart, else 0."""
    if cand_sen not in SENIORITY or role_sen not in SENIORITY:
        return 0.0
    gap = abs(SENIORITY.index(cand_sen) - SENIORITY.index(role_sen))
    return 1.0 if gap == 0 else 0.5 if gap == 1 else 0.0


def content_matrices(profiles, roles):
    """Return dict of (n_profiles x n_roles) matrices: skill, location, seniority.
    profiles: DataFrame with skills, location, seniority. roles: roles DataFrame."""
    P, R = profiles.to_dict("records"), roles.to_dict("records")
    skill = np.array([[skill_overlap(p["skills"], r["required_skills"]) for r in R] for p in P])
    loc = np.array([[location_match(p["location"], r["location"]) for r in R] for p in P])
    sen = np.array([[seniority_match(p["seniority"], r["seniority"]) for r in R] for p in P])
    return {"skill": skill, "location": loc, "seniority": sen}
