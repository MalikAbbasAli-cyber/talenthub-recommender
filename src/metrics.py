"""Ranking metrics used across the project (see docs/metrics_note.md)."""
import numpy as np


def precision_at_k(recommended, relevant, k=5):
    return len(set(recommended[:k]) & set(relevant)) / k


def recall_at_k(recommended, relevant, k=10):
    return len(set(recommended[:k]) & set(relevant)) / len(relevant) if relevant else np.nan


def evaluate(recs_by_candidate, relevant_by_candidate, p_k=5, r_k=10):
    """Mean precision@p_k and recall@r_k over candidates with >=1 relevant test role."""
    p, r = [], []
    for cid, rel in relevant_by_candidate.items():
        if not rel:
            continue
        recs = recs_by_candidate.get(cid, [])
        p.append(precision_at_k(recs, rel, p_k)); r.append(recall_at_k(recs, rel, r_k))
    return {f"precision@{p_k}": float(np.mean(p)), f"recall@{r_k}": float(np.mean(r)),
            "n_candidates": len(p)}
