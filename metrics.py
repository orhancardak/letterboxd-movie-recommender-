"""
metrics.py
----------
Ranking metrics required by the project guide: Precision@k, Recall@k and
Mean Average Precision (MAP@k).

Definitions (for one user, recommended list L of length k, relevant set R):
    Precision@k = |L ∩ R| / k
    Recall@k    = |L ∩ R| / |R|
    AP@k        = (1 / min(|R|, k)) * Σ_{i=1..k} P@i · rel(i)
    MAP@k       = mean of AP@k over all evaluated users
"""
import numpy as np


def precision_at_k(recommended, relevant, k=5):
    rec = list(recommended)[:k]
    return sum(1 for m in rec if m in relevant) / k


def recall_at_k(recommended, relevant, k=5):
    if not relevant:
        return 0.0
    rec = list(recommended)[:k]
    return sum(1 for m in rec if m in relevant) / len(relevant)


def average_precision_at_k(recommended, relevant, k=5):
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for i, m in enumerate(list(recommended)[:k], start=1):
        if m in relevant:
            hits += 1
            score += hits / i          # precision at this cut-off
    return score / min(len(relevant), k)


def evaluate_lists(rec_lists, relevant_sets, k=5, recall_ks=(5, 10)):
    """Mean metrics over users. rec_lists[i] is ranked (len >= max(k, recall_ks))."""
    p, ap, rc = [], [], {kk: [] for kk in recall_ks}
    hit = []
    for rec, rel in zip(rec_lists, relevant_sets):
        p.append(precision_at_k(rec, rel, k))
        ap.append(average_precision_at_k(rec, rel, k))
        hit.append(float(any(m in rel for m in list(rec)[:k])))
        for kk in recall_ks:
            rc[kk].append(recall_at_k(rec, rel, kk))
    out = {f"Precision@{k}": np.mean(p)}
    for kk in recall_ks:
        out[f"Recall@{kk}"] = np.mean(rc[kk])
    out[f"MAP@{k}"] = np.mean(ap)
    out[f"HitRate@{k}"] = np.mean(hit)
    return out, {"precision": np.array(p), "ap": np.array(ap), "recall": np.array(rc[recall_ks[0]])}
