"""Ranking metrics with binary relevance (vectorised over a batch of users)."""
import numpy as np


def topk_indices(S, kmax):
    """Column indices of the kmax highest scores per row, best first. S: (B, N)."""
    part = np.argpartition(-S, kmax - 1, axis=1)[:, :kmax]
    vals = np.take_along_axis(S, part, 1)
    order = np.argsort(-vals, axis=1, kind="stable")
    return np.take_along_axis(part, order, 1)


def ranking_metrics(hits, n_rel, ks=(5, 10)):
    """hits: (B, Kmax) 0/1 relevance of the recommended items in rank order.
    n_rel: (B,) number of relevant items of each user (must be >= 1).
    Returns {metric name: (B,) array}."""
    hits = np.asarray(hits, dtype=float)
    n_rel = np.asarray(n_rel)
    kmax = hits.shape[1]
    disc = 1.0 / np.log2(np.arange(2, kmax + 2))   # 1/log2(rank+1), rank = 1..kmax
    cum = np.cumsum(disc)
    out = {}
    for k in ks:
        h = hits[:, :k]
        nh = h.sum(1)
        out[f"P@{k}"] = nh / k
        out[f"R@{k}"] = nh / n_rel
        dcg = (h * disc[:k]).sum(1)
        idcg = cum[np.minimum(n_rel, k) - 1]
        out[f"NDCG@{k}"] = dcg / idcg
    return out


def bootstrap_ratio(num, den, rng, n_boot=1000, transform=None):
    """Point estimate and 95% percentile CI of sum(num)/sum(den), resampling users."""
    num = np.asarray(num, float); den = np.asarray(den, float)
    f = transform or (lambda x: x)
    point = f(num.sum() / den.sum())
    U = len(num)
    est = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, U, U)
        est[b] = f(num[idx].sum() / den[idx].sum())
    return point, *np.percentile(est, [2.5, 97.5])
