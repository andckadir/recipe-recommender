import sys; sys.path.insert(0, ".")
import numpy as np
from recsys.metrics import ranking_metrics, topk_indices

# Worked example from the session: Ayse's relevant items are {A, B}; model puts only A in its top 10.
hits = np.zeros((1, 10)); hits[0, 2] = 1          # A at rank 3
m = ranking_metrics(hits, np.array([2]), ks=(5, 10))
assert np.isclose(m["P@10"][0], 0.1) and np.isclose(m["R@10"][0], 0.5)
assert np.isclose(m["NDCG@10"][0], (1/np.log2(4)) / (1 + 1/np.log2(3)))
# perfect ranking -> NDCG 1
h = np.zeros((1, 10)); h[0, :2] = 1
assert np.isclose(ranking_metrics(h, np.array([2]))["NDCG@10"][0], 1.0)
# more relevant items than K: ideal fills all K
h = np.ones((1, 10)); assert np.isclose(ranking_metrics(h, np.array([50]))["NDCG@5"][0], 1.0)

# vectorised top-k + metrics == naive python loops on random data
rng = np.random.default_rng(1)
B, N, K = 40, 200, 10
S = rng.random((B, N)); rel = rng.random((B, N)) < 0.05
rel[:, 0] = True
top = topk_indices(S, K)
hh = np.take_along_axis(rel, top, 1); nrel = rel.sum(1)
vec = ranking_metrics(hh, nrel, ks=(5, 10))
for u in range(B):
    order = np.argsort(-S[u])[:K]
    assert (order == top[u]).all()
    for k in (5, 10):
        r = rel[u, order[:k]]
        dcg = sum(r[i] / np.log2(i + 2) for i in range(k))
        idcg = sum(1 / np.log2(i + 2) for i in range(min(nrel[u], k)))
        assert np.isclose(vec[f"P@{k}"][u], r.sum() / k)
        assert np.isclose(vec[f"R@{k}"][u], r.sum() / nrel[u])
        assert np.isclose(vec[f"NDCG@{k}"][u], dcg / idcg)
print("metric tests passed")
