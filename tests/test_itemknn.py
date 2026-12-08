"""Hand-checkable test: 4 users, 4 items. Item-kNN cosine and scores verified against a brute-force numpy version."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from recsys.itemknn import ItemKNN

rows = [(1,10,5),(1,20,4),(2,10,5),(2,20,5),(2,30,4),(3,20,3),(3,30,5),(4,10,4),(4,40,5)]
tr = pd.DataFrame(rows, columns=["user_id","recipe_id","rating"])
m = ItemKNN(k=10).fit(tr)
items = list(m.item_idx)
X = np.zeros((4,4))
for u,i,_ in rows: X[u-1, items.index(i)] = 1
n = X.sum(0); cos = (X.T@X) / np.sqrt(np.outer(n,n)); np.fill_diagonal(cos, 0)
assert np.allclose(m.S.toarray(), cos, atol=1e-6), (m.S.toarray(), cos)
# user 1 knows items 10 and 20 -> score(30) = cos(30,10)+cos(30,20)
m.prepare(tr)
sc = m.score(np.array([1]), np.array([10,20,30,40]))[0]
exp = cos[:, [0,1]].sum(1)[[0,1,2,3]]            # sum of sims to known items 10, 20
assert np.allclose(sc, exp, atol=1e-6), (sc, exp)
print("item-kNN similarity and score match brute force:", np.round(sc,3))
