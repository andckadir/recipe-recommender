"""Independent naive re-implementation of warm-val PopularityCount P@10/R@10/NDCG@10 and RMSE of BiasOnly,
compared with the vectorised evaluator."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from recsys.data import load_split
from recsys.evaluation import make_scenarios, evaluate
from recsys.baselines import PopularityCount, BiasOnly

tr, te = load_split("warm_train"), load_split("warm_val")
cnt = tr.groupby("recipe_id").size()
pool = cnt.index.values                      # candidate pool = recipes in train
seen = tr.groupby("user_id").recipe_id.apply(set)
rel = te[te.rating >= 4].groupby("user_id").recipe_id.apply(set)
rng = np.random.default_rng(0)
pos = pd.Series(np.arange(len(pool)), index=pool)
cvals = cnt.values.astype(float)
P, R, N = [], [], []
disc = np.array([1 / np.log2(i + 2) for i in range(10)])
for u, relset in rel.items():
    sc_ = cvals + rng.random(len(pool)) * 1e-3             # independent tie-breaking
    s_ = [pos[i] for i in seen.get(u, set())]
    sc_[s_] = -np.inf                                      # remove already-rated recipes
    top = np.argsort(-sc_)[:10]                            # full sort, no argpartition
    h = np.array([1 if pool[j] in relset else 0 for j in top])
    P.append(h.sum() / 10); R.append(h.sum() / len(relset))
    N.append((h * disc).sum() / disc[:min(len(relset), 10)].sum())
print("naive      P@10 %.4f  R@10 %.4f  NDCG@10 %.4f  (users %d)" % (np.mean(P), np.mean(R), np.mean(N), len(P)))

sc = make_scenarios("val", verbose=False)[0]
r = pd.DataFrame(evaluate(PopularityCount().fit(tr), "pop", sc, n_boot=10))
g = lambda m: r[(r.metric == m) & ((r.threshold == 4) | r.threshold.isna())].value.iloc[0]
print("evaluator  P@10 %.4f  R@10 %.4f  NDCG@10 %.4f" % (g("P@10"), g("R@10"), g("NDCG@10")))

# RMSE of BiasOnly by hand
params = json.load(open("results/baseline_params.json"))
b = BiasOnly(params["lam_i"], params["lam_u"]).fit(tr); b.prepare(tr)
mu = tr.rating.mean()
bi = ((tr.rating - mu).groupby(tr.recipe_id).sum() / (params["lam_i"] + tr.groupby("recipe_id").size()))
bu = ((tr.rating - mu - tr.recipe_id.map(bi)).groupby(tr.user_id).sum() / (params["lam_u"] + tr.groupby("user_id").size()))
pred = (mu + te.user_id.map(bu).fillna(0) + te.recipe_id.map(bi).fillna(0)).clip(1, 5)
print("hand RMSE %.4f   evaluator RMSE %.4f" % (np.sqrt(((pred - te.rating) ** 2).mean()),
      pd.DataFrame(evaluate(b, "b", sc, ranking=False, n_boot=10)).query("metric=='RMSE'").value.iloc[0]))
