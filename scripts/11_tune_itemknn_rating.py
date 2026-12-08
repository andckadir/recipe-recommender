"""Item-kNN rating-prediction config (separate from the ranking config: heavy shrinkage makes sims ~0 and r_hat -> bias baseline)."""
import sys, json, itertools
sys.path.insert(0, ".")
import numpy as np
from recsys.data import load_split
from recsys.itemknn import ItemKNN
from recsys.evaluation import make_scenarios
tr = load_split("warm_train")
scs = [s for s in make_scenarios("val", verbose=False) if s.name != "new_item"]
m = ItemKNN().fit(tr); res = []
for k, sh in itertools.product([20, 50, 200], [0, 5, 20]):
    m.build_similarity(k, sh, 0.5)
    for lam in [0.5, 2, 5, 20]:
        m.lam_s = lam; rr = []
        for sc in scs:
            m.prepare(sc.hist)
            p = np.clip(m.predict(sc.test.user_id.values, sc.test.recipe_id.values), 1, 5)
            rr.append(float(np.sqrt(((p - sc.test.rating.values) ** 2).mean())))
        res.append((np.mean(rr), k, sh, lam, rr)); print(k, sh, lam, np.round(rr, 4), flush=True)
b = min(res); P = json.load(open("results/itemknn_params.json"))
P["rating"] = dict(k=b[1], lam_sh=b[2], alpha=0.5, lam_s=b[3]); json.dump(P, open("results/itemknn_params.json", "w")); print("chosen", P)
