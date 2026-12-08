"""Tune SVD on the validation split. Stage 1: factors / reg / epochs / lr on warm-val RMSE.
Stage 2 (fold-in lambda) on new-user val RMSE for k = 1, 3, 5."""
import sys, json, time, itertools
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from recsys.data import load_split
from recsys.svd import SVDModel
from recsys.evaluation import make_scenarios

stage = sys.argv[1]
tr = load_split("warm_train")
scs = {(s.name, s.k_known): s for s in make_scenarios("val", verbose=False)}
rmse = lambda p, y: float(np.sqrt(((np.clip(p, 1, 5) - y) ** 2).mean()))

if stage == "grid":
    sc = scs[("warm", 0)]; rows = []; t0 = time.time()
    for f, reg, ep, lr in itertools.product([20, 50, 100], [0.02, 0.05, 0.1, 0.2], [20, 40], [0.005]):
        m = SVDModel(f, ep, lr, reg).fit(tr); m.prepare(sc.hist)
        r = rmse(m.predict(sc.test.user_id.values, sc.test.recipe_id.values), sc.test.rating.values)
        rows.append(dict(n_factors=f, reg=reg, n_epochs=ep, lr=lr, rmse=r)); print(rows[-1], f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("rmse"); df.to_csv("results/svd_grid.csv", index=False)
    b = df.iloc[0]; json.dump(dict(n_factors=int(b.n_factors), reg=float(b.reg), n_epochs=int(b.n_epochs), lr=float(b.lr)), open("results/svd_params.json", "w"))
    print(df.head(5).to_string(index=False))

if stage == "fold":
    P = json.load(open("results/svd_params.json"))
    out = []
    for lam in [1, 3, 10, 30, 100]:
        m = SVDModel(P["n_factors"], P["n_epochs"], P["lr"], P["reg"], lam_fold=lam).fit(tr)
        rr = {}
        for k in (1, 3, 5):
            sc = scs[("new_user", k)]; m.prepare(sc.hist)
            rr[k] = rmse(m.predict(sc.test.user_id.values, sc.test.recipe_id.values), sc.test.rating.values)
        print("lam_fold", lam, {k: round(v, 4) for k, v in rr.items()}, flush=True); out.append((np.mean(list(rr.values())), lam))
    P["lam_fold"] = min(out)[1]; json.dump(P, open("results/svd_params.json", "w")); print("chosen", P)
