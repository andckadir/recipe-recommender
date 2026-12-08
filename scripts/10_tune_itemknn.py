"""Tune item-kNN on the validation split.
Stage 'sim': k, shrinkage, popularity exponent -> val NDCG@10 (relevant >= 4), mean of warm and new-user k=1,3,5.
Stage 'rating': lam_s -> val RMSE (warm + new-user)."""
import sys, json, time, itertools
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from recsys.data import load_split
from recsys.itemknn import ItemKNN
from recsys.evaluation import make_scenarios, evaluate

stage = sys.argv[1]
tr = load_split("warm_train")
scs = [s for s in make_scenarios("val", verbose=False) if s.name != "new_item"]
m = ItemKNN().fit(tr); t0 = time.time()

if stage == "sim":
    rows = []
    for k, sh, a in itertools.product([400, 1000], [1000, 3000, 10000, 100000], [0.5]):
        m.build_similarity(k, sh, a); res = {}
        for sc in scs:
            r = evaluate(m, "ItemKNN", sc, ks=(10,), thresholds=(4,), n_boot=5, rating=False)
            res[f"{sc.name}{sc.k_known}"] = [x["value"] for x in r if x["metric"] == "NDCG@10"][0]
        rows.append(dict(k=k, lam_sh=sh, alpha=a, **res, mean=np.mean(list(res.values()))))
        print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rows[-1].items()}, f"({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv("results/itemknn_grid3.csv", index=False)
    df = pd.DataFrame(rows).sort_values("mean", ascending=False); b = df.iloc[0]
    json.dump(dict(k=int(b.k), lam_sh=float(b.lam_sh), alpha=float(b.alpha)), open("results/itemknn_params.json", "w"))
    print(df.head(5).to_string(index=False))

if stage == "rating":
    P = json.load(open("results/itemknn_params.json")); m.build_similarity(P["k"], P["lam_sh"], P["alpha"])
    out = []
    for lam in [1, 5, 20, 50]:
        m.lam_s = lam; rr = []
        for sc in scs:
            m.prepare(sc.hist)
            p = np.clip(m.predict(sc.test.user_id.values, sc.test.recipe_id.values), 1, 5)
            rr.append(float(np.sqrt(((p - sc.test.rating.values) ** 2).mean())))
        print("lam_s", lam, np.round(rr, 4), flush=True); out.append((np.mean(rr), lam))
    P["lam_s"] = min(out)[1]; json.dump(P, open("results/itemknn_params.json", "w")); print("chosen", P)
