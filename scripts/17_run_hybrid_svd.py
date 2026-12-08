"""Hybrid exactly as specified in the Part 1 report (Eq. 3.4-3.5): SVD as the collaborative part, no popularity term.
beta = 1 is taken from the tuned (item-kNN) hybrid and NOT tuned separately for this variant. Also a gamma = 0.6 variant.
Output: results/hybrid_svd_{split}.csv  (kept apart from all_models_test.csv)."""
import sys, json, time
sys.path.insert(0, ".")
import pandas as pd
from recsys.data import load_split
from recsys.svd import SVDModel
from recsys.content_based import ContentFeatures, ContentBased
from recsys.hybrid import Hybrid
from recsys.evaluation import make_scenarios, evaluate

split = sys.argv[1]
tr = load_split("warm_train")
SP, CBP, HP = (json.load(open(f"results/{n}_params.json")) for n in ("svd", "cb", "hybrid"))
svd = SVDModel(SP["n_factors"], SP["n_epochs"], SP["lr"], SP["reg"], SP["lam_fold"]).fit(tr)
cb = ContentBased(ContentFeatures(CBP["weights"]), k=CBP["k"], centered=True, profile=CBP["profile"], lam_s=CBP["lam_s"]).fit(tr)
hy = Hybrid(svd, svd, cb, beta=HP["beta"]).fit(tr)
rows, t0 = [], time.time()
for name, g in (("Hybrid-SVD (Part 1 spec)", 0.0), ("Hybrid-SVD + popularity", HP["gamma"])):
    hy.gamma = g
    for sc in make_scenarios(split, verbose=False):
        rows += evaluate(hy, name, sc, rating=(g == 0.0))
        print(name, sc.name, sc.k_known, f"({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(f"results/hybrid_svd_{split}.csv", index=False); print("saved")
