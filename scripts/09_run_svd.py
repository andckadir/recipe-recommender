import sys, json, time
sys.path.insert(0, ".")
import pandas as pd
from recsys.data import load_split
from recsys.svd import SVDModel
from recsys.evaluation import make_scenarios, evaluate

split = sys.argv[1]
P = json.load(open("results/svd_params.json"))
tr = load_split("warm_train")
m = SVDModel(P["n_factors"], P["n_epochs"], P["lr"], P["reg"], P["lam_fold"]).fit(tr)
rows, t0 = [], time.time()
for sc in make_scenarios(split, verbose=False):
    rows += evaluate(m, "SVD", sc)
    print(f"{sc.name} k={sc.k_known} done ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(f"results/svd_{split}.csv", index=False); print("saved")
