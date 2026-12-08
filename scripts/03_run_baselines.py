import sys, json, time, itertools
sys.path.insert(0, ".")
import pandas as pd
from recsys.data import load_split
from recsys.evaluation import make_scenarios, evaluate
from recsys.baselines import RandomRanker, GlobalMean, BiasOnly, PopularityCount, BayesAverage

split = sys.argv[1]            # val | test
tr = load_split("warm_train")

# ---- tune bias-only lambdas and Bayes m on warm validation (RMSE) ----
if split == "val":
    warm_val = make_scenarios("val", verbose=False)[0]
    best = (9e9, None)
    for li, lu in itertools.product([2, 5, 10, 25], [2, 5, 10, 25]):
        r = evaluate(BiasOnly(li, lu).fit(tr), "tmp", warm_val, ranking=False, n_boot=20)
        rmse = [x["value"] for x in r if x["metric"] == "RMSE"][0]
        print(f"bias lam_i={li:3d} lam_u={lu:3d}  warm-val RMSE={rmse:.4f}")
        best = min(best, (rmse, (li, lu)))
    best_m = (9e9, None)
    for m in [1, 3, 10, 25]:
        r = evaluate(BayesAverage(m).fit(tr), "tmp", warm_val, ranking=False, n_boot=20)
        rmse = [x["value"] for x in r if x["metric"] == "RMSE"][0]
        print(f"bayes m={m:3d}  warm-val RMSE={rmse:.4f}")
        best_m = min(best_m, (rmse, m))
    params = {"lam_i": best[1][0], "lam_u": best[1][1], "bayes_m": best_m[1]}
    json.dump(params, open("results/baseline_params.json", "w")); print("chosen:", params)
params = json.load(open("results/baseline_params.json"))

models = {
    "GlobalMean": (GlobalMean().fit(tr), False),
    "Random": (RandomRanker().fit(tr), True),
    "PopularityCount": (PopularityCount().fit(tr), True),
    "BayesAverage": (BayesAverage(params["bayes_m"]).fit(tr), True),
    "BiasOnly": (BiasOnly(params["lam_i"], params["lam_u"]).fit(tr), True),
}
rows = []
t0 = time.time()
for sc in make_scenarios(split):
    print(f"== {sc.name} k={sc.k_known}: test rows {len(sc.test)}, users {sc.test.user_id.nunique()}, pool {len(sc.cand)}", flush=True)
    for name, (m, rk) in models.items():
        rows += evaluate(m, name, sc, ranking=rk)
        print(f"   {name:16s} done ({time.time()-t0:.0f}s)", flush=True)
df = pd.DataFrame(rows)
df.to_csv(f"results/baselines_{split}.csv", index=False)
print("saved", len(df), "rows")
