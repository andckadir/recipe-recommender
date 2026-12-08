import sys, json, time
sys.path.insert(0, ".")
import pandas as pd
from recsys.data import load_split
from recsys.content_based import ContentFeatures, ContentBased
from recsys.evaluation import make_scenarios, evaluate

split = sys.argv[1]
P = json.load(open("results/cb_params.json"))
tr = load_split("warm_train")
feats = ContentFeatures(P["weights"])
models = {
    # Eq. 3.2 exactly as written in the report (plain similarity-weighted average)
    "CB-plain": ContentBased(feats, k=P["k"], centered=False, profile=P["profile"]).fit(tr),
    # baseline-adjusted version with similarity shrinkage (used in the hybrid)
    "CB": ContentBased(feats, k=P["k"], centered=True, profile=P["profile"], lam_s=P["lam_s"]).fit(tr),
}
rows, t0 = [], time.time()
for sc in make_scenarios(split, verbose=False):
    for name, m in models.items():
        rows += evaluate(m, name, sc, ranking=(name == "CB"))     # ranking score is identical for both variants
    print(f"{sc.name} k={sc.k_known} done ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(f"results/cb_{split}.csv", index=False)
print("saved")
