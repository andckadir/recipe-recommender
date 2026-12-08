import sys, json, time
sys.path.insert(0, ".")
import pandas as pd
from recsys.data import load_split
from recsys.itemknn import ItemKNN
from recsys.content_based import ContentFeatures, ContentBased
from recsys.hybrid import Hybrid
from recsys.evaluation import make_scenarios, evaluate

split = sys.argv[1]
tr = load_split("warm_train")
IK, CBP, HP = (json.load(open(f"results/{n}_params.json")) for n in ("itemknn", "cb", "hybrid"))
R = IK["rating"]
cf_rank = ItemKNN().fit(tr); cf_rank.build_similarity(IK["k"], IK["lam_sh"], IK["alpha"])
cf_rate = ItemKNN().fit(tr); cf_rate.build_similarity(R["k"], R["lam_sh"], R["alpha"]); cf_rate.lam_s = R["lam_s"]
cb = ContentBased(ContentFeatures(CBP["weights"]), k=CBP["k"], centered=True, profile=CBP["profile"], lam_s=CBP["lam_s"]).fit(tr)
hy = Hybrid(cf_rank, cf_rate, cb, beta=HP["beta"]).fit(tr)
rows, t0 = [], time.time()
scs = make_scenarios(split, verbose=False)
for name, g in (("Hybrid", HP["gamma"]), ("Hybrid-pure", HP["gamma_pure"])):
    hy.gamma = g
    for sc in scs:
        rows += evaluate(hy, name, sc)
        print(name, sc.name, sc.k_known, f"({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(f"results/hybrid_{split}.csv", index=False); print("saved")
