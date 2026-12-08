"""Tune the hybrid on validation: beta (alpha = m/(m+beta)) and gamma (popularity weight) for ranking NDCG@10 (>=4).
Objective = mean over warm, new-user k=1,3,5 and new-item (all five scenarios, so the hybrid has to be good everywhere)."""
import sys, json, time, itertools
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from recsys.data import load_split
from recsys.itemknn import ItemKNN
from recsys.content_based import ContentFeatures, ContentBased
from recsys.hybrid import Hybrid
from recsys.evaluation import make_scenarios, evaluate

tr = load_split("warm_train")
IK, CBP = json.load(open("results/itemknn_params.json")), json.load(open("results/cb_params.json"))
R = IK["rating"]
cf_rank = ItemKNN().fit(tr); cf_rank.build_similarity(IK["k"], IK["lam_sh"], IK["alpha"])
cf_rate = ItemKNN().fit(tr); cf_rate.build_similarity(R["k"], R["lam_sh"], R["alpha"]); cf_rate.lam_s = R["lam_s"]
cb = ContentBased(ContentFeatures(CBP["weights"]), k=CBP["k"], centered=True, profile=CBP["profile"], lam_s=CBP["lam_s"]).fit(tr)
hy = Hybrid(cf_rank, cf_rate, cb).fit(tr)
scs = make_scenarios("val", verbose=False); rows = []; t0 = time.time()
for beta, gamma in itertools.product([float(x) for x in sys.argv[1].split(",")], [float(x) for x in sys.argv[2].split(",")]):
    hy.beta, hy.gamma = beta, gamma; res = {}
    for sc in scs:
        r = evaluate(hy, "Hybrid", sc, ks=(10,), thresholds=(4,), n_boot=5, rating=False)
        res[f"{sc.name}{sc.k_known}"] = [x["value"] for x in r if x["metric"] == "NDCG@10"][0]
    rows.append(dict(beta=beta, gamma=gamma, **res, mean=np.mean(list(res.values()))))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, f"({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(sys.argv[3], index=False)
