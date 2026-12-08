import sys, json, time
sys.path.insert(0, ".")
import pandas as pd
from recsys.data import load_split
from recsys.itemknn import ItemKNN
from recsys.evaluation import make_scenarios, evaluate

split = sys.argv[1]
P = json.load(open("results/itemknn_params.json")); R = P["rating"]
tr = load_split("warm_train"); m = ItemKNN().fit(tr)
rows, t0 = [], time.time()
scs = make_scenarios(split, verbose=False)
# ranking: tuned (heavy shrinkage) and plain cosine reference; rating: separately tuned config
m.build_similarity(P["k"], P["lam_sh"], P["alpha"])
for sc in scs: rows += evaluate(m, "ItemKNN", sc, rating=False)
print("ranking done", round(time.time() - t0), flush=True)
m.build_similarity(50, 0.0, 0.5)
for sc in scs: rows += evaluate(m, "ItemKNN-cosine", sc, rating=False)
m.build_similarity(R["k"], R["lam_sh"], R["alpha"]); m.lam_s = R["lam_s"]
for sc in scs: rows += evaluate(m, "ItemKNN", sc, ranking=False)
m.build_similarity(50, 0.0, 0.5); m.lam_s = R["lam_s"]          # plain cosine reference, rating prediction too
for sc in scs: rows += evaluate(m, "ItemKNN-cosine", sc, ranking=False)
pd.DataFrame(rows).to_csv(f"results/itemknn_{split}.csv", index=False); print("saved", round(time.time() - t0), "s")
