"""Block weights for the demo's "Similar recipes -> by content" list (item-to-item), added 8 Dec 2026.

The weights in cb_params["weights"] are tuned for personal ranking (NDCG of a user profile, script 05). A list of
recipes similar to ONE recipe is a different task, so its weights are chosen here with two item-to-item checks:
  crowd@10      mean co-rating cosine c_ij / sqrt(n_i n_j) (warm_train) between a recipe and its 10 most similar
                recipes; 400 random recipes with >= 20 training ratings, neighbours among recipes with >= 5.
                It does not use any content feature, so it is an independent check (main criterion).
  same-dish@10  share of the 10 most similar recipes (>= 3 ratings, as in the demo) whose name contains the same dish
                word as the query (29 dish words, up to 40 recipes each). Biased towards the name block (secondary).
Rule: best crowd@10; among grid points within 1% of it, the highest same-dish@10.

  python scripts/05b_tune_similar.py run [FROM:TO]   -> results/cb_similar_weights_part_FROM.csv (about 45 s per point)
  python scripts/05b_tune_similar.py pick            -> results/cb_similar_weights.csv, cb_params["sim_weights"]"""
import sys, json, glob, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, scipy.sparse as sp
from recsys.data import load_split, load_recipes
from recsys.content_based import ContentFeatures

GRID = [(.5, 0, .3, .2, 0), (.6, 0, .4, 0, 0), (.4, .2, .3, .1, 0), (.4, .2, .3, .05, .05), (.4, .3, .3, 0, 0),
        (.5, .2, .3, 0, 0), (.3, .3, .3, .05, .05), (.35, .25, .3, .05, .05), (.4, .2, .3, 0, .1),
        (.3, .25, .35, .05, .05), (.35, .25, .25, .1, .05), (.4, .25, .25, .05, .05), (.3, .4, .2, .1, 0)]
WCOLS = ["w_ing", "w_name", "w_text", "w_nut", "w_time"]
KW = ["tikka masala", "butter chicken", "korma", "lasagna", "carbonara", "guacamole", "banana bread", "gyro", "souvlaki",
      "pad thai", "enchilada", "risotto", "tiramisu", "hummus", "fajita", "meatloaf", "chili con carne", "paella", "pesto",
      "falafel", "biryani", "moussaka", "goulash", "cheesecake", "brownies", "minestrone", "teriyaki", "jambalaya", "gumbo"]
stage = sys.argv[1]

if stage == "run":
    t0 = time.time()
    rec = load_recipes(); ids = rec.recipe_id.values; pos = pd.Index(ids)
    st = pd.read_parquet("data/recipe_stats.parquet").set_index("recipe_id")
    nr = st.n_ratings.reindex(ids).fillna(0).values; valid = nr >= 3
    names = rec.name.fillna("").values.astype(str)
    rng = np.random.default_rng(0); qs = []
    for k in KW:
        m = np.flatnonzero(np.char.find(names, k) >= 0); m = m[valid[m]]
        qs += [(k, i) for i in rng.permutation(m)[:40]]
    tr = load_split("warm_train")
    it, us = pos.get_indexer(tr.recipe_id.values), pd.factorize(tr.user_id)[0]
    R = sp.csr_matrix((np.ones(len(tr), np.float32), (it, us)), shape=(len(ids), us.max() + 1))
    ni = np.asarray(R.sum(1)).ravel(); cand = ni >= 5
    qc = rng.permutation(np.flatnonzero(ni >= 20))[:400]
    lo, hi = (int(x) for x in sys.argv[2].split(":")) if len(sys.argv) > 2 else (0, len(GRID))
    feats = ContentFeatures(GRID[0]); rows = []
    for w in GRID[lo:hi]:
        feats.set_weights(w); same, crowd = [], []
        for k, i in qs:
            s = np.where(valid, feats.sim_to(i), -np.inf); s[i] = -np.inf
            top = np.argpartition(-s, 10)[:10]; same.append(np.mean([k in names[j] for j in top]))
        for i in qc:
            s = np.where(cand, feats.sim_to(i), -np.inf); s[i] = -np.inf
            top = np.argpartition(-s, 10)[:10]
            c = np.asarray((R[top] @ R[i].T).todense()).ravel(); crowd.append(np.mean(c / np.sqrt(ni[top] * ni[i])))
        rows.append({**dict(zip(WCOLS, w)), "crowd10": float(np.mean(crowd)), "same_dish10": float(np.mean(same)),
                     "n_crowd_queries": len(qc), "n_dish_queries": len(qs)})
        print(w, {k: round(v, 4) for k, v in rows[-1].items() if not k.startswith(("w_", "n_"))}, f"({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"results/cb_similar_weights_part_{lo}.csv", index=False)

if stage == "pick":
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/cb_similar_weights_part_*.csv"))]).drop_duplicates(WCOLS)
    assert len(df) == len(GRID), f"{len(df)} of {len(GRID)} grid points found"
    near = df[df.crowd10 >= 0.99 * df.crowd10.max()]
    best = near.sort_values("same_dish10", ascending=False).iloc[0]
    df["chosen"] = (df[WCOLS] == best[WCOLS]).all(1)
    df.sort_values("crowd10", ascending=False).to_csv("results/cb_similar_weights.csv", index=False)
    print(df.sort_values("crowd10", ascending=False).round(4).to_string(index=False))
    P = json.load(open("results/cb_params.json")); P["sim_weights"] = [float(best[c]) for c in WCOLS]
    json.dump(P, open("results/cb_params.json", "w")); print("chosen sim_weights:", P["sim_weights"])
