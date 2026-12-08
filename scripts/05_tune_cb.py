"""Tune the CB block weights (and later k / centring / profile) on the VALIDATION split only.
Objective for weights: geometric mean of NDCG@10 (rating>=4) over warm, new-user (k=3) and new-item,
each on a fixed random sample of users. Five blocks since 8 Dec 2026: ingredients, name, tags/text, nutrition, time.

  python scripts/05_tune_cb.py weights [N_USERS] [FROM:TO]   all grid points, or only grid points FROM..TO-1
                                                             (writes results/cb_tuning_weights_part_FROM.csv)
  python scripts/05_tune_cb.py pick                         merge the parts, choose the best -> cb_params.json
  python scripts/05_tune_cb.py rest                         profile, k, centring, lambda_s (RMSE)
The weights used by the demo's "similar recipes" list are chosen separately (scripts/05b_tune_similar.py)."""
import sys, time, json, itertools
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from recsys.data import load_split
from recsys.content_based import ContentFeatures, ContentBased
from recsys.evaluation import make_scenarios, evaluate, Scenario

N_USERS = int(sys.argv[2]) if len(sys.argv) > 2 else 500
stage = sys.argv[1]
PARAMS = "results/cb_params.json"
GRID = [(1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1),
        (.5, 0, .3, .2, 0), (.6, 0, .4, 0, 0), (.5, .2, .3, 0, 0), (.4, .2, .3, .1, 0), (.35, .25, .3, .05, .05),
        (.45, .1, .3, .15, 0), (.5, .1, .3, .1, 0), (.4, .1, .3, .2, 0), (.4, .2, .2, .2, 0), (.3, .3, .3, .1, 0),
        (.6, .1, .2, .1, 0), (.45, .15, .25, .15, 0), (.5, .15, .2, .15, 0), (.4, .15, .3, .1, .05), (.2, .2, .2, .2, .2),
        (.25, .35, .3, .1, 0), (.2, .4, .3, .1, 0), (.3, .4, .2, .1, 0), (.3, .3, .3, .05, .05), (.3, .3, .4, 0, 0), (.2, .5, .2, .1, 0)]
WCOLS = ["w_ing", "w_name", "w_text", "w_nut", "w_time"]


def load_params():
    import os
    return json.load(open(PARAMS)) if os.path.exists(PARAMS) else {}


def pick(df):
    df = df.sort_values("geo", ascending=False); df.to_csv("results/cb_tuning_weights.csv", index=False)
    print("\nBEST:\n", df.head(4).round(4).to_string(index=False))
    P = load_params(); P["weights"] = [float(df.iloc[0][c]) for c in WCOLS]
    json.dump(P, open(PARAMS, "w"))
tr = load_split("warm_train")

def sub(sc, n, seed=0):
    us = np.random.default_rng(seed).choice(np.sort(sc.test.user_id.unique()), min(n, sc.test.user_id.nunique()), replace=False)
    return Scenario(sc.name, sc.k_known, sc.hist[sc.hist.user_id.isin(us)], sc.test[sc.test.user_id.isin(us)], sc.cand)

scs = {(s.name, s.k_known): s for s in make_scenarios("val", verbose=False)}
rank_sc = {key: sub(scs[key], N_USERS) for key in [("warm", 0), ("new_user", 3), ("new_item", 0)]}
rate_sc = {key: sub(scs[key], N_USERS) for key in [("warm", 0), ("new_user", 3)]}
feats = ContentFeatures()

def rank_obj(weights, **kw):
    feats.set_weights(weights)
    m = ContentBased(feats, **kw).fit(tr)
    out = {}
    for key, sc in rank_sc.items():
        r = pd.DataFrame(evaluate(m, "cb", sc, thresholds=(4,), n_boot=2, rating=False))
        out[key[0]] = r[r.metric == "NDCG@10"].value.iloc[0]
    out["geo"] = float(np.exp(np.mean(np.log(np.maximum(list(out.values()), 1e-6)))))
    return out

if stage == "weights":
    lo, hi = (int(x) for x in sys.argv[3].split(":")) if len(sys.argv) > 3 else (0, len(GRID))
    rows = []; t0 = time.time()
    for w in GRID[lo:hi]:
        o = rank_obj(w); rows.append({**dict(zip(WCOLS, w)), **o})
        print(w, {k: round(v, 4) for k, v in o.items()}, f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    if len(sys.argv) > 3:
        df.to_csv(f"results/cb_tuning_weights_part_{lo}.csv", index=False)
    else:
        pick(df)

if stage == "pick":
    import glob
    parts = sorted(glob.glob("results/cb_tuning_weights_part_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True).drop_duplicates(WCOLS)
    assert len(df) == len(GRID), f"{len(df)} of {len(GRID)} grid points found in {parts}"
    pick(df)

if stage == "rest":
    out = load_params(); w = out["weights"]; out.pop("profile_scores", None)
    for prof in ["rating", "uniform"]:
        o = rank_obj(w, profile=prof); print("profile", prof, {k: round(v, 4) for k, v in o.items()}, flush=True)
        out.setdefault("profile_scores", {})[prof] = o["geo"]
    out["profile"] = max(out["profile_scores"], key=out["profile_scores"].get)
    feats.set_weights(w); best = (9, None); rate3 = {**rate_sc, ("new_item", 0): sub(scs[("new_item", 0)], N_USERS)}
    for k, cen, ls in [(50, False, 0)] + [(k, True, ls) for k in (20, 50) for ls in (3, 10, 20, 40, 100)]:
        m = ContentBased(feats, k=k, centered=cen, lam_s=ls).fit(tr); vals = []
        for key, sc in rate3.items():
            r = pd.DataFrame(evaluate(m, "cb", sc, ranking=False, n_boot=2))
            vals.append(r[r.metric == "RMSE"].value.iloc[0])
        print(f"k={k:3d} centered={cen!s:5s} lam_s={ls:3d}  RMSE warm {vals[0]:.4f}  new_user(k=3) {vals[1]:.4f}  new_item {vals[2]:.4f}", flush=True)
        if cen: best = min(best, (float(np.mean(vals)), (k, cen, ls)))
    out["k"], out["centered"], out["lam_s"] = best[1]
    json.dump(out, open(PARAMS, "w")); print("chosen:", out)
