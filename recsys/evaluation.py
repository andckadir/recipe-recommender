"""Scenario builder and evaluator shared by every model.

Model API (see recsys/baselines.py):
    fit(train_df)                   learn from warm_train
    prepare(hist_df)                see the ratings known at evaluation time (user_id, recipe_id, rating)
    predict(user_ids, recipe_ids)   -> rating predictions for pairs
    score(user_ids, cand_ids)       -> (len(users), len(cand)) ranking scores
"""
from dataclasses import dataclass
import numpy as np, pandas as pd, scipy.sparse as sp
from .data import load_split
from .metrics import topk_indices, ranking_metrics, bootstrap_ratio


@dataclass
class Scenario:
    name: str          # warm | new_user | new_item
    k_known: int       # revealed ratings per user (new_user only)
    hist: pd.DataFrame # ratings the model may use at evaluation time
    test: pd.DataFrame # ratings to be predicted / ranked
    cand: np.ndarray   # candidate recipe ids that are ranked


def make_scenarios(split="test", verbose=True):
    assert split in ("val", "test")
    tr = load_split("warm_train")
    warm_cands = np.sort(tr.recipe_id.unique())
    scs = []
    te = load_split(f"warm_{split}")
    scs.append(Scenario("warm", 0, tr, te, warm_cands))

    nu = load_split(f"newuser_{split}")
    nu_te = nu[nu["rank"] >= 5]
    in_pool = nu_te.recipe_id.isin(warm_cands)
    if verbose:
        print(f"[{split}] new-user test rows outside candidate pool (recipe has no train rating): "
              f"{(~in_pool).sum()} of {len(nu_te)} -> dropped")
    nu_te = nu_te[in_pool]
    for k in (1, 3, 5):
        hist = pd.concat([tr, nu[nu["rank"] < k][list(tr.columns)]], ignore_index=True)
        scs.append(Scenario("new_user", k, hist, nu_te, warm_cands))

    ni = load_split(f"newitem_{split}")
    known_user = ni.user_id.isin(tr.user_id)
    if verbose:
        print(f"[{split}] new-item test rows by users unseen in train: {(~known_user).sum()} of {len(ni)} -> dropped")
    ni = ni[known_user]
    scs.append(Scenario("new_item", 0, tr, ni, np.sort(ni.recipe_id.unique())))
    return scs


def _rows(sc, model_name, metric, thr, point, lo, hi, n):
    return dict(scenario=sc.name, k_known=sc.k_known, model=model_name, threshold=thr,
                metric=metric, value=point, ci_lo=lo, ci_hi=hi, n_users=n)


def evaluate(model, model_name, sc, ks=(5, 10), thresholds=(4, 5), batch=256,
             seed=0, n_boot=1000, ranking=True, rating=True):
    rng = np.random.default_rng(seed)
    model.prepare(sc.hist)
    test = sc.test
    rows = []

    if rating:
        # ---------------- rating prediction (all test rows) ----------------
        pred = np.clip(model.predict(test.user_id.values, test.recipe_id.values), 1, 5)
        err = pred - test.rating.values.astype(float)
        g = (pd.DataFrame({"u": test.user_id.values, "se": err ** 2, "ae": np.abs(err)})
             .groupby("u").agg(se=("se", "sum"), ae=("ae", "sum"), n=("se", "size")))
        p, lo, hi = bootstrap_ratio(g.se.values, g.n.values, rng, n_boot, np.sqrt)
        rows.append(_rows(sc, model_name, "RMSE", np.nan, p, lo, hi, len(g)))
        p, lo, hi = bootstrap_ratio(g.ae.values, g.n.values, rng, n_boot)
        rows.append(_rows(sc, model_name, "MAE", np.nan, p, lo, hi, len(g)))
    if not ranking:
        return rows

    # ---------------- ranking ----------------
    cand = sc.cand; N = len(cand); kmax = max(ks)
    tmin = min(thresholds)
    users = np.sort(test.loc[test.rating >= tmin, "user_id"].unique())
    upos, cpos = pd.Index(users), pd.Index(cand)

    t = test[test.user_id.isin(users)]
    tr_, tc_ = upos.get_indexer(t.user_id), cpos.get_indexer(t.recipe_id)
    ok = (tr_ >= 0) & (tc_ >= 0)
    R = sp.csr_matrix((t.rating.values[ok].astype(np.int8), (tr_[ok], tc_[ok])), shape=(len(users), N))

    h = sc.hist
    hr, hc = upos.get_indexer(h.user_id), cpos.get_indexer(h.recipe_id)
    ok = (hr >= 0) & (hc >= 0)
    H = sp.csr_matrix((np.ones(ok.sum(), np.int8), (hr[ok], hc[ok])), shape=(len(users), N))

    tie_noise = np.random.default_rng(12345).random(N) * 1e-9   # fixed random tie-breaking
    hits = {thr: [] for thr in thresholds}; nrel = {thr: [] for thr in thresholds}
    seen_items = np.zeros(N, bool)
    for b0 in range(0, len(users), batch):
        b1 = min(b0 + batch, len(users))
        S = np.asarray(model.score(users[b0:b1], cand), dtype=np.float64) + tie_noise
        S[H[b0:b1].toarray() > 0] = -np.inf
        top = topk_indices(S, kmax)
        seen_items[np.unique(top)] = True
        Rd = R[b0:b1].toarray()
        topr = np.take_along_axis(Rd, top, 1)
        for thr in thresholds:
            hits[thr].append(topr >= thr); nrel[thr].append((Rd >= thr).sum(1))

    for thr in thresholds:
        hh = np.vstack(hits[thr]); nr = np.concatenate(nrel[thr])
        m = nr > 0
        res = ranking_metrics(hh[m], nr[m], ks)
        for name, arr in res.items():
            idx_boot = np.empty(n_boot)
            for b in range(n_boot):
                idx_boot[b] = arr[rng.integers(0, len(arr), len(arr))].mean()
            rows.append(_rows(sc, model_name, name, thr, arr.mean(), *np.percentile(idx_boot, [2.5, 97.5]), int(m.sum())))
    rows.append(_rows(sc, model_name, f"Coverage@{kmax}", np.nan, seen_items.mean(), np.nan, np.nan, len(users)))
    return rows
