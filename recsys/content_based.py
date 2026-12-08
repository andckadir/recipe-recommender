"""Content-based filtering (report Section 3.3).

Recipe vector = five L2-normalised blocks (ingredients, recipe name, tags/text, nutrition, time) each scaled by sqrt(w_b),
so the dot product of two recipe vectors is  sim(i, j) = sum_b w_b * cos_b(i, j)   (Eq. 3.1, weights sum to 1).
The two sparse blocks (ingredients, name) are stored side by side in `sparse`, the three dense ones in `dense`.
(The name block was added on 8 Dec 2026; before that the name was only part of the tags/text block.)

Rating prediction (Eq. 3.2): similarity-weighted average of the user's ratings on the k most similar rated recipes.
Ranking: cosine between the recipe and the user profile (rating-weighted mean of the rated recipe vectors).
"""
import numpy as np, pandas as pd, scipy.sparse as sp

_RAW = {}


def _load_blocks():
    if not _RAW:
        _RAW["ing"] = sp.load_npz("data/cb_ing.npz").tocsr()
        _RAW["name"] = sp.load_npz("data/cb_name.npz").tocsr()
        _RAW["text"] = np.load("data/cb_text.npy")
        _RAW["nut"] = np.load("data/cb_nut.npy")
        _RAW["time"] = np.load("data/cb_time.npy")
        _RAW["ids"] = np.load("data/cb_ids.npy")
    return _RAW


class ContentFeatures:
    BLOCKS = ("ingredients", "name", "tags_text", "nutrition", "time")

    def __init__(self, weights=(0.35, 0.25, 0.3, 0.05, 0.05)):
        raw = _load_blocks()
        self.index = pd.Index(raw["ids"])
        self.set_weights(weights)

    def set_weights(self, weights):
        raw = _load_blocks()
        w = np.asarray(weights, float)
        if len(w) != len(self.BLOCKS):
            raise ValueError(f"need {len(self.BLOCKS)} block weights {self.BLOCKS}, got {len(w)}")
        w = w / w.sum()
        self.w = w
        s = np.sqrt(w)
        self.sparse = sp.hstack([raw["ing"] * np.float32(s[0]), raw["name"] * np.float32(s[1])]).astype(np.float32).tocsr()
        self.dense = np.hstack([raw["text"] * s[2], raw["nut"] * s[3], raw["time"] * s[4]]).astype(np.float32)

    def sim_to(self, i):
        """Content similarity of recipe position i to every recipe (one row of the item-item matrix)."""
        return np.asarray((self.sparse @ self.sparse[i].T).todense()).ravel() + self.dense @ self.dense[i]


class ContentBased:
    def __init__(self, feats, k=20, centered=False, profile="rating", lam_u=5.0, lam_s=0.0):
        self.f, self.k, self.centered, self.profile, self.lam_u, self.lam_s = feats, k, centered, profile, lam_u, lam_s
        self._cand_key = None

    def fit(self, train, lam_i=10.0):
        self.mu = train.rating.mean()
        # damped recipe bias, used by the baseline-adjusted variant (centered=True); 0 for recipes unseen in train
        g = (train.rating - self.mu).groupby(train.recipe_id.values).agg(["sum", "size"])
        self.b_item = np.zeros(len(self.f.index), dtype=np.float32)
        pos = self.f.index.get_indexer(g.index.values)
        self.b_item[pos] = (g["sum"] / (lam_i + g["size"])).values
        return self

    # ------------------------------------------------------------------ history
    def prepare(self, hist):
        f = self.f
        pos = f.index.get_indexer(hist.recipe_id.values)
        assert (pos >= 0).all(), "history contains recipes without content features"
        users = np.sort(hist.user_id.unique())
        self.uidx = pd.Index(users)
        rows = self.uidx.get_indexer(hist.user_id.values)
        r = hist.rating.values.astype(np.float32)
        order = np.argsort(rows, kind="stable")
        self.h_pos, self.h_r = pos[order], r[order]
        self.h_ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(users)))])
        cnt = np.diff(self.h_ptr)
        self.u_mean = np.add.reduceat(self.h_r, self.h_ptr[:-1]) / cnt
        # damped user baseline mu + b_u (used by the baseline-adjusted variant)
        res = self.h_r - self.mu - self.b_item[self.h_pos]
        self.u_base = self.mu + np.add.reduceat(res, self.h_ptr[:-1]) / (self.lam_u + cnt)
        wts = r if self.profile == "rating" else np.ones_like(r)
        W = sp.csr_matrix((wts, (rows, pos)), shape=(len(users), len(f.index)))
        W = sp.diags(1.0 / np.asarray(W.sum(1)).ravel()) @ W
        self.P_sp = (W @ f.sparse).tocsr().astype(np.float32)
        self.P_d = np.asarray(W @ f.dense, dtype=np.float32)
        self._cand_key = None

    # ------------------------------------------------------------------ rating prediction (Eq. 3.2)
    def predict(self, users, items):
        f = self.f
        users = np.asarray(users); ipos = f.index.get_indexer(np.asarray(items))
        upos = self.uidx.get_indexer(users)
        out = np.full(len(users), self.mu, dtype=float)
        order = np.argsort(upos, kind="stable")
        su = upos[order]
        bounds = np.flatnonzero(np.diff(su)) + 1
        for g in np.split(order, bounds):
            u = upos[g[0]]
            if u < 0 or ipos[g].min() < 0: continue
            a, b = self.h_ptr[u], self.h_ptr[u + 1]
            if b == a: continue
            H, r = self.h_pos[a:b], self.h_r[a:b]
            T = ipos[g]
            sims = (f.sparse[T] @ f.sparse[H].T).toarray() + f.dense[T] @ f.dense[H].T
            sims = np.maximum(sims, 0.0)                    # only positively similar neighbours count
            k = min(self.k, len(H))
            hb = self.b_item[H]
            if k < len(H):
                idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
                s = np.take_along_axis(sims, idx, 1); rr = r[idx]; bb = hb[idx]
            else:
                s, rr, bb = sims, np.broadcast_to(r, sims.shape), np.broadcast_to(hb, sims.shape)
            den = s.sum(1)
            um = self.u_mean[u]
            if self.centered:
                # baseline-adjusted: user mean + recipe bias + similarity-weighted residuals of the neighbours
                ub = self.u_base[u]
                num = (s * (rr - ub - bb)).sum(1)
                pred = ub + self.b_item[T] + np.divide(num, den + self.lam_s, out=np.zeros_like(den), where=den > 1e-9)
            else:
                num = (s * rr).sum(1)
                pred = np.divide(num, den, out=np.full_like(den, um), where=den > 1e-9)
            out[g] = pred
        return out

    # ------------------------------------------------------------------ ranking: cosine to the user profile
    def _cand(self, cand):
        key = (len(cand), int(cand[0]), int(cand[-1]), int(cand.sum()))
        if key != self._cand_key:
            cp = self.f.index.get_indexer(cand)
            self._Xi, self._Xd, self._cand_key = self.f.sparse[cp], self.f.dense[cp], key
        return self._Xi, self._Xd

    def score(self, users, cand):
        Xi, Xd = self._cand(np.asarray(cand))
        upos = self.uidx.get_indexer(np.asarray(users))
        ok = upos >= 0
        up = np.where(ok, upos, 0)
        S = np.asarray(Xi @ self.P_sp[up].T.toarray()).T + self.P_d[up] @ Xd.T
        S[~ok] = 0.0
        return S
