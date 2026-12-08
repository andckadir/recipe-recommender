"""Item-based collaborative filtering (item-kNN) on interactions.

Similarity (binary interaction vectors, cosine with optional popularity exponent and shrinkage):
    sim(i, j) = c_ij / ( n_i^a * n_j^(1-a) + lam_sh )
  c_ij = number of users who rated both i and j, n_i = number of users who rated i.
  a = 0.5 is plain cosine.  Only the k most similar items are kept for each item.
Ranking score of candidate i for user u:   score(u, i) = sum_{j in H_u} sim(i, j)
  H_u = the recipes u is known to have rated at evaluation time (train history + revealed ratings).
Rating prediction (baseline-adjusted, shrunken neighbourhood average):
    r_hat(u, i) = mu + b_i + b_u + sum_j sim(i,j) (r_uj - mu - b_j - b_u) / (lam_s + sum_j sim(i,j))
Items with no training rating have no neighbours: score 0 (ties broken randomly), r_hat = mu + b_u.
"""
import numpy as np, pandas as pd, scipy.sparse as sp


class ItemKNN:
    def __init__(self, k=50, lam_sh=0.0, alpha=0.5, lam_s=5.0, lam_i=10.0, lam_u=5.0, block=1500):
        self.k, self.lam_sh, self.alpha, self.lam_s = k, lam_sh, alpha, lam_s
        self.lam_i, self.lam_u, self.block = lam_i, lam_u, block

    # ---------------------------------------------------------------- fit
    def fit(self, train):
        self.item_idx = pd.Index(np.sort(train.recipe_id.unique()))
        users = pd.Index(np.sort(train.user_id.unique()))
        ui, ii = users.get_indexer(train.user_id), self.item_idx.get_indexer(train.recipe_id)
        X = sp.csr_matrix((np.ones(len(ui), np.float32), (ui, ii)), shape=(len(users), len(self.item_idx)))
        self.X = X.tocsc()
        self.n_i = np.asarray(X.sum(0)).ravel()
        self.mu = train.rating.mean()
        g = train.assign(ii=ii).groupby("ii").rating.agg(["sum", "size"])
        self.bi = np.zeros(len(self.item_idx))
        self.bi[g.index.values] = (g["sum"] - g["size"] * self.mu).values / (g["size"].values + self.lam_i)
        self._cooc()
        self.build_similarity()
        return self

    def _cooc(self):
        """raw co-occurrence counts, kept as per-block sparse rows (diagonal removed)."""
        Xr = self.X.tocsr(); n = len(self.item_idx); self._C = []
        for b0 in range(0, n, self.block):
            b1 = min(b0 + self.block, n)
            C = (self.X[:, b0:b1].T @ Xr).tocsr()          # (block x n_items)
            # remove diagonal entries
            coo = C.tocoo(); keep = coo.col != (coo.row + b0)
            self._C.append(sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=C.shape))

    def build_similarity(self, k=None, lam_sh=None, alpha=None):
        """(re)build the k-nearest-neighbour similarity matrix from the stored co-occurrence counts."""
        if k is not None: self.k = k
        if lam_sh is not None: self.lam_sh = lam_sh
        if alpha is not None: self.alpha = alpha
        a, n = self.alpha, len(self.item_idx)
        pa, pb = np.power(np.maximum(self.n_i, 1), a), np.power(np.maximum(self.n_i, 1), 1 - a)
        rows, cols, vals = [], [], []
        for bi_, C in enumerate(self._C):
            b0 = bi_ * self.block
            coo = C.tocoo()
            s = coo.data / (pa[coo.row + b0] * pb[coo.col] + self.lam_sh)
            M = sp.csr_matrix((s, (coo.row, coo.col)), shape=C.shape)
            for r in range(M.shape[0]):
                lo, hi = M.indptr[r], M.indptr[r + 1]
                if hi == lo: continue
                d, c = M.data[lo:hi], M.indices[lo:hi]
                if hi - lo > self.k:
                    top = np.argpartition(-d, self.k - 1)[: self.k]; d, c = d[top], c[top]
                rows.append(np.full(len(d), r + b0)); cols.append(c); vals.append(d)
        S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.S = S.astype(np.float32)          # S[i, j] = sim(i, j); row i holds item i's neighbours
        self.ST = self.S.T.tocsc()             # ST[j, i] = sim(i, j)

    # ---------------------------------------------------------------- evaluation-time history
    def prepare(self, hist):
        ipos = self.item_idx.get_indexer(hist.recipe_id.values); ok = ipos >= 0
        h = hist[ok]; ipos = ipos[ok]
        self.users_h = pd.Index(np.sort(hist.user_id.unique()))
        ur = self.users_h.get_indexer(h.user_id.values)
        nU, nI = len(self.users_h), len(self.item_idx)
        self.H = sp.csr_matrix((np.ones(len(ur), np.float32), (ur, ipos)), shape=(nU, nI))
        # user bias from history (item biases removed), damped
        res = h.rating.values - self.mu - self.bi[ipos]
        sums = np.bincount(ur, weights=res, minlength=nU); cnt = np.bincount(ur, minlength=nU)
        self.bu = sums / (cnt + self.lam_u)
        self.Rres = sp.csr_matrix(((res - self.bu[ur]).astype(np.float32), (ur, ipos)), shape=(nU, nI))

    # ---------------------------------------------------------------- prediction
    def _urows(self, users):
        u = self.users_h.get_indexer(np.asarray(users)); return u, u >= 0

    def predict(self, users, items):
        users, items = np.asarray(users), np.asarray(items)
        u, oku = self._urows(users); i = self.item_idx.get_indexer(items); oki = i >= 0
        bu = np.where(oku, self.bu[np.where(oku, u, 0)], 0.0)
        bi = np.where(oki, self.bi[np.where(oki, i, 0)], 0.0)
        pred = self.mu + bu + bi
        m = oku & oki
        if m.any():
            num = np.zeros(len(users)); den = np.zeros(len(users))
            idx = np.where(m)[0]
            for s0 in range(0, len(idx), 20000):
                sel = idx[s0:s0 + 20000]
                Srow = self.S[i[sel]]
                num[sel] = np.asarray(Srow.multiply(self.Rres[u[sel]]).sum(1)).ravel()
                den[sel] = np.asarray(Srow.multiply(self.H[u[sel]]).sum(1)).ravel()
            pred = pred + num / (self.lam_s + den)
        return pred

    def drop_cooc(self):
        """free the raw co-occurrence counts (the demo does not re-tune the similarity)."""
        self._C = None

    def score(self, users, cand):
        u, oku = self._urows(users)
        u = np.where(oku, u, 0)
        H = self.H[u]; H = sp.diags(oku.astype(np.float32)) @ H      # unknown users -> empty history
        i = self.item_idx.get_indexer(np.asarray(cand)); oki = i >= 0
        out = np.zeros((len(u), len(i)))
        if oki.any():
            M = H @ self.ST[:, i[oki]]                                 # only recipes that have neighbours
            out[:, oki] = M.toarray() if sp.issparse(M) else M
        return out
