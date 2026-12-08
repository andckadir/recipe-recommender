"""Collaborative filtering with biased matrix factorisation (report Section 3.4, Eq. 3.3):
    r_hat(u, i) = mu + b_u + b_i + q_i . p_u
Trained with Surprise's SVD (regularised SGD). Users unseen in training get (b_u, p_u) by *fold-in*:
with all item parameters frozen, a ridge regression on the user's known ratings,
    min  sum_j (r_j - mu - b_j - b_u - q_j . p)^2 + lam * (b_u^2 + |p|^2)
Unseen recipes have b_i = 0, q_i = 0, so only mu + b_u can be predicted for them.
"""
import numpy as np, pandas as pd
from surprise import SVD, Dataset, Reader


class SVDModel:
    def __init__(self, n_factors=100, n_epochs=30, lr=0.005, reg=0.05, lam_fold=10.0, seed=0):
        self.n_factors, self.n_epochs, self.lr, self.reg, self.lam_fold, self.seed = n_factors, n_epochs, lr, reg, lam_fold, seed

    def fit(self, train):
        data = Dataset.load_from_df(train[["user_id", "recipe_id", "rating"]], Reader(rating_scale=(1, 5)))
        ts = data.build_full_trainset()
        algo = SVD(n_factors=self.n_factors, n_epochs=self.n_epochs, lr_all=self.lr, reg_all=self.reg,
                   random_state=self.seed, verbose=False)
        algo.fit(ts)
        self.mu = ts.global_mean
        self.train_users = pd.Index([ts.to_raw_uid(i) for i in range(ts.n_users)])
        self.item_idx = pd.Index([ts.to_raw_iid(i) for i in range(ts.n_items)])
        self.bu0, self.pu0 = algo.bu.astype(np.float64), algo.pu.astype(np.float64)
        self.bi, self.qi = algo.bi.astype(np.float64), algo.qi.astype(np.float64)
        return self

    # ------------------------------------------------------------------ evaluation-time history / fold-in
    def prepare(self, hist):
        known = self.train_users.get_indexer(hist.user_id.values) >= 0
        new = hist[~known]
        self.folded = pd.Index([], dtype=hist.user_id.dtype)
        bu, pu = self.bu0, self.pu0
        if len(new):
            ipos = self.item_idx.get_indexer(new.recipe_id.values)
            ok = ipos >= 0
            new, ipos = new[ok], ipos[ok]
            users = np.sort(new.user_id.unique())
            f = self.n_factors
            fb, fp = np.zeros(len(users)), np.zeros((len(users), f))
            urow = pd.Index(users).get_indexer(new.user_id.values)
            order = np.argsort(urow, kind="stable")
            urow, ipos = urow[order], ipos[order]
            resid = (new.rating.values[order] - self.mu - self.bi[ipos]).astype(np.float64)
            X = np.hstack([np.ones((len(ipos), 1)), self.qi[ipos]])
            bounds = np.concatenate([[0], np.cumsum(np.bincount(urow, minlength=len(users)))])
            for u in range(len(users)):
                a, b = bounds[u], bounds[u + 1]
                if b == a: continue
                Xu = X[a:b]
                theta = np.linalg.solve(Xu.T @ Xu + self.lam_fold * np.eye(f + 1), Xu.T @ resid[a:b])
                fb[u], fp[u] = theta[0], theta[1:]
            self.folded = pd.Index(users)
            bu, pu = np.concatenate([self.bu0, fb]), np.vstack([self.pu0, fp])
        self.users_all = self.train_users.append(self.folded)
        self.bu, self.pu = bu, pu

    # ------------------------------------------------------------------ prediction
    def _user(self, users):
        u = self.users_all.get_indexer(np.asarray(users))
        ok = u >= 0; u = np.where(ok, u, 0)
        return np.where(ok, self.bu[u], 0.0), np.where(ok[:, None], self.pu[u], 0.0)

    def predict(self, users, items):
        bu, pu = self._user(users)
        i = self.item_idx.get_indexer(np.asarray(items)); ok = i >= 0; i = np.where(ok, i, 0)
        bi = np.where(ok, self.bi[i], 0.0)
        dot = np.where(ok, (pu * self.qi[i]).sum(1), 0.0)
        return self.mu + bu + bi + dot

    def score(self, users, cand):
        bu, pu = self._user(users)
        i = self.item_idx.get_indexer(np.asarray(cand)); ok = i >= 0; i = np.where(ok, i, 0)
        bi = np.where(ok, self.bi[i], 0.0)
        Q = np.where(ok[:, None], self.qi[i], 0.0)
        return self.mu + bu[:, None] + bi[None, :] + pu @ Q.T
