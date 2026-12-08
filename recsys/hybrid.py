"""Hybrid recommender (report Section 3.5): per (user, recipe) pair the weight of the collaborative part is
    alpha(u, i) = m / (m + beta),    m = min(n_u, n_i)
  n_u = ratings the user is known to have at evaluation time, n_i = training ratings of the recipe.
  alpha -> 1 when both user and recipe have plenty of ratings (warm), alpha = 0 for a new recipe or a user with no ratings.

Ranking score:  alpha * CF'(u,i) + (1 - alpha) * CB'(u,i) + gamma * POP'(i)
  CF = item-kNN co-occurrence score, CB = cosine to the user's content profile, POP = log(1 + n_i).
  Each part is rescaled per user to [0, 1] over the candidate pool (CF, POP: divided by the max; CB: min-max)
  so the three parts are comparable. A user with no ratings at all gets the popularity ranking.
Rating prediction:  alpha * CF_rating(u,i) + (1 - alpha) * CB_rating(u,i)   (both are baseline-adjusted predictors).
"""
import numpy as np, pandas as pd


class Hybrid:
    def __init__(self, cf_rank, cf_rate, cb, beta=10.0, gamma=0.0):
        self.cf_rank, self.cf_rate, self.cb, self.beta, self.gamma = cf_rank, cf_rate, cb, beta, gamma

    def fit(self, train):
        c = train.recipe_id.value_counts()
        self.item_ids = pd.Index(c.index.values); self.n_item = c.values.astype(float)
        return self

    def prepare(self, hist):
        self.cf_rank.prepare(hist); self.cf_rate.prepare(hist); self.cb.prepare(hist)
        c = hist.user_id.value_counts()
        self.u_ids = pd.Index(c.index.values); self.n_user = c.values.astype(float)

    def _n_user(self, users):
        p = self.u_ids.get_indexer(np.asarray(users)); return np.where(p >= 0, self.n_user[np.where(p >= 0, p, 0)], 0.0)

    def _n_item(self, items):
        p = self.item_ids.get_indexer(np.asarray(items)); return np.where(p >= 0, self.n_item[np.where(p >= 0, p, 0)], 0.0)

    def _alpha(self, nu, ni):
        m = np.minimum(nu, ni); return m / (m + self.beta)

    @staticmethod
    def _unit(S, minmax=False):
        if minmax:
            lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
            return (S - lo) / np.where(hi - lo > 1e-12, hi - lo, 1.0)
        hi = S.max(1, keepdims=True)
        return S / np.where(hi > 1e-12, hi, 1.0)

    def components(self, users, cand):
        """alpha, normalised CF / CB / popularity parts and the final score (all (len(users), len(cand)))."""
        users, cand = np.asarray(users), np.asarray(cand)
        nu, ni = self._n_user(users), self._n_item(cand)
        alpha = self._alpha(nu[:, None], ni[None, :])
        cf_raw = np.maximum(self.cf_rank.score(users, cand), 0.0)
        cf = self._unit(cf_raw)
        cb_raw = self.cb.score(users, cand)
        cb = self._unit(cb_raw, minmax=True)
        pop = self._unit(np.log1p(ni)[None, :] * np.ones((len(users), 1)))
        S = alpha * cf + (1 - alpha) * cb + self.gamma * pop
        cold = nu == 0
        if cold.any(): S[cold] = pop[cold]
        return dict(alpha=alpha, cf=cf, cf_raw=cf_raw, cb=cb, cb_raw=cb_raw, pop=pop, S=S)

    def score(self, users, cand):
        return self.components(users, cand)["S"]

    def predict(self, users, items):
        users, items = np.asarray(users), np.asarray(items)
        a = self._alpha(self._n_user(users), self._n_item(items))
        return a * self.cf_rate.predict(users, items) + (1 - a) * self.cb.predict(users, items)
