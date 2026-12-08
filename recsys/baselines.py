"""Baseline recommenders. All follow the model API documented in evaluation.py."""
import numpy as np, pandas as pd


def _lookup(index, values, ids, default=0.0):
    pos = index.get_indexer(ids)
    out = np.full(len(ids), default, dtype=float)
    ok = pos >= 0
    out[ok] = values[pos[ok]]
    return out


class RandomRanker:
    """Per-user random ranking; predicts the global mean."""
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def fit(self, train): self.mu = train.rating.mean(); return self
    def prepare(self, hist): pass
    def predict(self, users, items): return np.full(len(users), self.mu)
    def score(self, users, cand): return self.rng.random((len(users), len(cand)))


class GlobalMean:
    """Rating prediction only (constant), so it is evaluated without ranking."""
    def fit(self, train): self.mu = train.rating.mean(); return self
    def prepare(self, hist): pass
    def predict(self, users, items): return np.full(len(users), self.mu)


class BiasOnly:
    """mu + b_i + b_u with damped (regularised) means.
    b_i = sum(r - mu) / (lam_i + n_i)  from train;  b_u is computed from the history known at evaluation time."""
    def __init__(self, lam_i=10.0, lam_u=10.0): self.lam_i, self.lam_u = lam_i, lam_u
    def fit(self, train):
        self.mu = train.rating.mean()
        g = train.assign(d=train.rating - self.mu).groupby("recipe_id").d.agg(["sum", "size"])
        self.item_idx = g.index
        self.b_i = (g["sum"] / (self.lam_i + g["size"])).values
        return self
    def prepare(self, hist):
        bi = _lookup(self.item_idx, self.b_i, hist.recipe_id.values)
        d = pd.Series(hist.rating.values - self.mu - bi).groupby(hist.user_id.values).agg(["sum", "size"])
        self.user_idx = d.index
        self.b_u = (d["sum"] / (self.lam_u + d["size"])).values
    def predict(self, users, items):
        return (self.mu + _lookup(self.user_idx, self.b_u, users)
                + _lookup(self.item_idx, self.b_i, items))
    def score(self, users, cand):
        bu = _lookup(self.user_idx, self.b_u, users)
        bi = _lookup(self.item_idx, self.b_i, cand)
        return bu[:, None] + bi[None, :]


class PopularityCount:
    """Rank by number of training ratings (most rated first). Predicts the global mean."""
    def fit(self, train):
        self.mu = train.rating.mean()
        c = train.groupby("recipe_id").size()
        self.item_idx, self.cnt = c.index, c.values.astype(float)
        return self
    def prepare(self, hist): pass
    def predict(self, users, items): return np.full(len(users), self.mu)
    def score(self, users, cand):
        return np.tile(_lookup(self.item_idx, self.cnt, cand), (len(users), 1))


class BayesAverage:
    """Bayesian (damped) average rating of the recipe: (n*mean_i + m*mu) / (n + m).
    Used for ranking and as an item-only rating predictor. This is also the popularity fallback of the hybrid."""
    def __init__(self, m=10.0): self.m = m
    def fit(self, train):
        self.mu = train.rating.mean()
        g = train.groupby("recipe_id").rating.agg(["sum", "size"])
        self.item_idx = g.index
        self.val = ((g["sum"] + self.m * self.mu) / (g["size"] + self.m)).values
        return self
    def prepare(self, hist): pass
    def predict(self, users, items): return _lookup(self.item_idx, self.val, items, default=self.mu)
    def score(self, users, cand):
        return np.tile(_lookup(self.item_idx, self.val, cand, default=self.mu), (len(users), 1))
