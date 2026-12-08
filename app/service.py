"""Recommendation service used by the API. The demo currently serves the content-based model;
a hybrid service only has to provide the same methods (search, details, similar, recommend)."""
import json, re, threading
import numpy as np, pandas as pd
from recsys.data import load_split, load_recipes
from recsys.content_based import ContentFeatures, ContentBased

DIET_TAGS = ["vegetarian", "vegan", "gluten-free", "low-calorie", "low-fat", "low-carb", "healthy", "desserts"]


def clean_name(s):
    return " ".join(str(s).split()).title()


class CBService:
    model_name = "content-based"

    def __init__(self):
        P = json.load(open("results/cb_params.json"))
        rec = load_recipes().reset_index(drop=True)
        stats = pd.read_parquet("data/recipe_stats.parquet").set_index("recipe_id")
        disp = pd.read_parquet("data/recipe_display.parquet").set_index("recipe_id")
        self.feats = ContentFeatures(P["weights"])
        # item-to-item "similar recipes" weights (scripts/05b_tune_similar.py); the same object when they are equal
        sw = P.get("sim_weights", P["weights"])
        self.sim_feats = self.feats if list(sw) == list(P["weights"]) else ContentFeatures(sw)
        assert (self.feats.index.values == rec.recipe_id.values).all(), "feature order != recipe order"
        self.ids = rec.recipe_id.values
        self.pos = pd.Index(self.ids)
        self.n_ratings = stats.n_ratings.reindex(self.ids).fillna(0).astype(int).values
        self.mean_rating = stats.mean_rating.reindex(self.ids).fillna(0.0).values
        self.global_mean = float((stats.mean_rating * stats.n_ratings).sum() / stats.n_ratings.sum())
        self.names = [clean_name(x) for x in rec.name]
        self.names_l = pd.Series([x.lower() for x in self.names])
        tagsets = [set(t) for t in rec.tags]
        self.tag_mask = {t: np.fromiter((t in s for s in tagsets), bool, len(rec)) for t in DIET_TAGS}
        self.rec = rec[["n_steps", "n_ingredients", "calories"]]
        self.ingredients = disp.ingredients.reindex(self.ids).values
        self.minutes = disp.minutes.reindex(self.ids).fillna(0).values      # raw minutes; 0 = unknown (data error)
        self.description = disp.description.reindex(self.ids).fillna("").values
        self.steps = disp.steps.reindex(self.ids).values
        tr = load_split("warm_train")
        self.model = ContentBased(self.feats, k=P["k"], centered=True, profile=P["profile"], lam_s=P["lam_s"]).fit(tr)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _loc(self, recipe_id):
        i = self.pos.get_indexer([recipe_id])[0]
        if i < 0:
            raise KeyError(f"unknown recipe_id {recipe_id}")
        return int(i)

    def _item(self, i, score=None):
        r = self.rec.iloc[i]
        tags = [t for t in DIET_TAGS if self.tag_mask[t][i]]
        out = dict(recipe_id=int(self.ids[i]), name=self.names[i], minutes=(int(self.minutes[i]) if self.minutes[i] > 0 else None),
                   n_steps=int(r.n_steps), n_ingredients=int(r.n_ingredients), calories=round(float(r.calories)),
                   n_ratings=int(self.n_ratings[i]), mean_rating=round(float(self.mean_rating[i]), 2),
                   ingredients=list(self.ingredients[i]) if self.ingredients[i] is not None else [],
                   description=self.description[i], diet_tags=tags,
                   steps=[str(x).strip().capitalize() for x in self.steps[i]] if self.steps[i] is not None else [],
                   url=f"https://www.food.com/recipe/{re.sub('[^a-z0-9]+', '-', self.names[i].lower()).strip('-')}-{int(self.ids[i])}")
        if score is not None:
            out["score"] = round(float(score), 4)
        return out

    def _valid_mask(self, min_ratings=0, max_minutes=None, tags=()):
        m = self.n_ratings >= min_ratings
        if max_minutes:
            m &= (self.minutes > 0) & (self.minutes <= max_minutes)
        for t in tags:
            m &= self.tag_mask[t]
        return m

    @staticmethod
    def _top(S, n):
        n = min(n, int((S > -np.inf).sum()))
        idx = np.argpartition(-S, n - 1)[:n]
        return idx[np.argsort(-S[idx])]

    # ------------------------------------------------------------------ public API
    def search(self, q, limit=20):
        toks = q.lower().split()
        if not toks:
            return []
        m = np.ones(len(self.ids), bool)
        for t in toks:
            m &= self.names_l.str.contains(t, regex=False).values
        idx = np.flatnonzero(m)
        idx = idx[np.argsort(-self.n_ratings[idx], kind="stable")][:limit]
        return [self._item(i) for i in idx]

    def details(self, recipe_id):
        return self._item(self._loc(recipe_id))

    def recommend(self, ratings, n=10, min_ratings=0, max_minutes=None, tags=()):
        """ratings: list of (recipe_id, rating). Empty list -> popularity fallback (Bayesian average)."""
        valid = self._valid_mask(min_ratings, max_minutes, tags)
        if not ratings:
            m = 10.0
            S = (self.n_ratings * self.mean_rating + m * self.global_mean) / (self.n_ratings + m)
            S = np.where(valid, S, -np.inf)
            return "popularity", [self._item(i, S[i]) for i in self._top(S, n)]
        locs = [self._loc(r) for r, _ in ratings]
        hist = pd.DataFrame({"user_id": 0, "recipe_id": [int(self.ids[i]) for i in locs],
                             "rating": [float(v) for _, v in ratings]})
        with self._lock:                       # the model keeps per-call state in prepare()
            self.model.prepare(hist)
            S = np.array(self.model.score([0], self.ids)[0], dtype=float)
        S[locs] = -np.inf                      # never recommend what the user already rated
        S[~valid] = -np.inf
        return "content-based", [self._item(i, S[i]) for i in self._top(S, n)]

    def similar(self, recipe_id, n=10, min_ratings=0, max_minutes=None, tags=()):
        return self.recommend([(recipe_id, 5.0)], n, min_ratings, max_minutes, tags)[1]


class HybridService(CBService):
    """Serves the hybrid model (report Section 3.5) and, on request, its building blocks:
    content-based, collaborative (item-kNN) and popularity. Recipes outside warm_train have no collaborative
    signal (alpha = 0), so they can only enter the lists through their content."""
    model_name = "hybrid"
    MODELS = ("hybrid", "content", "collaborative", "popularity")

    def __init__(self):
        super().__init__()
        from recsys.itemknn import ItemKNN
        from recsys.hybrid import Hybrid
        IK, HP = json.load(open("results/itemknn_params.json")), json.load(open("results/hybrid_params.json"))
        tr = load_split("warm_train")
        self.cf = ItemKNN().fit(tr)
        self.cf.build_similarity(IK["k"], IK["lam_sh"], IK["alpha"]); self.cf.drop_cooc()
        self.hy = Hybrid(self.cf, self.cf, self.model, beta=HP["beta"], gamma=HP["gamma"]).fit(tr)
        self.hp = HP
        self.n_train = self.hy._n_item(self.ids)                 # training ratings per recipe (0 = unseen by the CF part)

    def _popularity(self, valid, n):
        m = 10.0
        S = (self.n_ratings * self.mean_rating + m * self.global_mean) / (self.n_ratings + m)
        S = np.where(valid, S, -np.inf)
        return [self._item(i, S[i]) for i in self._top(S, n)]

    def recommend(self, ratings, n=10, min_ratings=0, max_minutes=None, tags=(), model="hybrid"):
        """ratings: list of (recipe_id, rating). Returns (method, items). No ratings -> popularity fallback."""
        if model not in self.MODELS:
            raise ValueError(f"model must be one of {self.MODELS}")
        valid = self._valid_mask(min_ratings, max_minutes, tags)
        if not ratings or model == "popularity":
            return "popularity", self._popularity(valid, n)
        locs = [self._loc(r) for r, _ in ratings]
        valid[locs] = False                                        # never recommend what the user already rated
        cand_pos = np.flatnonzero(valid)
        if len(cand_pos) == 0:
            return model, []
        hist = pd.DataFrame({"user_id": 0, "recipe_id": [int(self.ids[i]) for i in locs],
                             "rating": [float(v) for _, v in ratings]})
        with self._lock:                                           # the models keep per-call state in prepare()
            self.hy.prepare(hist)
            comp = self.hy.components([0], self.ids[cand_pos])
        S = {"hybrid": comp["S"][0], "content": comp["cb_raw"][0], "collaborative": comp["cf_raw"][0]}[model].astype(float)
        if model == "collaborative":
            S = np.where(S > 0, S, -np.inf)                       # recipes without co-rating neighbours have no score
        top = [j for j in self._top(S, n) if S[j] > -np.inf]
        P = cand_pos[top]
        expl = self._explain(P, locs, [float(v) for _, v in ratings])
        out = []
        for t, j in enumerate(top):
            it = self._item(cand_pos[j], S[j])                    # raw model score (scale differs between models)
            sim, src_content, src_crowd = expl[t]
            if model == "content":
                it["similarity"] = round(sim, 3)                  # cosine to the closest rated recipe, 0..1
            kind = {"content": "content", "collaborative": "crowd"}.get(model)
            if model == "hybrid":
                a = float(comp["alpha"][0, j]); g = self.hp["gamma"]
                part = np.array([a * comp["cf"][0, j], (1 - a) * comp["cb"][0, j], g * comp["pop"][0, j]])
                share = part / part.sum() if part.sum() > 0 else np.zeros(3)
                it["parts"] = dict(alpha=round(a, 2), collaborative=round(float(comp["cf"][0, j]), 2),
                                   content=round(float(comp["cb"][0, j]), 2), popularity=round(float(comp["pop"][0, j]), 2),
                                   share=dict(collaborative=round(float(share[0]), 3), content=round(float(share[1]), 3),
                                              popularity=round(float(share[2]), 3)))
                kind = ["crowd", "content", "popular"][int(np.argmax(share))]
            src = {"content": src_content, "crowd": src_crowd}.get(kind)
            if kind == "popular":
                it["because"] = dict(kind="popular")
            elif src is not None and len(locs) > 1:               # with a single picked recipe the reason is obvious
                h, stars = src
                it["because"] = dict(kind=kind, recipe_id=int(self.ids[h]), name=self.names[h], rating=stars)
            it["n_train_ratings"] = int(self.n_train[cand_pos[j]])
            out.append(it)
        return model, out

    def _explain(self, P, locs, stars):
        """For each recommended recipe: cosine to the closest rated recipe (content), and which rated recipe
        contributed most by content and by co-rating (crowd). Only recipes rated 4-5 stars are used as reasons
        (3 stars if there is none); a reason is None when nothing qualifies or nothing is shared."""
        H = np.asarray(locs); r = np.asarray(stars)
        f = self.feats
        C = (f.sparse[P] @ f.sparse[H].T).toarray() + f.dense[P] @ f.dense[H].T    # cosine: every vector has norm 1
        ip, ih = self.cf.item_idx.get_indexer(self.ids[P]), self.cf.item_idx.get_indexer(self.ids[H])
        K = np.zeros((len(P), len(H)))
        okp, okh = ip >= 0, ih >= 0
        if okp.any() and okh.any():
            K[np.ix_(okp, okh)] = self.cf.S[ip[okp]][:, ih[okh]].toarray()
        good = r >= 4 if (r >= 4).any() else r >= 3
        out = []
        for t in range(len(P)):
            sim = float(C[t].max()) if len(H) else 0.0
            c = np.where(good, C[t], -np.inf); k = np.where(good, K[t], 0.0)
            src_c = (int(H[c.argmax()]), int(r[c.argmax()])) if good.any() else None
            src_k = (int(H[k.argmax()]), int(r[k.argmax()])) if k.max() > 0 else None
            out.append((sim, src_c, src_k))
        return out

    def similar(self, recipe_id, n=10, min_ratings=0, max_minutes=None, tags=(), model="content"):
        """item-to-item: 'content' = recipes with similar ingredients/name/text/nutrition (works for any recipe),
        'collaborative' = recipes that the same people rated (needs training ratings), 'hybrid' = both."""
        if model != "content":
            return self.recommend([(recipe_id, 5.0)], n, min_ratings, max_minutes, tags, model)[1]
        i = self._loc(recipe_id)
        S = self.sim_feats.sim_to(i).astype(float)
        others = np.delete(S, i)
        valid = self._valid_mask(min_ratings, max_minutes, tags); valid[i] = False
        S = np.where(valid, S, -np.inf)
        out = []
        for j in self._top(S, n):
            if S[j] == -np.inf:
                break
            it = self._item(j, S[j])
            it["similarity"] = round(float(S[j]), 3)
            # share of all other recipes that are at least this similar (in %), so 0.55 can be read as "top 0.01%"
            it["similarity_top_pct"] = round(100.0 * float((others >= S[j]).mean()), 4)
            it["n_train_ratings"] = int(self.n_train[j])
            out.append(it)
        return out
