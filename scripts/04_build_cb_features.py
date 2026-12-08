"""Five feature blocks of the content-based recipe representation (report Table 3.1, extended on 8 Dec 2026).
Every block is L2-normalised per recipe; block weights are applied later in recsys/content_based.py.

  1) ingredients  TF-IDF over the core name of every ingredient ("chicken breast") and its content words
                  ("chicken", "breast"), see recsys/ingredients.py; terms used in < 5 recipes are dropped
  2) name         TF-IDF over the words and word pairs of the recipe name (min_df 3)        [added 8 Dec]
                  without a leading owner part ("kittencal s famous greek salad" -> "famous greek salad"), otherwise
                  recipes by the same author look alike
  3) tags + text  TF-IDF over tags + description (the name now has its own block), truncated SVD to 64 dims
  4) nutrition    log transform + z-score of the seven nutrition values
  5) time         log transform + min-max of minutes, n_steps, n_ingredients, then mean-centred
The whole script runs in about 30 s and always rebuilds every block."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from recsys.data import load_recipes
from recsys.ingredients import core, tokens

t0 = time.time()
rec = load_recipes()
print("recipes:", len(rec), flush=True)
log = lambda m: print(f"{m} ({time.time()-t0:.0f}s)", flush=True)

# 1) ingredients: core names + content words
docs = [["C:" + core(x) for x in L] + ["T:" + t for x in L for t in tokens(x)] for L in rec.ingredients_norm]
tf = TfidfVectorizer(analyzer=lambda x: x, lowercase=False, min_df=5, sublinear_tf=True, dtype=np.float32)
ing = normalize(tf.fit_transform(docs)).astype(np.float32).tocsr()
voc = tf.get_feature_names_out()
sp.save_npz("data/cb_ing.npz", ing)
log(f"ingredients block {ing.shape} ({sum(v.startswith('C:') for v in voc)} core names + "
    f"{sum(v.startswith('T:') for v in voc)} words), nnz/row {ing.nnz/ing.shape[0]:.1f}, empty rows {(ing.getnnz(1) == 0).sum()}")

# 2) recipe name, without a leading owner part: everything up to an "s" (from "'s") among the first four words
def strip_owner(name):
    w = str(name).split()
    k = next((j for j, t in enumerate(w[:4]) if t == "s" and j > 0), None)
    return " ".join(w[k + 1:]) if k is not None and k + 1 < len(w) else " ".join(w)


names = rec.name.fillna("").map(strip_owner)
print("recipe names with an owner part removed:", int((names != rec.name.fillna("").map(lambda x: " ".join(str(x).split()))).sum()))
nv = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, sublinear_tf=True, dtype=np.float32,
                     token_pattern=r"(?u)\b[a-z][a-z]+\b")
name = normalize(nv.fit_transform(names)).astype(np.float32).tocsr()
sp.save_npz("data/cb_name.npz", name)
log(f"name block {name.shape}, nnz/row {name.nnz/name.shape[0]:.1f}, empty rows {(name.getnnz(1) == 0).sum()}")

# 3) tags + description: TF-IDF, then truncated SVD
docs = (rec.tags.apply(lambda t: " ".join(x.replace("-", "_") for x in t)) + " " + rec.description.str.slice(0, 600)).tolist()
tv = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.5, max_features=20000, sublinear_tf=True, dtype=np.float32)
Xt = tv.fit_transform(docs).tocsr(); sp.save_npz("data/cb_text_tfidf.npz", Xt); log(f"text tf-idf {Xt.shape}")
svd = TruncatedSVD(n_components=64, random_state=0, algorithm="randomized", n_iter=3)
text = svd.fit_transform(Xt)
print("text SVD explained variance: %.3f" % svd.explained_variance_ratio_.sum())
np.save("data/cb_text.npy", normalize(text).astype(np.float32)); log("text SVD block saved")

# 4) nutrition: log transform + z-score
ncols = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "sat_fat_pdv", "carb_pdv"]
z = np.log1p(rec[ncols].values.astype(float)); z = (z - z.mean(0)) / z.std(0)
np.save("data/cb_nut.npy", normalize(z).astype(np.float32))
# 5) time / complexity: log transform + min-max, then mean-centred (so cosine is informative)
v = np.log1p(rec[["minutes", "n_steps", "n_ingredients"]].values.astype(float))
v = (v - v.min(0)) / (v.max(0) - v.min(0))
np.save("data/cb_time.npy", normalize(v - v.mean(0)).astype(np.float32))
np.save("data/cb_ids.npy", rec.recipe_id.values); log("nutrition + time blocks saved")
print("DONE")
