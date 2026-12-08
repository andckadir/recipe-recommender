"""Preprocessing + the three evaluation splits (warm / new-user / new-item).

Protocol (agreed):
  * drop rating==0 and duplicate (user, recipe) pairs
  * warm core = users and recipes with >=5 ratings (iterated until stable)
  * new-item: 10% of warm-core recipes (test) + 5% (validation); ALL their ratings are held out
  * new-user: 10% of warm users (test) + 5% (validation), chosen among users with >=10 ratings
    on non-new-item recipes; ALL their ratings are held out of training.
    Ratings are shuffled once (fixed seed); first k (1,3,5) are "revealed", ranks >=5 are the
    test ratings, identical for every k.
  * remaining ratings: random 80/10/10 train/val/test. Val/test rows are kept only when the user and the
    recipe each have >=5 TRAIN ratings (definition of 'warm start').
"""
import ast, json, re
import numpy as np, pandas as pd
import sys
sys.path.insert(0, ".")

SEED = 42
rng = np.random.default_rng(SEED)
OUT = "data"

# ------------------------------------------------------------------ interactions
inter = pd.read_csv("RAW_interactions.csv", usecols=["user_id","recipe_id","date","rating"])
n_raw = len(inter)
inter = inter[inter.rating > 0].drop_duplicates(["user_id","recipe_id"]).reset_index(drop=True)
print("raw:", n_raw, " after dropping zero/duplicates:", len(inter))

w = inter
while True:
    uc = w.groupby("user_id").size(); ic = w.groupby("recipe_id").size()
    keep = w.user_id.map(uc).ge(5) & w.recipe_id.map(ic).ge(5)
    if keep.all(): break
    w = w[keep]
core = w.reset_index(drop=True)
print("warm core:", len(core), "ratings,", core.user_id.nunique(), "users,", core.recipe_id.nunique(), "recipes")

# ------------------------------------------------------------------ choose new-item recipes
core_recipes = np.sort(core.recipe_id.unique())
perm = rng.permutation(core_recipes)
n_ni_test, n_ni_val = round(0.10*len(perm)), round(0.05*len(perm))
ni_test_ids = set(perm[:n_ni_test]); ni_val_ids = set(perm[n_ni_test:n_ni_test+n_ni_val])
ni_all = ni_test_ids | ni_val_ids

# ------------------------------------------------------------------ choose new-user users
core_users = np.sort(core.user_id.unique())
cnt_non_ni = core[~core.recipe_id.isin(ni_all)].groupby("user_id").size()
eligible = np.sort(cnt_non_ni[cnt_non_ni >= 10].index.values)
eperm = rng.permutation(eligible)
n_nu_test, n_nu_val = round(0.10*len(core_users)), round(0.05*len(core_users))
nu_test_ids = set(eperm[:n_nu_test]); nu_val_ids = set(eperm[n_nu_test:n_nu_test+n_nu_val])
nu_all = nu_test_ids | nu_val_ids
print(f"new-item recipes: test {len(ni_test_ids)}, val {len(ni_val_ids)} | "
      f"new-user users: eligible {len(eligible)}, test {len(nu_test_ids)}, val {len(nu_val_ids)}")

# ------------------------------------------------------------------ assign every rating to exactly one place
u_nu = core.user_id.isin(nu_all); i_ni = core.recipe_id.isin(ni_all)
dropped_overlap = (u_nu & i_ni).sum()
nu_rows = core[u_nu & ~i_ni].copy()
ni_rows = core[~u_nu & i_ni].copy()
warm_pool = core[~u_nu & ~i_ni].copy()
print("ratings dropped (new-user x new-item overlap):", dropped_overlap)

# new-user: shuffle each user's ratings once; rank 0..n-1 (first k are revealed)
nu_rows = nu_rows.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
nu_rows["rank"] = nu_rows.groupby("user_id").cumcount()
nu_test = nu_rows[nu_rows.user_id.isin(nu_test_ids)]
nu_val = nu_rows[nu_rows.user_id.isin(nu_val_ids)]
ni_test = ni_rows[ni_rows.recipe_id.isin(ni_test_ids)]
ni_val = ni_rows[ni_rows.recipe_id.isin(ni_val_ids)]

# warm 80/10/10
r = rng.random(len(warm_pool))
tr = warm_pool[r < 0.8]; va = warm_pool[(r >= 0.8) & (r < 0.9)]; te = warm_pool[r >= 0.9]
uc_tr = tr.groupby("user_id").size(); ic_tr = tr.groupby("recipe_id").size()
def warm_filter(df):
    return df[df.user_id.map(uc_tr).fillna(0).ge(5) & df.recipe_id.map(ic_tr).fillna(0).ge(5)]
va_w, te_w = warm_filter(va), warm_filter(te)
print(f"warm: train {len(tr)}, val {len(va)}->{len(va_w)}, test {len(te)}->{len(te_w)} (rows kept with >=5 train ratings)")

# ------------------------------------------------------------------ leakage checks
train_users, train_recipes = set(tr.user_id), set(tr.recipe_id)
assert not (train_users & nu_all), "new-user users leaked into train"
assert not (train_recipes & ni_all), "new-item recipes leaked into train"
assert not (set(nu_test.user_id) & set(nu_val.user_id))
assert not (set(ni_test.recipe_id) & set(ni_val.recipe_id))
assert (nu_test.groupby("user_id").size() >= 10).all()
print("leakage checks passed")

# ------------------------------------------------------------------ recipes
rec = pd.read_csv("RAW_recipes.csv",
                  usecols=["name","id","minutes","tags","nutrition","n_steps","description","ingredients","n_ingredients"])
rec = rec.rename(columns={"id":"recipe_id"})
for c in ["tags","nutrition","ingredients"]:
    rec[c] = rec[c].apply(ast.literal_eval)
nut_cols = ["calories","total_fat_pdv","sugar_pdv","sodium_pdv","protein_pdv","sat_fat_pdv","carb_pdv"]
nut = pd.DataFrame(rec.nutrition.tolist(), columns=nut_cols)
rec = pd.concat([rec.drop(columns="nutrition").reset_index(drop=True), nut], axis=1)

# outliers: winsorise at 1st / 99th percentile (before any log transform)
clip_cols = ["minutes","n_steps","n_ingredients"] + nut_cols
bounds = {}
for c in clip_cols:
    lo, hi = rec[c].quantile([0.01, 0.99]); bounds[c] = (float(lo), float(hi))
    rec[c] = rec[c].clip(lo, hi)

# ingredient names: lowercase, tidy, lemmatise plural words only (recsys/ingredients.py). All names are kept here;
# names / words used in fewer than 5 recipes are dropped when the features are built (scripts/04, min_df = 5).
from recsys.ingredients import normalise, core as ing_core, tokens as ing_tokens
rec["ingredients_norm"] = rec.ingredients.apply(lambda L: sorted({normalise(x) for x in L if normalise(x)}))
rec["description"] = rec.description.fillna("")
cnt = lambda it: pd.Series(list(it)).value_counts()
f_full = cnt(x for L in rec.ingredients_norm for x in L)
f_core = cnt(c for L in rec.ingredients_norm for c in {ing_core(x) for x in L})
f_word = cnt(t for L in rec.ingredients_norm for t in {t for x in L for t in ing_tokens(x)})
ing_vocab = {"raw_strings": int(len({x for L in rec.ingredients for x in L})), "normalised_names": int(len(f_full)),
             "core_names": int(len(f_core)), "core_names_ge5": int((f_core >= 5).sum()),
             "words": int(len(f_word)), "words_ge5": int((f_word >= 5).sum())}
print("ingredient vocabulary:", ing_vocab)
print("recipes with 0 ingredients:", int((rec.ingredients_norm.str.len() == 0).sum()))
rec = rec.drop(columns="ingredients")

# ------------------------------------------------------------------ save
import os; os.makedirs(OUT, exist_ok=True)
keepcols = ["user_id","recipe_id","rating","date"]
tr[keepcols].to_parquet(f"{OUT}/warm_train.parquet", index=False)
va_w[keepcols].to_parquet(f"{OUT}/warm_val.parquet", index=False)
te_w[keepcols].to_parquet(f"{OUT}/warm_test.parquet", index=False)
nu_val[keepcols+["rank"]].to_parquet(f"{OUT}/newuser_val.parquet", index=False)
nu_test[keepcols+["rank"]].to_parquet(f"{OUT}/newuser_test.parquet", index=False)
ni_val[keepcols].to_parquet(f"{OUT}/newitem_val.parquet", index=False)
ni_test[keepcols].to_parquet(f"{OUT}/newitem_test.parquet", index=False)
rec.to_parquet(f"{OUT}/recipes_clean.parquet", index=False)
core_ids = {"warm_core_recipes": [int(x) for x in core_recipes]}
pd.Series(core_recipes, name="recipe_id").to_frame().to_parquet(f"{OUT}/warm_core_recipes.parquet", index=False)

summary = {
 "seed": SEED, "raw_rows": int(n_raw), "clean_rows": int(len(inter)),
 "warm_core": {"ratings": int(len(core)), "users": int(core.user_id.nunique()), "recipes": int(core.recipe_id.nunique())},
 "new_item": {"test_recipes": len(ni_test_ids), "val_recipes": len(ni_val_ids), "test_ratings": int(len(ni_test)), "val_ratings": int(len(ni_val))},
 "new_user": {"eligible_users": int(len(eligible)), "test_users": len(nu_test_ids), "val_users": len(nu_val_ids),
              "test_ratings": int(len(nu_test)), "val_ratings": int(len(nu_val))},
 "overlap_dropped_ratings": int(dropped_overlap),
 "warm": {"train": int(len(tr)), "val": int(len(va_w)), "test": int(len(te_w)), "val_before_filter": int(len(va)), "test_before_filter": int(len(te))},
 "ingredient_vocab": ing_vocab, "clip_bounds_1_99pct": bounds,
}
json.dump(summary, open("results/02_split_summary.json","w"), indent=1)
print(json.dumps(summary, indent=1)[:1500])
