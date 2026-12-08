import sys
import pandas as pd, numpy as np

D = "."
inter = pd.read_csv(f"{D}/RAW_interactions.csv", usecols=["user_id","recipe_id","date","rating"])
rec = pd.read_csv(f"{D}/RAW_recipes.csv", usecols=["id","minutes","n_steps","n_ingredients","nutrition"])

print("interactions rows:", len(inter))
print("users:", inter.user_id.nunique(), " recipes rated:", inter.recipe_id.nunique())
print("recipes in recipe file:", len(rec), " unique ids:", rec.id.nunique())
print("date range:", inter.date.min(), inter.date.max())
print("\nrating distribution:")
print(inter.rating.value_counts(normalize=True).sort_index().round(4).to_string())
print("\nduplicate (user,recipe) pairs:", inter.duplicated(["user_id","recipe_id"]).sum())
print("zero ratings:", (inter.rating==0).sum())

nz = inter[inter.rating>0].drop_duplicates(["user_id","recipe_id"])
print("\nafter dropping zero + duplicates:", len(nz))
nu, ni = nz.user_id.nunique(), nz.recipe_id.nunique()
print("users:", nu, "recipes:", ni, "density: %.2e" % (len(nz)/(nu*len(rec))))
uc = nz.groupby("user_id").size(); ic = nz.groupby("recipe_id").size()
print("\nratings per user: median", uc.median(), " mean %.2f" % uc.mean(), " max", uc.max())
for k in [1,2,3,5,10,20]:
    print(f"  users with >={k} ratings: {(uc>=k).sum()} ({(uc>=k).mean():.1%})")
print("ratings per recipe: median", ic.median(), " mean %.2f" % ic.mean(), " max", ic.max())
for k in [1,2,3,5,10,20]:
    print(f"  recipes with >={k} ratings: {(ic>=k).sum()} ({(ic>=k).sum()/len(rec):.1%} of all recipes)")
print("recipes with 0 ratings:", len(rec) - ni)

# warm core: iterative filter users>=5 and recipes>=5
w = nz
while True:
    uc2 = w.groupby("user_id").size(); ic2 = w.groupby("recipe_id").size()
    keep = w.user_id.map(uc2).ge(5) & w.recipe_id.map(ic2).ge(5)
    if keep.all(): break
    w = w[keep]
print("\nwarm core (iterative >=5/>=5): ratings", len(w), " users", w.user_id.nunique(), " recipes", w.recipe_id.nunique())
print("users with >=10 ratings inside warm core:", (w.groupby('user_id').size()>=10).sum())

print("\nrecipe columns:")
print(rec[["minutes","n_steps","n_ingredients"]].describe(percentiles=[.5,.99]).round(1).to_string())
print("minutes > 1 day (1440):", (rec.minutes>1440).sum(), " minutes==0:", (rec.minutes==0).sum())
