"""Demo-only data: per-recipe rating statistics (all cleaned interactions) and raw ingredient lists and preparation steps for display."""
import ast
import pandas as pd

inter = pd.read_csv("RAW_interactions.csv", usecols=["user_id", "recipe_id", "rating"])
inter = inter[inter.rating > 0].drop_duplicates(["user_id", "recipe_id"])
stats = inter.groupby("recipe_id").rating.agg(n_ratings="size", mean_rating="mean").reset_index()
stats.to_parquet("data/recipe_stats.parquet", index=False)
print("stats:", len(stats), "recipes with ratings")

d = pd.read_csv("RAW_recipes.csv", usecols=["id", "minutes", "ingredients", "description", "steps"]).rename(columns={"id": "recipe_id"})
d["ingredients"] = d.ingredients.apply(ast.literal_eval)
d["steps"] = d.steps.apply(ast.literal_eval)
d["description"] = d.description.fillna("").str.slice(0, 300)
d.to_parquet("data/recipe_display.parquet", index=False)
print("display:", len(d))
