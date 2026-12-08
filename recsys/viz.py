"""Shared look for result figures (report PNGs and the demo's comparison tab).
Each model keeps one colour everywhere (colour follows the model, never its rank). Categorical palette validated
for colour-vision deficiency (adjacent CVD dE >= 11.8 light / 10.1 dark); light colours below 3:1 contrast are always
backed by direct labels or a table."""
MAIN = ["PopularityCount", "CB", "SVD", "ItemKNN", "Hybrid"]
LABEL = {"PopularityCount": "Popularity", "CB": "Content-based", "SVD": "SVD (MF)", "ItemKNN": "Item-kNN",
         "Hybrid": "Hybrid", "Random": "Random", "BiasOnly": "Bias only", "GlobalMean": "Global mean",
         "BayesAverage": "Bayes average", "CB-plain": "CB (Eq. 3.2 plain)", "ItemKNN-cosine": "Item-kNN (plain cosine)",
         "Hybrid-pure": "Hybrid without popularity term"}
LIGHT = {"Hybrid": "#257de0", "CB": "#f47230", "ItemKNN": "#00b894", "PopularityCount": "#f2a600", "SVD": "#ee7fac",
         # baselines take the palette's remaining hues; ablation variants a darker step of their parent's hue
         "BiasOnly": "#008a17", "GlobalMean": "#6a4ce2", "BayesAverage": "#ec4647", "Random": "#9a9a9a",
         "CB-plain": "#a3461a", "ItemKNN-cosine": "#007a5e", "Hybrid-pure": "#16509a"}
DARK = {"Hybrid": "#338ced", "CB": "#e76624", "ItemKNN": "#00a888", "PopularityCount": "#d28e05", "SVD": "#e24d8b",
        "BiasOnly": "#0aac23", "GlobalMean": "#9887ef", "BayesAverage": "#eb6263", "Random": "#7a7a7a",
        "CB-plain": "#a0461a", "ItemKNN-cosine": "#006d58", "Hybrid-pure": "#2660b5"}
VARIANTS = ("CB-plain", "ItemKNN-cosine", "Hybrid-pure")      # also drawn dashed in line charts
GREY = {"light": "#9a9a9a", "dark": "#7a7a7a"}          # baselines and ablation variants share a neutral
SCEN = [("warm", 0, "Warm"), ("new_user", 1, "New user, 1 rating"), ("new_user", 3, "New user, 3 ratings"),
        ("new_user", 5, "New user, 5 ratings"), ("new_item", 0, "New recipe")]


def color(model, mode="light"):
    return (LIGHT if mode == "light" else DARK).get(model, GREY[mode])
