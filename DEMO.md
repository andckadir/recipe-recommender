# Recipe recommender demo (hybrid)

Run these from the project root (the folder that contains `app/`, `data/`, `recsys/`).

## 1. One-time setup
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Needed files: `data/` (`recipes_clean.parquet`, `cb_*`, `recipe_stats.parquet`, `recipe_display.parquet`,
`warm_train.parquet`) and `results/cb_params.json`, `itemknn_params.json`, `hybrid_params.json`.
They are produced by `scripts/02`, `04`, `07` and the tuning scripts `05`, `10`, `11`, `13`.

## 2. Start
    ./run_demo.sh            # API on :8000, UI on :8501 (start-up takes ~15 s)

or in two terminals:

    python -m uvicorn app.api:app --port 8000
    python -m streamlit run app/streamlit_app.py

Open http://localhost:8501. The API docs are at http://localhost:8000/docs.

## What you can do
- **Find similar recipes**: pick a recipe and choose the sense of "similar":
  *by content* (ingredients, recipe name, tags/description, nutrition; works for recipes nobody has rated; the card
  shows the similarity and "top x%", the share of all recipes that are at least this similar),
  *by people* (item-kNN: recipes the same users rated), or *both* (hybrid).
- **Recommend for me**: rate a few recipes and pick the model: hybrid, content-based only, collaborative only,
  or popularity only. With no ratings you always get the popularity fallback (Bayesian average rating).
  Hybrid cards show alpha (weight of the crowd) and the content / collaborative / popularity parts.
- Sidebar filters: minimum number of ratings (set 0 to let brand-new recipes in), max. preparation time, diet tags.
- Search is live: suggestions appear while you type (press `/` from anywhere to open it; ↑ ↓ Enter, Esc).
  The browser asks the API for them directly, so the API allows CORS from localhost.
- Light / Dark / Auto switch at the top right (Auto follows the OS). Your ratings are kept in the URL, so they survive the switch.

## How the hybrid scores a recipe (see recsys/hybrid.py)
    alpha = m / (m + beta),  m = min(your ratings, the recipe's training ratings),  beta = 1
    score = alpha * collaborative + (1 - alpha) * content + gamma * popularity,  gamma = 0.6
Recipes without training ratings get alpha = 0, so they are judged by their content only.

## Tests
    python tests/test_api.py      # API
    python tests/test_ui.py       # headless Streamlit
    python tests/test_itemknn.py  # item-kNN against a brute-force version

## Compare models tab and report figures
The third tab reads `results/all_models_test.csv` directly (no API needed): a "which method is good at what" table,
a share-of-best heatmap, an interactive bar chart with 95% CIs (any metric, relevance 4+ or 5 stars, any models),
the new-user learning curve, accuracy vs. variety, and the report PNGs with download buttons.
Regenerate the PNGs with `python scripts/15_figures.py` (written to `results/figures/`).
