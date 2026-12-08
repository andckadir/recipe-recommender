# A Hybrid Recipe Recommendation System on the Food.com Dataset

CME4418 term project (Dokuz Eylül University), Part 2.
Abdulkadir ANDIÇ (2022510093), Adnan GÖKSU (2022510121).

We compare **content-based filtering**, **collaborative filtering** (SVD matrix factorisation and item-based kNN) and a
**weighted hybrid** on Food.com ratings, in three situations:

- **warm**: known users and known recipes,
- **new user**: a user who has given only 1, 3 or 5 ratings,
- **new item**: a recipe nobody has rated yet.

Two tasks are evaluated: rating prediction (RMSE, MAE) and top-N ranking (Precision, Recall, NDCG at 5 and 10,
catalogue coverage), with 95% bootstrap confidence intervals. A FastAPI + Streamlit demo serves every model.

## Main results (test split, NDCG@10, relevant = rating ≥ 4)

| Model | Warm | New user k=1 | New user k=3 | New user k=5 | New item |
|---|---|---|---|---|---|
| Popularity | 0.0180 | **0.0587** | **0.0592** | 0.0596 | 0.0014 |
| Content-based | 0.0033 | 0.0045 | 0.0079 | 0.0087 | **0.0171** |
| SVD (MF) | 0.0007 | 0.0036 | 0.0035 | 0.0034 | 0.0014 |
| Item-kNN | **0.0221** | 0.0290 | 0.0487 | 0.0581 | 0.0014 |
| Hybrid | **0.0222** | 0.0386 | 0.0554 | **0.0616** | **0.0171** |
| Random | 0.0002 | 0.0017 | 0.0013 | 0.0011 | 0.0016 |

- No single method is best everywhere. For new recipes only content works (about 11× random); the hybrid falls back
  to it there. For warm users item-kNN and the hybrid are best. Popularity is a strong baseline for new users and is
  only matched after about 5 ratings.
- For rating prediction no model beats the simple bias baseline (warm RMSE 0.5618).
- Full tables with confidence intervals: `results/report_tables.md`. Figures: `results/figures/`.
  Every number, decision and deviation from the Part 1 report: `REPORT_BRIEF.md`.

## Quick start (demo)

Requirements: Python 3.10 or newer. The processed data in `data/` and the parameters in `results/` must be present.

```bash
./run_demo.sh            # Linux / macOS
run_demo.bat             # Windows
```

On the first run the script creates `.venv` and installs `requirements.txt`. The API starts on port 8000 (docs at
http://localhost:8000/docs), the UI on http://localhost:8501 (start-up takes about 15 s). Details: `DEMO.md`.

The demo has three tabs:
- **Similar recipes**: pick a recipe and see similar ones by content (ingredients, recipe name, tags/description,
  nutrition), by people (item-kNN: recipes the same users rated) or both (hybrid). Content cards show the similarity
  and "top x%", the share of all 231,637 recipes that are at least this similar.
- **Recommend for me**: rate a few recipes and get hybrid, content, collaborative or popularity recommendations.
- **Compare models**: interactive charts of every offline result, with explanations in Turkish and English.

## Data

Kaggle, "Food.com Recipes and User Interactions" (Majumder et al., 2019): `RAW_recipes.csv` (231,637 recipes) and
`RAW_interactions.csv` (1,132,367 interactions), placed in the project root. They are only needed to rebuild `data/`
(scripts 01, 02 and 07); the demo uses the processed files.

## Project structure

```
recsys/          models and evaluation
  ingredients.py     ingredient name normalisation (core names, content words)
  content_based.py   content-based model (5 feature blocks, weighted cosine)
  baselines.py       random, global mean, bias only, popularity count, Bayesian average
  svd.py             biased matrix factorisation (Surprise) with fold-in for new users
  itemknn.py         item-based kNN (ranking and rating configurations)
  hybrid.py          alpha = m / (m + beta) weighted hybrid with a popularity term
  evaluation.py      scenarios, ranking and rating metrics, bootstrap CIs
scripts/         the pipeline, numbered in run order (see below)
data/            splits and content features (generated)
results/         all numbers, chosen parameters, logs, report tables and figures (generated)
app/             FastAPI service (api.py, service.py) and Streamlit UI
tests/           unit tests, an independent evaluator cross-check, API and UI tests
docs/            text of the report brief (REPORT_BRIEF.md = this text + the generated tables)
v2/              notes on the 8 December 2026 update (in Turkish)
```

## Reproducing all results

Run from the project root. Each step takes seconds to about 3 minutes on a 2-core, 3 GB machine.

```bash
python scripts/01_explore.py                 # dataset counts
python scripts/02_preprocess.py              # cleaning, ingredient normalisation, splits (seed 42)
python scripts/03_run_baselines.py val ; python scripts/03_run_baselines.py test
python scripts/04_build_cb_features.py       # content feature blocks
python scripts/05_tune_cb.py weights ; python scripts/05_tune_cb.py rest
python scripts/05b_tune_similar.py run 0:3   # ... 3:6, 6:9, 9:12, 12:13, then:
python scripts/05b_tune_similar.py pick      # weights of the demo's similar-recipe list
python scripts/06_run_cb.py val ; python scripts/06_run_cb.py test
python scripts/07_build_demo_data.py
python scripts/08_tune_svd.py grid ; python scripts/08_tune_svd.py fold
python scripts/09_run_svd.py val ; python scripts/09_run_svd.py test
python scripts/10_tune_itemknn.py sim ; python scripts/11_tune_itemknn_rating.py
python scripts/12_run_itemknn.py val ; python scripts/12_run_itemknn.py test
python scripts/13_tune_hybrid.py 3,10 0 results/hybrid_grid_a.csv
python scripts/13_tune_hybrid.py 0.3,1,3 0,0.1,0.3 results/hybrid_grid_b.csv
python scripts/13_tune_hybrid.py 1 0.6,1,2,5 results/hybrid_grid_c.csv
python scripts/14_run_hybrid.py test
python scripts/17_run_hybrid_svd.py test     # the hybrid exactly as specified in Part 1 (SVD + content)
python scripts/18_collect_results.py         # -> results/all_models_test.csv
python scripts/15_figures.py ; python scripts/16_report_tables.py
```

All hyper-parameters are chosen on the validation split; the test split is only used for the final tables.

## Tests

```bash
python tests/test_metrics.py          # metric unit tests
python tests/crosscheck_evaluator.py  # independent numpy re-implementation of the evaluator
python tests/test_itemknn.py          # item-kNN against a brute-force version
python tests/test_ingredients.py      # ingredient normalisation
python tests/test_api.py              # API
python tests/test_ui.py               # headless Streamlit (starts the API itself)
python tests/test_compare_toggles.py  # "Compare models" tab
```

## Notes

- **8 December 2026 update:** the content-based features were rebuilt (ingredient normalisation fixed, recipe name as
  its own block). Content-based and hybrid results changed (new-item NDCG@10 0.0124 → 0.0171); everything else is
  unchanged. Before/after comparison: table T17 in `results/report_tables.md`; details in `v2/v2_guncellemeler.md`.
- **AI assistance:** the code, the experiments and the report brief were produced by Abdulkadir working with an AI
  assistant (Claude, by Anthropic) in chat-based sessions on 6–8 December 2026.
- The dataset ends in 2018 and is mostly American; recipe links to Food.com are built from the name and id, and a few
  recipes may no longer exist there.
