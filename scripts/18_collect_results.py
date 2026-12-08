"""results/all_models_test.csv = the test results of every model in one file (read by scripts 15, 16 and the demo's
"Compare models" tab): baselines (03), content-based (06), SVD (09), item-kNN (12) and hybrid (14).
The Part 1 hybrid variants (17, results/hybrid_svd_test.csv) are kept apart, as before. Run after 14, before 15 and 16."""
import pandas as pd

parts = [pd.read_csv(f"results/{n}_test.csv") for n in ("baselines", "cb", "svd", "itemknn", "hybrid")]
A = pd.concat(parts, ignore_index=True)
key = ["scenario", "k_known", "model", "threshold", "metric"]
assert not A.duplicated(key).any(), "the same (scenario, model, metric) appears in two files"
A.to_csv("results/all_models_test.csv", index=False)
print("all_models_test.csv:", len(A), "rows,", A.model.nunique(), "models:", sorted(A.model.unique()))
