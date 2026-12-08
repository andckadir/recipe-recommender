"""Report figures -> results/figures/*.png (test split unless noted). Run after all *_test.csv files exist."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recsys.viz import MAIN, LABEL, SCEN, color
from matplotlib.ticker import FuncFormatter
TICK = ["Warm", "New user\n1 rating", "New user\n3 ratings", "New user\n5 ratings", "New recipe"]

OUT = "results/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight"})
A = pd.read_csv("results/all_models_test.csv")


def get(metric, thr=None, models=None):
    d = A[A.metric == metric]
    if thr is not None: d = d[d.threshold == thr]
    if models is not None: d = d[d.model.isin(models)]
    return d


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("saved", name)


# 1. ranking quality per scenario ------------------------------------------------------------------------
def fig_ndcg(thr):
    d = get("NDCG@10", thr, MAIN + ["Random"]); models = MAIN + ["Random"]
    fig, ax = plt.subplots(figsize=(9.5, 4.2)); w = .8 / len(models); x = np.arange(len(SCEN))
    for j, m in enumerate(models):
        r = [d[(d.model == m) & (d.scenario == s) & (d.k_known == k)].iloc[0] for s, k, _ in SCEN]
        v = np.array([q.value for q in r]); lo = v - [q.ci_lo for q in r]; hi = np.array([q.ci_hi for q in r]) - v
        ax.bar(x + (j - (len(models) - 1) / 2) * w, v, w, color=color(m), edgecolor="white", linewidth=1,
               label=LABEL[m], yerr=[lo, hi], error_kw=dict(ecolor="#555555", elinewidth=.8, capsize=1.5))
    ax.set_xticks(x, TICK); ax.set_ylabel(f"NDCG@10 (relevant = rating {'≥ 4' if thr == 4 else '5'})")
    ax.grid(axis="x", visible=False); ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=9)
    ax.set_title("Ranking quality by scenario (test, 95% bootstrap CI)", loc="left", pad=28, fontsize=11)
    save(fig, f"fig1_ndcg10_by_scenario{'' if thr == 4 else '_5star'}")


# 2. new-user learning curve ------------------------------------------------------------------------------
def fig_curve():
    d = get("NDCG@10", 4, MAIN); fig, ax = plt.subplots(figsize=(6.6, 4.2)); ks = [1, 3, 5]; ends = []
    for m in MAIN:
        r = d[(d.model == m) & (d.scenario == "new_user")].set_index("k_known").loc[ks]
        ax.fill_between(ks, r.ci_lo, r.ci_hi, color=color(m), alpha=.12, linewidth=0)
        ax.plot(ks, r.value, "-o", color=color(m), lw=2, ms=6, mec="white", mew=1.5)
        ends.append((r.value.iloc[-1], m))
    ends.sort(); ys = []; gap = .0034
    for y, m in ends: ys.append(max(y, ys[-1] + gap) if ys else y)
    for (y, m), yl in zip(ends, ys):
        ax.annotate(LABEL[m], (5, y), xytext=(5.25, yl), textcoords="data", va="center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=.6) if abs(yl - y) > 1e-4 else None)
    ax.set_xticks(ks, ["1", "3", "5"]); ax.set_xlim(.7, 6.9); ax.set_xlabel("ratings the new user has given")
    ax.set_ylabel("NDCG@10 (rating ≥ 4)"); ax.grid(axis="x", visible=False)
    ax.set_title("New users: more ratings, better collaborative ranking", loc="left", fontsize=11)
    save(fig, "fig2_new_user_curve")


# 3. rating prediction ------------------------------------------------------------------------------------
def fig_rmse():
    models = ["GlobalMean", "BiasOnly", "CB", "SVD", "ItemKNN", "Hybrid"]; d = get("RMSE", None, models)
    fig, ax = plt.subplots(figsize=(9.5, 3.9)); x = np.arange(len(SCEN)); off = np.linspace(-.3, .3, len(models))
    for j, m in enumerate(models):
        r = [d[(d.model == m) & (d.scenario == s) & (d.k_known == k)].iloc[0] for s, k, _ in SCEN]
        v = np.array([q.value for q in r])
        ax.errorbar(x + off[j], v, yerr=[v - [q.ci_lo for q in r], [q.ci_hi for q in r] - v], fmt="o" if m in MAIN else "s",
                    color=color(m), ms=7, mec="white", mew=1.2, ecolor=color(m), elinewidth=1, label=LABEL[m],
                    )
    ax.set_xticks(x, TICK); ax.set_ylabel("RMSE (lower is better)"); ax.grid(axis="x", visible=False)
    ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=9)
    ax.set_title("Rating prediction: every model sits on the bias baseline", loc="left", pad=28, fontsize=11)
    save(fig, "fig3_rmse_by_scenario")


# 4. accuracy vs catalogue coverage (warm) ---------------------------------------------------------------
def fig_cov():
    models = MAIN + ["ItemKNN-cosine", "Random"]; fig, ax = plt.subplots(figsize=(6.6, 4.4))
    n = get("NDCG@10", 4, models); c = get("Coverage@10", None, models)
    for m in models:
        q = lambda dd: dd[(dd.model == m) & (dd.scenario == "warm")].value.iloc[0]
        ax.scatter(q(c) * 100, q(n), s=70, color=color(m), edgecolor="white", linewidth=1.5, zorder=3,
                   marker="o" if m in MAIN else "s")
        off = (7, -13) if m == "CB" else (7, 4)            # CB sits just below-left of plain-cosine item-kNN
        ax.annotate(LABEL[m], (q(c) * 100, q(n)), xytext=off, textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%")); ax.set_xlabel("catalogue coverage of all top-10 lists (log scale)")
    ax.set_ylabel("NDCG@10 (rating ≥ 4)"); ax.set_title("Warm users: accuracy vs. variety", loc="left", fontsize=11)
    save(fig, "fig4_coverage_vs_ndcg_warm")


# 5. hybrid sensitivity (validation) ---------------------------------------------------------------------
def fig_hybrid():
    g = pd.concat([pd.read_csv(f"results/hybrid_grid_{s}.csv") for s in "abc"]).drop_duplicates(["beta", "gamma"])
    cols = [("warm0", "Warm"), ("new_user1", "New user, 1"), ("new_user3", "New user, 3"), ("new_user5", "New user, 5")]
    shades = ["#0d3d73", "#1f63b0", "#4d90da", "#8db9ea"]       # one hue, light -> dark = few -> many ratings
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    a = g[g.gamma == 0].sort_values("beta"); b = g[g.beta == 1].sort_values("gamma")
    for (col, lab), sh in zip(cols, shades[::-1]):
        axs[0].plot(a.beta, a[col], "-o", color=sh, lw=2, ms=5, label=lab)
        axs[1].plot(range(len(b)), b[col], "-o", color=sh, lw=2, ms=5, label=lab)
    axs[0].set_xscale("log"); axs[0].set_xticks(a.beta, [f"{v:g}" for v in a.beta]); axs[0].minorticks_off()
    axs[0].set_xlabel("β in α = m / (m + β)   (γ = 0)")
    axs[1].set_xticks(range(len(b)), [f"{v:g}" for v in b.gamma]); axs[1].set_xlabel("popularity weight γ   (β = 1)")
    gi = list(b.gamma).index(.6); axs[1].axvline(gi, color="#999999", lw=1, ls="--")
    axs[1].annotate("chosen", (gi, axs[1].get_ylim()[0]), xytext=(4, 6), textcoords="offset points", fontsize=8.5, color=MUTED)
    axs[0].axvline(1, color="#999999", lw=1, ls="--")
    axs[0].set_ylabel("NDCG@10 (validation)"); axs[0].legend(fontsize=9)
    ni = g.new_item0.unique(); assert len(ni) == 1, "new-item NDCG should not depend on beta / gamma (alpha = 0)"
    fig.suptitle("Hybrid tuning (validation): trust the crowd early (small β) and add a little popularity.\n"
                 f"New-recipe NDCG stays {ni[0]:.4f} for every setting, because α = 0 there.",
                 x=.06, ha="left", fontsize=11)
    save(fig, "fig5_hybrid_sensitivity_val")


# 6. SVD capacity does not matter ------------------------------------------------------------------------
def fig_svd():
    g = pd.read_csv("results/svd_grid.csv"); g = g[g.n_epochs == 20]
    base = pd.read_csv("results/baselines_val.csv")
    b = base[(base.model == "BiasOnly") & (base.metric == "RMSE") & (base.scenario == "warm")].value.iloc[0]
    regs = sorted(g.reg.unique()); shades = ["#f5b3cf", "#ee7fac", "#d14f86", "#8f2a57"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for r, sh in zip(regs, shades):
        q = g[g.reg == r].sort_values("n_factors"); ax.plot(q.n_factors, q.rmse, "-o", color=sh, lw=2, ms=5, label=f"reg = {r}")
    ax.axhline(b, color=INK, lw=1, ls="--"); ax.annotate(f"bias only {b:.4f}", (100, b), xytext=(-4, 5),
                                                        textcoords="offset points", ha="right", fontsize=9, color=INK)
    ax.set_xticks([20, 50, 100]); ax.set_xlabel("latent factors"); ax.set_ylabel("RMSE, warm validation")
    ax.legend(fontsize=9, loc="upper left"); ax.set_ylim(b - .0006, None); ax.set_title("SVD: no setting beats the bias-only baseline", loc="left", fontsize=11)
    save(fig, "fig6_svd_factors_val")


# 7. what makes the data hard ----------------------------------------------------------------------------
def fig_data():
    it = pd.read_csv("RAW_interactions.csv", usecols=["user_id", "recipe_id", "rating"])
    it = it[it.rating > 0].drop_duplicates(["user_id", "recipe_id"])
    share = it.rating.value_counts(normalize=True).sort_index() * 100
    bins, labs = [0, 1, 4, 9, 19, 49, 10 ** 9], ["1", "2–4", "5–9", "10–19", "20–49", "50+"]
    pu = pd.cut(it.user_id.value_counts(), bins, labels=labs).value_counts(normalize=True).reindex(labs) * 100
    pr = pd.cut(it.recipe_id.value_counts(), bins, labels=labs).value_counts(normalize=True).reindex(labs) * 100
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.5))
    for ax, s, t, xl in [(axs[0], share, "Ratings are mostly 5 stars", "rating"),
                         (axs[1], pu, "Most users rate once", "ratings per user"),
                         (axs[2], pr, "Most recipes have few ratings", "ratings per recipe")]:
        ax.bar([str(i) for i in s.index], s.values, color="#257de0", edgecolor="white", width=.7)
        for i, v in enumerate(s.values): ax.annotate(f"{v:.0f}%", (i, v), xytext=(0, 3), textcoords="offset points",
                                                     ha="center", fontsize=8.5, color=INK)
        ax.set_title(t, loc="left", fontsize=10.5); ax.set_xlabel(xl); ax.tick_params(axis="x", labelsize=8.5); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("% of ratings / users / recipes")
    save(fig, "fig0_data_sparsity")


for t in (4, 5): fig_ndcg(t)
fig_curve(); fig_rmse(); fig_cov(); fig_hybrid(); fig_svd(); fig_data()
