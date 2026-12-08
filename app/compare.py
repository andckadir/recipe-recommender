"""'Compare models' tab: offline results of every model, live charts with explanations in Turkish or English.
Reads results/*.csv directly, so it works without the API. Findings under each chart are computed from the data
for the models currently selected, so they stay true when the selection changes. Texts: app/compare_text.py."""
from pathlib import Path
import sys
import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from recsys.viz import MAIN, LABEL, SCEN, LIGHT, DARK, VARIANTS  # noqa: E402
from app import compare_text as X  # noqa: E402
from app.compare_text import L  # noqa: E402

EXTRA_GREYS = ["#9a9a9a", "#6e6e6e", "#bdbdbd", "#575757", "#d4d4d4", "#848484", "#a8a8a8"]
ALL_MODELS = ["PopularityCount", "CB", "SVD", "ItemKNN", "Hybrid", "Random", "BiasOnly", "GlobalMean",
              "BayesAverage", "CB-plain", "ItemKNN-cosine", "Hybrid-pure"]
RANK = ["NDCG@10", "P@10", "R@10", "NDCG@5", "P@5", "R@5"]
CSS = """<style>
.cmp-intro { color: var(--muted); font-size: .95rem; max-width: 52rem; margin: .2rem 0 1rem 0; line-height: 1.5; }
.cmp-q { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: .8rem; margin: .4rem 0 1rem 0; }
.cmp-q > div { border: 1px solid var(--line); background: var(--surface); padding: .8rem 1rem; }
.cmp-q b { display: block; font-size: .8rem; color: var(--muted); font-weight: 600; margin-bottom: .25rem; }
.cmp-q p { margin: 0; font-size: .92rem; line-height: 1.5; color: var(--text); }
.cmp-find { border-left: 3px solid var(--accent); background: var(--accent-soft); padding: .8rem 1rem; margin: .6rem 0 1.2rem 0; }
.cmp-find b.h { display: block; margin-bottom: .35rem; color: var(--text); }
.cmp-find ul { margin: 0; padding-left: 1.1rem; } .cmp-find li { margin: .2rem 0; font-size: .92rem; line-height: 1.5; }
.cmp-sub { color: var(--muted); font-size: .88rem; }
.cmp-count { text-align: right; color: var(--accent); font-weight: 600; font-size: .9rem; padding-top: .2rem; }
.cmp-grp { margin: .9rem 0 .3rem 0; font-size: .85rem; font-weight: 600; color: var(--muted); }
.cmp-desc { display: flex; gap: .45rem; align-items: baseline; margin: -.5rem 0 .8rem 0; font-size: .82rem; line-height: 1.4; color: var(--muted); }
.cmp-desc i { flex: none; width: .65rem; height: .65rem; border-radius: 50%; transform: translateY(.05rem); }
.cmp-miss { border: 1px dashed var(--muted); padding: .55rem .9rem; margin: .2rem 0 .8rem 0; font-size: .88rem; color: var(--muted); }
.cmp-miss b { color: var(--text); font-weight: 600; }
.cmp-metric { border: 1px solid var(--line); background: var(--surface); padding: .7rem 1rem; font-size: .9rem; line-height: 1.5; margin-bottom: .6rem; }
</style>"""


def M(m):
    return X.METRICS[X.lang()][m]


def sc_map():
    return X.SCEN[X.lang()]


@st.cache_data
def load():
    a = pd.read_csv(ROOT / "results/all_models_test.csv")
    a["Model"] = a.model.map(LABEL).fillna(a.model)
    return a


@st.cache_data
def load_csv(name):
    return pd.read_csv(ROOT / f"results/{name}.csv")


def box(what, how, conclusion=None):
    cells = [(L("q_what"), what), (L("q_how"), how)] + ([(L("q_so"), conclusion)] if conclusion else [])
    st.markdown('<div class="cmp-q">' + "".join(f"<div><b>{h}</b><p>{t}</p></div>" for h, t in cells) + "</div>", unsafe_allow_html=True)


def findings(title, items):
    if items:
        st.markdown(f'<div class="cmp-find"><b class="h">{title}</b><ul>' + "".join(f"<li>{x}</li>" for x in items)
                    + "</ul></div>", unsafe_allow_html=True)


def metric_card(m):
    q, yon, tanim, formul, *_ = M(m)
    st.markdown(f'<div class="cmp-metric"><b>{m}</b>: {q} <i>({yon})</i><br>{tanim}<br><code>{formul}</code></div>', unsafe_allow_html=True)


def colors(models, dark):
    base = DARK if dark else LIGHT; greys = iter(EXTRA_GREYS)
    return alt.Scale(domain=[LABEL[m] for m in models], range=[base[m] if m in base else next(greys) for m in models])


LEG = dict(orient="top", symbolOpacity=1, symbolType="circle", symbolSize=120, symbolStrokeWidth=0, title=None, labelLimit=220)


def cenc(models, dark):
    """colour channel whose legend lists exactly the models drawn in this chart"""
    return alt.Color("Model:N", scale=colors(models, dark), legend=alt.Legend(**LEG))


def shown(d, models):
    """the selected models that have data in d, in selection order"""
    have = set(d.model)
    return [m for m in models if m in have]


def note_missing(models, drawn, rating=False):
    """visible box naming the selected models this chart cannot draw, and why"""
    miss = [m for m in models if m not in drawn]
    if miss:
        why = {m: L("why_star_only") for m in ("GlobalMean", "CB-plain")}
        st.markdown(f'<div class="cmp-miss"><b>{L("not_drawn")}</b>'
                    + "; ".join(f"{LABEL[m]} ({why.get(m, L('why_nodata'))})" for m in miss) + "</div>", unsafe_allow_html=True)


def fmt(v, metric):
    return f"{v * 100:.1f}%" if metric == "Coverage@10" else f"{v:.4f}"


def best_vs_second(d, metric, order, lower=False):
    out = []
    for sc in order:
        x = d[d.Senaryo == sc].sort_values("value", ascending=lower)
        if len(x) < 2: continue
        b, s = x.iloc[0], x.iloc[1]
        overlap = (b.ci_lo <= s.ci_hi) if not lower else (b.ci_hi >= s.ci_lo)
        tail = "" if pd.isna(b.ci_lo) else (L("tie") if overlap else L("clear"))
        out.append(L("best2").format(sc=sc, b=b.Model, bv=fmt(b.value, metric), s=s.Model, sv=fmt(s.value, metric)) + tail)
    return out


def xsc(order):
    return alt.X("Senaryo:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=170))


def model_switches(a, dark):
    """Always-visible on/off switch per model, with its chart colour and a one-line description."""
    have = [m for m in ALL_MODELS if m in set(a.model)]
    for m in have:                                             # default: main methods + random switched on
        st.session_state.setdefault(f"tg_{m}", m in MAIN + ["Random"])
    picked = [m for m in have if st.session_state[f"tg_{m}"]]
    col = colors(have, dark)
    hexes = dict(zip(col.domain, col.range))
    with st.container(border=True):
        h1, h2 = st.columns([3, 1])
        h1.markdown(f"**{L('models_head')}**  \n<span class='cmp-sub'>{L('models_note')}</span>", unsafe_allow_html=True)
        h2.markdown(f"<div class='cmp-count'>{L('n_sel').format(n=len(picked))}</div>", unsafe_allow_html=True)
        for grp, ms in ((L("grp_main"), [m for m in have if m in MAIN + ["Random"]]),
                        (L("grp_base"), [m for m in have if m not in MAIN + ["Random"]])):
            st.markdown(f"<div class='cmp-grp'>{grp}</div>", unsafe_allow_html=True)
            cols = st.columns(3)
            for i, m in enumerate(ms):
                with cols[i % 3]:
                    st.toggle(LABEL[m], key=f"tg_{m}")
                    st.markdown(f"<div class='cmp-desc'><i style='background:{hexes[LABEL[m]]}'></i>{X.DESC[X.lang()][m]}</div>",
                                unsafe_allow_html=True)
    return picked


# ====================================================================================================================
def render():
    st.segmented_control("Dil / Language", ["tr", "en"], key="cmp_lang", default="tr",
                         format_func=lambda v: {"tr": "Türkçe", "en": "English"}[v])
    a = load().copy()
    smap = sc_map(); order = [smap[(s, k)] for s, k, _ in SCEN]
    a["Senaryo"] = [smap[(s, k)] for s, k in zip(a.scenario, a.k_known)]
    dark = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
    ink = "#e4e9e5" if dark else "#1c2320"
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<p class="cmp-intro">{L("intro")}</p>', unsafe_allow_html=True)

    picked = model_switches(a, dark)
    if not picked:
        st.info(L("pick_one")); return
    tips_base = [alt.Tooltip("ci_lo:Q", title=L("ci_lo"), format=".4f"), alt.Tooltip("ci_hi:Q", title=L("ci_hi"), format=".4f")]
    t0, t1, t2, t3, t4, t5, t6, t7 = st.tabs(L("tabs"))
    thr_lab = L("thr")

    # ---------------------------------------------------------------------------------------------------- summary
    with t0:
        box(L("sum_what"), L("sum_how"), L("sum_so"))
        st.dataframe(pd.DataFrame(L("verdict"), columns=L("verdict_cols")).set_index(L("verdict_cols")[0]), width="stretch")
        rel = a[(a.metric == "NDCG@10") & (a.threshold == 4) & a.model.isin(picked)].copy()
        hm = shown(rel, picked)
        rel["oran"] = rel.value / rel.groupby("Senaryo").value.transform("max")
        base = alt.Chart(rel).encode(x=xsc(order), y=alt.Y("Model:N", sort=[LABEL[m] for m in hm], title=None))
        heat = base.mark_rect(stroke="#181D1A" if dark else "white", strokeWidth=2).encode(
            color=alt.Color("oran:Q", scale=alt.Scale(domain=[0, 1], range=["#1d2a3a", "#8db9ea"] if dark else ["#eef4fc", "#0d3d73"]),
                            legend=alt.Legend(title=L("share"), format=".0%")),
            tooltip=["Model", alt.Tooltip("Senaryo:N", title=L("scenario")), alt.Tooltip("value:Q", title="NDCG@10", format=".4f"),
                     alt.Tooltip("oran:Q", title=L("share"), format=".0%")])
        txt = base.mark_text(fontSize=13).encode(text=alt.Text("oran:Q", format=".0%"), color=alt.condition(
            alt.datum.oran > .55, alt.value("#121614" if dark else "white"), alt.value(ink)))
        if hm:
            st.altair_chart((heat + txt).properties(height=60 + 36 * len(hm), title=L("heat_title")), width="stretch")
            st.caption(L("heat_note"))
        note_missing(picked, hm)
        findings(L("main_points"), L("sum_find"))

    # ---------------------------------------------------------------------------------------------------- ranking
    with t1:
        box(L("rk_what"), L("rk_how"))
        c1, c2, c3 = st.columns([1.3, 1, 1.4])
        metric = c1.selectbox(L("metric"), RANK, key=f"cmp_rank_metric_{X.lang()}", format_func=lambda m: f"{m}: {M(m)[0]}")
        thr = c2.radio(L("relevant"), [4, 5], key=f"cmp_thr_{X.lang()}", format_func=lambda v: thr_lab[v])
        mode = c3.radio(L("display"), ["value", "diff"], key=f"cmp_mode_{X.lang()}", horizontal=True, format_func=lambda v: L("modes")[v])
        metric_card(metric)
        d = a[(a.metric == metric) & (a.threshold == thr) & a.model.isin(picked)].copy()
        rk = shown(d, picked)
        ytitle = f"{metric} (relevant = {'4–5' if thr == 4 else '5'} {L('stars')})"
        if mode == "diff":
            refm = st.selectbox(L("ref"), rk or picked, format_func=lambda m: LABEL[m], key="cmp_ref",
                                index=rk.index("PopularityCount") if "PopularityCount" in rk else 0)
            ref = d[d.model == refm].set_index("Senaryo").value
            d["value"] = (d.value / d.Senaryo.map(ref) - 1) * 100
            d[["ci_lo", "ci_hi"]] = float("nan"); ytitle = L("vs").format(m=LABEL[refm])
        b = alt.Chart(d).encode(x=xsc(order), xOffset=alt.XOffset("Model:N", sort=[LABEL[m] for m in rk]))
        tip = ["Model", alt.Tooltip("Senaryo:N", title=L("scenario")),
               alt.Tooltip("value:Q", title=ytitle, format=".4f" if mode == "value" else "+.0f"), *tips_base,
               alt.Tooltip("n_users:Q", title=L("users"))]
        ch = b.mark_bar(stroke="#181D1A" if dark else "white", strokeWidth=1).encode(y=alt.Y("value:Q", title=ytitle), color=cenc(rk, dark), tooltip=tip)
        if mode == "value":
            ch = ch + b.mark_rule(color="#cccccc" if dark else "#555555").encode(y="ci_lo:Q", y2="ci_hi:Q")
        if rk:
            st.altair_chart(ch.properties(height=400), width="stretch")
        note_missing(picked, rk)
        if mode == "value":
            findings(L("seen"), best_vs_second(d, metric, order))
        else:
            findings(L("seen"), [f"<b>{sc}:</b> " + ", ".join(f"{r.Model} {r.value:+.0f}%" for r in d[(d.Senaryo == sc) & (d.model != refm)]
                                                               .sort_values("value", ascending=False).itertuples())
                                 for sc in order] + [L("diff_note")])
        findings(L("q_so"), L("rk_so"))
        with st.expander(L("table")):
            t = d.pivot_table(index="Senaryo", columns="Model", values="value").reindex(order)
            t.index.name = L("scenario")
            st.dataframe(t, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.4f") for c in t.columns})

    # ---------------------------------------------------------------------------------------------------- new users
    with t2:
        box(L("nu_what"), L("nu_how"))
        c1, c2 = st.columns([1.3, 1])
        nm = c1.selectbox(L("metric"), RANK + ["RMSE", "MAE"], key=f"cmp_nu_metric_{X.lang()}", format_func=lambda m: f"{m}: {M(m)[0]}")
        thr2 = 4
        if nm in RANK:
            thr2 = c2.radio(L("relevant"), [4, 5], key=f"cmp_thr2_{X.lang()}", format_func=lambda v: thr_lab[v])
        metric_card(nm)
        cu = a[(a.metric == nm) & (a.scenario == "new_user") & a.model.isin(picked)]
        if nm in RANK: cu = cu[cu.threshold == thr2]
        lower = nm in ("RMSE", "MAE")
        nu = shown(cu, picked)
        dash = alt.StrokeDash("Model:N", scale=alt.Scale(domain=[LABEL[m] for m in nu],
                                                         range=[[6, 4] if m in VARIANTS else [1, 0] for m in nu]), legend=None)
        lc = alt.Chart(cu).encode(x=alt.X("k_known:O", title=L("nu_x"), axis=alt.Axis(labelAngle=0)), color=cenc(nu, dark))
        tip = ["Model", alt.Tooltip("k_known:O", title=L("nu_x")), alt.Tooltip("value:Q", title=nm, format=".4f"), *tips_base]
        curve = (lc.mark_area(opacity=.12).encode(y="ci_lo:Q", y2="ci_hi:Q")
                 + lc.mark_line(strokeWidth=2.5).encode(y=alt.Y("value:Q", title=nm + (L("lower") if lower else ""), scale=alt.Scale(zero=not lower)), strokeDash=dash)
                 + lc.mark_point(filled=True, size=80, stroke="white", strokeWidth=1.5, opacity=1).encode(y="value:Q", tooltip=tip))
        if nu:
            st.altair_chart(curve.properties(height=360), width="stretch")
        note_missing(picked, nu, rating=nm in ("RMSE", "MAE"))
        items = []
        for m in nu:
            r = cu[cu.model == m].set_index("k_known").value
            if len(r) == 3 and r[1] > 0:
                items.append(L("nu_change").format(m=LABEL[m], a=fmt(r[1], nm), b=fmt(r[5], nm), c=(r[5] / r[1] - 1) * 100))
        if "Hybrid" in nu and "PopularityCount" in nu and nm in RANK:
            for k in (1, 3, 5):
                h = cu[(cu.model == "Hybrid") & (cu.k_known == k)].iloc[0]; p = cu[(cu.model == "PopularityCount") & (cu.k_known == k)].iloc[0]
                same = h.ci_lo <= p.ci_hi and p.ci_lo <= h.ci_hi
                items.append(L("nu_vs").format(k=k, h=fmt(h.value, nm), p=fmt(p.value, nm))
                             + (L("nu_tie") if same else (L("nu_pop") if p.value > h.value else L("nu_hyb"))))
        findings(L("seen"), items)
        findings(L("q_so"), L("nu_so"))

    # ---------------------------------------------------------------------------------------------------- rating prediction
    with t3:
        box(L("rt_what"), L("rt_how"))
        rm = st.radio(L("metric"), ["RMSE", "MAE"], horizontal=True, key=f"cmp_rmse_{X.lang()}")
        metric_card(rm)
        allr = a[a.metric == rm]
        rp = shown(allr, picked)
        if not rp:
            st.info(L("rt_none"))
        else:
            d = allr[allr.model.isin(rp)]
            b = alt.Chart(d).encode(x=xsc(order), xOffset=alt.XOffset("Model:N", sort=[LABEL[m] for m in rp]),
                                    color=cenc(rp, dark))
            ch = (b.mark_rule(strokeWidth=1.5).encode(y=alt.Y("ci_lo:Q", title=rm + L("lower"), scale=alt.Scale(zero=False)), y2="ci_hi:Q")
                  + b.mark_point(filled=True, size=90, stroke="white", strokeWidth=1.5, opacity=1).encode(
                      y="value:Q", tooltip=["Model", alt.Tooltip("Senaryo:N", title=L("scenario")), alt.Tooltip("value:Q", title=rm, format=".4f"), *tips_base]))
            st.altair_chart(ch.properties(height=380), width="stretch")
        note_missing(picked, rp, rating=True)
        st.caption(L("rt_note"))
        items = []
        for sc in order:          # always compared with Bias only, even when it is switched off in the chart
            x = allr[allr.Senaryo == sc].set_index("model").value
            others = x[[m for m in rp if m not in ("BiasOnly", "GlobalMean") and m in x.index]]
            if "BiasOnly" in x and len(others):
                bm = others.idxmin()
                items.append(L("rt_line").format(sc=sc, b=x["BiasOnly"], m=LABEL[bm], v=others.min(), d=others.min() - x["BiasOnly"], g=x["GlobalMean"]))
        findings(L("seen"), items)
        findings(L("q_so"), L("rt_so"))

    # ---------------------------------------------------------------------------------------------------- variety
    with t4:
        box(L("cv_what"), L("cv_how"))
        sc = st.radio(L("scenario"), order[:4], horizontal=True, key=f"cmp_cov_scen_{X.lang()}")
        metric_card("Coverage@10")
        s_, k_ = [key for key, v in smap.items() if v == sc][0]
        n = a[(a.metric == "NDCG@10") & (a.threshold == 4) & (a.scenario == s_) & (a.k_known == k_) & a.model.isin(picked)]
        c = a[(a.metric == "Coverage@10") & (a.scenario == s_) & (a.k_known == k_)][["model", "value"]].rename(columns={"value": "cov"})
        sx = n.merge(c, on="model")
        cv = shown(sx, picked)
        pts = alt.Chart(sx).encode(x=alt.X("cov:Q", title=L("cv_x"), scale=alt.Scale(type="log"), axis=alt.Axis(format="%")),
                                   y=alt.Y("value:Q", title="NDCG@10"))
        if cv:
            st.altair_chart((pts.mark_circle(size=150, opacity=1, stroke="white", strokeWidth=1.5).encode(
                color=cenc(cv, dark), tooltip=["Model", alt.Tooltip("value:Q", title="NDCG@10", format=".4f"), alt.Tooltip("cov:Q", title="Coverage@10", format=".2%")])
                + pts.mark_text(align="left", dx=10, dy=-7, fontSize=12, color=ink).encode(text="Model")).properties(height=380), width="stretch")
        note_missing(picked, cv)
        findings(L("seen"), [L("cv_line").format(m=r.Model, v=r.value, c=r.cov * 100) for r in sx.sort_values("cov").itertuples()])
        findings(L("q_so"), L("cv_so"))

    # ---------------------------------------------------------------------------------------------------- tuning
    with t5:
        st.caption(L("ab_note"))
        which = st.radio(L("ab_which"), ["hyb", "knn", "svd", "cb"], horizontal=True, key=f"cmp_abl_{X.lang()}", format_func=lambda v: L("ab_opts")[v])
        if which == "hyb":
            box(L("hy_what"), L("hy_how"), L("hy_so"))
            g = pd.concat([load_csv(f"hybrid_grid_{s}") for s in "abc"]).drop_duplicates(["beta", "gamma"])
            cols = L("hy_cols")
            seq = alt.Scale(domain=list(cols.values()), range=["#2f4f75", "#4d90da", "#8db9ea", "#cfe2f8"] if dark else ["#8db9ea", "#4d90da", "#1f63b0", "#0d3d73"])
            c1, c2 = st.columns(2)
            for col, par, fixed, sel, xt in ((c1, "beta", g.gamma == 0, 1.0, "β"), (c2, "gamma", g.beta == 1, 0.6, L("gamma_x"))):
                q = g[fixed].melt(id_vars=["beta", "gamma"], value_vars=list(cols), var_name="s", value_name="NDCG@10")
                q["Senaryo"] = q.s.map(cols); q[par] = q[par].map(lambda v: f"{v:g}")
                ch = alt.Chart(q).mark_line(point=True, strokeWidth=2.5).encode(
                    x=alt.X(f"{par}:O", title=xt, sort=sorted(q[par].unique(), key=float), axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("NDCG@10:Q", title="NDCG@10 (validation)"),
                    color=alt.Color("Senaryo:N", scale=seq, legend=alt.Legend(orient="top", symbolOpacity=1, symbolType="circle", symbolSize=120, symbolStrokeWidth=0, title=None)),
                    tooltip=[alt.Tooltip("Senaryo:N", title=L("scenario")), alt.Tooltip(f"{par}:O", title=xt), alt.Tooltip("NDCG@10:Q", format=".4f")])
                rule = alt.Chart(pd.DataFrame({par: [f"{sel:g}"]})).mark_rule(strokeDash=[4, 3], color="#999").encode(x=f"{par}:O")
                col.altair_chart((ch + rule).properties(height=320), width="stretch")
            findings(L("we_see"), L("hy_see"))
        elif which == "knn":
            box(L("kn_what"), L("kn_how"), L("kn_so"))
            g = pd.concat([load_csv(f) for f in ("itemknn_grid", "itemknn_grid2", "itemknn_grid3")]).drop_duplicates(["k", "lam_sh", "alpha"])
            g = g[(g.alpha == .5) & (g.lam_sh > 0)].copy(); g["k"] = g.k.astype(int).astype(str)
            ch = alt.Chart(g).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("lam_sh:Q", scale=alt.Scale(type="log"), title=L("kn_x")), y=alt.Y("mean:Q", title=L("kn_y")),
                color=alt.Color("k:N", sort=sorted(g.k.unique(), key=int), scale=alt.Scale(scheme="greens"), legend=alt.Legend(orient="top", symbolOpacity=1, symbolType="circle", symbolSize=120, symbolStrokeWidth=0, title=L("kn_k"))),
                tooltip=["k", alt.Tooltip("lam_sh:Q", title="λ"), alt.Tooltip("mean:Q", format=".4f")])
            st.altair_chart(ch.properties(height=360), width="stretch")
            findings(L("we_see"), L("kn_see"))
        elif which == "svd":
            box(L("sv_what"), L("sv_how"), L("sv_so"))
            g = load_csv("svd_grid"); g = g[g.n_epochs == 20].copy(); g["reg"] = g.reg.astype(str)
            bv = load_csv("baselines_val"); bias = bv[(bv.model == "BiasOnly") & (bv.metric == "RMSE") & (bv.scenario == "warm")].value.iloc[0]
            ch = alt.Chart(g).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("n_factors:O", title=L("sv_x"), axis=alt.Axis(labelAngle=0)), y=alt.Y("rmse:Q", title=L("sv_y"), scale=alt.Scale(zero=False)),
                color=alt.Color("reg:N", scale=alt.Scale(scheme="purplered"), legend=alt.Legend(orient="top", symbolOpacity=1, symbolType="circle", symbolSize=120, symbolStrokeWidth=0, title="reg")),
                tooltip=["n_factors", "reg", alt.Tooltip("rmse:Q", format=".4f")])
            rule = alt.Chart(pd.DataFrame({"y": [bias]})).mark_rule(strokeDash=[4, 3], color=ink).encode(y="y:Q")
            lab = alt.Chart(pd.DataFrame({"y": [bias], "t": [f"bias only {bias:.4f}"]})).mark_text(align="left", dx=4, dy=-6, color=ink).encode(
                y="y:Q", text="t:N", x=alt.value(4))
            st.altair_chart((ch + rule + lab).properties(height=360), width="stretch")
            s0, s1 = L("sv_see")
            findings(L("we_see"), [s0.format(s=g.rmse.min(), b=bias, d=g.rmse.min() - bias), s1])
        else:
            box(L("cb_what"), L("cb_how"), L("cb_so"))
            g = load_csv("cb_tuning_weights").sort_values("geo", ascending=False).head(12).copy()
            g.columns = L("cb_cols")
            st.dataframe(g.reset_index(drop=True), width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4f") for c in g.columns[5:]})

    # ---------------------------------------------------------------------------------------------------- glossary
    with t6:
        st.markdown(f'<p class="cmp-intro">{L("gl_intro")}</p>', unsafe_allow_html=True)
        for grp, ms in zip(L("gl_groups"), (RANK[:3], RANK[3:], ["RMSE", "MAE"], ["Coverage@10"])):
            st.markdown(f"**{grp}**")
            for m in ms:
                q, yon, tanim, formul, ornek, neden = M(m)
                with st.expander(f"{m}: {q} ({yon})", expanded=(m == "NDCG@10")):
                    st.markdown(f"{tanim}\n\n**{L('calc')}:** `{formul}`\n\n**{L('example')}:** {ornek}\n\n**{L('why')}:** {neden}")
        st.markdown(f"**{L('other')}**")
        for key in ("gl_rel", "gl_ci", "gl_sc", "gl_small"):
            title, body = L(key)
            with st.expander(title):
                st.markdown(body)

    # ---------------------------------------------------------------------------------------------------- report figures
    with t7:
        st.markdown(f'<p class="cmp-intro">{L("fg_intro")}</p>', unsafe_allow_html=True)
        where = L("fg_where")
        for f in sorted((ROOT / "results/figures").glob("*.png")):
            note = next((v for k, v in sorted(where.items(), key=lambda kv: -len(kv[0])) if f.name.startswith(k)), "")
            with st.expander(f.name + (f": {note}" if note else "")):
                st.image(str(f), width="stretch")
                st.download_button(L("download"), f.read_bytes(), file_name=f.name, mime="image/png", key=f"dl_{f.name}")
