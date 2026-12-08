"""Every chart of the 'Compare models' tab must draw exactly the models switched on that have data for it,
its legend must list exactly those, and a caption must name the switched-on models it cannot draw.
Run from the project root:  python tests/test_compare_toggles.py   (starts the API itself)."""
import json, random, re, subprocess, sys, time
import pyarrow as pa, requests
sys.path.insert(0, ".")
from recsys.viz import LABEL

ALL = ["PopularityCount", "CB", "SVD", "ItemKNN", "Hybrid", "Random", "BiasOnly", "GlobalMean", "BayesAverage",
       "CB-plain", "ItemKNN-cosine", "Hybrid-pure"]
NO_RANK = {"GlobalMean", "CB-plain"}            # star prediction only
NO_STAR = set()                                 # every model has star-prediction results
NOT_STAR_MODEL = set()                          # Random / Popularity predict the global mean and are drawn


def expected(P):
    rank = [m for m in P if m not in NO_RANK]
    star = [m for m in P if m not in NO_STAR | NOT_STAR_MODEL]
    return {"heat": rank, "ranking": rank, "curve": rank, "rating": star, "variety": rank}


def kind(spec):
    t = json.dumps(spec)
    if '"oran"' in t: return "heat"
    if '"k_known"' in t: return "curve"
    if '"cov"' in t: return "variety"
    if '"xOffset"' in t and ("RMSE" in t or "MAE" in t): return "rating"
    if '"xOffset"' in t: return "ranking"
    return None                                   # tuning charts: no models


def domains(o, out):
    if isinstance(o, dict):
        c = o.get("color")
        if isinstance(c, dict) and c.get("field") == "Model" and "domain" in c.get("scale", {}):
            out.add(tuple(c["scale"]["domain"]))
        for v in o.values(): domains(v, out)
    elif isinstance(o, list):
        for v in o: domains(v, out)
    return out


def charts(at):
    res = {}
    for el in at.get("vega_lite_chart"):
        spec = json.loads(el.proto.spec); k = kind(spec)
        if not k: continue
        models = set()
        for ds in el.proto.datasets:
            tb = pa.ipc.open_stream(ds.data.data).read_all().to_pandas()
            if "Model" in tb: models |= set(tb.Model)
        if el.proto.data.data:
            tb = pa.ipc.open_stream(el.proto.data.data).read_all().to_pandas()
            if "Model" in tb: models |= set(tb.Model)
        res[k] = (models, domains(spec, set()))
    return res


def check(at, P, tag):
    assert not at.exception, (tag, at.exception)
    exp = expected(P); got = charts(at); errors = []
    captions = " | ".join(m.value for m in at.markdown if "cmp-miss" in m.value)
    for k, want in exp.items():
        want_l = {LABEL[m] for m in want}
        if not want:
            if k in got: errors.append(f"{k}: drawn although nothing should be")
            continue
        if k not in got: errors.append(f"{k}: chart missing, expected {sorted(want_l)}"); continue
        models, doms = got[k]
        if models != want_l: errors.append(f"{k}: data {sorted(models)} != expected {sorted(want_l)}")
        if k != "heat" and doms != {tuple(LABEL[m] for m in want)}: errors.append(f"{k}: legend {doms} != {[LABEL[m] for m in want]}")
        for m in P:                                   # every switched-on model that is not drawn is named in a caption
            if m not in want and LABEL[m] not in captions:
                errors.append(f"{k}: {LABEL[m]} not drawn and not explained")
    if errors:
        raise AssertionError(f"[{tag}] " + "\n  ".join(errors))
    return len(got)


api = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api:app", "--port", "8000"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(60):
        try:
            if requests.get("http://127.0.0.1:8000/health", timeout=2).ok: break
        except Exception: time.sleep(1)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=90).run()

    def set_models(P):
        for m in ALL: at.toggle(key=f"tg_{m}").set_value(m in P)
        at.run()

    cases = [("all 12", ALL), ("none", [])] + [(f"only {m}", [m]) for m in ALL]
    rnd = random.Random(7)
    cases += [(f"random {i}", sorted(rnd.sample(ALL, rnd.randint(2, 8)), key=ALL.index)) for i in range(6)]
    t0 = time.time()
    for tag, P in cases:
        set_models(P)
        if not P:
            assert any("en az bir model" in i.value for i in at.info), "no 'pick a model' message"
            print(f"ok  {tag:22s} -> message shown"); continue
        n = check(at, P, tag)
        print(f"ok  {tag:22s} {len(P):2d} models, {n} model charts checked ({time.time() - t0:.0f}s)", flush=True)
    # other metrics and modes on the full set
    set_models(ALL)
    at.selectbox(key="cmp_nu_metric_tr").select_index(6).run()          # new-user curve with RMSE
    exp_star = [m for m in ALL if m not in NO_STAR | NOT_STAR_MODEL]
    models, doms = charts(at)["curve"]
    assert models == {LABEL[m] for m in exp_star}, ("curve RMSE", sorted(models)); print("ok  new-user curve, RMSE")
    at.selectbox(key="cmp_nu_metric_tr").select_index(0).run()
    at.radio(key="cmp_rmse_tr").set_value("MAE").run(); check(at, ALL, "MAE"); print("ok  rating chart, MAE")
    at.radio(key="cmp_thr_tr").set_value(5).run(); check(at, ALL, "5 stars"); print("ok  ranking, 5 stars only")
    at.radio(key="cmp_mode_tr").set_value("diff").run(); assert not at.exception, at.exception
    models, _ = charts(at)["ranking"]; assert models == {LABEL[m] for m in ALL if m not in NO_RANK}; print("ok  ranking, difference mode")
    at.session_state["cmp_lang"] = "en"; at.run(); check(at, ALL, "english"); print("ok  english")
    print("ALL TOGGLE CHECKS PASSED")
finally:
    api.terminate()
