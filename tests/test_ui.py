import re
import subprocess, sys, time, requests
sys.path.insert(0, ".")
api = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api:app", "--port", "8000"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(60):
        try:
            if requests.get("http://127.0.0.1:8000/health", timeout=2).ok: break
        except Exception: time.sleep(1)
    else: raise SystemExit("API did not start")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=60).run()
    assert not at.exception, at.exception
    btn = lambda label: next(b for b in at.button if b.label == label)

    # The live search (app/search.js) runs in the browser: it calls the API directly and hands the picked
    # recipe to Python. Here we check the API side of that and simulate the pick through session_state.
    def pick(key, q):
        r = requests.get("http://127.0.0.1:8000/recipes/search", params={"q": q, "limit": 25},
                         headers={"Origin": "http://localhost:8501"}, timeout=10)
        assert r.headers.get("access-control-allow-origin") == "http://localhost:8501", "CORS header missing"
        assert r.json(), f"no search results for {q!r}"
        at.session_state[f"pick_{key}"] = r.json()[0]
        at.run()

    # tab 1: pick a recipe -> similar recipes appear
    pick("sim", "banana bread")
    assert not at.exception, at.exception
    heads = [m.value for m in at.markdown if re.match(r"^\*\*\d+\. ", m.value)]
    print("similar results shown:", len(heads), heads[:3])
    assert len(heads) == 10
    tops = [c.value for c in at.caption if c.value.startswith("top ")]
    sims = [m.value for m in at.metric if m.label == "Similarity"]
    print("similarity shown:", sims[:3], tops[:3])
    assert len(tops) == 10 and len(sims) == 10           # every content card shows the similarity and its "top x%"

    # tab 2: fallback without ratings, then rate two recipes and recommend
    btn("Get recommendations").click().run()
    print("no-ratings message:", [i.value for i in at.info][:1])
    assert any("most popular" in i.value for i in at.info)
    for q in ["lasagna", "chicken curry"]:
        pick("rate", q)
        btn("Add to my ratings").click().run()
    print("my ratings:", [v[0] for v in at.session_state["ratings"].values()])
    assert len(at.session_state["ratings"]) == 2
    btn("Get recommendations").click().run()
    assert not at.exception, at.exception
    print("success msg:", [s.value for s in at.success])
    assert any("2 rated" in s.value for s in at.success)
    # switch model / similarity type
    at.selectbox(key="model_sel").set_value("Collaborative only (item-kNN)").run()
    btn("Get recommendations").click().run()
    assert not at.exception, at.exception
    print("collaborative msg:", [s.value for s in at.success]); assert any("Collaborative" in s.value for s in at.success)
    at.radio[0].set_value("By people (those who rated it also rated these)").run()
    assert not at.exception, at.exception
    heads = [m.value for m in at.markdown if re.match(r"^\*\*\d+\. ", m.value)]
    print("collaborative similar shown:", len(heads)); assert len(heads) >= 5
    # tab 3: model comparison renders and reacts to the controls
    print("compare tab: tables", len(at.dataframe), "charts", len(at.get("vega_lite_chart")))
    assert len(at.get("vega_lite_chart")) >= 4
    for metric in ("RMSE", "P@10", "NDCG@10"):
        at.selectbox(key="cmp_nu_metric_tr").select_index(["NDCG@10", "P@10", "R@10", "NDCG@5", "P@5", "R@5", "RMSE", "MAE"].index(metric)).run()
        assert not at.exception, (metric, at.exception)
    at.radio(key="cmp_mode_tr").set_value("diff").run(); assert not at.exception, at.exception
    for w in ("knn", "svd", "cb", "hyb"):
        at.radio(key="cmp_abl_tr").set_value(w).run(); assert not at.exception, (w, at.exception)
    for m in ("PopularityCount", "SVD", "Random"):
        at.toggle(key=f"tg_{m}").set_value(False)
    for m in ("BiasOnly", "GlobalMean", "BayesAverage", "CB-plain", "ItemKNN-cosine", "Hybrid-pure"): at.toggle(key=f"tg_{m}").set_value(True)
    at.run(); assert not at.exception, at.exception
    print("models after toggles:", [m.value for m in at.markdown if "models selected" in m.value or "model seçili" in m.value][:1])
    at.session_state["cmp_lang"] = "en"; at.run(); assert not at.exception, at.exception
    eng = [m.value for m in at.markdown if "Key findings" in m.value]; print("english findings shown:", bool(eng)); assert eng
    print("UI test passed")
finally:
    api.terminate()
