import sys, time; sys.path.insert(0, ".")
from fastapi.testclient import TestClient
from app.api import app

t0 = time.time()
with TestClient(app) as c:
    print("startup %.1fs" % (time.time() - t0))
    assert c.get("/health").json()["status"] == "ok"
    r = c.get("/recipes/search", params={"q": "chocolate chip cookies", "limit": 5}).json()
    print("search:", [(x["name"], x["n_ratings"]) for x in r])
    assert len(r) == 5 and all("chocolate" in x["name"].lower() for x in r)
    rid = r[0]["recipe_id"]
    assert r[0]["url"].startswith("https://www.food.com/recipe/") and r[0]["url"].endswith(str(rid)), r[0]["url"]
    print("link:", r[0]["url"])
    d = c.get(f"/recipes/{rid}").json(); assert d["recipe_id"] == rid and d["ingredients"]
    t = time.time(); s = c.get(f"/similar/{rid}", params={"n": 8}).json()["items"]; dt = time.time() - t
    print("\nsimilar to", d["name"], "(%.2fs)" % dt)
    for x in s: print("   %.3f  %-45s %4s min  %5d ratings" % (x["score"], x["name"][:45], x["minutes"], x["n_ratings"]))
    assert rid not in [x["recipe_id"] for x in s] and len(s) == 8
    sims = [x["similarity"] for x in s]
    assert sims == sorted(sims, reverse=True) and all(0 <= x["similarity_top_pct"] <= 100 for x in s)
    # item-to-item by content: the other chicken tikka masala recipes must come first (8 Dec feature change)
    tm = c.get("/similar/57521", params={"n": 6, "min_ratings": 3}).json()["items"]
    print("similar to chicken tikka masala:", [x["name"] for x in tm])
    assert sum("tikka masala" in x["name"].lower() for x in tm) >= 5, tm
    # profile from several ratings
    rs = [c.get("/recipes/search", params={"q": q, "limit": 1}).json()[0] for q in ["lasagna", "chicken curry", "banana bread"]]
    body = {"ratings": [{"recipe_id": x["recipe_id"], "rating": v} for x, v in zip(rs, [5, 4, 5])], "n": 10, "min_ratings": 5}
    t = time.time(); out = c.post("/recommend", json=body).json(); dt = time.time() - t
    print("\nrated:", [x["name"] for x in rs], "(%.2fs)" % dt, "method:", out["method"])
    for x in out["items"]: print("   %.3f  %-45s %4s min  %5d ratings" % (x["score"], x["name"][:45], x["minutes"], x["n_ratings"]))
    assert out["method"] == "hybrid" and not ({x["recipe_id"] for x in out["items"]} & {x["recipe_id"] for x in rs})
    assert all(x["n_ratings"] >= 5 for x in out["items"])
    assert all("parts" in x for x in out["items"])
    for mdl in ("content", "collaborative"):
        o = c.post("/recommend", json={**body, "model": mdl}).json()
        print("%-13s" % mdl, o["method"], [x["name"][:28] for x in o["items"][:3]])
        assert o["method"] == mdl and o["items"]
    sc = c.get(f"/similar/{rid}", params={"n": 5, "model": "collaborative"}).json()["items"]
    print("collaborative similar to", d["name"], [x["name"][:28] for x in sc[:3]]); assert sc
    assert c.get(f"/similar/{rid}", params={"model": "nonsense"}).status_code == 422
    assert c.post("/recommend", json={**body, "model": "nonsense"}).status_code == 422
    # a recipe with a handful of ratings can enter the hybrid list when it is not filtered out
    low = c.post("/recommend", json={**body, "n": 50, "min_ratings": 0}).json()["items"]
    print("hybrid top-50 with min_ratings=0: %d recipes with < 5 ratings" % sum(x["n_ratings"] < 5 for x in low))
    # filters
    f = c.post("/recommend", json={**body, "max_minutes": 30, "tags": ["vegetarian"]}).json()["items"]
    print("\nvegetarian + <=30 min:", [(x["name"][:30], x["minutes"], x["diet_tags"]) for x in f[:4]])
    assert f and all(x["minutes"] and x["minutes"] <= 30 and "vegetarian" in x["diet_tags"] for x in f)
    # fallback, errors
    p = c.post("/recommend", json={"ratings": [], "n": 5, "min_ratings": 20}).json()
    print("\nno ratings ->", p["method"], [x["name"][:30] for x in p["items"]]); assert p["method"] == "popularity" and len(p["items"]) == 5
    assert c.get("/recipes/1").status_code == 404
    assert c.post("/recommend", json={"ratings": [{"recipe_id": 1, "rating": 5}]}).status_code == 404
    assert c.post("/recommend", json={"ratings": [], "tags": ["nonsense"]}).status_code == 422
    assert c.post("/recommend", json={"ratings": [{"recipe_id": rid, "rating": 9}]}).status_code == 422
print("\nall API tests passed")
