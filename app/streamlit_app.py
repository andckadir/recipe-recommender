"""Streamlit front end of the recipe recommender demo (talks to the REST API).
Run:  streamlit run app/streamlit_app.py     (the API must be running: uvicorn app.api:app --port 8000)
Look and feel: .streamlit/config.toml (light and dark palettes for Streamlit's own widgets) + app/style.css."""
import html
from pathlib import Path
import requests
import streamlit as st
from streamlit.components.v2 import component

st.set_page_config(page_title="Recipe recommender", page_icon="🍲", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>", unsafe_allow_html=True)

# Light / Dark / Auto switch. Streamlit keeps the chosen theme in localStorage and reads it on load, so the switch
# writes it there and reloads (the ratings survive in the URL). The same script tags <html data-theme> with the theme
# Streamlit actually painted, which is what style.css keys on.
THEME_SWITCH = """
<div class="theme-bar"><div class="theme-switch" role="group" aria-label="Colour theme">
  <button data-t="Light">☀ Light</button><button data-t="Dark">☾ Dark</button><button data-t="System">Auto</button>
</div></div>
<script>
(() => {
  const key = `stActiveTheme-${location.pathname}-v2`;
  let current = "System";
  try { current = JSON.parse(localStorage.getItem(key)) || "System"; } catch (e) {}
  document.querySelectorAll(".theme-switch button").forEach(b => {
    b.setAttribute("aria-pressed", b.dataset.t === current);
    if (b.dataset.bound) return;
    b.dataset.bound = 1;
    b.addEventListener("click", () => {
      try { localStorage.setItem(key, JSON.stringify(b.dataset.t)); } catch (e) {}
      location.reload();
    });
  });
  if (window.__themeTagger) return;
  const tag = () => {
    const app = document.querySelector(".stApp");
    const rgb = app && getComputedStyle(app).backgroundColor.match(/\\d+/g);
    if (!rgb) return;
    const lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255;
    const t = lum < 0.5 ? "dark" : "light";
    if (document.documentElement.dataset.theme !== t) document.documentElement.dataset.theme = t;
  };
  tag();
  window.__themeTagger = setInterval(tag, 400);
})();
</script>
"""

st.html(THEME_SWITCH, unsafe_allow_javascript=True)
st.markdown(
    '<p class="eyebrow">Food.com · hybrid recommender</p>'
    '<div class="hero-title">Find your next recipe</div>'
    '<p class="lead">Recipes ranked by what they are made of, by what other people rated, or by both. '
    'Pick a dish you like, or rate a few, and see where each suggestion comes from.</p>',
    unsafe_allow_html=True)
st.markdown(
    '<div class="modes">'
    '<div class="mode"><b><i class="dot c-content"></i>Content</b><p>Ingredients, recipe name, tags and nutrition. Works even for recipes nobody rated yet.</p></div>'
    '<div class="mode"><b><i class="dot c-crowd"></i>Crowd</b><p>Follows the people: recipes rated by those who rated yours.</p></div>'
    '<div class="mode"><b><i class="dot split"></i>Hybrid</b><p>Blends both and trusts the crowd more as ratings pile up.</p></div>'
    '</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar: grouped, collapsible settings
API = "http://127.0.0.1:8000"


def call(method, path, **kw):
    try:
        r = requests.request(method, API + path, timeout=60, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Could not reach the API at {API} ({path}): {e}. Start it with: uvicorn app.api:app --port 8000")
        st.stop()


with st.sidebar:
    st.markdown('<div class="side-brand"><span>🍲</span><div><b>Recipe recommender</b>'
                '<small>Filters apply to both tabs</small></div></div>', unsafe_allow_html=True)
    with st.expander("Results", expanded=True):
        n = st.slider("Number of results", 5, 30, 10)
        min_ratings = st.slider("Minimum number of ratings", 0, 50, 3,
                                help="Hides recipes that almost nobody rated. Set 0 to include brand-new recipes.")
    with st.expander("Time and diet", expanded=False):
        max_minutes = st.number_input("Max. preparation time (min, 0 = any)", 0, 2000, 0, step=15)
        tags = st.multiselect("Diet / type", call("GET", "/diet_tags"))
    with st.expander("How the hybrid decides", expanded=False):
        st.markdown(
            "**Content** compares ingredients, recipe names, tags and nutrition. It works for recipes nobody rated.\n\n"
            "**Collaborative** follows what the same people rated. It needs ratings.\n\n"
            "**Hybrid** weighs the two per recipe with **α = m / (m + β)**, where m is the smaller of your "
            "ratings and the recipe's ratings. Few ratings: content decides. Many: the crowd decides. "
            "A small popularity term is added on top.\n\n"
            "With no ratings you get the most popular recipes.")
    with st.expander("Connection", expanded=False):
        API = st.text_input("API URL", API)

filters = dict(min_ratings=min_ratings, **({"max_minutes": int(max_minutes)} if max_minutes else {}))
if "ratings" not in st.session_state:
    st.session_state.ratings = {}          # recipe_id -> (name, rating)
    for pair in filter(None, st.query_params.get("rated", "").split(".")):     # restored after a theme switch
        rid, v = map(int, pair.split("-"))
        st.session_state.ratings[rid] = (call("GET", f"/recipes/{rid}")["name"], v)


def save_ratings():
    if st.session_state.ratings:
        st.query_params["rated"] = ".".join(f"{r}-{v}" for r, (_, v) in st.session_state.ratings.items())
    else:
        st.query_params.pop("rated", None)


# ---------------------------------------------------------------- shared widgets
def facts_html(item):
    mins = f"<b>{item['minutes']}</b> min" if item["minutes"] else "time unknown"
    rated = (f"★ <b>{item['mean_rating']}</b> · {item['n_ratings']} ratings" if item["n_ratings"] else "no ratings yet")
    parts = [mins, f"<b>{item['calories']}</b> kcal", f"<b>{item['n_ingredients']}</b> ingredients", rated]
    out = '<div class="facts">' + "".join(f"<span>{p}</span>" for p in parts) + "</div>"
    if item["diet_tags"]:
        out += '<div class="tags">' + "".join(f"<span>{html.escape(t)}</span>" for t in item["diet_tags"]) + "</div>"
    if item["n_ratings"] < 5:
        out += '<div class="fresh">Few ratings: found through its content</div>'
    return out


def provenance_html(parts):
    s = parts["share"]
    pct = lambda v: f"{round(100 * v)}%"
    bar = (f'<div class="prov"><i class="c-crowd" style="width:{s["collaborative"]*100}%"></i>'
           f'<i class="c-content" style="width:{s["content"]*100}%"></i><i class="c-pop" style="width:{s["popularity"]*100}%"></i></div>')
    legend = (f'<div class="prov-legend"><span><em class="c-crowd"></em>Crowd {pct(s["collaborative"])}</span>'
              f'<span><em class="c-content"></em>Content {pct(s["content"])}</span>'
              f'<span><em class="c-pop"></em>Popularity {pct(s["popularity"])}</span></div>')
    return bar + legend


def because_html(b, item):
    """one line saying why the recipe is on the list"""
    if b["kind"] == "popular":
        txt = f"Mostly because it is popular: <b>{item['n_ratings']:,}</b> ratings on Food.com"
    else:
        name = html.escape(b["name"]); stars = "★" * b["rating"]
        txt = (f"Similar ingredients and style to <b>{name}</b>, which you rated {stars}" if b["kind"] == "content" else
               f"People who rated <b>{name}</b> ({stars} from you) also rated this")
    return f'<div class="why">{txt}</div>'


def fmt_top(p):
    """share in % with two significant digits: 0.00173 -> '0.0017%', 0.37 -> '0.37%', 12.3 -> '12%'.
    The smallest possible value is 1 recipe in 231,636 = 0.00043%, so no scientific notation appears."""
    return f"{max(p, 0.0001):.2g}%" if p < 10 else f"{p:.0f}%"


def show(item, rank=None, key=""):
    with st.container(border=True, key=f"card_{key}_{item['recipe_id']}"):
        c1, c2 = st.columns([8, 1.3])
        c1.markdown(f"**{rank}. {item['name']}**" if rank else f"**{item['name']}**")
        c1.markdown(facts_html(item), unsafe_allow_html=True)
        if "url" not in item or "steps" not in item:      # picks remembered by the browser may predate these fields
            try:
                item = {**requests.get(f"{API}/recipes/{item['recipe_id']}", timeout=10).json(), **item}
            except Exception:
                pass
        if item.get("url"):
            c2.link_button("Food.com", item["url"], help="Opens the recipe on Food.com (photo, steps, reviews). "
                           "The dataset is from 2019, so a few recipes may have been removed since.")
        if "similarity_top_pct" in item:                  # "Similar recipes" tab, by content
            c2.metric("Similarity", f"{item['similarity']:.2f}",
                      help="Weighted cosine similarity of ingredients, recipe name, tags/description and nutrition to the "
                           "recipe you picked (1 = identical content, 0 = nothing in common; slightly negative values are "
                           "possible because the nutrition values are centred). Most recipes score below 0.1, so read the "
                           "'top %' line: the share of all recipes that are at least this similar.")
            c2.caption(f"top {fmt_top(item['similarity_top_pct'])}")
        elif "similarity" in item:                        # "Recommend for me" tab, content-based model
            c2.metric("Similarity", f"{item['similarity']:.2f}",
                      help="Weighted cosine similarity of ingredients, recipe name, tags/description and nutrition to the "
                           "closest recipe you rated (1 = identical content, 0 = nothing in common). The order of the "
                           "list uses all your ratings together, so this number does not have to go down the list.")
        if "because" in item:
            c1.markdown(because_html(item["because"], item), unsafe_allow_html=True)
        if "parts" in item:
            c1.markdown(provenance_html(item["parts"]), unsafe_allow_html=True)
        with st.expander("Ingredients and steps"):
            if item["description"]:
                st.caption(item["description"])
            st.markdown("**Ingredients**")
            st.write(", ".join(item["ingredients"]))
            if item.get("steps"):
                st.markdown(f"**Steps ({len(item['steps'])})**")
                st.markdown("\n".join(f"{k}. {t}" for k, t in enumerate(item["steps"], 1)))


def section(title, note=""):
    st.markdown(f'<div class="section-head"><b>{html.escape(title)}</b><span>{html.escape(note)}</span></div>',
                unsafe_allow_html=True)


EXAMPLES = ["banana bread", "lasagna", "chicken curry", "guacamole", "pancakes"]
# Live search (app/search.js): the browser asks the API for matches while typing; Python only hears about the pick.
live_search = component("recipe_search", js=(Path(__file__).parent / "search.js").read_text(), isolate_styles=False)


def search_box(key, placeholder):
    """The picked recipe (a /recipes/search item) is kept in st.session_state[f"pick_{key}"]."""
    pk = f"pick_{key}"
    res = live_search(key=f"search_{key}", on_pick_change=lambda: None, on_unpick_change=lambda: None,
                      data=dict(api=API, examples=EXAMPLES, placeholder=placeholder,
                                picked=(st.session_state.get(pk) or {}).get("name")))
    if res.pick:
        st.session_state[pk] = res.pick
    if res.unpick:
        st.session_state.pop(pk, None)
    return st.session_state.get(pk)


tab1, tab2, tab3 = st.tabs(["Similar recipes", "Recommend for me", "Compare models"])

# ---------------------------------------------------------------- tab 1: item-to-item
with tab1:
    SIM_KINDS = {"By content (ingredients, name, text, nutrition)": "content",
                 "By people (those who rated it also rated these)": "collaborative", "Both (hybrid)": "hybrid"}
    sim_model = SIM_KINDS[st.radio("Similar in what sense?", list(SIM_KINDS), horizontal=True)]
    sel = search_box("sim", "Search a recipe you like")
    if sel:
        section("You picked")
        show(sel, key="pick")
        items = call("GET", f"/similar/{sel['recipe_id']}", params={"n": n, "tags": tags, "model": sim_model, **filters})["items"]
        section("Similar recipes", f"{len(items)} results")
        if not items:
            st.warning("No recipe satisfies the filters." if sim_model == "content" else
                       "No results: nobody co-rated this recipe with others in the training data. "
                       "Try 'By content' or lower the minimum number of ratings.")
        for i, it in enumerate(items, 1):
            show(it, i, key="sim")
    else:
        st.markdown('<div class="empty"><b>Start from a dish you already like</b>'
                    '<p>Suggestions appear as you type. Pick one and the similar recipes show up here; '
                    'switch the sense of "similar" to compare the lists.</p></div>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 2: user profile
with tab2:
    MODELS = {"Hybrid (content + collaborative + popularity)": "hybrid", "Content-based only": "content",
              "Collaborative only (item-kNN)": "collaborative", "Popularity only": "popularity"}
    model = MODELS[st.selectbox("Model", list(MODELS), key="model_sel")]
    left, right = st.columns(2, gap="large")
    with left:
        sel = search_box("rate", "Search a recipe you have tried")
        stars = st.slider("Your rating", 1, 5, 5, key="stars")
        if st.button("Add to my ratings", disabled=not sel):
            st.session_state.ratings[sel["recipe_id"]] = (sel["name"], stars)
            st.session_state.pop("pick_rate", None)
            save_ratings()
            st.rerun()
    with right:
        with st.container(border=True, key="myratings"):
            st.markdown(f"**My ratings** · {len(st.session_state.ratings)}")
            if not st.session_state.ratings:
                st.markdown('<div class="steps"><span data-n="1">Search a recipe</span><span data-n="2">Rate it</span>'
                            '<span data-n="3">Get recommendations</span></div>', unsafe_allow_html=True)
                st.caption("Without ratings you get the most popular recipes.")
            for rid, (name, v) in list(st.session_state.ratings.items()):
                a, b = st.columns([8, 1], vertical_alignment="center")
                a.markdown(f'<span class="stars">{"★" * v}<s>{"★" * (5 - v)}</s></span>'
                           f'<span class="rated-name">{html.escape(name)}</span>', unsafe_allow_html=True)
                if b.button("✕", key=f"rm_{rid}", type="tertiary", help="Remove"):
                    del st.session_state.ratings[rid]
                    save_ratings()
                    st.rerun()
    if st.button("Get recommendations", type="primary"):
        body = dict(ratings=[{"recipe_id": r, "rating": v} for r, (_, v) in st.session_state.ratings.items()],
                    n=n, tags=tags, model=model, **filters)
        out = call("POST", "/recommend", json=body)
        if out["method"] == "popularity":
            st.info("No ratings yet, so these are the most popular recipes (Bayesian average rating).")
        else:
            st.success(f"{out['method'].capitalize()} recommendations from your {len(body['ratings'])} rated recipe(s).")
        section("Recommended for you", f"{len(out['items'])} results")
        if not out["items"]:
            st.warning("No recipe satisfies the filters.")
        for i, it in enumerate(out["items"], 1):
            show(it, i, key="rec")

# ---------------------------------------------------------------- tab 3: offline results of every model
with tab3:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.compare import render as render_compare
    render_compare()
