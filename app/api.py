"""REST API of the recipe recommender demo.  Run from the project root:  uvicorn app.api:app --port 8000"""
from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from app.service import HybridService, DIET_TAGS

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["svc"] = HybridService()
    yield


app = FastAPI(title="Recipe recommender (hybrid demo)", lifespan=lifespan)
# the Streamlit page fetches search suggestions from the browser while the user types
app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?", allow_methods=["GET"])


class RateItem(BaseModel):
    recipe_id: int
    rating: float = Field(ge=1, le=5)


class RecommendRequest(BaseModel):
    ratings: List[RateItem] = []
    n: int = Field(10, ge=1, le=50)
    min_ratings: int = Field(0, ge=0)
    max_minutes: Optional[int] = Field(None, ge=1)
    tags: List[str] = []
    model: str = "hybrid"          # hybrid | content | collaborative | popularity


def _check_tags(tags):
    bad = [t for t in tags if t not in DIET_TAGS]
    if bad:
        raise HTTPException(422, f"unknown tags {bad}; allowed: {DIET_TAGS}")


def _check_model(model):
    if model not in HybridService.MODELS:
        raise HTTPException(422, f"unknown model {model!r}; allowed: {list(HybridService.MODELS)}")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "model": state["svc"].model_name}


@app.get("/diet_tags")
def diet_tags():
    return DIET_TAGS


@app.get("/recipes/search")
def search(q: str = Query(..., min_length=1), limit: int = Query(20, ge=1, le=100)):
    return state["svc"].search(q, limit)


@app.get("/recipes/{recipe_id}")
def details(recipe_id: int):
    try:
        return state["svc"].details(recipe_id)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.get("/similar/{recipe_id}")
def similar(recipe_id: int, n: int = Query(10, ge=1, le=50), min_ratings: int = 0,
            max_minutes: Optional[int] = None, tags: List[str] = Query([]), model: str = "content"):
    _check_tags(tags); _check_model(model)
    try:
        return {"items": state["svc"].similar(recipe_id, n, min_ratings, max_minutes, tags, model)}
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/recommend")
def recommend(req: RecommendRequest):
    _check_tags(req.tags); _check_model(req.model)
    try:
        method, items = state["svc"].recommend([(r.recipe_id, r.rating) for r in req.ratings], req.n,
                                               req.min_ratings, req.max_minutes, req.tags, req.model)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return {"method": method, "items": items}
