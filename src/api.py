"""Recommendation API.  Run:  uvicorn src.api:app --reload   (MODEL_PATH env var overrides the model file)"""
import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.recommender import HybridRecommender

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "recommender.joblib"))
CACHE_MAX = 20_000

app = FastAPI(title="Recommendation Engine API", version="2.0.0")
_lock = threading.RLock()          # add_item mutates the model, so all model access is serialised
_model = None
_cache: dict = {}


def get_model() -> HybridRecommender:
    global _model
    with _lock:
        if _model is None:
            if not MODEL_PATH.exists():
                raise HTTPException(503, "Model not trained yet. Run: python -m src.train")
            _model = HybridRecommender.load(MODEL_PATH)
        return _model


class HistoryRequest(BaseModel):
    item_ids: list[int] = Field(min_length=1, max_length=200)
    k: int = Field(10, ge=1, le=50)


class NewItem(BaseModel):
    item_id: int
    title: str = Field(min_length=1)
    category: str = "uncategorized"
    text: str = Field(min_length=3, description="product description used for content similarity")


@app.get("/health")
def health():
    info = {"status": "ok", "model_file_exists": MODEL_PATH.exists(), "model_loaded": _model is not None}
    if _model is not None:
        info.update(n_users=_model.meta["n_users"], n_items=len(_model.item_ids),
                    trained_at=_model.meta["trained_at"], items_added_since_training=len(_model.new_item_ids))
    return info


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = Query(10, ge=1, le=50)):
    m = get_model()
    with _lock:
        key = (user_id, k)
        if key not in _cache:
            if len(_cache) >= CACHE_MAX:
                _cache.clear()
            strategy, recs = m.recommend(user_id, k)
            _cache[key] = {"user_id": user_id, "strategy": strategy, "recommendations": recs}
        return _cache[key]


@app.post("/recommend")
def recommend_for_history(req: HistoryRequest):
    """Brand-new visitor with a few clicks/cart items: personalised without any retraining."""
    m = get_model()
    with _lock:
        unknown = [i for i in req.item_ids if i not in m.item_idx]
        if unknown:
            raise HTTPException(404, {"unknown_item_ids": unknown})
        return {"strategy": "session_hybrid", "recommendations": m.recommend_for_history(req.item_ids, req.k)}


@app.get("/similar/{item_id}")
def similar(item_id: int, k: int = Query(10, ge=1, le=50)):
    m = get_model()
    with _lock:
        if item_id not in m.item_idx:
            raise HTTPException(404, "Unknown item_id")
        return {"item_id": item_id, "similar": m.similar_items(item_id, k)}


@app.post("/items", status_code=201)
def add_item(item: NewItem):
    """Add a new product immediately (no retrain). In-memory only: persist it in your catalog DB and
    include it in the next scheduled retrain. With several uvicorn workers each process has its own copy."""
    m = get_model()
    with _lock:
        try:
            m.add_item(item.item_id, item.title, item.category, item.text)
        except ValueError as e:
            raise HTTPException(409, str(e))
        _cache.clear()
    return {"added": item.item_id, "note": "in-memory until next retrain"}
