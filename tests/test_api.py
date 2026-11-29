import json

from fastapi.testclient import TestClient

from src.api import MODEL_PATH, app, get_model

client = TestClient(app)


def test_health_reports_real_state():
    get_model()
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True and body["n_items"] > 0


def test_recommend_returns_k_unseen_items_and_is_cached_consistently():
    m = get_model()
    a = client.get("/recommend/5?k=8").json()
    b = client.get("/recommend/5?k=8").json()
    assert a == b and a["strategy"] == "hybrid" and len(a["recommendations"]) == 8
    seen = set(m.item_ids[m.matrix[m.user_idx[5]].indices])
    assert not seen & {r["item_id"] for r in a["recommendations"]}


def test_unknown_user_gets_popularity_fallback():
    body = client.get("/recommend/999999").json()
    assert body["strategy"] == "popularity_fallback" and len(body["recommendations"]) == 10


def test_session_history_cold_start():
    body = client.post("/recommend", json={"item_ids": [0, 1, 2], "k": 10}).json()
    got = [r["item_id"] for r in body["recommendations"]]
    assert len(got) == 10 and not {0, 1, 2} & set(got)
    assert sum(r["category"] == "laptops" for r in body["recommendations"]) >= 5   # ids 0-2 are laptops


def test_unknown_ids_404_and_validation_422():
    assert client.get("/similar/-1").status_code == 404
    assert client.post("/recommend", json={"item_ids": [-5]}).status_code == 404
    assert client.post("/recommend", json={"item_ids": []}).status_code == 422
    assert client.get("/recommend/1?k=500").status_code == 422


def test_add_item_endpoint_makes_new_product_discoverable():
    payload = {"item_id": 777001, "title": "Fresh Laptop", "category": "laptops",
               "text": "laptopsterm2 laptopsterm5 laptopsterm8 common1 premium"}
    assert client.post("/items", json=payload).status_code == 201
    assert client.post("/items", json=payload).status_code == 409
    sim = client.get("/similar/777001?k=10").json()["similar"]
    assert sum(r["category"] == "laptops" for r in sim) >= 6
    assert client.get("/health").json()["items_added_since_training"] >= 1


def test_heldout_metrics_beat_baselines():
    """Significance-based: hybrid must beat popularity by more than 2 standard errors of NDCG."""
    t = json.loads(MODEL_PATH.with_name("metrics.json").read_text())["test"]
    h, p = t["hybrid"], t["popularity"]
    assert h["ndcg@10"] > p["ndcg@10"] + 2 * max(h["ndcg_se"], p["ndcg_se"])
    assert h["recall@10"] > 3 * t["random"]["recall@10"]
    assert h["ndcg@10"] > t["content"]["ndcg@10"]
    assert h["catalog_coverage"] > 5 * p["catalog_coverage"]      # not just a popularity list
