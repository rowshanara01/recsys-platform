import numpy as np
import pandas as pd

from src.movielens import load_movielens
from src.train import main as train


def _fake_movielens(path, n_users=80, n_movies=120, seed=0):
    rng = np.random.default_rng(seed)
    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance"]
    movies = pd.DataFrame({"movieId": range(1, n_movies + 1),
                           "title": [f"Movie {i} ({1990 + i % 30})" for i in range(1, n_movies + 1)],
                           "genres": ["|".join(rng.choice(genres, 2, replace=False)) for _ in range(n_movies)]})
    rows = []
    for u in range(1, n_users + 1):
        for t, mv in enumerate(rng.choice(np.arange(1, n_movies + 1), 45, replace=False)):
            rows.append({"userId": u, "movieId": int(mv), "rating": float(rng.integers(1, 6)),
                         "timestamp": 1_000_000 + t})
    movies.to_csv(path / "movies.csv", index=False)
    pd.DataFrame(rows).to_csv(path / "ratings.csv", index=False)


def test_loader_and_full_pipeline_on_movielens_format(tmp_path):
    _fake_movielens(tmp_path)
    items, inter = load_movielens(tmp_path)
    assert {"item_id", "title", "category", "text"} <= set(items.columns)
    assert {"user_id", "item_id", "ts"} == set(inter.columns) and len(inter) > 500
    assert inter["item_id"].isin(items["item_id"]).all()
    out = tmp_path / "out"
    res = train(dataset="movielens", path=tmp_path, model_dir=out, verbose=False)
    assert (out / "recommender.joblib").exists() and "hybrid" in res["test"]
