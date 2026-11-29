"""Loader for the MovieLens CSV format (ml-latest-small, ml-25m, ...): ratings.csv + movies.csv."""
from pathlib import Path

import pandas as pd


def load_movielens(path, min_rating: float = 4.0, min_user: int = 10, min_item: int = 5):
    path = Path(path)
    ratings = pd.read_csv(path / "ratings.csv")
    movies = pd.read_csv(path / "movies.csv")

    pos = ratings[ratings["rating"] >= min_rating][["userId", "movieId", "timestamp"]]  # implicit positives
    for _ in range(3):                                                                  # k-core filtering
        pos = pos[pos.groupby("movieId")["movieId"].transform("size") >= min_item]
        pos = pos[pos.groupby("userId")["userId"].transform("size") >= min_user]

    m = movies[movies["movieId"].isin(pos["movieId"].unique())].copy()
    genres = m["genres"].replace("(no genres listed)", "")
    items = pd.DataFrame({
        "item_id": m["movieId"].astype(int),
        "title": m["title"],
        "category": genres.str.split("|").str[0].replace("", "unknown"),
        "text": m["title"] + " " + genres.str.replace("|", " ", regex=False),
    }).reset_index(drop=True)
    inter = pos.rename(columns={"userId": "user_id", "movieId": "item_id", "timestamp": "ts"})
    return items, inter.reset_index(drop=True)
