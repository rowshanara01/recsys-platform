"""Hybrid recommender: collaborative filtering (SVD) + content (TF-IDF) + popularity prior.

One scoring code path (`components` -> `combine` -> `top_k`) serves training-time evaluation,
known users, brand-new users with a few clicks, and the API.
"""
import re
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(s) -> str:
    s = re.sub(r"<[^>]+>", " ", str(s).lower())      # strip HTML tags
    s = re.sub(r"[^a-z0-9\s]", " ", s)               # punctuation -> space
    return re.sub(r"\s+", " ", s).strip()


def _rownorm(x: np.ndarray) -> np.ndarray:
    mn, mx = x.min(1, keepdims=True), x.max(1, keepdims=True)
    return (x - mn) / (mx - mn + 1e-9)


def _vecnorm(v: np.ndarray) -> np.ndarray:
    return (v - v.min()) / (v.max() - v.min() + 1e-9)


class HybridRecommender:
    def __init__(self, n_factors: int = 32, alpha: float = 0.6, pop_weight: float = 0.05, seed: int = 42):
        self.n_factors, self.alpha, self.pop_weight, self.seed = n_factors, alpha, pop_weight, seed

    # ------------------------------------------------------------------ training
    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame):
        self.items = items[["item_id", "title", "category", "text"]].reset_index(drop=True)
        self.item_ids = self.items["item_id"].to_numpy()
        self.item_idx = {int(i): k for k, i in enumerate(self.item_ids)}
        inter = interactions[interactions["item_id"].isin(self.item_idx)].drop_duplicates(["user_id", "item_id"])
        self.user_ids = np.sort(inter["user_id"].unique())
        self.user_idx = {int(u): k for k, u in enumerate(self.user_ids)}

        rows = inter["user_id"].map(self.user_idx).to_numpy()
        cols = inter["item_id"].map(self.item_idx).to_numpy()
        m = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(self.user_ids), len(self.item_ids)))
        self.matrix = m
        self.popularity = np.asarray(m.sum(0)).ravel().astype(float)

        nf = max(1, min(self.n_factors, m.shape[0] - 1, m.shape[1] - 1))
        svd = TruncatedSVD(nf, random_state=self.seed).fit(m)
        self.item_f = svd.components_.T.copy()                  # item x factor

        self.vectorizer = TfidfVectorizer(preprocessor=clean_text, stop_words="english",
                                          ngram_range=(1, 2), sublinear_tf=True)
        self.item_tfidf = self.vectorizer.fit_transform(self.items["text"]).tocsr()
        self.new_item_ids = []
        self.meta = {"sklearn": sklearn.__version__, "trained_at": datetime.now(timezone.utc).isoformat(),
                     "n_users": int(m.shape[0]), "n_items": int(m.shape[1]),
                     "params": {"n_factors": nf, "alpha": self.alpha, "pop_weight": self.pop_weight}}
        return self

    # ------------------------------------------------------------------ scoring
    def components(self, R) -> dict:
        """R: sparse (n x items) 0/1 history matrix (rows may be known users or fresh sessions)."""
        R = csr_matrix(R)
        cf = _rownorm(np.asarray(R @ self.item_f) @ self.item_f.T)            # SVD fold-in, no retrain
        content = _rownorm(((R @ self.item_tfidf) @ self.item_tfidf.T).toarray())
        return {"cf": cf, "content": content}

    def combine(self, comp: dict, mode="hybrid", alpha=None, pop_weight=None) -> np.ndarray:
        a = self.alpha if alpha is None else alpha
        pw = self.pop_weight if pop_weight is None else pop_weight
        n, ni = comp["cf"].shape
        pop = _vecnorm(self.popularity)
        if mode == "popularity":
            return np.tile(pop, (n, 1))
        if mode == "random":
            return np.random.default_rng(self.seed).random((n, ni))
        if mode == "cf":
            return comp["cf"].copy()
        if mode == "content":
            return comp["content"].copy()
        return a * comp["cf"] + (1 - a) * comp["content"] + pw * pop

    def top_k(self, R, k=10, mode="hybrid", alpha=None, pop_weight=None, comp=None):
        R = csr_matrix(R)
        s = self.combine(comp or self.components(R), mode, alpha, pop_weight)
        r, c = R.nonzero()
        s[r, c] = -np.inf                                   # never re-recommend seen items
        k = min(k, s.shape[1])
        idx = np.argpartition(-s, k - 1, axis=1)[:, :k]     # O(n_items), not a full sort
        vals = np.take_along_axis(s, idx, 1)
        order = np.argsort(-vals, axis=1)
        return np.take_along_axis(idx, order, 1), np.take_along_axis(vals, order, 1)

    # ------------------------------------------------------------------ public API
    def _fmt(self, idx, vals):
        out = []
        for i, v in zip(idx, vals):
            if np.isfinite(v):
                r = self.items.iloc[int(i)]
                out.append({"item_id": int(r["item_id"]), "title": r["title"],
                            "category": r["category"], "score": round(float(v), 4)})
        return out

    def recommend(self, user_id: int, k: int = 10):
        if user_id in self.user_idx:
            R, strategy = self.matrix[self.user_idx[user_id]], "hybrid"
        else:                                               # unknown user -> empty history -> popularity
            R, strategy = csr_matrix((1, self.matrix.shape[1])), "popularity_fallback"
        idx, vals = self.top_k(R, k)
        return strategy, self._fmt(idx[0], vals[0])

    def recommend_for_history(self, item_ids, k: int = 10):
        """Cold-start user with a few clicks: fold them in without retraining."""
        cols = [self.item_idx[int(i)] for i in item_ids]    # KeyError on unknown ids
        R = csr_matrix((np.ones(len(cols)), ([0] * len(cols), cols)), shape=(1, self.matrix.shape[1]))
        idx, vals = self.top_k(R, k)
        return self._fmt(idx[0], vals[0])

    def similar_items(self, item_id: int, k: int = 10):
        j = self.item_idx[int(item_id)]
        content = (self.item_tfidf @ self.item_tfidf[j].T).toarray().ravel()
        nf = self.item_f / (np.linalg.norm(self.item_f, axis=1, keepdims=True) + 1e-9)
        s = 0.5 * _vecnorm(content) + 0.5 * _vecnorm(nf @ nf[j])
        s[j] = -np.inf
        k = min(k, len(s) - 1)
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return self._fmt(idx, s[idx])

    def add_item(self, item_id: int, title: str, category: str, text: str):
        """Add a brand-new product WITHOUT retraining: content vector from its text, and a collaborative
        vector estimated from its most similar existing products. Lives in memory until the next retrain."""
        item_id = int(item_id)
        if item_id in self.item_idx:
            raise ValueError(f"item_id {item_id} already exists")
        vec = self.vectorizer.transform([text])
        sims = (self.item_tfidf @ vec.T).toarray().ravel()
        top = np.argsort(-sims)[:5]
        top = top[sims[top] > 0]
        f_new = (sims[top] / sims[top].sum()) @ self.item_f[top] if len(top) else np.zeros(self.item_f.shape[1])
        self.item_f = np.vstack([self.item_f, f_new])
        self.item_tfidf = vstack([self.item_tfidf, vec]).tocsr()
        self.matrix = hstack([self.matrix, csr_matrix((self.matrix.shape[0], 1))]).tocsr()
        self.popularity = np.append(self.popularity, 0.0)
        self.items = pd.concat([self.items, pd.DataFrame([{"item_id": item_id, "title": title,
                                "category": category, "text": text}])], ignore_index=True)
        self.item_ids = np.append(self.item_ids, item_id)
        self.item_idx[item_id] = len(self.item_ids) - 1
        self.new_item_ids.append(item_id)

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        model = joblib.load(path)
        built = getattr(model, "meta", {}).get("sklearn")
        if built and built != sklearn.__version__:
            warnings.warn(f"Model built with scikit-learn {built}, running {sklearn.__version__}. "
                          "Retrain with `python -m src.train` to be safe.")
        return model
