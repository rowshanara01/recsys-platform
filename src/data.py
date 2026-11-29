"""Synthetic e-commerce data. Deliberately noisy so offline metrics are not unrealistically high.

Replace with real data via `python -m src.train --dataset movielens --path <dir>` (see README).
"""
import numpy as np
import pandas as pd

CATEGORIES = ["laptops", "phones", "fashion", "beauty", "books",
              "kitchen", "sports", "toys", "gaming", "home"]
GENERIC = ["premium", "new", "bestseller", "discount", "original"]


def generate_data(n_users: int = 2500, items_per_cat: int = 60, seed: int = 7, noise: float = 0.45):
    """noise = share of each user's interactions that fall outside their two favourite categories."""
    rng = np.random.default_rng(seed)
    n_cats = len(CATEGORIES)
    vocab = {c: [f"{c}term{j}" for j in range(15)] for c in CATEGORIES}
    shared = [f"common{j}" for j in range(40)]

    rows = []
    for c, cat in enumerate(CATEGORIES):
        others = [w for oc in CATEGORIES if oc != cat for w in vocab[oc]]
        for k in range(items_per_cat):
            words = (list(rng.choice(vocab[cat], 3)) + list(rng.choice(others, 2))   # overlapping vocab
                     + list(rng.choice(shared, 3)) + [rng.choice(GENERIC)])
            rng.shuffle(words)
            rows.append({"item_id": c * items_per_cat + k, "title": f"{cat.title()} Product {k + 1}",
                         "category": cat, "text": " ".join(words)})
    items = pd.DataFrame(rows)
    n_items = len(items)
    item_cat = items["category"].map({c: i for i, c in enumerate(CATEGORIES)}).to_numpy()
    item_pop = rng.lognormal(0, 1.3, n_items)

    inter = []
    for u in range(n_users):
        primary, secondary = rng.choice(n_cats, 2, replace=False)
        cat_w = np.full(n_cats, noise / (n_cats - 2))
        cat_w[primary], cat_w[secondary] = (1 - noise) * 0.64, (1 - noise) * 0.36
        p = cat_w[item_cat] * item_pop
        p /= p.sum()
        n = int(rng.integers(12, 40))
        chosen = rng.permutation(rng.choice(n_items, n, replace=False, p=p))  # shuffle: time order must not leak popularity
        inter.extend({"user_id": u, "item_id": int(it), "ts": t} for t, it in enumerate(chosen))
    return items, pd.DataFrame(inter)
