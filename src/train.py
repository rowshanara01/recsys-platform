"""Tune on VALIDATION, report on untouched TEST, then retrain on everything.

    python -m src.train                                         # synthetic data
    python -m src.train --dataset movielens --path ./ml-latest-small
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import generate_data
from src.evaluate import evaluate_many
from src.movielens import load_movielens
from src.recommender import HybridRecommender

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
K, N_VAL, N_TEST = 10, 3, 3
FACTORS = [16, 32, 64]
ALPHAS = [round(a, 1) for a in np.arange(0, 1.01, 0.1)]
POP_WEIGHTS = [0.0, 0.05, 0.15]


def temporal_split(inter: pd.DataFrame, n_val: int = N_VAL, n_test: int = N_TEST):
    """Per user: last n_test interactions -> test, the n_val before -> validation, rest -> train."""
    inter = inter.sort_values(["user_id", "ts", "item_id"]).reset_index(drop=True)
    eligible = inter.groupby("user_id")["item_id"].transform("size") >= n_val + n_test + 3
    from_end = inter.groupby("user_id").cumcount(ascending=False)
    test = inter[eligible & (from_end < n_test)]
    val = inter[eligible & (from_end >= n_test) & (from_end < n_test + n_val)]
    train = inter[~(eligible & (from_end < n_test + n_val))]
    return train, val, test


def load_dataset(dataset: str, path=None):
    if dataset == "movielens":
        if not path:
            raise SystemExit("--path is required for movielens (folder with ratings.csv and movies.csv)")
        return load_movielens(path)
    return generate_data()


def main(dataset: str = "synthetic", path=None, model_dir=MODEL_DIR, verbose: bool = True) -> dict:
    model_dir = Path(model_dir)
    items, inter = load_dataset(dataset, path)
    train, val, test = temporal_split(inter)

    # 1) hyper-parameter search on the validation split only
    tuning = []
    for nf in FACTORS:
        m = HybridRecommender(n_factors=nf).fit(train, items)
        cfgs = {(a, pw): ("hybrid", a, pw) for a in ALPHAS for pw in POP_WEIGHTS}
        for (a, pw), r in evaluate_many(m, val, cfgs, K).items():
            tuning.append({"n_factors": nf, "alpha": a, "pop_weight": pw, **r})
    best = max(tuning, key=lambda r: r[f"ndcg@{K}"])
    a, pw, nf = best["alpha"], best["pop_weight"], best["n_factors"]

    # 2) one-shot evaluation on the test split (model sees train + validation only)
    m = HybridRecommender(nf, a, pw).fit(pd.concat([train, val]), items)
    test_res = evaluate_many(m, test, {
        "random": ("random", None, None), "popularity": ("popularity", None, None),
        "content": ("content", None, None), "cf": ("cf", None, None), "hybrid": ("hybrid", a, pw)}, K)

    # 3) final model for serving: all data
    final = HybridRecommender(nf, a, pw).fit(inter, items)
    model_dir.mkdir(exist_ok=True)
    final.save(model_dir / "recommender.joblib")
    result = {"dataset": dataset, "k": K,
              "selected_on_validation": {"n_factors": nf, "alpha": a, "pop_weight": pw,
                                         f"val_ndcg@{K}": best[f"ndcg@{K}"]},
              "test": test_res,
              "tuning_top5": sorted(tuning, key=lambda r: -r[f"ndcg@{K}"])[:5]}
    (model_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    if verbose:
        print(f"selected on validation: n_factors={nf} alpha={a} pop_weight={pw}")
        cols = list(test_res["hybrid"])[:5]
        print(f"{'TEST':<12}" + "".join(f"{c:>18}" for c in cols))
        for name, r in test_res.items():
            print(f"{name:<12}" + "".join(f"{r[c]:>18}" for c in cols))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synthetic", "movielens"], default="synthetic")
    ap.add_argument("--path")
    main(**vars(ap.parse_args()))
