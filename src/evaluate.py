"""Vectorised offline evaluation: Precision@K, Recall@K, NDCG@K, catalog coverage (+ standard error)."""
import numpy as np
from scipy.sparse import csr_matrix


def build_truth(model, eval_df):
    df = eval_df[eval_df["user_id"].isin(model.user_idx) & eval_df["item_id"].isin(model.item_idx)]
    rows = df["user_id"].map(model.user_idx).to_numpy()
    cols = df["item_id"].map(model.item_idx).to_numpy()
    T = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=model.matrix.shape)
    T.data[:] = 1.0
    return T, np.unique(rows)


def evaluate_many(model, eval_df, configs: dict, k: int = 10, chunk: int = 1000) -> dict:
    """configs: name -> (mode, alpha, pop_weight). Components are computed once per chunk and reused."""
    T, users = build_truth(model, eval_df)
    k = min(k, model.matrix.shape[1])
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(disc)
    acc = {n: {"p": [], "r": [], "n": [], "cov": set()} for n in configs}
    for s in range(0, len(users), chunk):
        rows = users[s:s + chunk]
        R = model.matrix[rows]
        truth = T[rows].toarray()
        n_rel = truth.sum(1)
        comp = model.components(R)
        for name, (mode, alpha, pw) in configs.items():
            idx, _ = model.top_k(R, k, mode, alpha, pw, comp=comp)
            hits = np.take_along_axis(truth, idx, 1)
            a = acc[name]
            a["p"].append(hits.sum(1) / k)
            a["r"].append(hits.sum(1) / n_rel)
            a["n"].append((hits @ disc) / ideal[np.minimum(n_rel, k).astype(int) - 1])
            a["cov"].update(np.unique(idx).tolist())
    out = {}
    for name, a in acc.items():
        p, r, n = (np.concatenate(a[x]) for x in "prn")
        out[name] = {f"precision@{k}": round(float(p.mean()), 4), f"recall@{k}": round(float(r.mean()), 4),
                     f"ndcg@{k}": round(float(n.mean()), 4),
                     "ndcg_se": round(float(n.std(ddof=1) / np.sqrt(len(n))), 4),
                     "catalog_coverage": round(len(a["cov"]) / model.matrix.shape[1], 4),
                     "n_users": int(len(n))}
    return out
