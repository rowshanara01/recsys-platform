import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data import generate_data
from src.recommender import HybridRecommender, clean_text
from src.train import temporal_split


@pytest.fixture(scope="module")
def small():
    items, inter = generate_data(n_users=300, items_per_cat=20, seed=3)
    return items, inter, HybridRecommender(n_factors=16).fit(inter, items)


def test_seen_items_never_recommended(small):
    _, _, m = small
    for u in (0, 7, 42):
        seen = set(m.item_ids[m.matrix[m.user_idx[u]].indices])
        _, recs = m.recommend(u, 15)
        assert not seen & {r["item_id"] for r in recs}


def test_fold_in_matches_known_user(small):
    """A 'new' session containing a known user's full history must give that user's recommendations."""
    _, _, m = small
    seen = [int(i) for i in m.item_ids[m.matrix[m.user_idx[5]].indices]]
    known = [r["item_id"] for r in m.recommend(5, 10)[1]]
    session = [r["item_id"] for r in m.recommend_for_history(seen, 10)]
    assert known == session


def test_empty_history_is_popularity(small):
    _, _, m = small
    idx, _ = m.top_k(csr_matrix((1, m.matrix.shape[1])), 5)
    assert set(idx[0]) == set(np.argsort(-m.popularity)[:5])


def test_add_item_without_retrain(small):
    """New products are findable without retraining. Averaged over many random descriptions because a
    single text can be unlucky on noisy data (chance level = 0.1, existing items score ~0.55)."""
    items, inter, _ = small
    rng = np.random.default_rng(0)
    vocab = [f"laptopsterm{j}" for j in range(15)]
    fracs = []
    for t in range(12):
        m = HybridRecommender(n_factors=16).fit(inter, items)      # private copy (add_item mutates)
        text = " ".join(list(rng.choice(vocab, 3, replace=False)) + [f"common{rng.integers(40)}", "premium"])
        m.add_item(99001, "Brand New Laptop", "laptops", text)
        fracs.append(np.mean([r["category"] == "laptops" for r in m.similar_items(99001, 10)]))
        assert m.recommend(1, 5)[1]                                 # model still consistent after growth
        with pytest.raises(ValueError):
            m.add_item(99001, "dup", "laptops", text)
    assert np.mean(fracs) >= 0.4


def test_clean_text_strips_html_and_punctuation():
    assert clean_text("<b>Sony</b> WH-1000XM4, Noise-Cancelling!") == "sony wh 1000xm4 noise cancelling"


def test_split_has_no_time_leakage():
    _, inter = generate_data(n_users=200, items_per_cat=20, seed=5)
    train, val, test = temporal_split(inter)
    t, v, s = (d.groupby("user_id")["ts"] for d in (train, val, test))
    assert (t.max().loc[v.min().index] < v.min()).all()
    assert (v.max() < s.min().loc[v.max().index]).all()
    keys = lambda d: set(zip(d.user_id, d.item_id))
    assert not (keys(train) & keys(val)) and not (keys(train) & keys(test)) and not (keys(val) & keys(test))
