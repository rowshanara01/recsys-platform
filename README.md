#### Hybrid Recommendation Engine ####

Recommender for e-commerce ("Recommended for you", "Similar products", cold-start visitors), the same
family of systems used by Amazon, Netflix and Daraz. Runs end to end: data -> tuning -> honest
evaluation -> FastAPI service -> tests -> Docker.

#### How it works ####
| Component | Technique | Why is |
|---|---|---|
| Collaborative filtering | Truncated SVD on the user-item matrix | learns taste from behaviour |
| Content-based | TF-IDF (cleaned text, bigrams) on product descriptions | works for new / niche items |
| Popularity prior | small weight | tie-breaker and cold-start fallback |
| Hybrid | `alpha*CF + (1-alpha)*content + pop_weight*popularity` | **alpha, pop_weight, n_factors are tuned on a validation split** |

One scoring code path serves evaluation, known users, brand-new visitors and the API.

#### Quick start ####
```bash
pip install -r requirements-dev.txt
python -m src.train                  # tune on validation, test once, save models/recommender.joblib
uvicorn src.api:app --reload         # http://localhost:8000/docs
pytest -q                            # 14 tests
```
Docker: `docker build -t recsys . && docker run -p 8000:8000 recsys`

#### Use real data (MovieLens) ####
```bash
#### download + unzip ml-latest-small from https://grouplens.org/datasets/movielens/ (needs ratings.csv + movies.csv)
python -m src.train --dataset movielens --path ./ml-latest-small
```
Ratings >= 4 are treated as positive interactions; users/items with too little data are filtered.

#### Endpoints ####
| Method | Path | What | ####
|---|---|---|
| GET | `/recommend/{user_id}?k=10` | personalised list, seen items excluded; unknown user -> popularity fallback |
| POST | `/recommend` `{"item_ids":[..],"k":10}` | **new visitor with a few clicks** -> personalised, no retraining |
| GET | `/similar/{item_id}?k=10` | similar products |
| POST | `/items` | **add a new product immediately**, no retraining |
| GET | `/health` | real model state (loaded, size, trained_at, items added since training) |

#### Evaluation protocol (no leakage) ####
Per user, by time: last 3 interactions = **test**, the 3 before = **validation**, the rest = train.
1. Hyper-parameters (33 `alpha` x `pop_weight` combos x 3 factor sizes) are picked on **validation** only.
2. The **test** split is touched once, with a model that has seen train + validation.
3. The served model is then retrained on all data.

Selected on validation: `n_factors=16`, `alpha=0.6`, `pop_weight=0.15`.

Held-out TEST results on the bundled synthetic data (K=10):

| model | precision@10 | recall@10 | ndcg@10 (± s.e.) | catalog coverage |
|---|---|---|---|---|
| random | 0.005 | 0.016 | 0.010 ± 0.001 | 100% |
| popularity | 0.050 | 0.166 | 0.119 ± 0.003 | 4% |
| content | 0.010 | 0.032 | 0.021 ± 0.001 | 100% |
| cf | 0.054 | 0.180 | 0.133 ± 0.004 | 25% |
| hybrid or remote | 0.056 | 0.187 | 0.140 ± 0.004 | 36% |

How to read this honestly:
- The synthetic data is deliberately noisy (45% of interactions fall outside a user's favourite categories,
  overlapping product vocabulary, skewed popularity), so popularity is a strong baseline, as in real data.
- Hybrid beats popularity by a modest margin, and by far more on coverage; the test suite checks the gap
  is larger than 2 standard errors.
- These are offline numbers on synthetic data. Run on MovieLens or your own orders before quoting any figure,
  and A/B test (CTR, conversion) before trusting it.

#### Performance (measured) ####
50,000 products, single thread, one request at a time: about 12 ms median, 16 ms p95 for
`/recommend`, `/recommend` (history) and `/similar`. Top-K uses `argpartition`; hot users are cached.

#### Known limitations
- **** Scale:** scoring is linear in catalog size. Fine for tens of thousands of items; for millions you need a
  candidate-generation stage (ANN such as FAISS) before this ranker. Not implemented.
- ****`POST /items` is in-memory.** The item is lost on restart and not shared between uvicorn workers; store it
  in your catalog DB and include it in the next retrain. Its collaborative vector is only an estimate from
  similar products, so quality depends on the description text.
- ****MovieLens loader** is tested on files in the same format, not on the real download.
- ****Docker image** has not been built in the environment this was developed in (no Docker there). The pinned
  `requirements.lock` was verified in a clean Python 3.12 virtualenv (install, `pip check`, train, serve).
- Model file is a pickle: load only files you trained yourself, with the same scikit-learn version
  (a warning is raised on mismatch).

#### Production roadmap ####
1. ALS (`implicit`) or a two-tower neural model; ANN retrieval stage
2. Re-ranking for diversity, stock and business rules
3. Nightly retrain (Airflow / GitHub Actions), model registry
4. Log impressions/clicks for online metrics and A/B tests
5. Call from your Laravel / Next.js store: homepage, product page, cart widgets
