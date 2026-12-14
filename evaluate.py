"""
evaluate.py
-----------
Step 3 of the pipeline: hyper-parameter selection on a validation split,
final evaluation on the held-out test set, and the saved model used by the GUI.

Run:  python evaluate.py        (after prepare.py)

Protocol
  * Relevant items for a user = movies in that user's TEST set rated >= LIKE_THRESHOLD.
  * Candidate items = the whole catalog minus the user's TRAIN movies.
  * Only users with at least one relevant test movie are evaluated.
  * The genre weight is chosen on a validation split cut out of the TRAIN set
    (the test set is never used for tuning).
Compared methods
  * Random            - random ranking of unseen movies (lower bound)
  * Popularity        - unseen movies ranked by number of likes in train
  * CB genres only    - content-based, one-hot genre vectors only
  * CB TF-IDF only    - content-based, overview TF-IDF vectors only
  * CB TF-IDF+genres  - proposed content-based model (tuned genre weight)
  * CB + popularity   - same similarity, ranking re-weighted by popularity^alpha
                        (alpha tuned on validation)
"""
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

import config as C
from metrics import evaluate_lists
from model import ContentRecommender
from prepare import train_test_split_per_user

EVAL_K = 10                     # lists of 10 are produced so Recall@10 can be reported
BATCH = 1000
WEIGHT_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
ALPHA_GRID = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
VAL_USERS = 2000                # users sampled for validation (speed)


def relevant_sets(test: pd.DataFrame, users: pd.Index) -> list:
    liked = test[test["rating_val"] >= C.LIKE_THRESHOLD]
    g = liked.groupby("user_id")["movie_id"].apply(set)
    return [g.get(u, set()) for u in users]


def content_lists(rec: ContentRecommender, users: pd.Index) -> list:
    """Top-EVAL_K movie ids for each user, produced by the content model."""
    rows = rec._users.get_indexer(users)
    ids = rec.movies["movie_id"].to_numpy()
    out = []
    for s in range(0, len(rows), BATCH):
        top, _ = rec.top_k_rows(rows[s:s + BATCH], EVAL_K)
        out.extend([list(ids[t]) for t in top])
    return out


def popularity_lists(rec: ContentRecommender, train: pd.DataFrame, users: pd.Index) -> list:
    likes = train[train["rating_val"] >= C.LIKE_THRESHOLD]["movie_id"].value_counts()
    pop = rec.movies["movie_id"].map(likes).fillna(0).to_numpy(dtype=float)
    rows = rec._users.get_indexer(users)
    ids = rec.movies["movie_id"].to_numpy()
    out = []
    for s in range(0, len(rows), BATCH):
        S = np.tile(pop, (len(rows[s:s + BATCH]), 1))
        R = rec.rated[rows[s:s + BATCH]].tocoo()
        S[R.row, R.col] = -np.inf
        top = np.argsort(-S, axis=1)[:, :EVAL_K]
        out.extend([list(ids[t]) for t in top])
    return out


def random_lists(rec: ContentRecommender, users: pd.Index, seed=C.RANDOM_SEED) -> list:
    rng = np.random.default_rng(seed)
    rows = rec._users.get_indexer(users)
    ids = rec.movies["movie_id"].to_numpy()
    out = []
    for r in rows:
        seen = set(rec.rated[r].indices)
        cand = rng.choice(len(ids), EVAL_K + len(seen) + 5, replace=False)
        out.append([ids[c] for c in cand if c not in seen][:EVAL_K])
    return out


def with_item_matrix(rec: ContentRecommender, matrix):
    rec.item_matrix = normalize(matrix.tocsr())
    return rec


def _alpha(rec, a):
    rec.pop_alpha = a
    return rec


def eval_users(test, rec):
    users = pd.Index(sorted(set(test["user_id"]) & set(rec._users)))
    rel = relevant_sets(test, users)
    keep = [i for i, r in enumerate(rel) if r]
    return users[keep], [rel[i] for i in keep]


def main():
    t0 = time.time()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    movies = pd.read_pickle(C.PROCESSED_DIR / "movies.pkl")
    ratings = pd.read_pickle(C.PROCESSED_DIR / "ratings.pkl")
    train = pd.read_pickle(C.PROCESSED_DIR / "train.pkl")
    test = pd.read_pickle(C.PROCESSED_DIR / "test.pkl")

    rec = ContentRecommender().fit_features(movies)
    print(f"Item matrix {rec.item_matrix.shape}, TF-IDF vocabulary {len(rec.tfidf.vocabulary_)}")

    # ------------------------------------------------ 1. validation: choose genre weight
    rng = np.random.default_rng(C.RANDOM_SEED)
    val_users = rng.choice(train["user_id"].unique(), VAL_USERS, replace=False)
    sub = train[train["user_id"].isin(set(val_users))]
    sub_train, sub_val = train_test_split_per_user(sub, C.TEST_SIZE, C.RANDOM_SEED + 1)
    rec.fit_ratings(sub_train)
    vu, vrel = eval_users(sub_val, rec)
    tuning = []
    for w in WEIGHT_GRID:
        rec.set_genre_weight(w)
        m, _ = evaluate_lists(content_lists(rec, vu), vrel, C.TOP_K)
        tuning.append({"genre_weight": w, **m})
        print(f"  validation  genre_weight={w:<5} MAP@5={m['MAP@5']:.4f}  P@5={m['Precision@5']:.4f}")
    tuning = pd.DataFrame(tuning)
    best_w = float(tuning.loc[tuning["MAP@5"].idxmax(), "genre_weight"])
    tuning.to_csv(C.RESULTS_DIR / "genre_weight_tuning.csv", index=False)
    print("Selected genre weight:", best_w)

    # popularity exponent alpha for the popularity-aware ranking (same validation split)
    rec.set_genre_weight(best_w)
    alpha_tuning = []
    for a in ALPHA_GRID:
        rec.pop_alpha = a
        m, _ = evaluate_lists(content_lists(rec, vu), vrel, C.TOP_K)
        alpha_tuning.append({"pop_alpha": a, **m})
        print(f"  validation  pop_alpha={a:<5} MAP@5={m['MAP@5']:.4f}  P@5={m['Precision@5']:.4f}")
    alpha_tuning = pd.DataFrame(alpha_tuning)
    best_a = float(alpha_tuning.loc[alpha_tuning["MAP@5"].idxmax(), "pop_alpha"])
    alpha_tuning.to_csv(C.RESULTS_DIR / "pop_alpha_tuning.csv", index=False)
    rec.pop_alpha = 0.0
    print("Selected popularity exponent:", best_a)

    # ------------------------------------------------ 2. final evaluation on the test set
    rec.set_genre_weight(best_w).fit_ratings(train)
    users, rel = eval_users(test, rec)
    print(f"Evaluated users: {len(users)}")

    results, per_user = [], {}
    methods = {
        "Random": lambda: random_lists(rec, users),
        "Popularity": lambda: popularity_lists(rec, train, users),
        "CB (genres only)": lambda: content_lists(with_item_matrix(rec, rec.genre_matrix), users),
        "CB (TF-IDF only)": lambda: content_lists(with_item_matrix(rec, rec.text_matrix), users),
        "CB (TF-IDF + genres)": lambda: content_lists(rec.set_genre_weight(best_w), users),
        "CB + popularity ranking": lambda: content_lists(_alpha(rec, best_a), users),
    }
    for name, fn in methods.items():
        t = time.time()
        lists = fn()
        m, pu = evaluate_lists(lists, rel, C.TOP_K)
        # catalog coverage: share of the catalog that appears in at least one top-5 list
        m["Coverage@5"] = len({x for l in lists for x in l[:C.TOP_K]}) / len(rec.movies)
        results.append({"Method": name, **m})
        per_user[name] = pu
        print(f"  {name:22s} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()) + f"  ({time.time()-t:.0f}s)")
    res = pd.DataFrame(results)
    res.to_csv(C.RESULTS_DIR / "results.csv", index=False)

    # per-user scores of the model used in the GUI (for the distribution figure)
    best = per_user["CB + popularity ranking"]
    pd.DataFrame({"user_id": users, "precision@5": best["precision"], "ap@5": best["ap"],
                  "recall@5": best["recall"], "n_relevant": [len(r) for r in rel],
                  "n_train": np.asarray(rec.rated[rec._users.get_indexer(users)].sum(axis=1)).ravel()}
                 ).to_csv(C.RESULTS_DIR / "per_user_scores.csv", index=False)

    # ------------------------------------------------ 3. final model for the GUI
    # The GUI uses the same class and the same tuned parameters, but builds the
    # profile from ALL of a user's ratings (train + test) because it is not evaluating.
    rec.set_genre_weight(best_w)
    rec.pop_alpha = best_a
    rec.fit_ratings(ratings)
    rec.save()
    summary = {"selected_genre_weight": best_w, "selected_pop_alpha": best_a, "evaluated_users": int(len(users)),
               "mean_relevant_per_user": float(np.mean([len(r) for r in rel])),
               "feature_dim": int(rec.item_matrix.shape[1]),
               "tfidf_vocabulary": int(len(rec.tfidf.vocabulary_)),
               "runtime_seconds": round(time.time() - t0, 1)}
    (C.RESULTS_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
