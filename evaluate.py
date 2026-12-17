"""
evaluate.py
-----------
Step 2 of the pipeline: column-weight selection on a validation split, final
evaluation on the held-out test set, and the saved model used by the GUI.

Run:  python evaluate.py        (after prepare.py)

Protocol
  * Relevant items for a user = movies in that user's TEST set rated >= LIKE_THRESHOLD.
  * Candidate items = the whole catalog minus the user's TRAIN movies.
  * Only users with at least one relevant test movie are evaluated.
  * Similarity@5 = mean cosine similarity between the user profile and the five
    recommended movies.

Weight selection (validation only, the test set is never used for tuning)
  * 2,000 users are sampled and their TRAIN ratings are split again 80/20.
  * The overview (TF-IDF) block is the reference with weight 1; a random search
    over the other column weights (genres, language, country, decade, runtime,
    rating) and the popularity exponent alpha is followed by a coordinate-wise
    refinement around the best configuration. The search does not depend on the
    defaults in config.py, so it always selects the same weights.
  * Rule: among all configurations whose Similarity@5 >= SIMILARITY_TARGET (0.70),
    choose the one with the highest MAP@5.

Compared methods on the test set
  * Random, Popularity                         non-personalised baselines
  * CB TF-IDF only / CB genres only            single-column content models
  * CB TF-IDF + genres (+ popularity)          first version of the model
  * CB all columns (+ popularity)              final model with tuned column weights
"""
import json
import time

import numpy as np
import pandas as pd

import config as C
from metrics import evaluate_lists
from model import FEATURES, ContentRecommender
from prepare import train_test_split_per_user

EVAL_K = 10                     # lists of 10 are produced so Recall@10 can be reported
BATCH = 1000
VAL_USERS = 2000                # users sampled for validation (speed)
FIRST_VERSION = {"overview": 1.0, "genres": 0.25}   # first model: TF-IDF + genres (lambda = 0.25)
FIRST_VERSION_ALPHA = 8.0
TUNED = [n for n in FEATURES if n != "overview"]    # overview = reference block (weight 1)


# ============================================================ helpers
def relevant_sets(test: pd.DataFrame, users: pd.Index) -> list:
    liked = test[test["rating_val"] >= C.LIKE_THRESHOLD]
    g = liked.groupby("user_id")["movie_id"].apply(set)
    return [g.get(u, set()) for u in users]


def eval_users(test, rec):
    users = pd.Index(sorted(set(test["user_id"]) & set(rec._users)))
    rel = relevant_sets(test, users)
    keep = [i for i, r in enumerate(rel) if r]
    return users[keep], [rel[i] for i in keep]


def content_lists(rec: ContentRecommender, users: pd.Index):
    """Top-EVAL_K movie ids per user and the mean cosine similarity of the top 5."""
    rows = rec._users.get_indexer(users)
    ids = rec.movies["movie_id"].to_numpy()
    out, sims = [], []
    for s in range(0, len(rows), BATCH):
        S = rec.score_users(rows[s:s + BATCH])                    # cosine similarity
        F = S * rec.popularity ** rec.pop_alpha if rec.pop_alpha > 0 else S.copy()
        R = rec.rated[rows[s:s + BATCH]].tocoo()
        F[R.row, R.col] = -np.inf                                 # exclude rated movies
        top = np.argpartition(-F, EVAL_K, axis=1)[:, :EVAL_K]
        top = np.take_along_axis(top, np.take_along_axis(F, top, 1).argsort(1)[:, ::-1], 1)
        out.extend([list(ids[t]) for t in top])
        sims.append(np.take_along_axis(S, top[:, :C.TOP_K], 1))
    return out, float(np.vstack(sims).mean())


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


def configure(rec, weights: dict, alpha: float):
    rec.set_feature_weights(weights)
    rec.pop_alpha = alpha
    return rec


# ============================================================ weight search
def search_weights(rec, vu, vrel):
    """Random search + coordinate refinement of the column weights and alpha."""
    log, cache = [], {}

    def run(w, a):
        key = (tuple(w[n] for n in FEATURES), a)
        if key not in cache:
            lists, sim = content_lists(configure(rec, w, a), vu)
            m, _ = evaluate_lists(lists, vrel, C.TOP_K)
            cache[key] = {**{f"w_{n}": w[n] for n in FEATURES}, "pop_alpha": a,
                          "Similarity@5": sim, **m}
            log.append(cache[key])
        return cache[key]

    def better(r, best):           # the selection rule
        ok_r, ok_b = r["Similarity@5"] >= C.SIMILARITY_TARGET, best["Similarity@5"] >= C.SIMILARITY_TARGET
        return (ok_r, r["MAP@5"]) > (ok_b, best["MAP@5"])

    rng = np.random.default_rng(C.RANDOM_SEED)
    start = [({**dict.fromkeys(FEATURES, 0.0), **FIRST_VERSION}, FIRST_VERSION_ALPHA)]
    for _ in range(C.N_RANDOM_CONFIGS):
        w = {"overview": 1.0, **{n: float(rng.choice(C.WEIGHT_GRID)) for n in TUNED}}
        start.append((w, float(rng.choice(C.ALPHA_GRID))))
    best = None
    for i, (w, a) in enumerate(start):
        r = run(w, a)
        if best is None or better(r, best):
            best, best_w, best_a = r, dict(w), a
        if (i + 1) % 20 == 0:
            print(f"  random search {i + 1}/{len(start)}: best so far Similarity@5="
                  f"{best['Similarity@5']:.3f} MAP@5={best['MAP@5']:.4f}")

    for rnd in range(2):                                          # coordinate refinement
        improved = False
        for n in TUNED:
            for v in C.WEIGHT_GRID:
                w = {**best_w, n: float(v)}
                r = run(w, best_a)
                if better(r, best):
                    best, best_w, improved = r, w, True
        for a in C.ALPHA_GRID:
            r = run(best_w, float(a))
            if better(r, best):
                best, best_a, improved = r, float(a), True
        print(f"  refinement round {rnd + 1}: Similarity@5={best['Similarity@5']:.3f} "
              f"MAP@5={best['MAP@5']:.4f}  weights={best_w} alpha={best_a}")
        if not improved:
            break
    return best_w, best_a, best, pd.DataFrame(log)


# ============================================================ main
def main():
    t0 = time.time()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    movies = pd.read_pickle(C.PROCESSED_DIR / "movies.pkl")
    ratings = pd.read_pickle(C.PROCESSED_DIR / "ratings.pkl")
    train = pd.read_pickle(C.PROCESSED_DIR / "train.pkl")
    test = pd.read_pickle(C.PROCESSED_DIR / "test.pkl")

    rec = ContentRecommender().fit_features(movies)
    print("Column blocks:", {n: len(v) for n, v in rec.block_values.items()})

    # ------------------------------------------------ 1. validation: choose the column weights
    rng = np.random.default_rng(C.RANDOM_SEED)
    val_users = rng.choice(train["user_id"].unique(), VAL_USERS, replace=False)
    sub = train[train["user_id"].isin(set(val_users))]
    sub_train, sub_val = train_test_split_per_user(sub, C.TEST_SIZE, C.RANDOM_SEED + 1)
    rec.fit_ratings(sub_train)
    vu, vrel = eval_users(sub_val, rec)
    best_w, best_a, best_val, log = search_weights(rec, vu, vrel)
    log.to_csv(C.RESULTS_DIR / "weight_search.csv", index=False)
    print(f"Selected weights {best_w}, alpha {best_a} "
          f"(validation Similarity@5={best_val['Similarity@5']:.3f}, MAP@5={best_val['MAP@5']:.4f}, "
          f"{len(log)} configurations)")

    # ------------------------------------------------ 2. final evaluation on the test set
    rec.fit_ratings(train)
    users, rel = eval_users(test, rec)
    print(f"Evaluated test users: {len(users)}")
    only = lambda n: {**dict.fromkeys(FEATURES, 0.0), n: 1.0}       # noqa: E731
    first = {**dict.fromkeys(FEATURES, 0.0), **FIRST_VERSION}
    methods = {
        "Random": ("baseline", None, None),
        "Popularity": ("baseline", None, None),
        "CB (TF-IDF only)": ("cb", only("overview"), 0.0),
        "CB (genres only)": ("cb", only("genres"), 0.0),
        "CB (TF-IDF + genres)": ("cb", first, 0.0),
        "CB (TF-IDF + genres) + popularity": ("cb", first, FIRST_VERSION_ALPHA),
        "CB (all columns)": ("cb", best_w, 0.0),
        "CB (all columns) + popularity": ("cb", best_w, best_a),
    }
    results, per_user = [], {}
    for name, (kind, w, a) in methods.items():
        t = time.time()
        if name == "Random":
            lists, sim = random_lists(rec, users), np.nan
        elif name == "Popularity":
            lists, sim = popularity_lists(rec, train, users), np.nan
        else:
            lists, sim = content_lists(configure(rec, w, a), users)
        m, pu = evaluate_lists(lists, rel, C.TOP_K)
        m["Coverage@5"] = len({x for l in lists for x in l[:C.TOP_K]}) / len(rec.movies)
        m["Similarity@5"] = sim
        results.append({"Method": name, **m})
        per_user[name] = pu
        print(f"  {name:34s} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()) + f"  ({time.time()-t:.0f}s)")
    pd.DataFrame(results).to_csv(C.RESULTS_DIR / "results.csv", index=False)

    final = per_user["CB (all columns) + popularity"]
    pd.DataFrame({"user_id": users, "precision@5": final["precision"], "ap@5": final["ap"],
                  "recall@5": final["recall"], "n_relevant": [len(r) for r in rel],
                  "n_train": np.asarray(rec.rated[rec._users.get_indexer(users)].sum(axis=1)).ravel()}
                 ).to_csv(C.RESULTS_DIR / "per_user_scores.csv", index=False)

    # ------------------------------------------------ 3. final model for the GUI
    # Same class and tuned parameters; the profile is built from ALL of a user's
    # ratings (train + test) because the GUI does not evaluate.
    configure(rec, best_w, best_a).fit_ratings(ratings)
    rec.save()
    summary = {"selected_weights": best_w, "selected_pop_alpha": best_a,
               "validation_similarity5": best_val["Similarity@5"], "validation_map5": best_val["MAP@5"],
               "similarity_target": C.SIMILARITY_TARGET, "configurations_tried": int(len(log)),
               "evaluated_users": int(len(users)),
               "mean_relevant_per_user": float(np.mean([len(r) for r in rel])),
               "feature_dim": int(rec.item_matrix.shape[1]),
               "tfidf_vocabulary": int(len(rec.tfidf.vocabulary_)),
               "runtime_seconds": round(time.time() - t0, 1)}
    (C.RESULTS_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
