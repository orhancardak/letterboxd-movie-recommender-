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
    recommended movies; Diversity@5 = 1 - mean cosine similarity between the five
    recommended movies; column share = part of Similarity@5 produced by a column.

Weight selection (validation only, the test set is never used for tuning)
  * 2,000 users are sampled and their TRAIN ratings are split again 80/20.
  * The pure content model (ranking = cosine similarity, as in the project guide)
    is tuned. Stage 1 is a grid over the main columns (config.CORE_GRID), stage 2
    refines every column weight on config.WEIGHT_GRID around the best setting.
  * Rule: among all settings with Similarity@5 >= 0.70, no column share above 50 %,
    genres share >= 30 % and overview share >= 10 %, choose the highest MAP@5.
  * The popularity exponent alpha of the optional popularity-aware ranking is then
    chosen with the same weights (Similarity@5 >= 0.70, highest MAP@5).

Compared methods on the test set
  * Random, Popularity                         non-personalised baselines
  * CB TF-IDF only / CB genres only            single-column content models
  * CB TF-IDF + genres (+ popularity)          first version of the model
  * CB all columns (final model)               tuned column weights, LSA overview
  * CB all columns + popularity                optional popularity-aware ranking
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
FIRST_VERSION_GENRE_WEIGHT = 0.25   # first model: raw TF-IDF + 0.25 x genres
FIRST_VERSION_ALPHA = 8.0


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


def content_lists(rec: ContentRecommender, users: pd.Index, details=False):
    """Top-EVAL_K movie ids per user and the mean cosine similarity of the top 5.
    With details=True also Diversity@5 and the column shares of the similarity."""
    rows = rec._users.get_indexer(users)
    ids = rec.movies["movie_id"].to_numpy()
    out, sims, div, parts = [], [], [], []
    for s in range(0, len(rows), BATCH):
        S = rec.score_users(rows[s:s + BATCH])                    # cosine similarity
        F = S * rec.popularity ** rec.pop_alpha if rec.pop_alpha > 0 else S.copy()
        R = rec.rated[rows[s:s + BATCH]].tocoo()
        F[R.row, R.col] = -np.inf                                 # exclude rated movies
        top = np.argpartition(-F, EVAL_K, axis=1)[:, :EVAL_K]
        top = np.take_along_axis(top, np.take_along_axis(F, top, 1).argsort(1)[:, ::-1], 1)
        out.extend([list(ids[t]) for t in top])
        top5 = top[:, :C.TOP_K]
        sims.append(np.take_along_axis(S, top5, 1))
        if details:
            D = rec._dense_items()
            V = D[top5] if D is not None else np.stack([rec.item_matrix[t].toarray() for t in top5])
            G = np.einsum("uid,ujd->uij", V, V)                   # pairwise cosine of the 5 movies
            iu = np.triu_indices(C.TOP_K, 1)
            div.extend(1 - G[:, iu[0], iu[1]].mean(axis=1))
            parts.append((len(top5), rec.column_shares(rows[s:s + BATCH], top5)))
    sim = float(np.vstack(sims).mean())
    if not details:
        return out, sim
    n = sum(k for k, _ in parts)
    shares = {f: sum(k * p[f] for k, p in parts) / n for f in FEATURES}
    return out, sim, {"Diversity@5": float(np.mean(div)), **{f"share_{f}": v for f, v in shares.items()}}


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
def feasible(r):
    """The selection rule (config.py)."""
    shares = [r[f"share_{n}"] for n in FEATURES]
    return (r["Similarity@5"] >= C.SIMILARITY_TARGET and max(shares) <= C.MAX_COLUMN_SHARE
            and all(r[f"share_{n}"] >= v for n, v in C.MIN_COLUMN_SHARE.items()))


def search_weights(rec, vu, vrel):
    """Stage 1: grid over the main columns. Stage 2: coordinate refinement of every column."""
    log, cache = [], {}

    def run(w, stage):
        key = tuple(w[n] for n in FEATURES)
        if key not in cache:
            lists, sim, extra = content_lists(configure(rec, w, 0.0), vu, details=True)
            m, _ = evaluate_lists(lists, vrel, C.TOP_K)
            cache[key] = {"stage": stage, **{f"w_{n}": w[n] for n in FEATURES},
                          "Similarity@5": sim, **extra, **m}
            cache[key]["feasible"] = feasible(cache[key])
            log.append(cache[key])
        return cache[key]

    def better(r, best):
        return (r["feasible"], r["MAP@5"]) > (best["feasible"], best["MAP@5"])

    g = C.CORE_GRID
    grid = [{"overview": float(o), "genres": float(ge), "language": float(la), "country": 0.0,
             "decade": float(de), "runtime": 0.0, "rating": float(ra)}
            for o in g["overview"] for ge in g["genres"] if ge <= 2 * o and o <= 2 * ge
            for la in g["language"] for de in g["decade"] for ra in g["rating"]]
    best = None
    for i, w in enumerate(grid):
        r = run(w, "grid")
        if best is None or better(r, best):
            best, best_w = r, dict(w)
        if (i + 1) % 50 == 0:
            print(f"  grid {i + 1}/{len(grid)}: best so far Similarity@5={best['Similarity@5']:.3f} "
                  f"MAP@5={best['MAP@5']:.4f} feasible={best['feasible']}", flush=True)

    for rnd in range(3):                                          # coordinate refinement
        improved = False
        for n in FEATURES:
            for v in C.WEIGHT_GRID:
                w = {**best_w, n: float(v)}
                if w["overview"] == 0 or w["genres"] == 0:
                    continue
                r = run(w, f"refine{rnd + 1}")
                if better(r, best):
                    best, best_w, improved = r, w, True
        print(f"  refinement round {rnd + 1}: Similarity@5={best['Similarity@5']:.3f} "
              f"MAP@5={best['MAP@5']:.4f}  weights={best_w}", flush=True)
        if not improved:
            break

    alphas = []                                                   # popularity-aware variant
    for a in C.ALPHA_GRID:
        lists, sim = content_lists(configure(rec, best_w, float(a)), vu)
        m, _ = evaluate_lists(lists, vrel, C.TOP_K)
        alphas.append({"pop_alpha": float(a), "Similarity@5": sim, **m})
    al = pd.DataFrame(alphas)
    ok = al[al["Similarity@5"] >= C.SIMILARITY_TARGET]
    best_a = float((ok if len(ok) else al).sort_values("MAP@5").iloc[-1]["pop_alpha"])
    print(al.round(4).to_string(index=False))
    return best_w, best_a, best, pd.DataFrame(log), al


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
    best_w, best_a, best_val, log, alpha_log = search_weights(rec, vu, vrel)
    log.to_csv(C.RESULTS_DIR / "weight_search.csv", index=False)
    alpha_log.to_csv(C.RESULTS_DIR / "alpha_search.csv", index=False)
    print(f"Selected weights {best_w}, alpha {best_a} "
          f"(validation Similarity@5={best_val['Similarity@5']:.3f}, MAP@5={best_val['MAP@5']:.4f}, "
          f"{len(log)} configurations)")

    # ------------------------------------------------ 2. final evaluation on the test set
    rec.fit_ratings(train)
    users, rel = eval_users(test, rec)
    print(f"Evaluated test users: {len(users)}")
    only = lambda n: {**dict.fromkeys(FEATURES, 0.0), n: 1.0}       # noqa: E731
    import scipy.sparse as sp
    raw_tfidf = rec.text_matrix                                   # raw TF-IDF (no LSA)
    first = sp.hstack([raw_tfidf, FIRST_VERSION_GENRE_WEIGHT * rec.blocks["genres"]])
    methods = {
        "Random": ("baseline", None, None),
        "Popularity": ("baseline", None, None),
        "CB (TF-IDF only)": ("matrix", raw_tfidf, 0.0),
        "CB (genres only)": ("cb", only("genres"), 0.0),
        "CB (TF-IDF + genres)": ("matrix", first, 0.0),
        "CB (TF-IDF + genres) + popularity": ("matrix", first, FIRST_VERSION_ALPHA),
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
        elif kind == "matrix":
            rec.set_item_matrix(w)
            rec.pop_alpha = a
            lists, sim = content_lists(rec, users)
            extra = {"Diversity@5": np.nan}
        else:
            lists, sim, extra = content_lists(configure(rec, w, a), users, details=True)
        m, pu = evaluate_lists(lists, rel, C.TOP_K)
        m["Coverage@5"] = len({x for l in lists for x in l[:C.TOP_K]}) / len(rec.movies)
        m["Similarity@5"] = sim
        if kind == "cb":
            m.update(extra)
        results.append({"Method": name, **m})
        per_user[name] = pu
        print(f"  {name:34s} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()) + f"  ({time.time()-t:.0f}s)")
    pd.DataFrame(results).to_csv(C.RESULTS_DIR / "results.csv", index=False)

    final = per_user["CB (all columns)"]
    pd.DataFrame({"user_id": users, "precision@5": final["precision"], "ap@5": final["ap"],
                  "recall@5": final["recall"], "n_relevant": [len(r) for r in rel],
                  "n_train": np.asarray(rec.rated[rec._users.get_indexer(users)].sum(axis=1)).ravel()}
                 ).to_csv(C.RESULTS_DIR / "per_user_scores.csv", index=False)

    # ------------------------------------------------ 3. final model for the GUI
    # Same class and tuned parameters; the profile is built from ALL of a user's
    # ratings (train + test) because the GUI does not evaluate.
    configure(rec, best_w, 0.0).fit_ratings(ratings)             # pure content ranking by default
    rec.tuned_pop_alpha = best_a                                  # used by the GUI's optional mode
    rec.save()
    summary = {"selected_weights": best_w, "selected_pop_alpha": best_a,
               "validation_similarity5": best_val["Similarity@5"], "validation_map5": best_val["MAP@5"],
               "validation_shares": {n: best_val[f"share_{n}"] for n in FEATURES},
               "validation_diversity5": best_val["Diversity@5"],
               "feasible_configurations": int(log["feasible"].sum()),
               "similarity_target": C.SIMILARITY_TARGET, "configurations_tried": int(len(log)),
               "evaluated_users": int(len(users)),
               "mean_relevant_per_user": float(np.mean([len(r) for r in rel])),
               "feature_dim": int(rec.item_matrix.shape[1]),
               "tfidf_vocabulary": int(len(rec.tfidf.vocabulary_)),
               "lsa_components": int(rec.svd.n_components),
               "lsa_explained_variance": float(rec.svd.explained_variance_ratio_.sum()),
               "runtime_seconds": round(time.time() - t0, 1)}
    (C.RESULTS_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
