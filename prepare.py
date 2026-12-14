"""
prepare.py
----------
Step 1 of the pipeline: data loading, cleaning, filtering and the train/test split.

Run:  python prepare.py

Input  : data/raw/movie_data.csv, ratings_export.csv, users_export.csv (Kaggle)
Output : data/processed/movies.pkl        cleaned candidate catalog
         data/processed/ratings.pkl       cleaned ratings inside the catalog
         data/processed/train.pkl         80 % of every user's ratings
         data/processed/test.pkl          20 % of every user's ratings
         data/processed/users.pkl         user list (username, display name)
         results/data_summary.json        numbers used in the report
"""
import io
import json

import numpy as np
import pandas as pd

import config as C


# ============================================================ 1. LOADING
def load_movies(path=C.MOVIES_CSV) -> pd.DataFrame:
    """Read movie_data.csv.

    Some TMDB overviews contain bare carriage returns ('\\r') outside quotes,
    which split one record into several broken lines. They are replaced by a
    space before parsing. 'movie_id' is read as plain text so that slugs such
    as "null" or "nan" are not turned into missing values.
    """
    raw = path.read_bytes().replace(b"\r", b" ")
    return pd.read_csv(io.BytesIO(raw), converters={"movie_id": str})


def load_ratings(path=C.RATINGS_CSV) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["movie_id", "rating_val", "user_id"],
                       dtype={"movie_id": "string", "user_id": "string", "rating_val": "float32"})


def load_users(path=C.USERS_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


# ============================================================ 2. CLEANING
def parse_genres(value) -> list:
    """'["Drama","Comedy"]' -> ['Drama', 'Comedy'];  missing / malformed -> []"""
    if not isinstance(value, str):
        return []
    try:
        out = json.loads(value)
        return [g for g in out if isinstance(g, str)]
    except (json.JSONDecodeError, TypeError):
        return []


def clean_movies(movies: pd.DataFrame, stats: dict) -> pd.DataFrame:
    stats["movies_raw"] = len(movies)
    stats["movies_missing_overview"] = int(movies["overview"].isna().sum())
    stats["movies_missing_genres"] = int(movies["genres"].isna().sum())
    stats["movies_empty_genres"] = int((movies["genres"] == "[]").sum())

    # keep only the useful columns for a content-based recommender
    cols = ["movie_id", "movie_title", "genres", "overview", "original_language",
            "year_released", "runtime", "popularity", "image_url"]
    movies = movies[cols].copy()

    # remove rows without an id and duplicated ids
    movies["movie_id"] = movies["movie_id"].astype(str).str.strip()
    movies = movies[movies["movie_id"] != ""]
    stats["movies_duplicate_ids"] = int(movies["movie_id"].duplicated().sum())
    movies = movies.drop_duplicates("movie_id", keep="first")

    # textual columns: fill missing values, normalise white space
    movies["overview"] = (movies["overview"].fillna("").astype(str)
                          .str.replace(r"\s+", " ", regex=True).str.strip())
    movies["movie_title"] = movies["movie_title"].fillna(movies["movie_id"]).astype(str).str.strip()

    # categorical column: JSON string -> python list
    movies["genres"] = movies["genres"].apply(parse_genres)

    # numeric columns: erroneous values -> NaN
    rt = pd.to_numeric(movies["runtime"], errors="coerce")
    bad_rt = (rt <= 0) | (rt > C.MAX_RUNTIME_MIN)
    stats["movies_erroneous_runtime"] = int(bad_rt.sum())
    movies["runtime"] = rt.mask(bad_rt)
    movies["year_released"] = pd.to_numeric(movies["year_released"], errors="coerce").astype("Int64")
    return movies.reset_index(drop=True)


def clean_ratings(ratings: pd.DataFrame, stats: dict) -> pd.DataFrame:
    stats["ratings_raw"] = len(ratings)
    stats["users_raw"] = int(ratings["user_id"].nunique())
    stats["movies_rated_raw"] = int(ratings["movie_id"].nunique())
    stats["ratings_missing_movie_id"] = int(ratings["movie_id"].isna().sum())
    ratings = ratings.dropna(subset=["movie_id", "user_id", "rating_val"])

    stats["ratings_duplicates"] = int(ratings.duplicated(["user_id", "movie_id"]).sum())
    ratings = ratings.drop_duplicates(["user_id", "movie_id"], keep="last")

    out_of_range = ~ratings["rating_val"].between(1, 10)
    stats["ratings_out_of_range"] = int(out_of_range.sum())
    ratings = ratings[~out_of_range]
    return ratings.reset_index(drop=True)


# ============================================================ 3. FILTERING
def build_catalog(movies: pd.DataFrame, ratings: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Candidate catalog = movies with enough ratings AND usable content features."""
    counts = ratings["movie_id"].value_counts()
    stats["rated_movies_not_in_movie_data"] = int((~counts.index.isin(movies["movie_id"])).sum())

    movies = movies.copy()
    movies["num_ratings"] = movies["movie_id"].map(counts).fillna(0).astype(int)
    has_text = movies["overview"].str.split().str.len() >= C.MIN_OVERVIEW_WORDS
    has_genre = movies["genres"].str.len() > 0
    popular = movies["num_ratings"] >= C.MIN_MOVIE_RATINGS
    stats["movies_with_min_ratings"] = int(popular.sum())
    catalog = movies[popular & has_text & has_genre].reset_index(drop=True)
    stats["catalog_movies"] = len(catalog)
    return catalog


def filter_ratings(ratings, catalog, stats):
    r = ratings[ratings["movie_id"].isin(set(catalog["movie_id"]))]
    per_user = r["user_id"].value_counts()
    keep = per_user[per_user >= C.MIN_USER_RATINGS].index
    r = r[r["user_id"].isin(keep)].reset_index(drop=True)
    stats["final_ratings"] = len(r)
    stats["final_users"] = int(r["user_id"].nunique())
    stats["final_movies_rated"] = int(r["movie_id"].nunique())
    stats["rating_coverage_of_raw"] = round(len(r) / stats["ratings_raw"], 4)
    stats["sparsity"] = round(1 - len(r) / (stats["final_users"] * stats["catalog_movies"]), 4)
    return r


# ============================================================ 4. TRAIN / TEST
def train_test_split_per_user(ratings, test_size=C.TEST_SIZE, seed=C.RANDOM_SEED):
    """Per-user random 80/20 split.

    Every user keeps 80 % of their ratings for training (used to build the
    user profile) and 20 % for testing (only used for evaluation). Splitting
    inside each user guarantees that every test user also has a training
    profile, and that no test rating can leak into the profile.
    """
    rng = np.random.default_rng(seed)
    r = ratings.copy()
    r["_rand"] = rng.random(len(r))
    r["_rank"] = r.groupby("user_id")["_rand"].rank(method="first")
    r["_n"] = r.groupby("user_id")["user_id"].transform("size")
    n_test = np.floor(r["_n"] * test_size).clip(lower=1)
    is_test = r["_rank"] <= n_test
    train = r[~is_test].drop(columns=["_rand", "_rank", "_n"]).reset_index(drop=True)
    test = r[is_test].drop(columns=["_rand", "_rank", "_n"]).reset_index(drop=True)
    return train, test


def check_no_leakage(train, test):
    """Sanity check: no (user, movie) pair can be in both sets."""
    a = pd.MultiIndex.from_frame(train[["user_id", "movie_id"]])
    b = pd.MultiIndex.from_frame(test[["user_id", "movie_id"]])
    assert len(a.intersection(b)) == 0, "data leakage: overlapping (user, movie) pairs"


# ============================================================ MAIN
def main():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}

    print("Loading raw files ...")
    movies = clean_movies(load_movies(), stats)
    ratings = clean_ratings(load_ratings(), stats)
    users = load_users()
    stats["users_file_rows"] = len(users)

    print("Building candidate catalog ...")
    catalog = build_catalog(movies, ratings, stats)
    ratings = filter_ratings(ratings, catalog, stats)
    ratings["user_id"] = ratings["user_id"].astype(str)
    ratings["movie_id"] = ratings["movie_id"].astype(str)

    print("Splitting train / test ...")
    train, test = train_test_split_per_user(ratings)
    check_no_leakage(train, test)
    stats["train_ratings"] = len(train)
    stats["test_ratings"] = len(test)
    stats["like_threshold"] = C.LIKE_THRESHOLD
    stats["liked_share"] = round(float((ratings["rating_val"] >= C.LIKE_THRESHOLD).mean()), 4)

    users = (users[["username", "display_name"]].drop_duplicates("username")
             .rename(columns={"username": "user_id"}))
    users = users[users["user_id"].isin(set(ratings["user_id"]))]

    catalog.to_pickle(C.PROCESSED_DIR / "movies.pkl")
    ratings.to_pickle(C.PROCESSED_DIR / "ratings.pkl")
    train.to_pickle(C.PROCESSED_DIR / "train.pkl")
    test.to_pickle(C.PROCESSED_DIR / "test.pkl")
    users.to_pickle(C.PROCESSED_DIR / "users.pkl")
    (C.RESULTS_DIR / "data_summary.json").write_text(json.dumps(stats, indent=2))

    for k, v in stats.items():
        print(f"  {k:35s} {v}")
    print("Done. Processed files are in data/processed/")


if __name__ == "__main__":
    main()
