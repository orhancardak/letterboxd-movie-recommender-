"""
model.py
--------
Content-based recommender.

1. Feature vectorization (one block per column)
   - overview  -> TF-IDF (text_preprocessing.tokenize), reduced with LSA
                  (truncated SVD, 100 topics) so that overviews about the same
                  subject match even when they share few exact words
   - genres    -> one-hot (19 genres)
   - language  -> one-hot original language (top 30 + "other")
   - country   -> multi-hot production countries (top 40 + "other")
   - decade    -> one-hot release decade
   - runtime   -> one-hot runtime band
   - rating    -> one-hot TMDB vote-average band
   Every block is L2-normalised and multiplied by its column weight
   (config.FEATURE_WEIGHTS); the blocks are stacked and every movie vector is
   L2-normalised again, so the weights decide how much each column counts in
   the cosine similarity (a column's share is proportional to weight^2 times
   its own similarity, see column_shares).
2. User profile
   - weighted mean of the vectors of the movies the user liked
     (rating >= LIKE_THRESHOLD); weight w_ui = r_ui - LIKE_THRESHOLD + 1
     so that a 10/10 counts four times as much as a 7/10.
3. Similarity
   - cosine similarity between the profile and every movie vector. Because all
     vectors are unit length, cosine similarity = dot product.
4. Recommendation (ranking)
   - remove movies the user has already rated and rank the rest.
   - pure content-based model (pop_alpha = 0, the main model): rank by cosine
     similarity.
   - optional popularity-aware variant (pop_alpha > 0):
         score(u, i) = cos(p_u, v_i) * pop_i ** pop_alpha
     where pop_i = log(1 + #likes of movie i) / max(...), in [0, 1].
     The similarity is still purely content-based; popularity only re-weights
     the ranking of the candidates.
   - return the top 5.

The same `ContentRecommender` class is used by the notebook, by evaluate.py
and by the Streamlit GUI (app.py).
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

import config as C
from text_preprocessing import tokenize


FEATURES = ["overview", "genres", "language", "country", "decade", "runtime", "rating"]


# ------------------------------------------------------------ column -> label lists
def _top_or_other(label_lists, n):
    """Keep the n most frequent labels, map the rest to 'other', empty -> 'unknown'."""
    freq = pd.Series([v for lab in label_lists for v in lab]).value_counts()
    keep = set(freq.index[:n])
    return [[v if v in keep else "other" for v in lab] or ["unknown"] for lab in label_lists]


def _band(values, edges, names):
    """Numeric value -> band label, missing -> 'unknown'."""
    out = []
    for v in pd.to_numeric(pd.Series(values), errors="coerce"):
        out.append(["unknown"] if pd.isna(v) else [names[int(np.searchsorted(edges, v, side="right"))]])
    return out


def column_labels(movies: pd.DataFrame) -> dict:
    """Categorical labels of every non-text column (one list of labels per movie)."""
    year = pd.to_numeric(movies["year_released"], errors="coerce")
    return {
        "genres": [list(g) for g in movies["genres"]],
        "language": _top_or_other([[x] for x in movies["original_language"].astype(str)], C.TOP_LANGUAGES),
        "country": _top_or_other([list(c) for c in movies["production_countries"]], C.TOP_COUNTRIES),
        "decade": [["unknown"] if pd.isna(y) else [f"{int(y) // 10 * 10}s"] for y in year],
        "runtime": _band(movies["runtime"], [80, 100, 120, 150],
                         ["<80 min", "80-99 min", "100-119 min", "120-149 min", "150+ min"]),
        "rating": _band(movies["vote_average"], [5, 6, 7, 8], ["<5", "5-6", "6-7", "7-8", "8+"]),
    }


class ContentRecommender:
    def __init__(self, feature_weights: dict | None = None, like_threshold: float = C.LIKE_THRESHOLD,
                 pop_alpha: float = 0.0):
        self.feature_weights = dict(C.FEATURE_WEIGHTS if feature_weights is None else feature_weights)
        self.pop_alpha = pop_alpha
        self.like_threshold = like_threshold
        self.tfidf = None
        self.blocks = {}            # column name -> L2-normalised block matrix
        self.block_values = {}      # column name -> category names of the block
        self.movies = None          # catalog (DataFrame)
        self.item_matrix = None     # sparse (n_movies x n_features), rows L2-normalised
        self.movie_index = None     # movie_id -> row number
        self.user_ratings = None    # ratings used for profiles (DataFrame)

    # ------------------------------------------------------------ 1. features
    def fit_features(self, movies: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)
        self.movie_index = pd.Series(np.arange(len(self.movies)), index=self.movies["movie_id"])

        self.tfidf = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None,
            max_features=C.TFIDF_MAX_FEATURES, min_df=C.TFIDF_MIN_DF,
            max_df=C.TFIDF_MAX_DF, ngram_range=C.TFIDF_NGRAM_RANGE,
            sublinear_tf=True)
        self.text_matrix = self.tfidf.fit_transform(self.movies["overview"])      # already L2-normalised
        # LSA: project the TF-IDF vectors onto the main latent topics
        n = max(1, min(C.LSA_COMPONENTS, self.text_matrix.shape[1] - 1, len(self.movies) - 1))
        self.svd = TruncatedSVD(n_components=n, random_state=C.RANDOM_SEED)
        topics = normalize(self.svd.fit_transform(self.text_matrix))
        self.blocks = {"overview": sp.csr_matrix(topics)}
        self.block_values = {"overview": [f"topic {i + 1}" for i in range(n)]}

        for name, labels in column_labels(self.movies).items():
            mlb = MultiLabelBinarizer()
            self.blocks[name] = normalize(sp.csr_matrix(mlb.fit_transform(labels), dtype=np.float64))
            self.block_values[name] = list(mlb.classes_)
        self.genre_matrix = self.blocks["genres"]
        self._combine()
        return self

    def _combine(self):
        """Weighted concatenation of the column blocks (zero-weight blocks are left out)."""
        names = [n for n in FEATURES if self.feature_weights.get(n, 0) > 0]
        blocks = [self.feature_weights[n] * self.blocks[n] for n in names]
        self.item_matrix = normalize(sp.hstack(blocks).tocsr())
        ends = np.cumsum([0] + [self.blocks[n].shape[1] for n in names])
        self.block_slices = {n: slice(a, b) for n, a, b in zip(names, ends[:-1], ends[1:])}

    def set_feature_weights(self, weights: dict):
        """Change the column weights without refitting the vectorizers."""
        self.feature_weights = {n: float(weights.get(n, 0.0)) for n in FEATURES}
        self._combine()
        return self

    def set_item_matrix(self, matrix):
        """Use an arbitrary item matrix (used for the raw TF-IDF ablations)."""
        self.item_matrix = normalize(sp.csr_matrix(matrix))
        self.block_slices = {}
        return self

    def column_shares(self, user_rows: np.ndarray, items: np.ndarray) -> dict:
        """How much each column contributes to the cosine similarity between the
        profiles of `user_rows` and their recommended movies `items` (n_users x k).
        The cosine is a sum over columns, so the shares add up to 1."""
        P = self.user_profiles(user_rows).toarray()
        D = self._dense_items()
        parts = dict.fromkeys(FEATURES, 0.0)
        for j in range(items.shape[1]):
            V = D[items[:, j]] if D is not None else self.item_matrix[items[:, j]].toarray()
            for n, sl in self.block_slices.items():
                parts[n] += float((P[:, sl] * V[:, sl]).sum())
        total = sum(parts.values())
        return {n: (v / total if total else 0.0) for n, v in parts.items()}

    # ------------------------------------------------------------ 2. profiles
    def fit_ratings(self, ratings: pd.DataFrame):
        """Store the ratings used to build user profiles (train set in evaluation,
        all ratings in the GUI)."""
        r = ratings[ratings["movie_id"].isin(self.movie_index.index)]
        self.user_ratings = r.reset_index(drop=True)
        self._users = pd.Index(self.user_ratings["user_id"].unique())
        rows = self._users.get_indexer(self.user_ratings["user_id"])
        cols = self.movie_index.loc[self.user_ratings["movie_id"]].to_numpy()
        n_u, n_i = len(self._users), len(self.movies)

        # rated matrix (to exclude already-seen movies)
        self.rated = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_u, n_i))

        # profile weights: only liked movies, w = r - threshold + 1
        vals = self.user_ratings["rating_val"].to_numpy(dtype=np.float64)
        w = np.where(vals >= self.like_threshold, vals - self.like_threshold + 1, 0.0)
        W = sp.csr_matrix((w, (rows, cols)), shape=(n_u, n_i))
        W.eliminate_zeros()
        # fallback: a user without any liked movie -> mean of all rated movies
        no_like = np.asarray(W.sum(axis=1)).ravel() == 0
        if no_like.any():
            W = W + sp.diags(no_like.astype(float)) @ self.rated.astype(np.float64)
        self.weights = W.tocsr()

        # popularity prior: log-scaled number of likes, normalised to [0, 1]
        likes = np.bincount(cols[vals >= self.like_threshold], minlength=n_i).astype(float)
        lp = np.log1p(likes)
        self.popularity = lp / lp.max() if lp.max() > 0 else lp
        return self

    def has_user(self, user_id: str) -> bool:
        return self.user_ratings is not None and user_id in self._users

    def user_profiles(self, user_rows: np.ndarray) -> sp.csr_matrix:
        """Profile vectors for a batch of users (rows of the user index)."""
        P = self.weights[user_rows] @ self.item_matrix      # weighted sum of liked movie vectors
        return normalize(P)                                 # unit length -> cosine = dot product

    # ------------------------------------------------------------ 3+4. scores & ranking
    def _dense_items(self):
        """Dense copy of the item matrix when it is small (LSA + one-hot blocks)."""
        X = self.item_matrix
        if getattr(self, "_dense_src", None) is not X:
            self._dense_src = X
            self._dense = X.toarray() if X.shape[1] <= 2000 else None
        return self._dense

    def score_users(self, user_rows: np.ndarray) -> np.ndarray:
        """Cosine similarity between each user's profile and every movie (dense)."""
        P = self.user_profiles(user_rows)
        D = self._dense_items()
        if D is not None:
            return P.toarray() @ D.T
        return (P @ self.item_matrix.T).toarray()

    def rank_scores(self, user_rows: np.ndarray):
        """Final ranking score = cosine similarity (x popularity^alpha if alpha > 0)."""
        S = self.score_users(user_rows)
        if self.pop_alpha > 0:
            S = S * self.popularity ** self.pop_alpha
        return S

    def top_k_rows(self, user_rows: np.ndarray, k: int = C.TOP_K, exclude_rated=True):
        """Indices and scores of the k best unseen movies for a batch of users."""
        S = self.rank_scores(user_rows)
        if exclude_rated:
            R = self.rated[user_rows].tocoo()
            S[R.row, R.col] = -np.inf                      # never recommend a seen movie
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        order = np.take_along_axis(S, idx, 1).argsort(axis=1)[:, ::-1]
        return np.take_along_axis(idx, order, 1), np.take_along_axis(S, np.take_along_axis(idx, order, 1), 1)

    def recommend(self, user_id: str, k: int = C.TOP_K) -> pd.DataFrame:
        """Top-k new movies for one user, with their content features and the
        liked movie that is most similar to each recommendation."""
        if not self.has_user(user_id):
            raise KeyError(f"Unknown user id: {user_id!r}")
        u = self._users.get_loc(user_id)
        items, scores = self.top_k_rows(np.array([u]), k)
        items, scores = items[0], scores[0]

        liked = self.weights[u].indices                   # movies that form the profile
        sims = (self.item_matrix[items] @ self.item_matrix[liked].T).toarray()
        because = self.movies["movie_title"].to_numpy()[liked[sims.argmax(axis=1)]]

        out = self.movies.iloc[items][["movie_id", "movie_title", "year_released", "genres",
                                       "original_language", "overview", "image_url"]].copy()
        out.insert(0, "rank", np.arange(1, len(items) + 1))
        cos = self.score_users(np.array([u]))[0, items]
        out["similarity"] = np.round(cos, 4)                 # content (cosine) similarity
        out["score"] = np.round(scores, 4)                   # final ranking score
        out["because_you_liked"] = because
        return out.reset_index(drop=True)

    def liked_movies(self, user_id: str, n: int = 10) -> pd.DataFrame:
        """The user's highest-rated movies (shown in the GUI as the profile)."""
        r = self.user_ratings[self.user_ratings["user_id"] == user_id]
        r = r.merge(self.movies[["movie_id", "movie_title"]], on="movie_id")
        r = r.sort_values(["rating_val", "movie_title"], ascending=[False, True]).head(n)   # ties: A-Z
        r = r.drop(columns="movie_title")
        return r.merge(self.movies[["movie_id", "movie_title", "year_released", "genres"]], on="movie_id")

    # ------------------------------------------------------------ persistence
    def __getstate__(self):
        # the combined item matrix and its dense cache are rebuilt from the blocks
        state = dict(self.__dict__)
        if self.block_slices:
            state["item_matrix"] = None
        state["_dense_src"] = state["_dense"] = None
        if state.get("user_ratings") is not None:         # compact storage of the id columns
            ur = state["user_ratings"].copy()
            for c in ("user_id", "movie_id"):
                ur[c] = ur[c].astype("category")
            state["user_ratings"] = ur
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.user_ratings is not None:
            for c in ("user_id", "movie_id"):
                if isinstance(self.user_ratings[c].dtype, pd.CategoricalDtype):
                    self.user_ratings[c] = self.user_ratings[c].astype(str)
        if self.item_matrix is None:
            self._combine()

    def save(self, path=C.ARTIFACT_DIR / "recommender.joblib"):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=C.ARTIFACT_DIR / "recommender.joblib") -> "ContentRecommender":
        return joblib.load(path)
