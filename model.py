"""
model.py
--------
Content-based recommender.

1. Feature vectorization
   - overview  -> TF-IDF (text_preprocessing.tokenize)
   - genres    -> one-hot encoding (MultiLabelBinarizer)
   - both blocks are L2-normalised, the genre block is multiplied by
     GENRE_WEIGHT, they are stacked and every movie vector is L2-normalised.
2. User profile
   - weighted mean of the vectors of the movies the user liked
     (rating >= LIKE_THRESHOLD); weight w_ui = r_ui - LIKE_THRESHOLD + 1
     so that a 10/10 counts four times as much as a 7/10.
3. Similarity
   - cosine similarity between the profile and every movie vector. Because all
     vectors are unit length, cosine similarity = dot product.
4. Recommendation (ranking)
   - remove movies the user has already rated and rank the rest.
   - pure content-based model (pop_alpha = 0): rank by cosine similarity.
   - popularity-aware variant (pop_alpha > 0):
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

import config as C
from text_preprocessing import tokenize


class ContentRecommender:
    def __init__(self, genre_weight: float = C.GENRE_WEIGHT, like_threshold: float = C.LIKE_THRESHOLD,
                 pop_alpha: float = C.POP_ALPHA):
        self.genre_weight = genre_weight
        self.pop_alpha = pop_alpha
        self.like_threshold = like_threshold
        self.tfidf = None
        self.mlb = None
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

        self.mlb = MultiLabelBinarizer()
        self.genre_matrix = normalize(sp.csr_matrix(self.mlb.fit_transform(self.movies["genres"]),
                                                    dtype=np.float64))
        self._combine()
        return self

    def _combine(self):
        blocks = [self.text_matrix]
        if self.genre_weight > 0:
            blocks.append(self.genre_weight * self.genre_matrix)
        self.item_matrix = normalize(sp.hstack(blocks).tocsr())

    def set_genre_weight(self, w: float):
        """Change the text/genre balance without refitting TF-IDF."""
        self.genre_weight = w
        self._combine()
        return self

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
    def score_users(self, user_rows: np.ndarray) -> np.ndarray:
        """Cosine similarity between each user's profile and every movie (dense)."""
        P = self.user_profiles(user_rows)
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
                                       "overview", "image_url"]].copy()
        out.insert(0, "rank", np.arange(1, len(items) + 1))
        cos = self.score_users(np.array([u]))[0, items]
        out["similarity"] = np.round(cos, 4)                 # content (cosine) similarity
        out["score"] = np.round(scores, 4)                   # final ranking score
        out["because_you_liked"] = because
        return out.reset_index(drop=True)

    def liked_movies(self, user_id: str, n: int = 10) -> pd.DataFrame:
        """The user's highest-rated movies (shown in the GUI as the profile)."""
        r = self.user_ratings[self.user_ratings["user_id"] == user_id]
        r = r.sort_values("rating_val", ascending=False).head(n)
        return r.merge(self.movies[["movie_id", "movie_title", "year_released", "genres"]], on="movie_id")

    # ------------------------------------------------------------ persistence
    def save(self, path=C.ARTIFACT_DIR / "recommender.joblib"):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=C.ARTIFACT_DIR / "recommender.joblib") -> "ContentRecommender":
        return joblib.load(path)
