"""Unit tests:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import average_precision_at_k, precision_at_k, recall_at_k  # noqa: E402
from model import ContentRecommender  # noqa: E402
from prepare import check_no_leakage, merge_duplicate_movies, train_test_split_per_user  # noqa: E402
from text_preprocessing import PorterStemmer, tokenize  # noqa: E402


# ------------------------------------------------------------ metrics (hand-computed)
def test_precision_recall():
    rec, rel = ["a", "b", "c", "d", "e"], {"a", "c", "x", "y"}
    assert precision_at_k(rec, rel, 5) == pytest.approx(2 / 5)
    assert recall_at_k(rec, rel, 5) == pytest.approx(2 / 4)


def test_average_precision():
    rec, rel = ["a", "b", "c", "d", "e"], {"a", "c", "x"}
    # hits at 1 and 3 -> (1/1 + 2/3) / min(3,5)
    assert average_precision_at_k(rec, rel, 5) == pytest.approx((1 + 2 / 3) / 3)
    assert average_precision_at_k(rec, set(), 5) == 0.0


# ------------------------------------------------------------ text
def test_stemmer_reference_words():
    s = PorterStemmer()
    for w, exp in {"caresses": "caress", "ponies": "poni", "hopping": "hop",
                   "relational": "relat", "generalization": "gener", "adoption": "adopt"}.items():
        assert s.stem(w) == exp


def test_tokenize_removes_stopwords_and_punctuation():
    assert tokenize("The Killers, running in 1999!") == ["killer", "run"]


# ------------------------------------------------------------ split
def test_split_has_no_leakage():
    r = pd.DataFrame({"user_id": ["u"] * 10 + ["v"] * 10,
                      "movie_id": [f"m{i}" for i in range(20)], "rating_val": 7.0})
    tr, te = train_test_split_per_user(r, 0.2, 0)
    check_no_leakage(tr, te)
    assert len(te) == 4 and len(tr) == 16


# ------------------------------------------------------------ duplicate movies
def test_duplicate_movies_are_merged():
    ov = "A long overview " + "word " * 30
    movies = pd.DataFrame({"movie_id": ["a-cop", "un-flic", "short-1", "short-2"],
                           "movie_title": ["A Cop", "Un Flic", "Short One", "Short Two"],
                           "overview": [ov, ov, "A comedy short of the series.", "A comedy short of the series."],
                           "year_released": pd.array([1972, 1972, 1937, 1937], dtype="Int64")})
    ratings = pd.DataFrame({"user_id": ["u1", "u1", "u2", "u3"],
                            "movie_id": ["a-cop", "un-flic", "un-flic", "short-1"],
                            "rating_val": [8.0, 6.0, 9.0, 7.0]})
    stats = {}
    m, r = merge_duplicate_movies(movies, ratings, stats)
    # long identical overview -> same film under two titles -> merged into the more rated record
    assert "a-cop" not in set(m["movie_id"]) and "un-flic" in set(m["movie_id"])
    # short generic overview + different titles -> different films -> kept apart
    assert {"short-1", "short-2"} <= set(m["movie_id"])
    # u1 rated both records: only the rating of the kept record remains
    assert r[r.user_id == "u1"]["rating_val"].tolist() == [6.0]
    assert stats["duplicate_movies_merged"] == 1


# ------------------------------------------------------------ recommender
@pytest.fixture
def toy_model(monkeypatch):
    movies = pd.DataFrame({
        "movie_id": [f"m{i}" for i in range(8)],
        "movie_title": [f"Movie {i}" for i in range(8)],
        "year_released": 2000, "image_url": "",
        "overview": ["space ship alien war"] * 3 + ["love romance wedding paris"] * 3
                    + ["ghost haunted house horror", "detective murder crime city"],
        "genres": [["Science Fiction"]] * 3 + [["Romance"]] * 3 + [["Horror"], ["Crime"]],
        "original_language": "en", "production_countries": [["United States of America"]] * 8,
        "runtime": 100.0, "vote_average": 6.5,
    })
    ratings = pd.DataFrame({"user_id": ["u1", "u1", "u2"], "movie_id": ["m0", "m3", "m3"],
                            "rating_val": [10.0, 2.0, 9.0]})
    import config as C
    monkeypatch.setattr(C, "TFIDF_MIN_DF", 1)   # toy corpus is too small for min_df=2
    monkeypatch.setattr(C, "TFIDF_MAX_DF", 1.0)
    return ContentRecommender(pop_alpha=0.0).fit_features(movies).fit_ratings(ratings)


def test_recommend_returns_five_new_movies(toy_model):
    out = toy_model.recommend("u1")
    assert len(out) == 5
    assert not set(out["movie_id"]) & {"m0", "m3"}          # already rated movies excluded
    assert set(out["movie_id"].head(2)) == {"m1", "m2"}     # most similar to the liked sci-fi movie


def test_column_weights_change_the_similarity(toy_model):
    text_only = {"overview": 1.0}
    with_shared_columns = {"overview": 1.0, "language": 1.0, "decade": 1.0}
    s1 = toy_model.set_feature_weights(text_only).recommend("u1")["similarity"].iloc[-1]
    s2 = toy_model.set_feature_weights(with_shared_columns).recommend("u1")["similarity"].iloc[-1]
    assert s2 > s1               # columns that all movies share raise the cosine similarity


def test_unknown_user_raises(toy_model):
    with pytest.raises(KeyError):
        toy_model.recommend("nobody")


def test_column_shares_add_up_to_one(toy_model):
    rows = np.arange(len(toy_model._users))
    items = np.tile(np.arange(2), (len(rows), 1))
    shares = toy_model.column_shares(rows, items)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert all(shares[n] == 0 for n, w in toy_model.feature_weights.items() if w == 0)
