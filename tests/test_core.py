"""Unit tests:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import average_precision_at_k, precision_at_k, recall_at_k  # noqa: E402
from model import ContentRecommender  # noqa: E402
from prepare import check_no_leakage, train_test_split_per_user  # noqa: E402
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
    })
    ratings = pd.DataFrame({"user_id": ["u1", "u1", "u2"], "movie_id": ["m0", "m3", "m3"],
                            "rating_val": [10.0, 2.0, 9.0]})
    import config as C
    monkeypatch.setattr(C, "TFIDF_MIN_DF", 1)   # toy corpus is too small for min_df=2
    monkeypatch.setattr(C, "TFIDF_MAX_DF", 1.0)
    return ContentRecommender().fit_features(movies).fit_ratings(ratings)


def test_recommend_returns_five_new_movies(toy_model):
    out = toy_model.recommend("u1")
    assert len(out) == 5
    assert not set(out["movie_id"]) & {"m0", "m3"}          # already rated movies excluded
    assert set(out["movie_id"].head(2)) == {"m1", "m2"}     # most similar to the liked sci-fi movie


def test_unknown_user_raises(toy_model):
    with pytest.raises(KeyError):
        toy_model.recommend("nobody")
