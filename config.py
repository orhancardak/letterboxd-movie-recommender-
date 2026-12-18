"""
config.py
---------
Central configuration for the Letterboxd content-based recommender.
Every script (prepare, model, evaluate, GUI) reads its settings from here,
so the report, the notebook and the GUI always use the same parameters.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"              # Kaggle CSV files go here
PROCESSED_DIR = ROOT / "data" / "processed"  # output of prepare.py
ARTIFACT_DIR = ROOT / "artifacts"            # fitted model (vectorizers, matrix)
RESULTS_DIR = ROOT / "results"               # evaluation tables
FIGURE_DIR = ROOT / "figures"                # figures used in the report

MOVIES_CSV = RAW_DIR / "movie_data.csv"
RATINGS_CSV = RAW_DIR / "ratings_export.csv"
USERS_CSV = RAW_DIR / "users_export.csv"

# ---------------------------------------------------------------- preprocessing
MIN_MOVIE_RATINGS = 100   # a movie enters the candidate catalog only with >= 100 ratings
MIN_OVERVIEW_WORDS = 5    # ... and an overview of at least 5 words
MIN_USER_RATINGS = 20     # a user is kept only with >= 20 ratings inside the catalog
MAX_RUNTIME_MIN = 600     # runtimes above 10 hours (or 0) are treated as erroneous

# ---------------------------------------------------------------- train / test
TEST_SIZE = 0.20          # 80 % training, 20 % testing (per user)
RANDOM_SEED = 42          # fixed seed -> every result is reproducible

# ---------------------------------------------------------------- recommendation
LIKE_THRESHOLD = 7        # rating >= 7 on the 1-10 scale (3.5 stars) = "liked"
TOP_K = 5                 # number of recommendations returned

# ---------------------------------------------------------------- feature vectorization
TFIDF_MAX_FEATURES = 20000
TFIDF_MIN_DF = 2          # ignore terms that appear in only one overview
TFIDF_MAX_DF = 0.5        # ignore terms that appear in more than half of the overviews
TFIDF_NGRAM_RANGE = (1, 2)
LSA_COMPONENTS = 100       # TF-IDF -> LSA (truncated SVD): 100 latent "topic" dimensions

# ---------------------------------------------------------------- column (feature-block) weights
# Every movie vector is built from these blocks; each block is L2-normalised and
# multiplied by its weight. A weight of 0 removes the block. evaluate.py selects
# the weights on the validation split (see the selection rule below). The values
# here are the selected ones and are used when the model is built without tuning
# (e.g. in the notebook and the tests).
FEATURE_WEIGHTS = {
    "overview": 1.5,   # TF-IDF of the plot overview, reduced to 100 LSA topics
    "genres": 1.5,     # one-hot genres (19)
    "language": 0.5,   # one-hot original language (top 30 + "other")
    "country": 0.5,    # multi-hot production countries (top 40 + "other")
    "decade": 1.0,     # one-hot release decade (1870s ... 2020s)
    "runtime": 0.25,   # one-hot runtime band (<80, 80-99, 100-119, 120-149, 150+ min)
    "rating": 1.0,     # one-hot TMDB vote-average band (<5, 5-6, 6-7, 7-8, 8+)
}
TOP_LANGUAGES = 30
TOP_COUNTRIES = 40
POP_ALPHA = 8.0           # popularity exponent of the optional popularity-aware ranking

# ---------------------------------------------------------------- weight selection (evaluate.py)
# Among all weight settings that satisfy every condition below, the one with the
# highest validation MAP@5 is chosen (pure content ranking, as in the project guide).
SIMILARITY_TARGET = 0.70  # mean cosine similarity of the 5 recommended movies to the profile
MAX_COLUMN_SHARE = 0.50   # no single column may produce more than half of that similarity
MIN_COLUMN_SHARE = {"genres": 0.30, "overview": 0.10}   # the content columns must matter
# stage 1: grid over the main columns; stage 2: refinement of every column on WEIGHT_GRID
CORE_GRID = {"overview": [1, 1.5, 2, 3], "genres": [1, 1.5, 2, 3],
             "language": [0, 0.5, 1], "decade": [0, 0.5, 1], "rating": [0, 0.5, 1]}
WEIGHT_GRID = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6]
ALPHA_GRID = [1, 2, 4, 6, 8]
