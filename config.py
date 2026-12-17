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
# ---------------------------------------------------------------- column (feature-block) weights
# Every movie vector is built from these blocks; each block is L2-normalised and
# multiplied by its weight. A weight of 0 removes the block. The overview (TF-IDF)
# block is the reference (weight 1); evaluate.py selects the other weights on the
# validation split (see SIMILARITY_TARGET). The values below are the selected ones
# and are used when the model is built without tuning (e.g. in the notebook).
FEATURE_WEIGHTS = {
    "overview": 1.0,   # TF-IDF of the plot overview (reference block)
    "genres": 3.0,     # one-hot genres (19)
    "language": 1.0,   # one-hot original language (top 30 + "other")
    "country": 0.5,    # multi-hot production countries (top 40 + "other")
    "decade": 6.0,     # one-hot release decade (1870s ... 2020s)
    "runtime": 2.0,    # one-hot runtime band (<80, 80-99, 100-119, 120-149, 150+ min)
    "rating": 0.25,    # one-hot TMDB vote-average band (<5, 5-6, 6-7, 7-8, 8+)
}
TOP_LANGUAGES = 30
TOP_COUNTRIES = 40
POP_ALPHA = 4.0           # popularity exponent of the ranking (0 = pure content similarity)

# ---------------------------------------------------------------- weight selection (evaluate.py)
SIMILARITY_TARGET = 0.70  # choose the most accurate weights among those whose recommended
                          # movies have a mean cosine similarity >= this value
WEIGHT_GRID = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6]
ALPHA_GRID = [4, 6, 8]
N_RANDOM_CONFIGS = 120    # random search, followed by a coordinate-wise refinement
