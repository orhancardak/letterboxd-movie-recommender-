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
GENRE_WEIGHT = 0.25       # weight of the genre (one-hot) block vs. the text block (1.0);
                          # selected on the validation split by evaluate.py
POP_ALPHA = 0.0           # 0 = pure content-based ranking; > 0 = popularity-aware ranking
                          # (the value used by the GUI is selected on the validation split)
