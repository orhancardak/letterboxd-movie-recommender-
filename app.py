"""
app.py — Streamlit GUI for the Letterboxd content-based movie recommender.

Run:   streamlit run app.py
(needs the trained model: run prepare.py and evaluate.py first)

The GUI loads the SAME ContentRecommender object that evaluate.py trained and
saved, so the recommendations shown here come from the model described in the
report. A user ID (Letterboxd username) is entered, the "Recommend" button is
pressed and the top-5 movies are displayed with their title, year, genres,
language, a short overview and their cosine similarity to the user profile.
"""
import re

import pandas as pd
import streamlit as st

import config as C
from model import ContentRecommender

st.set_page_config(page_title="Letterboxd Movie Recommender", page_icon="🎬", layout="wide")


# ------------------------------------------------------------ loading (cached)
@st.cache_resource(show_spinner="Loading the recommendation model ...")
def load_model():
    return ContentRecommender.load()


@st.cache_data
def load_users():
    return pd.read_pickle(C.PROCESSED_DIR / "users.pkl")


try:
    rec = load_model()
    users = load_users()
except FileNotFoundError:
    st.error("Model files not found. Run `python prepare.py` and `python evaluate.py` first.")
    st.stop()

TUNED_ALPHA = getattr(rec, "tuned_pop_alpha", C.POP_ALPHA)
USER_RE = re.compile(r"^[A-Za-z0-9_\-\.]{1,40}$")

# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Ranking method",
                    ["Content similarity (main model)", "Content + popularity"],
                    help="Both use the cosine similarity between the user profile and the movie "
                         "vectors (weighted columns: genres, overview TF-IDF/LSA, decade, TMDB "
                         "rating band, language). The main model ranks by this similarity only; "
                         "the second option also weights the ranking by movie popularity "
                         f"(alpha = {TUNED_ALPHA:g}).")
    st.divider()
    st.caption("Model")
    st.write(f"Catalog: **{len(rec.movies):,}** movies")
    st.write(f"Users: **{len(rec._users):,}**")
    st.write(f"Features: **{rec.item_matrix.shape[1]:,}**")
    st.write(f"Like threshold: rating ≥ **{rec.like_threshold:g}** / 10")
    st.caption("Column weights")
    st.dataframe(pd.DataFrame({"column": list(rec.feature_weights),
                               "weight": [f"{w:g}" for w in rec.feature_weights.values()]}
                              ).query("weight != '0'"),
                 hide_index=True)

# ------------------------------------------------------------ main panel
st.title("🎬 Letterboxd Movie Recommender")
st.write("Content-based recommendations: enter a Letterboxd user ID and get **5 new movies** "
         "similar to the movies that user rated highly.")

examples = ["deathproof", "superpulse", "lilfilm", "punchdrunklizzy", "ianamurray"]
examples = [u for u in examples if rec.has_user(u)] or list(rec._users[:5])

c1, c2 = st.columns([3, 2])
with c1:
    user_id = st.text_input("User ID (Letterboxd username)", placeholder="e.g. deathproof").strip()
with c2:
    pick = st.selectbox("…or choose an example user", ["—"] + examples)
if pick != "—" and not user_id:
    user_id = pick

go = st.button("Recommend", type="primary")

if go:
    # ---------------- input validation
    if not user_id:
        st.warning("Please enter a user ID.")
        st.stop()
    if not USER_RE.match(user_id):
        st.error(f"“{user_id}” is not a valid user ID. Use letters, digits, '_', '-' or '.' only.")
        st.stop()
    if not rec.has_user(user_id):
        st.error(f"Unknown user ID “{user_id}”. This user is not in the dataset "
                 f"(or has fewer than {C.MIN_USER_RATINGS} ratings in the catalog). "
                 f"Try one of: {', '.join(examples)}.")
        st.stop()

    # ---------------- recommendation
    rec.pop_alpha = TUNED_ALPHA if mode.startswith("Content +") else 0.0
    recs = rec.recommend(user_id, k=C.TOP_K)
    rec.pop_alpha = 0.0

    name = users.set_index("user_id")["display_name"].get(user_id, None)
    n_rated = int(rec.rated[rec._users.get_loc(user_id)].sum())
    st.subheader(f"Top-5 recommendations for {name or user_id}" + (f" (@{user_id})" if name else ""))
    st.caption(f"{n_rated:,} rated movies in the catalog · ranking: {mode}")

    for _, r in recs.iterrows():
        with st.container(border=True):
            a, b = st.columns([5, 1])
            year = "" if pd.isna(r["year_released"]) else f" ({int(r['year_released'])})"
            a.markdown(f"### {r['rank']}. {r['movie_title']}{year}")
            a.markdown(" ".join(f"`{g}`" for g in r["genres"]) + f" · language: `{r['original_language']}`")
            ov = r["overview"]
            a.write(ov if len(ov) <= 320 else ov[:317].rsplit(" ", 1)[0] + "…")
            a.caption(f"Because you liked: **{r['because_you_liked']}**")
            b.metric("Similarity", f"{r['similarity']:.4f}")

    with st.expander("Movies this user rated highest (basis of the profile)"):
        liked = rec.liked_movies(user_id, 10)
        liked["genres"] = liked["genres"].apply(", ".join)
        liked["rating (1-10)"] = liked["rating_val"].astype(int)
        st.dataframe(liked[["movie_title", "year_released", "genres", "rating (1-10)"]],
                     hide_index=True)
