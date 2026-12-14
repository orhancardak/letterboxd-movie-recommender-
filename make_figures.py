"""
make_figures.py
---------------
Creates every figure and table used in the IEEE report from the files written
by prepare.py and evaluate.py.   Run:  python make_figures.py
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import config as C  # noqa: E402

# palette (validated categorical slots + neutral for baselines)
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29d", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
COL_W = 3.5   # IEEE single-column width in inches


def save(fig, name):
    C.FIGURE_DIR.mkdir(exist_ok=True)
    fig.savefig(C.FIGURE_DIR / f"{name}.png")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 1  pipeline
def fig_pipeline():
    """System architecture / recommendation pipeline (single IEEE column)."""
    fig, ax = plt.subplots(figsize=(COL_W, 3.55))
    ax.set_xlim(0, 100); ax.set_ylim(0, 102); ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=color + "1a", ec=color, lw=0.9))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=6.8, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 7.6, body, ha="center", va="top", fontsize=5.2, color=MUTED, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, color=MUTED, lw=0.8))

    W, H = 44, 21
    L, R = 1, 55
    box(L, 79, W, H, "1  Raw data (Kaggle)", "movie_data: 285,504 movies\nratings: 11.08 M ratings\nusers: 8,139 users", GRAY)
    box(R, 79, W, H, "2  Preprocessing", "broken rows, missing values,\nduplicates, catalog/user filters,\nper-user 80/20 split", BLUE)
    box(R, 53, W, H, "3  Vectorization", "overview: TF-IDF (20,000)\ngenres: one-hot (19)\nweighted concat, L2-norm", BLUE)
    box(L, 53, W, H, "4  User profile", "liked movies (r \u2265 7)\nweighted mean, w = r \u2212 6\nL2-normalised", BLUE)
    box(L, 27, W, H, "5  Similarity & top-5", "cosine(profile, movie)\n\u00d7 popularity^\u03b1\nrated removed, top 5", ORANGE)
    box(R, 27, W, H, "6  Streamlit GUI", "user ID + Recommend button\ntitle, year, genres\nmessage for unknown IDs", ORANGE)
    box(L, 1, 98, 19, "Evaluation", "validation split of TRAIN: tune \u03bb and \u03b1 (MAP@5)\n"
        "TEST (7,284 users): P@5, Recall@5/10, MAP@5 vs. baselines", AQUA)
    arrow(L + W + 0.8, 89.5, R - 0.8, 89.5)
    arrow(R + W / 2, 78.2, R + W / 2, 74.8)
    arrow(R - 0.8, 63.5, L + W + 0.8, 63.5)
    arrow(L + W / 2, 52.2, L + W / 2, 48.8)
    arrow(L + W + 0.8, 37.5, R - 0.8, 37.5)
    arrow(L + W / 2, 26.2, L + W / 2, 20.8)
    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------ Fig. 2  data distributions
def fig_data(ratings, movies):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55))
    vc = ratings["rating_val"].value_counts().sort_index()
    cols = [BLUE if v >= C.LIKE_THRESHOLD else GRAY for v in vc.index]
    axes[0].bar(vc.index, vc.values / 1e6, color=cols, width=0.75)
    axes[0].set_xticks(range(1, 11)); axes[0].set_xlabel("Rating (1–10)"); axes[0].set_ylabel("Ratings (millions)")
    axes[0].set_title("(a) Rating distribution")
    axes[0].set_ylim(0, vc.max() / 1e6 * 1.3)
    axes[0].text(8.5, vc.max() / 1e6 * 1.06, "liked (≥ 7)", ha="center", va="bottom", fontsize=6, color=BLUE)
    axes[0].grid(axis="x", visible=False)

    n = movies["num_ratings"]
    axes[1].hist(np.log10(n), bins=40, color=BLUE, edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("Ratings per movie (log$_{10}$)"); axes[1].set_ylabel("Movies")
    axes[1].set_title("(b) Ratings per catalog movie")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig2_data_distribution")


def fig_genres(movies):
    c = Counter(g for gs in movies["genres"] for g in gs)
    s = pd.Series(c).sort_values()
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    ax.barh(s.index, s.values, color=BLUE, height=0.7)
    ax.set_xlabel("Number of catalog movies"); ax.grid(axis="y", visible=False)
    for y, v in enumerate(s.values):
        ax.text(v + 60, y, f"{v:,}", va="center", fontsize=5.8, color=MUTED)
    ax.set_xlim(0, s.max() * 1.15)
    save(fig, "fig3_genres")


# ------------------------------------------------------------------ Fig. 4  results
def fig_results(res):
    metrics = ["Precision@5", "Recall@10", "MAP@5"]
    names = res["Method"].tolist()
    colors = [GRAY, GRAY, BLUE, BLUE, BLUE, ORANGE]
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 3.7), sharex=False)
    y = np.arange(len(names))[::-1]
    for ax, m, tag in zip(axes, metrics, "abc"):
        ax.barh(y, res[m], color=colors, height=0.66)
        for yi, v in zip(y, res[m]):
            ax.text(v + res[m].max() * 0.015, yi, f"{v:.3f}", va="center", fontsize=5.8, color=INK)
        ax.set_title(f"({tag}) {m}", loc="left", fontsize=7.5)
        ax.set_xlim(0, res[m].max() * 1.15); ax.grid(axis="y", visible=False)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.3)
        ax.tick_params(axis="x", labelsize=6)
    fig.tight_layout(h_pad=0.5)
    save(fig, "fig4_results")


def fig_tuning(tw, ta):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.5))
    axes[0].plot(tw["genre_weight"], tw["MAP@5"], color=BLUE, lw=1.5, marker="o", ms=3.5)
    b = tw.loc[tw["MAP@5"].idxmax()]
    axes[0].plot(b["genre_weight"], b["MAP@5"], "o", ms=6, mfc="white", mec=ORANGE, mew=1.5)
    axes[0].set_xlabel("Genre weight λ"); axes[0].set_ylabel("Validation MAP@5"); axes[0].set_title("(a) α = 0")
    axes[1].plot(ta["pop_alpha"], ta["MAP@5"], color=BLUE, lw=1.5, marker="o", ms=3.5)
    b = ta.loc[ta["MAP@5"].idxmax()]
    axes[1].plot(b["pop_alpha"], b["MAP@5"], "o", ms=6, mfc="white", mec=ORANGE, mew=1.5)
    axes[1].set_xlabel("Popularity exponent α"); axes[1].set_title("(b) λ = %.2g" % tw.loc[tw["MAP@5"].idxmax(), "genre_weight"])
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig5_tuning")


def fig_per_user(pu):
    fig, ax = plt.subplots(figsize=(COL_W, 1.5))
    vc = (pu["precision@5"] * 5).round().astype(int).value_counts().sort_index()
    vc = vc.reindex(range(6), fill_value=0)
    ax.bar(vc.index, vc.values / len(pu) * 100, color=ORANGE, width=0.65)
    for x, v in zip(vc.index, vc.values / len(pu) * 100):
        ax.text(x, v + 0.8, f"{v:.1f}%", ha="center", fontsize=6.2, color=INK)
    ax.set_xlabel("Relevant movies among the top-5 recommendations"); ax.set_ylabel("Users (%)")
    ax.grid(axis="x", visible=False); ax.set_ylim(0, vc.max() / len(pu) * 100 * 1.18)
    save(fig, "fig6_hits_per_user")


def main():
    movies = pd.read_pickle(C.PROCESSED_DIR / "movies.pkl")
    ratings = pd.read_pickle(C.PROCESSED_DIR / "ratings.pkl")
    res = pd.read_csv(C.RESULTS_DIR / "results.csv")
    fig_pipeline()
    fig_data(ratings, movies)
    fig_genres(movies)
    fig_results(res)
    fig_tuning(pd.read_csv(C.RESULTS_DIR / "genre_weight_tuning.csv"), pd.read_csv(C.RESULTS_DIR / "pop_alpha_tuning.csv"))
    pu = pd.read_csv(C.RESULTS_DIR / "per_user_scores.csv")
    fig_per_user(pu)
    # upper bound of Recall@5 (a user with |R| relevant movies can reach at most 5/|R|)
    ub = float(np.mean(np.minimum(5, pu["n_relevant"]) / pu["n_relevant"]))
    s = json.loads((C.RESULTS_DIR / "eval_summary.json").read_text())
    s["recall5_upper_bound"] = round(ub, 4)
    s["median_relevant_per_user"] = float(pu["n_relevant"].median())
    (C.RESULTS_DIR / "eval_summary.json").write_text(json.dumps(s, indent=2))
    print("Figures written to figures/ | Recall@5 upper bound:", round(ub, 4))


if __name__ == "__main__":
    main()
