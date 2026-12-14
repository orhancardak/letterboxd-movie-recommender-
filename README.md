# 🎬 Letterboxd Movie Recommender

**Content-based movie recommendation system built on 11 million Letterboxd ratings.**
Given a Letterboxd username, it recommends five new movies whose plot and genres
are most similar to the films that user rated highly, and explains each
recommendation with the liked movie it is closest to.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-GUI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-7%20passed-2ea44f)

> Term project for **SENG413 Data Mining**, Ankara Science University (2026).
>
> 🇹🇷 [Türkçe özet aşağıda](#-türkçe-özet)

![Streamlit GUI](figures/fig7_gui.png)

---

## Highlights

- **Large real-world dataset:** 11.08 M ratings from 7,477 users on 285,504 movies, with real data-quality problems (broken CSV records, missing overviews and genres, erroneous runtimes) handled in a reproducible pipeline.
- **Content-based model from scratch:** TF-IDF of cleaned plot overviews (with a Porter stemmer implemented in the project) and one-hot genre vectors, rating-weighted user profiles, cosine-similarity ranking.
- **Rigorous evaluation:** per-user 80/20 hold-out, hyper-parameters tuned on a validation split taken only from training data, Precision@5, Recall@5/10 and MAP@5 against random and popularity baselines, plus feature ablations.
- **Best model beats a strong popularity baseline** (MAP@5 0.366 vs. 0.350) while recommending 3× more distinct movies.
- **Fully reproducible:** fixed seeds and pinned versions; re-running the pipeline from the raw data gives exactly the reported numbers.
- **Interactive Streamlit GUI** with input validation, two ranking modes and an explanation ("because you liked …") for every recommendation.

## Results

Test set: 7,284 users, 1.77 M held-out ratings. A movie counts as relevant if the user rated it ≥ 7/10.

| Method | Precision@5 | Recall@5 | Recall@10 | MAP@5 | Hit rate@5 | Catalog coverage |
|---|---|---|---|---|---|---|
| Random | 0.011 | 0.000 | 0.001 | 0.005 | 0.050 | 90.6 % |
| Popularity | 0.422 | 0.022 | 0.040 | 0.350 | 0.773 | 0.4 % |
| Content-based (genres only) | 0.020 | 0.001 | 0.002 | 0.010 | 0.087 | 24.1 % |
| Content-based (TF-IDF only) | 0.023 | 0.003 | 0.005 | 0.013 | 0.102 | 10.7 % |
| Content-based (TF-IDF + genres) | 0.027 | 0.003 | 0.005 | 0.015 | 0.121 | 11.1 % |
| **Content-based + popularity ranking** | **0.442** | **0.026** | **0.045** | **0.366** | **0.812** | 1.1 % |

<p align="center"><img src="figures/fig4_results.png" width="430" alt="Results comparison"></p>

**What the numbers say**

- Pure content similarity is 2.6× (Precision@5) and 2.9× (MAP@5) better than random, and combining plot text with genres beats either one alone.
- The users in this dataset are very active and mostly watch well-known films, so popularity is a hard baseline. Re-weighting the content similarity with a popularity prior (`score = cosine × popularity^α`) gives the best result on every accuracy metric, and 81 % of users get at least one relevant movie in their top 5.
- Recall is low for every method by construction: users have 137 relevant test movies on average, so even a perfect top-5 list reaches at most Recall@5 = 0.111.

## How it works

<p align="center"><img src="figures/fig1_pipeline.png" width="430" alt="Pipeline"></p>

1. **Preprocessing** (`prepare.py`): repairs records broken by stray carriage returns, handles missing values, duplicates and erroneous runtimes, keeps movies with ≥ 100 ratings and usable content (15,522 movies) and users with ≥ 20 ratings (7,286 users), then makes a per-user 80/20 split with a fixed seed.
2. **Text cleaning** (`text_preprocessing.py`): lowercasing, punctuation and digit removal, tokenization, stop-word removal and Porter stemming.
3. **Feature vectors** (`model.py`): TF-IDF of the overview (unigrams and bigrams, 20,000 terms) and one-hot genres (19), each L2-normalized, combined with a genre weight λ.
4. **User profile:** rating-weighted mean of the vectors of the movies the user liked (rating ≥ 7), with weight `r − 6`.
5. **Ranking:** cosine similarity between profile and every movie, already-rated movies excluded, optionally multiplied by `popularity^α`; the top 5 are returned.
6. **Tuning and evaluation** (`evaluate.py`): λ = 0.25 and α = 8 are chosen by MAP@5 on a validation split carved out of the training data; the test set is used once, for the final numbers.

The full write-up (IEEE conference format, 7 pages) is in [`docs/IEEE_report.pdf`](docs/IEEE_report.pdf).

## Quick start

Requires **Python 3.11+**. The trained model is included, so the GUI runs without downloading the dataset.

```bash
git clone https://github.com/orhancardak/letterboxd-movie-recommender-.git
cd letterboxd-movie-recommender-
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, enter a username (e.g. `deathproof`) or pick an example, and press **Recommend**.

## Reproduce everything from the raw data

1. Download [Letterboxd Movie Ratings Data](https://www.kaggle.com/datasets/samlearner/letterboxd-movie-ratings-data) from Kaggle and put `movie_data.csv`, `ratings_export.csv` and `users_export.csv` into `data/raw/`.
2. Run the pipeline (about 4 minutes on a laptop CPU):

```bash
python prepare.py          # cleaning, filtering, 80/20 split
python evaluate.py         # tuning, test evaluation, saves the model
python make_figures.py     # figures
python -m pytest -q tests  # unit tests
```

Or open `letterboxd_recommender.ipynb`, which runs the same steps one by one and is saved with all outputs.

## Project structure

```
├── app.py                       Streamlit GUI
├── config.py                    all parameters (thresholds, split, seed, TF-IDF)
├── prepare.py                   loading, cleaning, filtering, train/test split
├── text_preprocessing.py        text cleaning and Porter stemmer
├── model.py                     ContentRecommender: vectors, profiles, cosine, top-5
├── metrics.py                   Precision@k, Recall@k, MAP@k
├── evaluate.py                  validation tuning, test evaluation, baselines
├── make_figures.py              figures used in the report
├── letterboxd_recommender.ipynb step-by-step notebook with outputs
├── tests/                       unit tests
├── artifacts/recommender.joblib trained model used by the GUI
├── data/                        raw data goes here (not included); user list for the GUI
├── results/                     evaluation tables
├── figures/                     charts and GUI screenshot
└── docs/IEEE_report.pdf         project report
```

## Tech stack

Python · pandas · NumPy · SciPy (sparse matrices) · scikit-learn · Matplotlib · Streamlit · pytest · Jupyter

## Data

The dataset is not included in this repository. It is published on Kaggle by
[samlearner](https://www.kaggle.com/datasets/samlearner/letterboxd-movie-ratings-data)
and was collected from public Letterboxd profiles, with movie metadata from TMDB.

## 🇹🇷 Türkçe Özet

**Letterboxd Film Öneri Sistemi**, Ankara Bilim Üniversitesi **SENG413 Veri Madenciliği** dersi için geliştirdiğim içerik tabanlı bir öneri sistemidir. Bir Letterboxd kullanıcı adı girildiğinde, kullanıcının yüksek puan verdiği filmlere konu ve tür olarak en çok benzeyen **5 yeni filmi** önerir ve her önerinin hangi beğenilen filme dayandığını gösterir.

- **Veri:** Kaggle'daki Letterboxd veri seti; 7.477 kullanıcının 285.504 film üzerine verdiği 11,08 milyon puan. Bozuk kayıtlar, eksik ve tekrar eden veriler temizlendi; 15.522 filmlik bir katalog oluşturuldu.
- **Yöntem:** Film özetleri için TF-IDF (Porter stemmer ile), türler için One-Hot kodlama, kullanıcı profili için puan ağırlıklı ortalama ve kosinüs benzerliği.
- **Değerlendirme:** Kullanıcı bazlı %80/20 bölme; parametreler yalnızca eğitim verisinden ayrılan doğrulama kümesiyle seçildi. Precision@5, Recall ve MAP ile rastgele ve popülerlik yöntemleriyle karşılaştırıldı.
- **Sonuç:** En iyi model **Precision@5 = 0,442** ve **MAP@5 = 0,366** ile güçlü popülerlik yöntemini geçiyor ve 3 kat daha çeşitli öneriler sunuyor. Kullanıcıların %81'i ilk 5 öneride beğeneceği en az bir film buluyor.
- **Arayüz:** Streamlit ile hazırlanan GUI; kullanıcı adı girişi, iki sıralama modu ve hatalı giriş uyarıları içerir.

Çalıştırmak için yukarıdaki **Quick start** adımlarını izleyin. Projenin IEEE formatındaki raporu [`docs/IEEE_report.pdf`](docs/IEEE_report.pdf) dosyasındadır.

## License

Code released under the [MIT License](LICENSE).
