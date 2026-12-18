# 🎬 Letterboxd Movie Recommender

**Content-based movie recommendation system built on 11 million Letterboxd ratings.**
Given a Letterboxd username, it recommends five new movies whose content (genres,
plot, decade, rating, language, country and runtime, each with its own tuned
weight) is most similar to the films that user rated highly, and explains each
recommendation with the liked movie it is closest to.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-GUI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-10%20passed-2ea44f)

> Term project for **SENG413 Data Mining**, Ankara Science University (2026).
>
> 🇹🇷 [Türkçe özet aşağıda](#-türkçe-özet)

![Streamlit GUI](figures/fig7_gui.png)

---

## Highlights

- **Large real-world dataset:** 11.08 M ratings from 7,477 users on 285,504 movies, with real data-quality problems (broken CSV records, missing overviews and genres, erroneous runtimes, and 9,011 films listed under several Letterboxd pages) handled in a reproducible pipeline.
- **Content-based model from scratch:** seven content columns, each encoded as its own block (TF-IDF of the cleaned plot overview, with a Porter stemmer implemented in the project, reduced to 100 LSA topics; one-hot genres, language, country, decade, runtime and rating) and combined with **tuned column weights**; rating-weighted user profiles and cosine-similarity ranking.
- **Weight tuning with a clear rule:** 462 weight settings are tried on validation data; the chosen one has the best MAP@5 among those whose recommendations reach a mean cosine similarity ≥ 0.70 **and** where genres and plot carry real weight (genres ≥ 30 %, overview ≥ 10 % of the similarity, no column above 50 %).
- **Results:** mean similarity **0.24 → 0.70**, Precision@5 **2.7×** and MAP@5 **2.7×** the first version, and recommendation lists that are varied instead of five copies of the same kind of film.
- **Rigorous evaluation:** per-user 80/20 hold-out, test set used once, Precision@5, Recall@5/10 and MAP@5 against random and popularity baselines and earlier model versions.
- **Fully reproducible:** fixed seeds and pinned versions; re-running the pipeline from the raw data gives exactly the reported numbers.
- **Interactive Streamlit GUI** with input validation, an optional popularity-aware ranking and an explanation ("because you liked …") for every recommendation.

## Results

Test set: 7,283 users, 1.76 M held-out ratings. A movie counts as relevant if the user rated it ≥ 7/10. *Similarity* is the mean cosine similarity between the user profile and the five recommended movies.

| Method | Precision@5 | Recall@5 | Recall@10 | MAP@5 | Hit rate@5 | Catalog coverage | Similarity |
|---|---|---|---|---|---|---|---|
| Random | 0.010 | 0.000 | 0.001 | 0.005 | 0.049 | 90.3 % | – |
| Popularity | 0.426 | 0.022 | 0.040 | 0.354 | 0.775 | 0.4 % | – |
| Content-based: TF-IDF only | 0.024 | 0.004 | 0.005 | 0.013 | 0.105 | 10.8 % | 0.16 |
| Content-based: genres only | 0.020 | 0.001 | 0.002 | 0.010 | 0.090 | 24.6 % | 0.84 |
| Content-based: TF-IDF + genres (first version) | 0.027 | 0.003 | 0.005 | 0.014 | 0.120 | 11.2 % | 0.24 |
| … + popularity ranking | 0.445 | 0.026 | 0.045 | 0.370 | 0.808 | 1.1 % | 0.18 |
| **Content-based: 7 weighted columns (final model)** | **0.074** | **0.005** | **0.009** | **0.039** | **0.289** | **8.0 %** | **0.70** |
| … + popularity ranking (optional) | 0.434 | 0.024 | 0.042 | 0.354 | 0.784 | 0.7 % | 0.62 |

<p align="center"><img src="figures/fig4_results.png" width="430" alt="Results comparison"></p>

**What the numbers say**

- The final model is the pure content model: it ranks unseen movies only by their similarity to what the user liked, as a content-based recommender should. Weighting the seven columns raises its similarity from 0.24 to 0.70 and its accuracy 2.7-fold (Precision@5 0.027 → 0.074, MAP@5 0.014 → 0.039); 29 % of the users find a movie they liked among the five recommendations.
- **Genres** produce the largest part of the similarity (38 %), followed by the TMDB rating band (22 %), the decade (14 %) and the **plot overview** (10 %). The plot can only take a small share: two different overviews rarely share words, so a large plot weight pulls the similarity below 0.70. With LSA the plot still matters — it separates films of the same genre and period by subject.
- Without the genre/overview rule, the search would let a single column take over (e.g. decade 67 %) and every list would contain five films of the same kind. With the rule, lists are far more varied (diversity 0.35 instead of 0.05).
- The users in this dataset are very active and mostly watch well-known films, so popularity is a hard baseline for offline accuracy. Multiplying the similarity with a popularity prior (`score = cosine × popularity^α`) reaches the baseline's accuracy but recommends mostly blockbusters, so it is offered only as an option in the GUI.
- Recall is low for every method by construction: users have 136 relevant test movies on average, so even a perfect top-5 list reaches at most Recall@5 = 0.112.

## How it works

<p align="center"><img src="figures/fig1_pipeline.png" width="430" alt="Pipeline"></p>

1. **Preprocessing** (`prepare.py`): repairs records broken by stray carriage returns, handles missing values, duplicates and erroneous runtimes, merges films listed under several Letterboxd pages (same overview and year, e.g. theatrical and extended cut), keeps movies with ≥ 100 ratings and usable content (15,420 movies) and users with ≥ 20 ratings (7,286 users), then makes a per-user 80/20 split with a fixed seed.
2. **Text cleaning** (`text_preprocessing.py`): lowercasing, punctuation and digit removal, tokenization, stop-word removal and Porter stemming.
3. **Weighted columns** (`model.py`): every column is encoded as its own L2-normalized block and multiplied by its weight:

   | Column | Encoding | Weight | Share of similarity |
   |---|---|---|---|
   | genres | one-hot (19) | 1.5 | 38 % |
   | TMDB vote average | one-hot band | 1 | 22 % |
   | release decade | one-hot | 1 | 14 % |
   | overview | TF-IDF (unigrams + bigrams, 20,000 terms) → LSA (100 topics) | 1.5 | 10 % |
   | original language | one-hot (top 30 + other) | 0.5 | 8 % |
   | production countries | multi-hot (top 40 + other) | 0.5 | 7 % |
   | runtime | one-hot band | 0.25 | 1 % |

4. **User profile:** rating-weighted mean of the vectors of the movies the user liked (rating ≥ 7), with weight `r − 6`.
5. **Ranking:** cosine similarity between profile and every movie, already-rated movies excluded; the top 5 are returned. (Optional: multiplied by `popularity^α`, α = 8.)
6. **Tuning and evaluation** (`evaluate.py`): the column weights are chosen on a validation split carved out of the training data (rule: highest MAP@5 among settings with similarity ≥ 0.70, genres ≥ 30 %, overview ≥ 10 % and no column > 50 % of the similarity); the test set is used once, for the final numbers.

<p align="center"><img src="figures/fig5_tuning.png" width="430" alt="Weight search"></p>

The full write-up (IEEE conference format) is in [`docs/IEEE_report.pdf`](docs/IEEE_report.pdf).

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
2. Run the pipeline (about 15 minutes on a laptop CPU, most of it the weight search):

```bash
python prepare.py          # cleaning, duplicate merging, filtering, 80/20 split
python evaluate.py         # weight search, test evaluation, saves the model
python make_figures.py     # figures
python -m pytest -q tests  # unit tests
```

Or open `letterboxd_recommender.ipynb`, which runs the same steps one by one and is saved with all outputs.

## Project structure

```
├── app.py                       Streamlit GUI
├── config.py                    all parameters (thresholds, split, seed, column weights)
├── prepare.py                   loading, cleaning, filtering, train/test split
├── text_preprocessing.py        text cleaning and Porter stemmer
├── model.py                     ContentRecommender: weighted columns, profiles, cosine, top-5
├── metrics.py                   Precision@k, Recall@k, MAP@k
├── evaluate.py                  weight search, test evaluation, baselines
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

**Letterboxd Film Öneri Sistemi**, Ankara Bilim Üniversitesi **SENG413 Veri Madenciliği** dersi için geliştirdiğim içerik tabanlı bir öneri sistemidir. Bir Letterboxd kullanıcı adı girildiğinde, kullanıcının yüksek puan verdiği filmlere en çok benzeyen **5 yeni filmi** önerir ve her önerinin hangi beğenilen filme dayandığını gösterir.

- **Veri:** Kaggle'daki Letterboxd veri seti; 7.477 kullanıcının 285.504 film üzerine verdiği 11,08 milyon puan. Bozuk kayıtlar, eksik ve tekrar eden veriler temizlendi, birden fazla sayfada görünen 9.011 film kaydı birleştirildi; 15.420 filmlik bir katalog oluşturuldu.
- **Yöntem:** Filmin 7 sütunu ayrı ayrı vektöre çevrildi: özet için TF-IDF (Porter stemmer ile) ve LSA (100 konu), tür, dil, ülke, on yıl, süre ve TMDB puanı için One-Hot kodlama. Her sütunun **ağırlığı** doğrulama verisiyle ayarlandı; benzerliğe en çok **tür** (%38) katkı veriyor, özet de %10 ile etkili. Kullanıcı profili puan ağırlıklı ortalama, benzerlik ölçüsü kosinüs benzerliği.
- **Değerlendirme:** Kullanıcı bazlı %80/20 bölme; ağırlıklar yalnızca eğitim verisinden ayrılan doğrulama kümesiyle seçildi (kural: benzerlik ≥ 0,70, tür payı ≥ %30, özet payı ≥ %10, hiçbir sütun > %50 olanlar arasında en yüksek MAP@5). Precision@5, Recall ve MAP ile rastgele ve popülerlik yöntemleriyle karşılaştırıldı.
- **Sonuç:** Önerilerin ortalama benzerliği **0,24'ten 0,70'e** çıktı; saf içerik modelinin doğruluğu **2,7 katına** çıktı (Precision@5 = 0,074, MAP@5 = 0,039) ve öneri listeleri çok daha çeşitli hale geldi.
- **Arayüz:** Streamlit ile hazırlanan GUI; kullanıcı adı girişi, isteğe bağlı popülerlik sıralaması, sütun ağırlıkları ve hatalı giriş uyarıları içerir.

Çalıştırmak için yukarıdaki **Quick start** adımlarını izleyin. Projenin IEEE formatındaki raporu [`docs/IEEE_report.pdf`](docs/IEEE_report.pdf) dosyasındadır.

## License

Code released under the [MIT License](LICENSE).
