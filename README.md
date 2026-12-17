# 🎬 Letterboxd Movie Recommender

**Content-based movie recommendation system built on 11 million Letterboxd ratings.**
Given a Letterboxd username, it recommends five new movies whose content (plot,
genres, language, country, decade, runtime and rating, each with its own tuned
weight) is most similar to the films that user rated highly, and explains each
recommendation with the liked movie it is closest to.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-GUI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-9%20passed-2ea44f)

> Term project for **SENG413 Data Mining**, Ankara Science University (2026).
>
> 🇹🇷 [Türkçe özet aşağıda](#-türkçe-özet)

![Streamlit GUI](figures/fig7_gui.png)

---

## Highlights

- **Large real-world dataset:** 11.08 M ratings from 7,477 users on 285,504 movies, with real data-quality problems (broken CSV records, missing overviews and genres, erroneous runtimes, and 9,011 films listed under several Letterboxd pages) handled in a reproducible pipeline.
- **Content-based model from scratch:** seven content columns, each encoded as its own block (TF-IDF of the cleaned plot overview with a Porter stemmer implemented in the project, one-hot genres, language, country, decade, runtime and rating) and combined with **tuned column weights**; rating-weighted user profiles and cosine-similarity ranking.
- **Weight tuning with a clear rule:** a random search plus coordinate refinement over 221 configurations on validation data picks the most accurate weights whose recommendations reach a mean cosine similarity ≥ 0.70.
- **Results:** mean similarity of the recommendations raised from **0.18 to 0.71**, best accuracy of all methods (MAP@5 0.374 vs. 0.354 for popularity), and the pure content model's accuracy doubled.
- **Rigorous evaluation:** per-user 80/20 hold-out, test set used once, Precision@5, Recall@5/10 and MAP@5 against random and popularity baselines and earlier model versions.
- **Fully reproducible:** fixed seeds and pinned versions; re-running the pipeline from the raw data gives exactly the reported numbers.
- **Interactive Streamlit GUI** with input validation, two ranking modes and an explanation ("because you liked …") for every recommendation.

## Results

Test set: 7,283 users, 1.76 M held-out ratings. A movie counts as relevant if the user rated it ≥ 7/10. *Similarity* is the mean cosine similarity between the user profile and the five recommended movies.

| Method | Precision@5 | Recall@5 | Recall@10 | MAP@5 | Hit rate@5 | Catalog coverage | Similarity |
|---|---|---|---|---|---|---|---|
| Random | 0.010 | 0.000 | 0.001 | 0.005 | 0.049 | 90.3 % | – |
| Popularity | 0.426 | 0.022 | 0.040 | 0.354 | 0.775 | 0.4 % | – |
| Content-based: TF-IDF only | 0.024 | 0.004 | 0.005 | 0.013 | 0.105 | 10.8 % | 0.16 |
| Content-based: genres only | 0.020 | 0.001 | 0.002 | 0.010 | 0.090 | 24.6 % | 0.84 |
| Content-based: TF-IDF + genres (first version) | 0.027 | 0.003 | 0.005 | 0.014 | 0.120 | 11.2 % | 0.24 |
| … + popularity ranking (first version) | 0.445 | 0.026 | 0.045 | 0.370 | 0.808 | 1.1 % | 0.18 |
| Content-based: 7 weighted columns | 0.054 | 0.003 | 0.006 | 0.029 | 0.218 | 12.9 % | 0.76 |
| **… + popularity ranking (final model)** | **0.446** | **0.024** | **0.041** | **0.374** | **0.808** | **1.5 %** | **0.71** |

<p align="center"><img src="figures/fig4_results.png" width="430" alt="Results comparison"></p>

**What the numbers say**

- Weighting all seven columns lifts the similarity of the recommendations from 0.18 to 0.71 while keeping the best accuracy. The release decade, genres and runtime get the largest weights: users prefer films of particular periods, genres and lengths.
- The pure content model (no popularity) improves the most: Precision@5 0.027 → 0.054 and MAP@5 0.014 → 0.029.
- Similarity can be pushed to 0.95 by weighting language and country heavily, but then almost every English-language US film looks alike and accuracy drops — so the weights are chosen by accuracy subject to similarity ≥ 0.70.
- The users in this dataset are very active and mostly watch well-known films, so popularity is a hard baseline; re-weighting the content similarity with a popularity prior (`score = cosine × popularity^α`) beats it.
- Recall is low for every method by construction: users have 136 relevant test movies on average, so even a perfect top-5 list reaches at most Recall@5 = 0.112.

## How it works

<p align="center"><img src="figures/fig1_pipeline.png" width="430" alt="Pipeline"></p>

1. **Preprocessing** (`prepare.py`): repairs records broken by stray carriage returns, handles missing values, duplicates and erroneous runtimes, merges films listed under several Letterboxd pages (same overview and year, e.g. theatrical and extended cut), keeps movies with ≥ 100 ratings and usable content (15,420 movies) and users with ≥ 20 ratings (7,286 users), then makes a per-user 80/20 split with a fixed seed.
2. **Text cleaning** (`text_preprocessing.py`): lowercasing, punctuation and digit removal, tokenization, stop-word removal and Porter stemming.
3. **Weighted columns** (`model.py`): every column is encoded as its own L2-normalized block and multiplied by its weight:

   | Column | Encoding | Weight |
   |---|---|---|
   | overview | TF-IDF (unigrams + bigrams, 20,000 terms) | 1 (reference) |
   | genres | one-hot (19) | 3 |
   | original language | one-hot (top 30 + other) | 1 |
   | production countries | multi-hot (top 40 + other) | 0.5 |
   | release decade | one-hot | 6 |
   | runtime | one-hot band | 2 |
   | TMDB vote average | one-hot band | 0.25 |

4. **User profile:** rating-weighted mean of the vectors of the movies the user liked (rating ≥ 7), with weight `r − 6`.
5. **Ranking:** cosine similarity between profile and every movie, already-rated movies excluded, optionally multiplied by `popularity^α` (α = 4); the top 5 are returned.
6. **Tuning and evaluation** (`evaluate.py`): the column weights and α are chosen on a validation split carved out of the training data (rule: highest MAP@5 among configurations with similarity ≥ 0.70); the test set is used once, for the final numbers.

<p align="center"><img src="figures/fig5_tuning.png" width="430" alt="Weight search"></p>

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
- **Yöntem:** Filmin 7 sütunu ayrı ayrı vektöre çevrildi: özet için TF-IDF (Porter stemmer ile), tür, dil, ülke, on yıl, süre ve TMDB puanı için One-Hot kodlama. Her sütunun **ağırlığı** doğrulama verisiyle ayarlandı. Kullanıcı profili puan ağırlıklı ortalama, benzerlik ölçüsü kosinüs benzerliği.
- **Değerlendirme:** Kullanıcı bazlı %80/20 bölme; ağırlıklar yalnızca eğitim verisinden ayrılan doğrulama kümesiyle seçildi (kural: benzerliği ≥ 0,70 olanlar arasında en yüksek MAP@5). Precision@5, Recall ve MAP ile rastgele ve popülerlik yöntemleriyle karşılaştırıldı.
- **Sonuç:** Önerilerin ortalama benzerliği **0,18'den 0,71'e** çıktı; final model **Precision@5 = 0,446** ve **MAP@5 = 0,374** ile tüm yöntemlerin en iyisi. Saf içerik modelinin doğruluğu 2 katına çıktı.
- **Arayüz:** Streamlit ile hazırlanan GUI; kullanıcı adı girişi, iki sıralama modu, sütun ağırlıkları ve hatalı giriş uyarıları içerir.

Çalıştırmak için yukarıdaki **Quick start** adımlarını izleyin. Projenin IEEE formatındaki raporu [`docs/IEEE_report.pdf`](docs/IEEE_report.pdf) dosyasındadır.

## License

Code released under the [MIT License](LICENSE).
