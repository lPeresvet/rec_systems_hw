# Content-Based Recommendation System (Python)

This project builds a simple **content-based recommender** for movies using MovieLens metadata.

## What it does
- Uses `genres` from `movies.csv` as item content features.
- Converts genres to TF-IDF vectors.
- Computes cosine similarity between movies.
- Returns top-K similar movies for a given title.

## Project files
- `recommender.py` - main recommendation logic and CLI.
- `download_dataset.py` - dataset downloader for testing.
- `requirements.txt` - Python dependencies.

## Setup
From the `content_based` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download dataset for testing
This project uses **MovieLens Latest Small**, a popular public dataset for recommenders.

```bash
python download_dataset.py
```

After download, you should have:
- `data/ml-latest-small/movies.csv`
- `data/ml-latest-small/ratings.csv`

## Run recommender
Use a movie title exactly as in `movies.csv`:

```bash
python recommender.py --title "Toy Story (1995)" --top-k 10
```

Or specify custom dataset path:

```bash
python recommender.py --movies-csv data/ml-latest-small/movies.csv --title "Jumanji (1995)"
```

## Other good datasets to try
- MovieLens 100K / 1M / 25M: https://grouplens.org/datasets/movielens/
- TMDB 5000 Movie Dataset (Kaggle): https://www.kaggle.com/tmdb/tmdb-movie-metadata
- Amazon product metadata/reviews: https://nijianmo.github.io/amazon/index.html

If you want, I can extend this into a **hybrid recommender** that uses both content (`genres`) and collaborative signal (`ratings`).
