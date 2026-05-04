# User-Based Collaborative Recommendation System (Python)

This module implements a **user-based collaborative filtering** recommender on MovieLens `ml-latest-small`.

## What it does
- Builds a user-item rating matrix from `ratings.csv`.
- Computes user-user cosine similarity on mean-centered ratings.
- Predicts unseen movie ratings for a target user from similar users.
- Returns top-K movies with highest predicted ratings.

## Project files
- `recommender.py` - recommendation logic and CLI.
- `requirements.txt` - Python dependencies.

## Setup
From the `collaborative_based` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run recommender
If your dataset is in `../ml-latest-small`:

```bash
python recommender.py --user-id 1 --top-k 10
```

Or pass explicit paths:

```bash
python recommender.py \
  --ratings-csv ../ml-latest-small/ratings.csv \
  --movies-csv ../ml-latest-small/movies.csv \
  --user-id 10 \
  --top-k 10
```

## Useful tuning options
- `--neighborhood-size` (default: `50`) - number of similar users used.
- `--min-common-ratings` (default: `2`) - minimum co-rated movies for neighbors.
- `--min-movie-ratings` (default: `5`) - skip extremely sparse movies.
