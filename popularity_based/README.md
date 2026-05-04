# Popularity-Based Recommendation System (Python)

This module implements a **popularity-based movie recommender** on MovieLens `ml-latest-small`.

## What it does
- Aggregates ratings per movie from `ratings.csv`.
- Computes an IMDb-style weighted score to avoid overrating movies with very few votes.
- Ranks movies by score and returns top-K popular titles.
- Supports optional genre filtering using `movies.csv`.
- Supports optional recency weighting so newer ratings contribute more.

## Project files
- `recommender.py` - recommendation logic and CLI.
- `requirements.txt` - Python dependencies.

## Setup
From the `popularity_based` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run recommender
If your dataset is in `../ml-latest-small`:

```bash
python recommender.py --top-k 10
```

Or use the prepared CLI wrapper command:

```bash
./run.sh --top-k 10
```

Or pass explicit paths:

```bash
python recommender.py \
  --ratings-csv ../ml-latest-small/ratings.csv \
  --movies-csv ../ml-latest-small/movies.csv \
  --top-k 15 \
  --min-ratings 30 \
  --quantile 0.9
```

With recency weighting:

```bash
./run.sh --top-k 10 --use-time-decay --half-life-days 180
```

## Useful options
- `--min-ratings` (default: `20`) - minimum number of votes in final results.
- `--quantile` (default: `0.9`) - controls strictness of weighted scoring threshold.
- `--genre` (optional) - filter by genre substring, e.g. `Comedy`, `Drama`.
- `--use-time-decay` - use timestamps so recent ratings get higher weight.
- `--half-life-days` (default: `180`) - recency half-life used in decay mode.
