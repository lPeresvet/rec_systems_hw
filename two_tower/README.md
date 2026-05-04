# Two-Tower Recommendation System (Python)

This module implements a **Two-Tower movie recommender** on MovieLens `ml-latest-small`.

## What it does
- Converts explicit ratings into implicit positives (`rating >= min_rating`).
- Builds user and item towers and trains them with negative sampling.
- Uses item content features (`genres` + tokenized `tags`) inside item tower.
- Uses dot product similarity between normalized tower outputs.
- Evaluates retrieval quality with leave-one-out `Recall@K`.
- Reports business metrics: catalog coverage, popularity bias, and novelty.
- Prints both global business metrics and per-user business metrics.
- Prints top-K movie recommendations for a target user.

## Project files
- `recommender.py` - model, training pipeline, evaluation, and CLI.
- `requirements.txt` - Python dependencies.
- `run.sh` - wrapper that points to dataset paths in `../ml-latest-small`.

## Setup
From the `two_tower` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run recommender

```bash
./run.sh --user-id 1 --top-k 10 --trace
```

Train and save checkpoint:

```bash
./run.sh --user-id 1 --top-k 10 --epochs 12 --save-checkpoint ./checkpoints/two_tower.pt
```

Load checkpoint and run inference only:

```bash
./run.sh --user-id 1 --top-k 10 --load-checkpoint ./checkpoints/two_tower.pt --skip-train
```

Or directly:

```bash
python recommender.py \
  --ratings-csv ../ml-latest-small/ratings.csv \
  --movies-csv ../ml-latest-small/movies.csv \
  --tags-csv ../ml-latest-small/tags.csv \
  --user-id 1 \
  --top-k 10 \
  --epochs 12 \
  --negatives-per-positive 5
```

## Useful options
- `--min-rating` (default: `4.0`) - threshold for implicit positives.
- `--min-user-interactions` (default: `5`) - filter users with too few positives.
- `--embedding-dim` / `--hidden-dim` - tower capacity.
- `--negatives-per-positive` - amount of negative sampling.
- `--epochs`, `--batch-size`, `--lr`, `--weight-decay` - training hyperparameters.
- `--eval-k` - `Recall@K` to report after training.
- `--business-k` - cutoff `K` for business metrics output.
- `--tags-csv` - path to `tags.csv` used for content features.
- `--max-tag-features` - size of tag-token vocabulary for item content.
- `--save-checkpoint` - save trained model weights.
- `--load-checkpoint` - load existing weights.
- `--skip-train` - skip training (use with `--load-checkpoint`).
