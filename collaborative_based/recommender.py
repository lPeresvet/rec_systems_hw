from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class RecommendationResult:
    item_id: int
    title: str
    score: float
    neighbor_support: int


class UserBasedCollaborativeRecommender:
    def __init__(
        self,
        ratings_df: pd.DataFrame,
        movies_df: pd.DataFrame,
        min_common_ratings: int = 2,
        min_movie_ratings: int = 5,
    ) -> None:
        required_rating_columns = {"userId", "movieId", "rating"}
        missing = required_rating_columns - set(ratings_df.columns)
        if missing:
            missing_cols = ", ".join(sorted(missing))
            raise ValueError(f"ratings.csv is missing required columns: {missing_cols}")

        required_movie_columns = {"movieId", "title"}
        missing = required_movie_columns - set(movies_df.columns)
        if missing:
            missing_cols = ", ".join(sorted(missing))
            raise ValueError(f"movies.csv is missing required columns: {missing_cols}")

        logger.info("Building user-item matrix from %d ratings", len(ratings_df))
        self.min_common_ratings = max(min_common_ratings, 1)
        self.min_movie_ratings = max(min_movie_ratings, 1)

        self.movies_df = movies_df[["movieId", "title"]].drop_duplicates("movieId").copy()
        self.movie_titles = self.movies_df.set_index("movieId")["title"].to_dict()

        ratings = ratings_df[["userId", "movieId", "rating"]].copy()
        self.user_item = ratings.pivot_table(
            index="userId", columns="movieId", values="rating", aggfunc="mean"
        )
        self.user_mean = self.user_item.mean(axis=1)
        self.user_item_centered = self.user_item.sub(self.user_mean, axis=0)
        self.filled_centered = self.user_item_centered.fillna(0.0)

        self.user_ids = self.filled_centered.index.to_numpy()
        sim_matrix = cosine_similarity(self.filled_centered)
        np.fill_diagonal(sim_matrix, 0.0)
        self.similarity = pd.DataFrame(
            sim_matrix, index=self.user_ids, columns=self.user_ids, dtype=float
        )

        self.common_counts = self.user_item.notna().astype(np.int16).dot(
            self.user_item.notna().astype(np.int16).T
        )

        self.movie_rating_counts = self.user_item.notna().sum(axis=0)
        logger.info(
            "Prepared matrix: users=%d, movies=%d",
            self.user_item.shape[0],
            self.user_item.shape[1],
        )

    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        neighborhood_size: int = 50,
    ) -> list[RecommendationResult]:
        if user_id not in self.user_item.index:
            raise ValueError(f"userId={user_id} not found in ratings.csv")

        user_ratings = self.user_item.loc[user_id]
        unrated_movies = user_ratings[user_ratings.isna()].index
        if len(unrated_movies) == 0:
            return []

        similarities = self.similarity.loc[user_id]
        valid_neighbors = similarities[
            (similarities > 0.0)
            & (self.common_counts.loc[user_id] >= self.min_common_ratings)
        ]
        if valid_neighbors.empty:
            logger.warning("No valid neighbors found for userId=%d", user_id)
            return []

        top_neighbors = valid_neighbors.nlargest(max(neighborhood_size, 1))
        neighbor_ids = top_neighbors.index
        neighbor_sims = top_neighbors.values

        predictions: list[RecommendationResult] = []
        target_mean = float(self.user_mean.loc[user_id])
        for movie_id in unrated_movies:
            if int(self.movie_rating_counts.get(movie_id, 0)) < self.min_movie_ratings:
                continue

            neighbor_centered_ratings = self.user_item_centered.loc[neighbor_ids, movie_id]
            mask = neighbor_centered_ratings.notna().to_numpy()
            if not np.any(mask):
                continue

            sims = neighbor_sims[mask]
            ratings = neighbor_centered_ratings.to_numpy(dtype=float)[mask]
            denom = np.abs(sims).sum()
            if denom <= 1e-12:
                continue

            pred = target_mean + float(np.dot(sims, ratings) / denom)
            pred = float(np.clip(pred, 0.5, 5.0))
            predictions.append(
                RecommendationResult(
                    item_id=int(movie_id),
                    title=self.movie_titles.get(int(movie_id), f"movieId={movie_id}"),
                    score=pred,
                    neighbor_support=int(mask.sum()),
                )
            )

        predictions.sort(key=lambda x: x.score, reverse=True)
        return predictions[: max(top_k, 1)]


def resolve_path(path: Path, candidates: list[str], dataset_name: str) -> Path:
    if path.exists():
        return path
    for candidate in candidates:
        candidate_path = Path(candidate)
        if candidate_path.exists():
            logger.info("Resolved %s via fallback path: %s", dataset_name, candidate_path)
            return candidate_path
    checked = ", ".join([str(path), *candidates])
    raise FileNotFoundError(f"{dataset_name} not found. Checked paths: {checked}")


def load_data(ratings_csv: Path, movies_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    resolved_ratings = resolve_path(
        ratings_csv,
        ["ml-latest-small/ratings.csv", "../ml-latest-small/ratings.csv"],
        "ratings.csv",
    )
    resolved_movies = resolve_path(
        movies_csv,
        ["ml-latest-small/movies.csv", "../ml-latest-small/movies.csv"],
        "movies.csv",
    )
    return pd.read_csv(resolved_ratings), pd.read_csv(resolved_movies)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="User-based collaborative movie recommender")
    parser.add_argument("--user-id", type=int, required=True, help="Target userId")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results")
    parser.add_argument(
        "--neighborhood-size",
        type=int,
        default=50,
        help="How many most similar users to use",
    )
    parser.add_argument(
        "--min-common-ratings",
        type=int,
        default=2,
        help="Minimum number of co-rated items to keep a neighbor",
    )
    parser.add_argument(
        "--min-movie-ratings",
        type=int,
        default=5,
        help="Require at least this many ratings per movie",
    )
    parser.add_argument(
        "--ratings-csv",
        type=Path,
        default=Path("data/ml-latest-small/ratings.csv"),
        help="Path to ratings.csv",
    )
    parser.add_argument(
        "--movies-csv",
        type=Path,
        default=Path("data/ml-latest-small/movies.csv"),
        help="Path to movies.csv",
    )
    parser.add_argument(
        "--print-matrix-head",
        action="store_true",
        help="Print top-left sample of the user-item ratings matrix",
    )
    parser.add_argument(
        "--matrix-users",
        type=int,
        default=5,
        help="How many users (rows) to show when printing matrix sample",
    )
    parser.add_argument(
        "--matrix-movies",
        type=int,
        default=8,
        help="How many movies (columns) to show when printing matrix sample",
    )
    parser.add_argument("--trace", action="store_true", help="Enable info logs")
    return parser.parse_args()


def print_user_item_matrix_sample(
    user_item: pd.DataFrame, movies_df: pd.DataFrame, users: int, movies: int
) -> None:
    users_n = max(users, 1)
    movies_n = max(movies, 1)

    sample = user_item.iloc[:users_n, :movies_n].copy()
    movie_titles = movies_df.set_index("movieId")["title"].to_dict()
    sample.columns = [
        f"{int(movie_id)}:{movie_titles.get(int(movie_id), 'Unknown')[:40]}"
        for movie_id in sample.columns
    ]

    print("\nUser-item matrix sample (ratings; NaN means not rated)\n")
    print(sample.to_string())
    print()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.trace else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )
    ratings_df, movies_df = load_data(args.ratings_csv, args.movies_csv)
    recommender = UserBasedCollaborativeRecommender(
        ratings_df=ratings_df,
        movies_df=movies_df,
        min_common_ratings=args.min_common_ratings,
        min_movie_ratings=args.min_movie_ratings,
    )
    if args.print_matrix_head:
        print_user_item_matrix_sample(
            user_item=recommender.user_item,
            movies_df=movies_df,
            users=args.matrix_users,
            movies=args.matrix_movies,
        )

    recommendations = recommender.recommend(
        user_id=args.user_id,
        top_k=args.top_k,
        neighborhood_size=args.neighborhood_size,
    )

    if not recommendations:
        print(
            "No recommendations found for this user with current filters. "
            "Try lowering --min-common-ratings or --min-movie-ratings."
        )
        return

    print(f"\nRecommendations for userId={args.user_id}\n")
    for rank, rec in enumerate(recommendations, start=1):
        print(
            f"{rank:02d}. {rec.title} "
            f"(movieId={rec.item_id}, predicted_rating={rec.score:.3f}, "
            f"neighbor_support={rec.neighbor_support})"
        )


if __name__ == "__main__":
    main()
