from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PopularRecommendation:
    movie_id: int
    title: str
    score: float
    mean_rating: float
    rating_count: int
    effective_rating_count: float


class PopularityBasedRecommender:
    def __init__(
        self,
        ratings_df: pd.DataFrame,
        movies_df: pd.DataFrame,
        min_ratings: int = 20,
        quantile: float = 0.9,
        use_time_decay: bool = False,
        half_life_days: float = 180.0,
    ) -> None:
        required_rating_columns = {"movieId", "rating"}
        missing = required_rating_columns - set(ratings_df.columns)
        if missing:
            missing_cols = ", ".join(sorted(missing))
            raise ValueError(f"ratings.csv is missing required columns: {missing_cols}")
        if use_time_decay and "timestamp" not in ratings_df.columns:
            raise ValueError("ratings.csv is missing required columns for decay mode: timestamp")

        required_movie_columns = {"movieId", "title"}
        missing = required_movie_columns - set(movies_df.columns)
        if missing:
            missing_cols = ", ".join(sorted(missing))
            raise ValueError(f"movies.csv is missing required columns: {missing_cols}")

        self.min_ratings = max(min_ratings, 1)
        self.quantile = min(max(quantile, 0.0), 1.0)
        self.use_time_decay = use_time_decay
        self.half_life_days = max(half_life_days, 1e-6)
        self.movies_full_df = movies_df.copy()
        self.movies_df = movies_df[["movieId", "title"]].drop_duplicates("movieId").copy()

        movie_stats = self._build_movie_stats(ratings_df)
        self.global_mean = float(
            movie_stats["weighted_rating_sum"].sum() / max(movie_stats["effective_rating_count"].sum(), 1e-12)
        )
        votes_threshold = float(movie_stats["effective_rating_count"].quantile(self.quantile))
        self.votes_threshold = max(votes_threshold, float(self.min_ratings))

        logger.info(
            "Prepared popularity stats for %d movies; C=%.4f, m=%.3f, decay=%s",
            len(movie_stats),
            self.global_mean,
            self.votes_threshold,
            self.use_time_decay,
        )

        joined = self.movies_df.merge(movie_stats, on="movieId", how="left")
        joined["rating_count"] = joined["rating_count"].fillna(0).astype(int)
        joined["effective_rating_count"] = (
            joined["effective_rating_count"].fillna(0.0).astype(float)
        )
        joined["mean_rating"] = joined["mean_rating"].fillna(self.global_mean).astype(float)
        joined["score"] = self._weighted_rating(
            v=joined["effective_rating_count"],
            r=joined["mean_rating"],
            m=self.votes_threshold,
            c=self.global_mean,
        )
        self.ranked_movies = joined.sort_values(
            by=["score", "effective_rating_count", "mean_rating"], ascending=False
        ).reset_index(drop=True)

    def _build_movie_stats(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        ratings = ratings_df[["movieId", "rating"]].copy()
        if self.use_time_decay:
            max_ts = float(ratings_df["timestamp"].max())
            age_days = (max_ts - ratings_df["timestamp"].astype(float)) / 86400.0
            raw_weight = 0.5 ** (age_days / self.half_life_days)
            # Keep average weight ~= 1 so min_ratings stays interpretable across modes.
            ratings["weight"] = raw_weight / max(float(raw_weight.mean()), 1e-12)
        else:
            ratings["weight"] = 1.0

        ratings["weighted_rating"] = ratings["weight"] * ratings["rating"].astype(float)
        movie_stats = (
            ratings.groupby("movieId")
            .agg(
                rating_count=("rating", "count"),
                effective_rating_count=("weight", "sum"),
                weighted_rating_sum=("weighted_rating", "sum"),
            )
            .reset_index()
        )
        movie_stats["mean_rating"] = (
            movie_stats["weighted_rating_sum"] / movie_stats["effective_rating_count"]
        )
        return movie_stats

    @staticmethod
    def _weighted_rating(
        v: pd.Series, r: pd.Series, m: int, c: float
    ) -> pd.Series:
        # IMDb-style smoothing: balances high average with enough rating support.
        return (v / (v + m)) * r + (m / (m + v)) * c

    def top_movies(
        self,
        top_k: int = 10,
        genre: str | None = None,
    ) -> list[PopularRecommendation]:
        top_n = max(top_k, 1)
        ranked = self.ranked_movies

        if genre:
            genre_lower = genre.strip().lower()
            movies_with_genres = self.movies_full_df.drop_duplicates("movieId").copy()
            # We source genres lazily from original movies metadata if present.
            if "genres" in movies_with_genres.columns:
                mask = (
                    movies_with_genres["genres"]
                    .fillna("")
                    .str.lower()
                    .str.contains(genre_lower, regex=False)
                )
                allowed_ids = set(movies_with_genres.loc[mask, "movieId"].tolist())
                ranked = ranked[ranked["movieId"].isin(allowed_ids)]
            else:
                logger.warning("Genre filter ignored because movies.csv has no 'genres' column")

        filtered = ranked[ranked["effective_rating_count"] >= float(self.min_ratings)].head(top_n)
        return [
            PopularRecommendation(
                movie_id=int(row.movieId),
                title=str(row.title),
                score=float(row.score),
                mean_rating=float(row.mean_rating),
                rating_count=int(row.rating_count),
                effective_rating_count=float(row.effective_rating_count),
            )
            for row in filtered.itertuples(index=False)
        ]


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
    parser = argparse.ArgumentParser(description="Popularity-based movie recommender")
    parser.add_argument("--top-k", type=int, default=10, help="Number of results to return")
    parser.add_argument(
        "--min-ratings",
        type=int,
        default=20,
        help="Minimum number of ratings to keep a movie in final output",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.9,
        help="Quantile used to compute m in weighted rating formula",
    )
    parser.add_argument(
        "--use-time-decay",
        action="store_true",
        help="Weight recent ratings more using exponential decay over timestamps",
    )
    parser.add_argument(
        "--half-life-days",
        type=float,
        default=180.0,
        help="Half-life in days for recency decay (used with --use-time-decay)",
    )
    parser.add_argument(
        "--genre",
        type=str,
        default=None,
        help="Optional genre filter (e.g., Comedy, Drama)",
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
    parser.add_argument("--trace", action="store_true", help="Enable info logs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.trace else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )
    ratings_df, movies_df = load_data(args.ratings_csv, args.movies_csv)
    recommender = PopularityBasedRecommender(
        ratings_df=ratings_df,
        movies_df=movies_df,
        min_ratings=args.min_ratings,
        quantile=args.quantile,
        use_time_decay=args.use_time_decay,
        half_life_days=args.half_life_days,
    )

    recommendations = recommender.top_movies(top_k=args.top_k, genre=args.genre)
    if not recommendations:
        print("No recommendations found. Try lowering --min-ratings.")
        return

    genre_suffix = f", genre contains: {args.genre}" if args.genre else ""
    mode_suffix = (
        f"time-decay half-life={args.half_life_days}d"
        if args.use_time_decay
        else "no time decay"
    )
    print(f"\nTop {len(recommendations)} popular movies ({mode_suffix}{genre_suffix})\n")
    for rank, rec in enumerate(recommendations, start=1):
        print(
            f"{rank:02d}. {rec.title} "
            f"(movieId={rec.movie_id}, score={rec.score:.3f}, "
            f"mean_rating={rec.mean_rating:.3f}, ratings={rec.rating_count}, "
            f"effective_ratings={rec.effective_rating_count:.2f})"
        )


if __name__ == "__main__":
    main()
