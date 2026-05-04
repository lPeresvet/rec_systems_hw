from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

logger = logging.getLogger(__name__)


@dataclass
class RecommendationResult:
    item_id: int
    title: str
    score: float


class ContentBasedRecommender:
    def __init__(self, df: pd.DataFrame) -> None:
        logger.info("Initializing recommender with %d rows", len(df))
        required_columns = {"movieId", "title", "genres", "content"}
        missing = required_columns - set(df.columns)
        if missing:
            missing_cols = ", ".join(sorted(missing))
            raise ValueError(f"Dataset is missing required columns: {missing_cols}")

        self.df = df.copy()
        self.df["content"] = self.df["content"].fillna("")
        self.df["title"] = self.df["title"].fillna("")
        self.df = self.df.reset_index(drop=True)

        self.vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = self.vectorizer.fit_transform(self.df["content"])
        self.similarity_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)
        self.indices = pd.Series(self.df.index, index=self.df["title"]).drop_duplicates()
        logger.info(
            "TF-IDF matrix shape=%s, unique titles=%d",
            tfidf_matrix.shape,
            len(self.indices),
        )

    def recommend(self, title: str, top_k: int = 10) -> List[RecommendationResult]:
        logger.info("Generating recommendations for title='%s', top_k=%d", title, top_k)
        if title not in self.indices:
            available = ", ".join(self.df["title"].head(10).tolist())
            raise ValueError(
                f"Title '{title}' not found. Example titles: {available}"
            )

        idx = int(self.indices[title])
        similarity_scores = list(enumerate(self.similarity_matrix[idx]))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

        # Exclude the query movie itself regardless of tie ordering.
        top_scores = [(i, score) for i, score in similarity_scores if i != idx][:top_k]
        results: List[RecommendationResult] = []
        for i, score in top_scores:
            row = self.df.iloc[i]
            results.append(
                RecommendationResult(
                    item_id=int(row["movieId"]),
                    title=str(row["title"]),
                    score=float(score),
                )
            )
        return results


def resolve_movies_path(movies_csv: Path) -> Path:
    if movies_csv.exists():
        return movies_csv

    # Common locations depending on where the command is run from.
    candidates = [
        Path("ml-latest-small/movies.csv"),
        Path("../ml-latest-small/movies.csv"),
        Path("data/ml-latest-small/movies.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            logger.info("Resolved movies.csv via fallback path: %s", candidate)
            return candidate

    checked = ", ".join(str(p) for p in [movies_csv, *candidates])
    raise FileNotFoundError(
        "movies.csv was not found. Checked paths: "
        f"{checked}. Pass --movies-csv explicitly if needed."
    )


def resolve_tags_path(tags_csv: Path) -> Path | None:
    if tags_csv.exists():
        return tags_csv
    candidates = [
        Path("ml-latest-small/tags.csv"),
        Path("../ml-latest-small/tags.csv"),
        Path("data/ml-latest-small/tags.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            logger.info("Resolved tags.csv via fallback path: %s", candidate)
            return candidate
    return None


def normalize_title_for_content(title: str) -> str:
    # Remove year suffix to keep semantic title words only.
    cleaned = re.sub(r"\(\d{4}\)$", "", title).strip().lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def build_content_features(movies_df: pd.DataFrame, tags_df: pd.DataFrame | None) -> pd.DataFrame:
    df = movies_df.copy()
    df["genres"] = df["genres"].fillna("").replace("(no genres listed)", "")
    df["title_tokens"] = df["title"].fillna("").map(normalize_title_for_content)

    if tags_df is not None and not tags_df.empty:
        tags_agg = (
            tags_df.assign(tag=tags_df["tag"].fillna("").str.lower())
            .groupby("movieId")["tag"]
            .apply(lambda s: " ".join(t for t in s if t))
            .reset_index()
            .rename(columns={"tag": "tags_text"})
        )
        df = df.merge(tags_agg, on="movieId", how="left")
    else:
        df["tags_text"] = ""

    df["tags_text"] = df["tags_text"].fillna("")
    # Genres are repeated to keep them influential while still using richer metadata.
    df["content"] = (
        df["genres"] + " " + df["genres"] + " " + df["title_tokens"] + " " + df["tags_text"]
    ).str.strip()
    return df


def load_movies(movies_csv: Path, tags_csv: Path) -> pd.DataFrame:
    resolved_movies_path = resolve_movies_path(movies_csv)
    logger.info("Loading movies dataset from: %s", resolved_movies_path)
    movies_df = pd.read_csv(resolved_movies_path)

    resolved_tags_path = resolve_tags_path(tags_csv)
    tags_df: pd.DataFrame | None = None
    if resolved_tags_path is not None:
        logger.info("Loading tags dataset from: %s", resolved_tags_path)
        tags_df = pd.read_csv(resolved_tags_path)
    else:
        logger.warning("tags.csv not found; running with genres/title only.")

    enriched_df = build_content_features(movies_df, tags_df)
    logger.info("Prepared content features for %d movies", len(enriched_df))
    return enriched_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Content-based movie recommender")
    parser.add_argument(
        "--movies-csv",
        type=Path,
        default=Path("data/ml-latest-small/movies.csv"),
        help="Path to MovieLens movies.csv",
    )
    parser.add_argument(
        "--title",
        type=str,
        required=True,
        help="Movie title to use as query",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of recommendations to return",
    )
    parser.add_argument(
        "--tags-csv",
        type=Path,
        default=Path("data/ml-latest-small/tags.csv"),
        help="Path to MovieLens tags.csv (optional, improves quality)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Enable trace logs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.trace else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )
    movies_df = load_movies(args.movies_csv, args.tags_csv)
    recommender = ContentBasedRecommender(movies_df)
    recommendations = recommender.recommend(args.title, args.top_k)

    print(f"\nRecommendations for: {args.title}\n")
    for rank, rec in enumerate(recommendations, start=1):
        print(f"{rank:02d}. {rec.title} (movieId={rec.item_id}, score={rec.score:.4f})")


if __name__ == "__main__":
    main()
