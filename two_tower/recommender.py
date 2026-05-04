from __future__ import annotations

import argparse
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


@dataclass
class TwoTowerRecommendation:
    movie_id: int
    title: str
    score: float


@dataclass
class BusinessMetrics:
    catalog_coverage: float
    avg_recommendation_popularity: float
    novelty_bits: float


@dataclass
class UserBusinessMetrics:
    avg_recommendation_popularity: float
    novelty_bits: float


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        hidden_dim: int,
        content_dim: int,
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.item_content_proj = nn.Linear(content_dim, embedding_dim)
        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.item_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.05)
        nn.init.xavier_uniform_(self.item_content_proj.weight)
        nn.init.zeros_(self.item_content_proj.bias)
        for layer in [self.user_tower[0], self.user_tower[2], self.item_tower[0], self.item_tower[2]]:
            assert isinstance(layer, nn.Linear)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode_users(self, user_idx: torch.Tensor) -> torch.Tensor:
        base = self.user_embedding(user_idx)
        vec = self.user_tower(base)
        return nn.functional.normalize(vec, dim=-1)

    def encode_items(self, item_idx: torch.Tensor, item_content: torch.Tensor) -> torch.Tensor:
        base = self.item_embedding(item_idx) + self.item_content_proj(item_content)
        vec = self.item_tower(base)
        return nn.functional.normalize(vec, dim=-1)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor, item_content: torch.Tensor) -> torch.Tensor:
        user_vec = self.encode_users(user_idx)
        item_vec = self.encode_items(item_idx, item_content)
        return (user_vec * item_vec).sum(dim=-1)


class TwoTowerRecommender:
    def __init__(
        self,
        ratings_df: pd.DataFrame,
        movies_df: pd.DataFrame,
        tags_df: pd.DataFrame,
        min_rating: float = 4.0,
        min_user_interactions: int = 5,
        seed: int = 42,
        max_tag_features: int = 500,
    ) -> None:
        required_rating_columns = {"userId", "movieId", "rating", "timestamp"}
        missing = required_rating_columns - set(ratings_df.columns)
        if missing:
            raise ValueError(f"ratings.csv is missing required columns: {', '.join(sorted(missing))}")

        required_movie_columns = {"movieId", "title"}
        missing = required_movie_columns - set(movies_df.columns)
        if missing:
            raise ValueError(f"movies.csv is missing required columns: {', '.join(sorted(missing))}")
        required_tag_columns = {"movieId", "tag"}
        missing = required_tag_columns - set(tags_df.columns)
        if missing:
            raise ValueError(f"tags.csv is missing required columns: {', '.join(sorted(missing))}")

        self.seed = seed
        self.min_rating = float(min_rating)
        self.min_user_interactions = int(min_user_interactions)
        self.max_tag_features = int(max_tag_features)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        interactions = ratings_df.loc[ratings_df["rating"] >= float(min_rating), ["userId", "movieId", "timestamp"]].copy()
        interactions.sort_values(["userId", "timestamp", "movieId"], inplace=True)
        interactions = interactions.drop_duplicates(subset=["userId", "movieId"], keep="last")

        user_counts = interactions.groupby("userId").size()
        keep_users = set(user_counts[user_counts >= int(min_user_interactions)].index.tolist())
        interactions = interactions[interactions["userId"].isin(keep_users)].copy()
        if interactions.empty:
            raise ValueError("No interactions left after filtering. Lower --min-rating or --min-user-interactions.")

        movie_counts = interactions.groupby("movieId").size()
        keep_movies = set(movie_counts[movie_counts >= 1].index.tolist())
        interactions = interactions[interactions["movieId"].isin(keep_movies)].copy()

        users = sorted(interactions["userId"].unique().tolist())
        items = sorted(interactions["movieId"].unique().tolist())
        self.user_to_idx = {uid: i for i, uid in enumerate(users)}
        self.idx_to_user = {i: uid for uid, i in self.user_to_idx.items()}
        self.item_to_idx = {mid: i for i, mid in enumerate(items)}
        self.idx_to_item = {i: mid for mid, i in self.item_to_idx.items()}
        self.movie_titles = movies_df.drop_duplicates("movieId").set_index("movieId")["title"].to_dict()
        self.item_content_matrix = self._build_item_content_matrix(
            movies_df=movies_df,
            tags_df=tags_df,
            max_tag_features=max(self.max_tag_features, 1),
        )

        interactions["user_idx"] = interactions["userId"].map(self.user_to_idx)
        interactions["item_idx"] = interactions["movieId"].map(self.item_to_idx)
        self.interactions = interactions
        item_counts = self.interactions.groupby("item_idx").size().to_dict()
        self.item_popularity_count = {int(item_idx): int(cnt) for item_idx, cnt in item_counts.items()}
        total_item_interactions = float(sum(self.item_popularity_count.values()))
        self.item_popularity_prob = {
            int(item_idx): float(cnt) / max(total_item_interactions, 1.0)
            for item_idx, cnt in self.item_popularity_count.items()
        }

        self.train_user_items: dict[int, set[int]] = {}
        self.val_user_target: dict[int, int] = {}
        self.train_pairs: list[tuple[int, int]] = []
        self.model: TwoTowerModel | None = None
        self._split_train_val()

    @staticmethod
    def _infer_model_dims_from_state_dict(
        state_dict: dict[str, torch.Tensor],
    ) -> tuple[int, int, int, int, int]:
        user_emb_shape = state_dict["user_embedding.weight"].shape
        item_emb_shape = state_dict["item_embedding.weight"].shape
        user_hidden_shape = state_dict["user_tower.0.weight"].shape
        item_content_proj_shape = state_dict["item_content_proj.weight"].shape
        num_users, embedding_dim = int(user_emb_shape[0]), int(user_emb_shape[1])
        num_items = int(item_emb_shape[0])
        hidden_dim = int(user_hidden_shape[0])
        content_dim = int(item_content_proj_shape[1])
        return num_users, num_items, embedding_dim, hidden_dim, content_dim

    @staticmethod
    def _tokenize_tag(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", str(text).lower())

    def _build_item_content_matrix(
        self,
        movies_df: pd.DataFrame,
        tags_df: pd.DataFrame,
        max_tag_features: int,
    ) -> np.ndarray:
        movie_ids_sorted = [self.idx_to_item[i] for i in range(len(self.idx_to_item))]
        idx_by_movie_id = {movie_id: idx for idx, movie_id in enumerate(movie_ids_sorted)}

        movie_meta = movies_df.drop_duplicates("movieId")[["movieId", "genres"]].copy()
        movie_meta["genres"] = movie_meta["genres"].fillna("(no genres listed)")

        genre_set: set[str] = set()
        for genres in movie_meta["genres"].tolist():
            for g in str(genres).split("|"):
                g = g.strip().lower()
                if g and g != "(no genres listed)":
                    genre_set.add(g)
        genre_list = sorted(genre_set)
        genre_to_col = {g: i for i, g in enumerate(genre_list)}

        tag_counter: dict[str, int] = {}
        tags_filtered = tags_df[tags_df["movieId"].isin(idx_by_movie_id.keys())][["movieId", "tag"]].copy()
        tags_filtered["tag"] = tags_filtered["tag"].fillna("")
        for tag_text in tags_filtered["tag"].tolist():
            for tok in self._tokenize_tag(tag_text):
                tag_counter[tok] = tag_counter.get(tok, 0) + 1
        top_tags = sorted(tag_counter.items(), key=lambda x: (-x[1], x[0]))[:max_tag_features]
        tag_vocab = [tok for tok, _ in top_tags]
        tag_to_col = {tok: i for i, tok in enumerate(tag_vocab)}

        content_dim = len(genre_list) + len(tag_vocab)
        if content_dim == 0:
            return np.zeros((len(movie_ids_sorted), 1), dtype=np.float32)
        content = np.zeros((len(movie_ids_sorted), content_dim), dtype=np.float32)

        for row in movie_meta.itertuples(index=False):
            movie_id = int(row.movieId)
            item_idx = idx_by_movie_id.get(movie_id)
            if item_idx is None:
                continue
            for g in str(row.genres).split("|"):
                g = g.strip().lower()
                if g in genre_to_col:
                    content[item_idx, genre_to_col[g]] = 1.0

        tag_offset = len(genre_list)
        for row in tags_filtered.itertuples(index=False):
            movie_id = int(row.movieId)
            item_idx = idx_by_movie_id.get(movie_id)
            if item_idx is None:
                continue
            for tok in self._tokenize_tag(row.tag):
                col = tag_to_col.get(tok)
                if col is not None:
                    content[item_idx, tag_offset + col] += 1.0

        # L2-normalize each item content vector for stable projection.
        norms = np.linalg.norm(content, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (content / norms).astype(np.float32)

    def _gather_item_content(self, item_indices: torch.Tensor, device: str) -> torch.Tensor:
        content_np = self.item_content_matrix[item_indices.detach().cpu().numpy()]
        return torch.tensor(content_np, dtype=torch.float32, device=device)

    def _split_train_val(self) -> None:
        train_pairs: list[tuple[int, int]] = []
        train_user_items: dict[int, set[int]] = {}
        val_user_target: dict[int, int] = {}

        grouped = self.interactions.groupby("user_idx")
        for user_idx, grp in grouped:
            grp_sorted = grp.sort_values("timestamp")
            item_indices = grp_sorted["item_idx"].astype(int).tolist()
            if len(item_indices) < 2:
                continue
            val_item = item_indices[-1]
            train_items = item_indices[:-1]
            train_user_items[user_idx] = set(train_items)
            val_user_target[user_idx] = int(val_item)
            for item_idx in train_items:
                train_pairs.append((int(user_idx), int(item_idx)))

        if not train_pairs:
            raise ValueError("Not enough data after split. Reduce filtering thresholds.")
        self.train_pairs = train_pairs
        self.train_user_items = train_user_items
        self.val_user_target = val_user_target
        logger.info(
            "Prepared interactions: train_pairs=%d, validation_users=%d",
            len(self.train_pairs),
            len(self.val_user_target),
        )

    def _sample_negatives(self, user_idx: int, positives: set[int], count: int, num_items: int, rng: np.random.Generator) -> list[int]:
        negatives: list[int] = []
        if len(positives) >= num_items:
            return negatives
        while len(negatives) < count:
            candidate = int(rng.integers(0, num_items))
            if candidate not in positives:
                negatives.append(candidate)
        return negatives

    def _build_train_loader(self, negatives_per_positive: int, batch_size: int) -> DataLoader:
        rng = np.random.default_rng(self.seed)
        users: list[int] = []
        items: list[int] = []
        labels: list[float] = []
        num_items = len(self.item_to_idx)

        for user_idx, item_idx in self.train_pairs:
            users.append(user_idx)
            items.append(item_idx)
            labels.append(1.0)

            user_positives = self.train_user_items[user_idx]
            negatives = self._sample_negatives(
                user_idx=user_idx,
                positives=user_positives,
                count=max(negatives_per_positive, 0),
                num_items=num_items,
                rng=rng,
            )
            for neg_item in negatives:
                users.append(user_idx)
                items.append(neg_item)
                labels.append(0.0)

        dataset = TensorDataset(
            torch.tensor(users, dtype=torch.long),
            torch.tensor(items, dtype=torch.long),
            torch.tensor(labels, dtype=torch.float32),
        )
        return DataLoader(dataset, batch_size=max(batch_size, 1), shuffle=True)

    def fit(
        self,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        epochs: int = 10,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        batch_size: int = 1024,
        negatives_per_positive: int = 4,
        device: str = "cpu",
    ) -> None:
        model = TwoTowerModel(
            num_users=len(self.user_to_idx),
            num_items=len(self.item_to_idx),
            embedding_dim=max(embedding_dim, 8),
            hidden_dim=max(hidden_dim, 8),
            content_dim=int(self.item_content_matrix.shape[1]),
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.BCEWithLogitsLoss()

        for epoch in range(1, max(epochs, 1) + 1):
            model.train()
            loader = self._build_train_loader(
                negatives_per_positive=negatives_per_positive,
                batch_size=batch_size,
            )
            total_loss = 0.0
            total_examples = 0
            for user_batch, item_batch, label_batch in loader:
                user_batch = user_batch.to(device)
                item_batch = item_batch.to(device)
                label_batch = label_batch.to(device)

                optimizer.zero_grad()
                item_content_batch = self._gather_item_content(item_batch, device=device)
                logits = model(user_batch, item_batch, item_content_batch)
                loss = criterion(logits, label_batch)
                loss.backward()
                optimizer.step()

                batch_size_current = int(label_batch.shape[0])
                total_examples += batch_size_current
                total_loss += float(loss.item()) * batch_size_current

            avg_loss = total_loss / max(total_examples, 1)
            recall10 = self.evaluate_recall_at_k(model=model, k=10, device=device)
            logger.info("Epoch %02d | loss=%.4f | recall@10=%.4f", epoch, avg_loss, recall10)

        self.model = model.eval()

    def save_checkpoint(self, checkpoint_path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Model is not trained yet. Nothing to save.")
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "metadata": {
                "num_users": len(self.user_to_idx),
                "num_items": len(self.item_to_idx),
                "seed": self.seed,
                "min_rating": self.min_rating,
                "min_user_interactions": self.min_user_interactions,
            },
        }
        torch.save(payload, checkpoint_path)
        logger.info("Saved checkpoint to %s", checkpoint_path)

    def load_checkpoint(self, checkpoint_path: Path, device: str = "cpu") -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location=device)
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        if not isinstance(state_dict, dict):
            raise ValueError("Invalid checkpoint format: expected a state_dict payload.")

        num_users, num_items, embedding_dim, hidden_dim, content_dim = self._infer_model_dims_from_state_dict(
            state_dict
        )
        if num_users != len(self.user_to_idx) or num_items != len(self.item_to_idx):
            raise ValueError(
                "Checkpoint is incompatible with current dataset preprocessing "
                f"(checkpoint users/items={num_users}/{num_items}, current={len(self.user_to_idx)}/{len(self.item_to_idx)})."
            )
        if content_dim != int(self.item_content_matrix.shape[1]):
            raise ValueError(
                "Checkpoint is incompatible with current content features "
                f"(checkpoint content_dim={content_dim}, current={int(self.item_content_matrix.shape[1])})."
            )

        model = TwoTowerModel(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            content_dim=content_dim,
        ).to(device)
        model.load_state_dict(state_dict)
        self.model = model.eval()
        logger.info("Loaded checkpoint from %s", checkpoint_path)

    def evaluate_recall_at_k(self, model: TwoTowerModel, k: int, device: str = "cpu") -> float:
        model.eval()
        k = max(k, 1)
        hits = 0
        total = 0
        for user_idx, true_item in self.val_user_target.items():
            topk_idx = self._topk_item_indices_for_user_idx(model=model, user_idx=user_idx, k=k, device=device)
            if int(true_item) in topk_idx:
                hits += 1
            total += 1

        return float(hits / max(total, 1))

    def _topk_item_indices_for_user_idx(
        self,
        model: TwoTowerModel,
        user_idx: int,
        k: int,
        device: str = "cpu",
    ) -> list[int]:
        model.eval()
        k = max(k, 1)
        num_items = len(self.item_to_idx)
        with torch.no_grad():
            all_item_idx = torch.arange(num_items, device=device, dtype=torch.long)
            all_item_content = self._gather_item_content(all_item_idx, device=device)
            all_item_vecs = model.encode_items(all_item_idx, all_item_content)
            user_tensor = torch.tensor([user_idx], device=device, dtype=torch.long)
            user_vec = model.encode_users(user_tensor)[0]
            scores = torch.matmul(all_item_vecs, user_vec)

            seen = self.train_user_items.get(user_idx, set())
            if seen:
                seen_tensor = torch.tensor(list(seen), dtype=torch.long, device=device)
                scores[seen_tensor] = -1e9

            topk_idx = torch.topk(scores, min(k, num_items)).indices.cpu().numpy().tolist()
        return [int(x) for x in topk_idx]

    def evaluate_business_metrics(self, model: TwoTowerModel, k: int, device: str = "cpu") -> BusinessMetrics:
        k = max(k, 1)
        recommended_item_indices: list[int] = []

        for user_idx in self.val_user_target:
            topk_idx = self._topk_item_indices_for_user_idx(model=model, user_idx=user_idx, k=k, device=device)
            recommended_item_indices.extend(topk_idx)

        if not recommended_item_indices:
            return BusinessMetrics(catalog_coverage=0.0, avg_recommendation_popularity=0.0, novelty_bits=0.0)

        unique_recommended = len(set(recommended_item_indices))
        total_items = len(self.item_to_idx)
        catalog_coverage = float(unique_recommended / max(total_items, 1))
        avg_recommendation_popularity, novelty_bits = self._popularity_and_novelty(recommended_item_indices)

        return BusinessMetrics(
            catalog_coverage=catalog_coverage,
            avg_recommendation_popularity=avg_recommendation_popularity,
            novelty_bits=novelty_bits,
        )

    def evaluate_user_business_metrics(
        self,
        model: TwoTowerModel,
        user_id: int,
        k: int,
        device: str = "cpu",
    ) -> UserBusinessMetrics:
        if user_id not in self.user_to_idx:
            raise ValueError(f"userId={user_id} not found after filtering.")
        user_idx = self.user_to_idx[user_id]
        topk_indices = self._topk_item_indices_for_user_idx(model=model, user_idx=user_idx, k=k, device=device)
        avg_recommendation_popularity, novelty_bits = self._popularity_and_novelty(topk_indices)
        return UserBusinessMetrics(
            avg_recommendation_popularity=avg_recommendation_popularity,
            novelty_bits=novelty_bits,
        )

    def _popularity_and_novelty(self, item_indices: list[int]) -> tuple[float, float]:
        popularity_values = [float(self.item_popularity_count.get(idx, 0)) for idx in item_indices]
        avg_recommendation_popularity = float(np.mean(popularity_values)) if popularity_values else 0.0

        # Higher novelty means recommendations lean less toward very popular items.
        novelty_bits_values: list[float] = []
        for idx in item_indices:
            p = float(self.item_popularity_prob.get(idx, 1e-12))
            novelty_bits_values.append(float(-np.log2(max(p, 1e-12))))
        novelty_bits = float(np.mean(novelty_bits_values)) if novelty_bits_values else 0.0
        return avg_recommendation_popularity, novelty_bits

    def recommend_for_user(self, user_id: int, top_k: int = 10, device: str = "cpu") -> list[TwoTowerRecommendation]:
        if self.model is None:
            raise RuntimeError("Model is not trained yet. Call fit() first.")
        if user_id not in self.user_to_idx:
            raise ValueError(f"userId={user_id} not found after filtering.")

        user_idx = self.user_to_idx[user_id]
        model = self.model.to(device).eval()
        num_items = len(self.item_to_idx)

        with torch.no_grad():
            all_item_idx = torch.arange(num_items, device=device, dtype=torch.long)
            all_item_content = self._gather_item_content(all_item_idx, device=device)
            all_item_vecs = model.encode_items(all_item_idx, all_item_content)
            user_tensor = torch.tensor([user_idx], device=device, dtype=torch.long)
            user_vec = model.encode_users(user_tensor)[0]
            scores = torch.matmul(all_item_vecs, user_vec)

            seen = self.train_user_items.get(user_idx, set())
            if user_idx in self.val_user_target:
                seen = seen | {self.val_user_target[user_idx]}
            if seen:
                seen_tensor = torch.tensor(list(seen), dtype=torch.long, device=device)
                scores[seen_tensor] = -1e9

            topk = torch.topk(scores, min(max(top_k, 1), num_items))
            item_indices = topk.indices.cpu().numpy().tolist()
            item_scores = topk.values.cpu().numpy().tolist()

        recs: list[TwoTowerRecommendation] = []
        for item_idx, score in zip(item_indices, item_scores):
            movie_id = int(self.idx_to_item[int(item_idx)])
            title = self.movie_titles.get(movie_id, f"movieId={movie_id}")
            recs.append(TwoTowerRecommendation(movie_id=movie_id, title=title, score=float(score)))
        return recs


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


def load_data(ratings_csv: Path, movies_csv: Path, tags_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    resolved_tags = resolve_path(
        tags_csv,
        ["ml-latest-small/tags.csv", "../ml-latest-small/tags.csv"],
        "tags.csv",
    )
    return pd.read_csv(resolved_ratings), pd.read_csv(resolved_movies), pd.read_csv(resolved_tags)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-Tower movie recommender (implicit feedback)")
    parser.add_argument("--user-id", type=int, required=True, help="Target userId for recommendation output")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommended movies to print")
    parser.add_argument("--min-rating", type=float, default=4.0, help="Ratings >= this value become positive interactions")
    parser.add_argument(
        "--min-user-interactions",
        type=int,
        default=5,
        help="Minimum number of positive interactions required per user",
    )
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding size for each tower")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer size for each tower")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=1024, help="Training batch size")
    parser.add_argument("--negatives-per-positive", type=int, default=4, help="Negative samples per positive sample")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-6, help="Adam weight decay")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--eval-k", type=int, default=10, help="Recall@K for validation reporting")
    parser.add_argument(
        "--business-k",
        type=int,
        default=10,
        help="Top-K cutoff for business metrics (coverage, popularity bias, novelty)",
    )
    parser.add_argument(
        "--save-checkpoint",
        type=Path,
        default=None,
        help="Optional path to save trained model checkpoint (e.g., ./checkpoints/two_tower.pt)",
    )
    parser.add_argument(
        "--load-checkpoint",
        type=Path,
        default=None,
        help="Optional path to load model checkpoint before inference/training",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training step (requires --load-checkpoint)",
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
        "--tags-csv",
        type=Path,
        default=Path("data/ml-latest-small/tags.csv"),
        help="Path to tags.csv",
    )
    parser.add_argument(
        "--max-tag-features",
        type=int,
        default=500,
        help="Maximum number of frequent tag tokens used as item content features",
    )
    parser.add_argument("--trace", action="store_true", help="Enable info logs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.trace else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    ratings_df, movies_df, tags_df = load_data(args.ratings_csv, args.movies_csv, args.tags_csv)
    recommender = TwoTowerRecommender(
        ratings_df=ratings_df,
        movies_df=movies_df,
        tags_df=tags_df,
        min_rating=args.min_rating,
        min_user_interactions=args.min_user_interactions,
        seed=args.seed,
        max_tag_features=args.max_tag_features,
    )

    if args.load_checkpoint is not None:
        recommender.load_checkpoint(checkpoint_path=args.load_checkpoint, device=device)

    if args.skip_train and args.load_checkpoint is None:
        raise ValueError("--skip-train requires --load-checkpoint.")

    if not args.skip_train:
        recommender.fit(
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            negatives_per_positive=args.negatives_per_positive,
            device=device,
        )
        if args.save_checkpoint is not None:
            recommender.save_checkpoint(args.save_checkpoint)

    assert recommender.model is not None
    recall = recommender.evaluate_recall_at_k(recommender.model, k=args.eval_k, device=device)
    global_business = recommender.evaluate_business_metrics(recommender.model, k=args.business_k, device=device)
    user_business = recommender.evaluate_user_business_metrics(
        recommender.model,
        user_id=args.user_id,
        k=args.business_k,
        device=device,
    )
    recommendations = recommender.recommend_for_user(user_id=args.user_id, top_k=args.top_k, device=device)

    print(f"\nValidation Recall@{args.eval_k}: {recall:.4f}")
    print(f"Global business catalog_coverage@{args.business_k}: {global_business.catalog_coverage:.4f}")
    print(
        f"Global business avg_recommendation_popularity@{args.business_k}: "
        f"{global_business.avg_recommendation_popularity:.2f}"
    )
    print(f"Global business novelty_bits@{args.business_k}: {global_business.novelty_bits:.4f}")
    print(
        f"User business avg_recommendation_popularity@{args.business_k}: "
        f"{user_business.avg_recommendation_popularity:.2f}"
    )
    print(f"User business novelty_bits@{args.business_k}: {user_business.novelty_bits:.4f}")
    print(f"Recommendations for userId={args.user_id}\n")
    for rank, rec in enumerate(recommendations, start=1):
        print(f"{rank:02d}. {rec.title} (movieId={rec.movie_id}, score={rec.score:.4f})")


if __name__ == "__main__":
    main()
