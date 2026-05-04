from __future__ import annotations

import argparse
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class GraphRecommendation:
    movie_id: int
    title: str
    score: float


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


def parse_genres(genres_cell: str) -> list[str]:
    if pd.isna(genres_cell) or str(genres_cell).strip() == "(no genres listed)":
        return []
    return [g.strip() for g in str(genres_cell).split("|") if g.strip()]


class HeteroUserMovieGenreModel(nn.Module):
    """LightGCN-style linear propagation on User–Movie and Movie–Genre edges (undirected)."""

    def __init__(
        self,
        num_nodes: int,
        embedding_dim: int,
        adj_indices: torch.Tensor,
        adj_values: torch.Tensor,
        n_layers: int,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.embedding = nn.Embedding(num_nodes, embedding_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.register_buffer("adj_indices", adj_indices, persistent=False)
        self.register_buffer("adj_values", adj_values, persistent=False)
        self.num_nodes = num_nodes
        self._adj: torch.Tensor | None = None

    def _get_adj(self) -> torch.Tensor:
        if self._adj is None or self._adj.device != self.embedding.weight.device:
            self._adj = torch.sparse_coo_tensor(
                self.adj_indices,
                self.adj_values,
                (self.num_nodes, self.num_nodes),
                device=self.embedding.weight.device,
            ).coalesce()
        return self._adj

    def forward_all(self) -> torch.Tensor:
        x = self.embedding.weight
        out_layers = [x]
        h = x
        adj = self._get_adj()
        for _ in range(self.n_layers):
            h = torch.sparse.mm(adj, h)
            out_layers.append(h)
        return torch.stack(out_layers, dim=0).mean(dim=0)


class HeterogeneousGraphRecommender:
    """
    User–Movie (from ratings) and Movie–Genre (from movies.csv) heterogeneous graph.
    Embeddings are learned with BPR on user–movie interactions and LightGCN propagation
    over the combined undirected adjacency.
    """

    def __init__(
        self,
        ratings_df: pd.DataFrame,
        movies_df: pd.DataFrame,
        embedding_dim: int = 64,
        n_layers: int = 2,
        seed: int = 42,
        min_rating: float | None = None,
    ) -> None:
        required_rating_columns = {"userId", "movieId"}
        missing = required_rating_columns - set(ratings_df.columns)
        if missing:
            raise ValueError(f"ratings.csv is missing required columns: {', '.join(sorted(missing))}")

        required_movie_columns = {"movieId", "title", "genres"}
        missing = required_movie_columns - set(movies_df.columns)
        if missing:
            raise ValueError(f"movies.csv is missing required columns: {', '.join(sorted(missing))}")

        self.seed = seed
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        ratings = ratings_df[["userId", "movieId"]].copy()
        if min_rating is not None and "rating" in ratings_df.columns:
            ratings = ratings_df[ratings_df["rating"] >= float(min_rating)][["userId", "movieId"]].copy()

        movies = movies_df[["movieId", "title", "genres"]].drop_duplicates(subset=["movieId"]).copy()

        self.raw_user_ids = np.sort(ratings["userId"].unique())
        self.raw_movie_ids = np.sort(movies["movieId"].unique())
        self.user_id_to_idx = {int(u): i for i, u in enumerate(self.raw_user_ids)}
        self.movie_id_to_idx = {int(m): i for i, m in enumerate(self.raw_movie_ids)}

        all_genres: set[str] = set()
        for g in movies["genres"]:
            all_genres.update(parse_genres(g))
        self.genre_list = sorted(all_genres)
        self.genre_to_idx = {g: i for i, g in enumerate(self.genre_list)}

        self.n_users = len(self.user_id_to_idx)
        self.n_movies = len(self.movie_id_to_idx)
        self.n_genres = len(self.genre_list)
        self.n_nodes = self.n_users + self.n_movies + self.n_genres
        self._user_offset = 0
        self._movie_offset = self.n_users
        self._genre_offset = self.n_users + self.n_movies

        self.movies_df = movies
        self.movie_titles = movies.set_index("movieId")["title"].to_dict()

        ratings = ratings[
            ratings["userId"].isin(self.user_id_to_idx.keys()) & ratings["movieId"].isin(self.movie_id_to_idx.keys())
        ]

        self.user_positive_movies: dict[int, set[int]] = {i: set() for i in range(self.n_users)}
        pairs_um: set[tuple[int, int]] = set()
        for row in ratings.itertuples(index=False):
            u_idx = self.user_id_to_idx[int(row.userId)]
            m_idx = self.movie_id_to_idx[int(row.movieId)]
            self.user_positive_movies[u_idx].add(m_idx)
            gu = u_idx
            gm = self._movie_offset + m_idx
            pairs_um.add((gu, gm))

        pairs_mg: set[tuple[int, int]] = set()
        for row in movies.itertuples(index=False):
            mid = int(row.movieId)
            if mid not in self.movie_id_to_idx:
                continue
            m_idx = self.movie_id_to_idx[mid]
            gm = self._movie_offset + m_idx
            for genre in parse_genres(row.genres):
                if genre not in self.genre_to_idx:
                    continue
                gg = self._genre_offset + self.genre_to_idx[genre]
                pairs_mg.add((gm, gg))

        neighbors: list[set[int]] = [set() for _ in range(self.n_nodes)]
        for i, j in pairs_um:
            neighbors[i].add(j)
            neighbors[j].add(i)
        for i, j in pairs_mg:
            neighbors[i].add(j)
            neighbors[j].add(i)

        deg = np.array([max(1, len(neighbors[i])) for i in range(self.n_nodes)], dtype=np.int64)

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for i, j in pairs_um:
            w = 1.0 / float(np.sqrt(deg[i] * deg[j]))
            rows.extend((i, j))
            cols.extend((j, i))
            vals.extend((w, w))
        for i, j in pairs_mg:
            w = 1.0 / float(np.sqrt(deg[i] * deg[j]))
            rows.extend((i, j))
            cols.extend((j, i))
            vals.extend((w, w))

        n_directed = len(rows)
        if n_directed == 0:
            raise ValueError("Graph has no edges after building User–Movie and Movie–Genre relations.")

        adj_indices = torch.tensor([rows, cols], dtype=torch.long)
        adj_values = torch.tensor(vals, dtype=torch.float32)

        self._model = HeteroUserMovieGenreModel(
            num_nodes=self.n_nodes,
            embedding_dim=embedding_dim,
            adj_indices=adj_indices,
            adj_values=adj_values,
            n_layers=n_layers,
        )
        self._device = torch.device("cpu")
        self._model.to(self._device)

        logger.info(
            "Hetero graph: users=%d movies=%d genres=%d nodes=%d directed_edges=%d layers=%d",
            self.n_users,
            self.n_movies,
            self.n_genres,
            self.n_nodes,
            n_directed,
            n_layers,
        )

    def fit(
        self,
        epochs: int = 120,
        batch_size: int = 1024,
        lr: float = 1e-3,
        reg_weight: float = 1e-4,
        device: str | None = None,
    ) -> None:
        if device is not None:
            self._device = torch.device(device)
        self._model.to(self._device)

        positives: list[tuple[int, int]] = []
        for u_idx, movies_set in self.user_positive_movies.items():
            for m_idx in movies_set:
                positives.append((u_idx, m_idx))
        if not positives:
            raise ValueError("No user–movie positive edges to train on.")

        opt = torch.optim.Adam(self._model.parameters(), lr=lr)
        movie_off = self._movie_offset

        for epoch in range(epochs):
            random.shuffle(positives)
            opt.zero_grad(set_to_none=True)
            emb = self._model.forward_all()
            chunk_losses: list[torch.Tensor] = []
            for start in range(0, len(positives), batch_size):
                batch = positives[start : start + batch_size]
                users = torch.tensor([p[0] for p in batch], dtype=torch.long, device=self._device)
                pos = torch.tensor([p[1] for p in batch], dtype=torch.long, device=self._device)
                neg = torch.randint(0, self.n_movies, (len(batch),), device=self._device)
                for i in range(len(batch)):
                    u = int(users[i].item())
                    m_neg = int(neg[i].item())
                    tries = 0
                    while m_neg in self.user_positive_movies[u] and tries < 50:
                        m_neg = int(torch.randint(0, self.n_movies, (1,), device=self._device).item())
                        tries += 1
                    neg[i] = m_neg

                u_emb = emb[users]
                pos_emb = emb[movie_off + pos]
                neg_emb = emb[movie_off + neg]
                pos_score = (u_emb * pos_emb).sum(dim=-1)
                neg_score = (u_emb * neg_emb).sum(dim=-1)
                chunk_losses.append(-F.logsigmoid(pos_score - neg_score).mean())

            loss = torch.stack(chunk_losses, dim=0).mean()
            reg = reg_weight * (self._model.embedding.weight**2).mean()
            (loss + reg).backward()
            opt.step()

            log_step = max(1, epochs // 10)
            if epoch == 0 or (epoch + 1) % log_step == 0 or epoch + 1 == epochs:
                logger.info("epoch %d/%d bpr_loss=%.4f", epoch + 1, epochs, float(loss.detach().item()))

    @torch.no_grad()
    def recommend(self, user_id: int, top_k: int = 10) -> list[GraphRecommendation]:
        if user_id not in self.user_id_to_idx:
            raise ValueError(f"userId={user_id} not found in training ratings")
        u_idx = self.user_id_to_idx[user_id]
        self._model.eval()
        emb = self._model.forward_all()
        u_vec = emb[u_idx]
        m_start = self._movie_offset
        movie_emb = emb[m_start : m_start + self.n_movies]
        scores = torch.mv(movie_emb, u_vec)

        seen = self.user_positive_movies[u_idx]
        for m_idx in seen:
            scores[m_idx] = -1e9

        k = min(top_k, int((scores > -1e8).sum().item()))
        if k <= 0:
            return []
        top_idx = torch.topk(scores, k=k).indices.cpu().numpy().tolist()
        out: list[GraphRecommendation] = []
        inv_movie = self.raw_movie_ids
        for m_idx in top_idx:
            mid = int(inv_movie[m_idx])
            out.append(
                GraphRecommendation(
                    movie_id=mid,
                    title=str(self.movie_titles.get(mid, f"movieId={mid}")),
                    score=float(scores[m_idx].item()),
                )
            )
        return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Heterogeneous User–Movie–Genre graph recommender (LightGCN + BPR)")
    p.add_argument("--user-id", type=int, help="If set, print top-k recommendations after training")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--ratings-csv", type=Path, default=Path("ml-latest-small/ratings.csv"))
    p.add_argument("--movies-csv", type=Path, default=Path("ml-latest-small/movies.csv"))
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--reg", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--implicit-threshold",
        type=float,
        default=None,
        help="If set, only ratings >= this value become user–movie edges",
    )
    p.add_argument("--device", type=str, default=None, help="e.g. cuda or cpu (default: cpu)")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
        try:
            torch.sparse.check_sparse_tensor_invariants(False)
        except Exception:
            pass
    args = parse_args()
    ratings, movies = load_data(args.ratings_csv, args.movies_csv)
    rec = HeterogeneousGraphRecommender(
        ratings_df=ratings,
        movies_df=movies,
        embedding_dim=args.embedding_dim,
        n_layers=args.n_layers,
        seed=args.seed,
        min_rating=args.implicit_threshold,
    )
    rec.fit(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        reg_weight=args.reg,
        device=args.device,
    )
    if args.user_id is not None:
        print("movieId\tscore\ttitle")
        for r in rec.recommend(args.user_id, top_k=args.top_k):
            print(f"{r.movie_id}\t{r.score:.4f}\t{r.title}")


if __name__ == "__main__":
    main()
