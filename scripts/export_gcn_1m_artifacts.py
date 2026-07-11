"""
export_gcn_1m_artifacts.py
==========================
Train HybridLightGCN trên MovieLens-1M và xuất bundle .pt tương thích
với AI-service (gcn_recommender.py).

Sự khác biệt so với 100k:
  - Dữ liệu: users.dat / movies.dat / ratings.dat (sep='::')
  - Genre: chuỗi pipe-separated (Action|Comedy|...) thay vì binary columns
  - User features: gender F/M map trực tiếp, occupation int, age bins
  - Item features: one-hot genre (18 class) — không có release_year_norm vì
    1M title đã chứa năm, nhưng ta vẫn extract để thêm vào feature
  - Output: gcn_1m_checkpoint.pt + gcn_1m_recommender_bundle.pt
"""
from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch import nn
from torch_geometric.data import Data


REPO_ROOT = Path(__file__).resolve().parent.parent

# 18 genre classes xuất hiện trong MovieLens-1M (bao gồm "Children's")
GENRE_COLUMNS_1M = [
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


# ─────────────────────────────────────────────
# Model (copy y chang từ export_gcn_100k — KHÔNG đổi interface)
# ─────────────────────────────────────────────

class HybridLightGCN(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_contexts: int,
        user_feature_dim: int,
        item_feature_dim: int,
        embedding_dim: int,
        num_layers: int,
        edge_dropout: float,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_contexts = num_contexts
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.edge_dropout = edge_dropout

        self.user_id_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_id_embedding = nn.Embedding(num_items, embedding_dim)
        self.context_id_embedding = nn.Embedding(max(num_contexts, 1), embedding_dim)

        self.user_feature_proj = nn.Sequential(
            nn.Linear(user_feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.item_feature_proj = nn.Sequential(
            nn.Linear(item_feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.context_feature_proj = nn.Linear(max(num_contexts, 1), embedding_dim, bias=False)

        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.context_bias = nn.Embedding(max(num_contexts, 1), 1)
        self.global_logit_bias = nn.Parameter(torch.zeros(1))

        self.register_buffer("context_eye", torch.eye(max(num_contexts, 1), dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.user_id_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)
        nn.init.xavier_uniform_(self.context_id_embedding.weight)
        for layer in self.user_feature_proj:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in self.item_feature_proj:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.context_feature_proj.weight)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        nn.init.zeros_(self.context_bias.weight)

    def initialize_priors(self, train_ratings: pd.DataFrame, positive_threshold: float) -> None:
        mean_rating = float(train_ratings["rating"].mean())
        base_prob = np.clip((mean_rating - 1.0) / 4.0, 1e-4, 1.0 - 1e-4)
        base_logit = float(np.log(base_prob / (1.0 - base_prob)))

        positive_counts = (
            train_ratings[train_ratings["rating"] >= positive_threshold]["movie_id"]
            .value_counts()
            .reindex(range(self.num_items), fill_value=0)
            .to_numpy(dtype=np.float32)
        )
        popularity_bias = np.log1p(positive_counts)
        popularity_bias = (popularity_bias - popularity_bias.mean()) / (popularity_bias.std() + 1e-8)
        popularity_bias *= 0.05

        with torch.no_grad():
            self.global_logit_bias.fill_(base_logit)
            self.item_bias.weight[:, 0] = torch.tensor(popularity_bias, dtype=torch.float32,
                                                        device=self.item_bias.weight.device)

    def initial_node_embeddings(self, user_features: torch.Tensor, item_features: torch.Tensor) -> torch.Tensor:
        device = user_features.device
        user_ids = torch.arange(self.num_users, device=device)
        item_ids = torch.arange(self.num_items, device=device)

        user_x = self.user_id_embedding(user_ids) + self.user_feature_proj(user_features)
        item_x = self.item_id_embedding(item_ids) + self.item_feature_proj(item_features)

        if self.num_contexts > 0:
            context_ids = torch.arange(self.num_contexts, device=device)
            context_features = self.context_eye[: self.num_contexts].to(device)
            context_x = self.context_id_embedding(context_ids) + self.context_feature_proj(context_features)
        else:
            context_x = user_features.new_zeros((0, self.embedding_dim))

        return torch.cat([user_x, item_x, context_x], dim=0)

    def propagate(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        if self.training and self.edge_dropout > 0.0 and edge_weight.numel():
            keep_mask = torch.rand(edge_weight.shape[0], device=edge_weight.device) >= self.edge_dropout
            if keep_mask.any():
                edge_index = edge_index[:, keep_mask]
                edge_weight = edge_weight[keep_mask] / max(1e-6, 1.0 - self.edge_dropout)

        row, col = edge_index
        degree = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        degree.index_add_(0, row, edge_weight)
        degree_inv_sqrt = degree.clamp(min=1e-8).pow(-0.5)
        normalized_weight = degree_inv_sqrt[row] * edge_weight * degree_inv_sqrt[col]

        layer_outputs = [x]
        propagated = x
        for _ in range(self.num_layers):
            aggregated = torch.zeros_like(propagated)
            aggregated.index_add_(0, row, propagated[col] * normalized_weight.unsqueeze(1))
            propagated = aggregated
            layer_outputs.append(propagated)

        return torch.stack(layer_outputs, dim=0).mean(dim=0)

    def forward(self, user_features: torch.Tensor, item_features: torch.Tensor, graph: Data) -> torch.Tensor:
        initial_x = self.initial_node_embeddings(user_features, item_features)
        return self.propagate(initial_x, graph.edge_index, graph.edge_weight)

    def split_embeddings(self, node_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user_embeddings = F.normalize(node_embeddings[: self.num_users], p=2, dim=1)
        item_start = self.num_users
        item_end = self.num_users + self.num_items
        item_embeddings = F.normalize(node_embeddings[item_start:item_end], p=2, dim=1)
        context_embeddings = node_embeddings[item_end:]
        if context_embeddings.numel():
            context_embeddings = F.normalize(context_embeddings, p=2, dim=1)
        return user_embeddings, item_embeddings, context_embeddings

    def raw_scores(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        context_embeddings: torch.Tensor | None = None,
        context_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        user_vec = user_embeddings[user_ids]
        item_vec = item_embeddings[item_ids]
        score = torch.sum(user_vec * item_vec, dim=1)

        if context_ids is not None and context_embeddings is not None and context_embeddings.numel():
            context_vec = context_embeddings[context_ids]
            score = score + 0.35 * torch.sum(context_vec * user_vec, dim=1)
            score = score + 0.35 * torch.sum(context_vec * item_vec, dim=1)
            score = score + self.context_bias(context_ids).squeeze(-1)

        score = score + self.user_bias(user_ids).squeeze(-1)
        score = score + self.item_bias(item_ids).squeeze(-1)
        score = score + self.global_logit_bias
        return score

    @staticmethod
    def logits_to_ratings(logits: torch.Tensor) -> torch.Tensor:
        return 1.0 + 4.0 * torch.sigmoid(logits)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_year(title: str) -> int | None:
    """Trích năm từ title dạng 'Toy Story (1995)'."""
    if isinstance(title, str):
        match = re.search(r"\((\d{4})\)$", title.strip())
        if match:
            return int(match.group(1))
    return None


def canonicalize_title(raw_title: str) -> str:
    title = raw_title or ""
    title = re.sub(r"\(\d{4}\)$", "", title).strip()
    title = re.sub(r",\s*(The|An|A)$", lambda m: f"{m.group(1)} {title[: m.start()].strip()}", title)
    title = title.lower().replace("&", " and ")
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    return re.sub(r"\s+", " ", title).strip()


# ─────────────────────────────────────────────
# Data loading — ML-1M
# ─────────────────────────────────────────────

def load_movielens_1m(folder_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(
        folder_path / "users.dat",
        sep="::",
        header=None,
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        engine="python",
        encoding="latin1",
    )

    movies = pd.read_csv(
        folder_path / "movies.dat",
        sep="::",
        header=None,
        names=["movie_id", "movie_title", "genres"],
        engine="python",
        encoding="latin1",
    )

    ratings = pd.read_csv(
        folder_path / "ratings.dat",
        sep="::",
        header=None,
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python",
        encoding="latin1",
    )
    return users, movies, ratings


def remap_ids(
    users: pd.DataFrame,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = users.copy()
    movies = movies.copy()
    ratings = ratings.copy()

    users["mapped_user_id"] = range(len(users))
    movies["mapped_movie_id"] = range(len(movies))

    user_map = dict(zip(users["user_id"], users["mapped_user_id"]))
    movie_map = dict(zip(movies["movie_id"], movies["mapped_movie_id"]))

    ratings["user_id"] = ratings["user_id"].map(user_map)
    ratings["movie_id"] = ratings["movie_id"].map(movie_map)

    users = users.drop(columns=["user_id", "zip_code"]).rename(columns={"mapped_user_id": "user_id"})
    movies = movies.drop(columns=["movie_id"]).rename(columns={"mapped_movie_id": "movie_id"})
    return users, movies, ratings


def add_temporal_features(ratings: pd.DataFrame) -> pd.DataFrame:
    ratings = ratings.copy()
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")
    ratings["day_of_week"] = ratings["timestamp"].dt.dayofweek
    ratings["hour"] = ratings["timestamp"].dt.hour
    ratings["time_of_day"] = pd.cut(
        ratings["hour"],
        bins=[0, 6, 12, 18, 24],
        labels=[0, 1, 2, 3],
        include_lowest=True,
    )
    ratings["month"] = ratings["timestamp"].dt.month
    ratings["is_weekend"] = ratings["day_of_week"].isin([5, 6]).astype(int)
    ratings["season"] = pd.cut(
        ratings["month"],
        bins=[0, 3, 6, 9, 12],
        labels=[0, 1, 2, 3],
    )
    return ratings


def build_movie_features_1m(movies: pd.DataFrame) -> tuple[torch.Tensor, list[str]]:
    """
    Xây dựng item feature matrix cho ML-1M.
    Feature = one-hot genre (18 dim) + release_year_norm (1 dim) = 19 dim tổng.
    """
    genre_matrix = np.zeros((len(movies), len(GENRE_COLUMNS_1M)), dtype=np.float32)
    genre_to_idx = {g: i for i, g in enumerate(GENRE_COLUMNS_1M)}

    for row_idx, genres_str in enumerate(movies["genres"]):
        if isinstance(genres_str, str):
            for g in genres_str.split("|"):
                g = g.strip()
                if g in genre_to_idx:
                    genre_matrix[row_idx, genre_to_idx[g]] = 1.0

    # Release year từ title
    year_values = movies["movie_title"].apply(extract_year).astype("float32")
    # Điền median cho các phim thiếu năm
    year_values = year_values.fillna(year_values.median())
    year_arr = year_values.to_numpy(dtype=np.float32)
    year_arr = (year_arr - year_arr.mean()) / (year_arr.std() + 1e-8)

    feature_matrix = np.concatenate([genre_matrix, year_arr.reshape(-1, 1)], axis=1)
    feature_names = GENRE_COLUMNS_1M + ["release_year_norm"]
    return torch.tensor(feature_matrix, dtype=torch.float32), feature_names


def build_user_features_1m(users: pd.DataFrame) -> torch.Tensor:
    """
    User features cho ML-1M: gender (F/M → 0/1) + age bins + occupation (one-hot).
    """
    users = users.copy()
    users["gender"] = users["gender"].map({"F": 0, "M": 1}).fillna(0).astype(int)

    bins = [0, 18, 30, 45, 60, 200]
    labels = list(range(len(bins) - 1))
    users["age"] = pd.cut(users["age"], bins=bins, labels=labels, right=False).astype(int)
    users["occupation"] = users["occupation"].astype(int)

    users_processed = pd.get_dummies(users[["gender", "age", "occupation"]])
    return torch.tensor(users_processed.values, dtype=torch.float32)


def preprocess_data_1m(
    users: pd.DataFrame,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    device: torch.device,
    val_ratio: float,
    test_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, torch.Tensor, torch.Tensor]:
    user_features = build_user_features_1m(users).to(device)
    movie_features, _ = build_movie_features_1m(movies)
    movie_features = movie_features.to(device)

    train_ratings, val_ratings, test_ratings = split_ratings_by_user(
        ratings, val_ratio=val_ratio, test_ratio=test_ratio
    )
    return train_ratings, val_ratings, test_ratings, user_features, movie_features


# ─────────────────────────────────────────────
# Metadata export (tương thích bundle format)
# ─────────────────────────────────────────────

def build_movie_metadata_1m(movies: pd.DataFrame) -> list[dict[str, object]]:
    metadata: list[dict[str, object]] = []
    for row in movies.to_dict(orient="records"):
        raw_genres = row.get("genres", "")
        genres = [g.strip() for g in raw_genres.split("|")] if isinstance(raw_genres, str) else []
        metadata.append(
            {
                "movielens_movie_id": int(row["movie_id"]),
                "title": row["movie_title"],
                "canonical_title": canonicalize_title(row["movie_title"]),
                "year": extract_year(row["movie_title"]),
                "release_date": None,
                "genres": genres,
            }
        )
    return metadata


# ─────────────────────────────────────────────
# Graph construction (copy từ 100k — logic không đổi)
# ─────────────────────────────────────────────

def build_bidirectional_edges(
    src_nodes: torch.Tensor,
    dst_nodes: torch.Tensor,
    edge_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    edge_index = torch.cat(
        [
            torch.stack([src_nodes, dst_nodes], dim=0),
            torch.stack([dst_nodes, src_nodes], dim=0),
        ],
        dim=1,
    )
    edge_weight = torch.cat([edge_weights, edge_weights], dim=0)
    return edge_index, edge_weight


def create_movie_knn_edges(
    movie_features: torch.Tensor,
    device: torch.device,
    top_k: int,
    similarity_threshold: float,
    max_edges: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if movie_features.numel() == 0:
        return (
            torch.empty((0, 2), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    normalized_features = F.normalize(movie_features.to(device), p=2, dim=1)
    similarity = normalized_features @ normalized_features.T
    similarity.fill_diagonal_(0.0)

    k = min(max(top_k, 1) + 1, similarity.shape[1])
    top_values, top_indices = torch.topk(similarity, k=k, dim=1)

    pair_to_weight: dict[tuple[int, int], float] = {}
    for movie_idx in range(similarity.shape[0]):
        for neighbor_idx, sim_value in zip(top_indices[movie_idx].tolist(), top_values[movie_idx].tolist()):
            if neighbor_idx == movie_idx or sim_value < similarity_threshold:
                continue
            left, right = sorted((movie_idx, neighbor_idx))
            current_value = pair_to_weight.get((left, right))
            if current_value is None or sim_value > current_value:
                pair_to_weight[(left, right)] = float(sim_value)

    if not pair_to_weight:
        return (
            torch.empty((0, 2), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    sorted_pairs = sorted(pair_to_weight.items(), key=lambda pair: pair[1], reverse=True)
    if max_edges > 0:
        sorted_pairs = sorted_pairs[:max_edges]

    edge_pairs = torch.tensor([list(pair) for pair, _ in sorted_pairs], dtype=torch.long, device=device)
    edge_weights = torch.tensor([weight for _, weight in sorted_pairs], dtype=torch.float32, device=device)
    return edge_pairs, edge_weights


def create_propagation_graph(
    ratings: pd.DataFrame,
    movie_features: torch.Tensor,
    num_users: int,
    num_items: int,
    num_contexts: int,
    device: torch.device,
    positive_threshold: float,
    item_knn_k: int,
    item_similarity_threshold: float,
    max_item_graph_edges: int,
    user_item_graph_weight: float,
    context_graph_weight: float,
    item_graph_weight: float,
) -> Data:
    graph_parts: list[torch.Tensor] = []
    weight_parts: list[torch.Tensor] = []

    positive_ratings = ratings[ratings["rating"] >= positive_threshold].copy()
    if positive_ratings.empty:
        positive_ratings = ratings.copy()

    if not positive_ratings.empty:
        user_ids = torch.tensor(positive_ratings["user_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=device)
        item_ids = torch.tensor(
            positive_ratings["movie_id"].to_numpy(dtype=np.int64) + num_users, dtype=torch.long, device=device
        )
        interaction_weight = torch.tensor(
            positive_ratings["rating"].to_numpy(dtype=np.float32) / 5.0 * user_item_graph_weight,
            dtype=torch.float32,
            device=device,
        )
        user_item_edges, user_item_weights = build_bidirectional_edges(user_ids, item_ids, interaction_weight)
        graph_parts.append(user_item_edges)
        weight_parts.append(user_item_weights)

        context_offset = num_users + num_items

        user_context = (
            positive_ratings.groupby(["user_id", "time_of_day"], observed=True)["rating"]
            .mean()
            .reset_index()
            .dropna()
        )
        if not user_context.empty:
            user_nodes = torch.tensor(user_context["user_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=device)
            context_nodes = torch.tensor(
                user_context["time_of_day"].cat.codes.to_numpy(dtype=np.int64) + context_offset,
                dtype=torch.long,
                device=device,
            )
            context_weights = torch.tensor(
                user_context["rating"].to_numpy(dtype=np.float32) / 5.0 * context_graph_weight,
                dtype=torch.float32,
                device=device,
            )
            user_ctx_edges, user_ctx_weights = build_bidirectional_edges(context_nodes, user_nodes, context_weights)
            graph_parts.append(user_ctx_edges)
            weight_parts.append(user_ctx_weights)

        item_context = (
            positive_ratings.groupby(["movie_id", "time_of_day"], observed=True)["rating"]
            .mean()
            .reset_index()
            .dropna()
        )
        if not item_context.empty:
            item_nodes = torch.tensor(
                item_context["movie_id"].to_numpy(dtype=np.int64) + num_users, dtype=torch.long, device=device
            )
            context_nodes_item = torch.tensor(
                item_context["time_of_day"].cat.codes.to_numpy(dtype=np.int64) + context_offset,
                dtype=torch.long,
                device=device,
            )
            ctx_weights_item = torch.tensor(
                item_context["rating"].to_numpy(dtype=np.float32) / 5.0 * context_graph_weight,
                dtype=torch.float32,
                device=device,
            )
            item_ctx_edges, item_ctx_weights = build_bidirectional_edges(
                context_nodes_item, item_nodes, ctx_weights_item
            )
            graph_parts.append(item_ctx_edges)
            weight_parts.append(item_ctx_weights)

    item_pairs, item_pair_weights = create_movie_knn_edges(
        movie_features=movie_features,
        device=device,
        top_k=item_knn_k,
        similarity_threshold=item_similarity_threshold,
        max_edges=max_item_graph_edges,
    )
    if item_pairs.numel():
        item_src = item_pairs[:, 0] + num_users
        item_dst = item_pairs[:, 1] + num_users
        item_item_edges, item_item_weights = build_bidirectional_edges(
            item_src, item_dst, item_pair_weights * item_graph_weight
        )
        graph_parts.append(item_item_edges)
        weight_parts.append(item_item_weights)

    if not graph_parts:
        raise RuntimeError("Propagation graph is empty. Check the training split and graph thresholds.")

    edge_index = torch.cat(graph_parts, dim=1)
    edge_weight = torch.cat(weight_parts, dim=0).clamp(min=1e-4)
    return Data(edge_index=edge_index, edge_weight=edge_weight, num_nodes=num_users + num_items + num_contexts)


# ─────────────────────────────────────────────
# Training utilities (copy từ 100k)
# ─────────────────────────────────────────────

def split_ratings_by_user(
    ratings: pd.DataFrame,
    val_ratio: float,
    test_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings = ratings.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in ratings.groupby("user_id", sort=False):
        group = group.reset_index(drop=True)
        size = len(group)

        if size == 1:
            train_parts.append(group)
            continue
        if size == 2:
            train_parts.append(group.iloc[:1])
            test_parts.append(group.iloc[1:])
            continue

        test_count = max(1, int(round(size * test_ratio)))
        val_count = max(1, int(round(size * val_ratio)))
        if size - test_count - val_count < 1:
            test_count = 1
            val_count = 1

        train_end = size - val_count - test_count
        val_end = size - test_count

        train_parts.append(group.iloc[:train_end])
        val_parts.append(group.iloc[train_end:val_end])
        test_parts.append(group.iloc[val_end:])

    def concat_parts(parts: list[pd.DataFrame]) -> pd.DataFrame:
        if not parts:
            return ratings.iloc[0:0].copy()
        return pd.concat(parts, ignore_index=True).copy()

    return concat_parts(train_parts), concat_parts(val_parts), concat_parts(test_parts)


def build_interaction_tensors(ratings: pd.DataFrame, device: torch.device) -> dict[str, torch.Tensor]:
    context_ids = ratings["time_of_day"].cat.codes.to_numpy(dtype=np.int64)
    return {
        "user_ids": torch.tensor(ratings["user_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=device),
        "item_ids": torch.tensor(ratings["movie_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=device),
        "ratings": torch.tensor(ratings["rating"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device),
        "context_ids": torch.tensor(context_ids, dtype=torch.long, device=device),
    }


def build_user_histories(
    ratings: pd.DataFrame,
    num_users: int,
    positive_threshold: float,
    negative_threshold: float,
) -> dict[str, object]:
    positive_by_user: list[list[int]] = [[] for _ in range(num_users)]
    hard_negative_by_user: list[list[int]] = [[] for _ in range(num_users)]
    interacted_by_user: list[set[int]] = [set() for _ in range(num_users)]
    positive_users: list[int] = []
    positive_items: list[int] = []

    for row in ratings.itertuples(index=False):
        user_id = int(row.user_id)
        movie_id = int(row.movie_id)
        rating_value = float(row.rating)
        interacted_by_user[user_id].add(movie_id)
        if rating_value >= positive_threshold:
            positive_by_user[user_id].append(movie_id)
            positive_users.append(user_id)
            positive_items.append(movie_id)
        elif rating_value <= negative_threshold:
            hard_negative_by_user[user_id].append(movie_id)

    return {
        "positive_by_user": positive_by_user,
        "hard_negative_by_user": hard_negative_by_user,
        "interacted_by_user": interacted_by_user,
        "positive_users_np": np.asarray(positive_users, dtype=np.int64),
        "positive_items_np": np.asarray(positive_items, dtype=np.int64),
    }


def build_positive_targets(
    ratings: pd.DataFrame, num_users: int, positive_threshold: float
) -> list[set[int]]:
    targets: list[set[int]] = [set() for _ in range(num_users)]
    for row in ratings.itertuples(index=False):
        if float(row.rating) >= positive_threshold:
            targets[int(row.user_id)].add(int(row.movie_id))
    return targets


def sample_bpr_triplets(
    history: dict[str, object],
    num_items: int,
    device: torch.device,
    sample_size: int,
    hard_negative_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positive_users_np = history["positive_users_np"]
    positive_items_np = history["positive_items_np"]
    if len(positive_users_np) == 0:
        empty = torch.empty((0,), dtype=torch.long, device=device)
        return empty, empty, empty

    sample_size = min(sample_size, len(positive_users_np))
    indices = np.random.randint(0, len(positive_users_np), size=sample_size)
    sampled_users = positive_users_np[indices]
    sampled_positive_items = positive_items_np[indices]

    hard_negative_by_user = history["hard_negative_by_user"]
    interacted_by_user = history["interacted_by_user"]
    sampled_negative_items: list[int] = []

    for user_id in sampled_users.tolist():
        hard_negatives = hard_negative_by_user[user_id]
        if hard_negatives and random.random() < hard_negative_ratio:
            sampled_negative_items.append(random.choice(hard_negatives))
            continue
        interacted_items = interacted_by_user[user_id]
        negative_item = random.randrange(num_items)
        while negative_item in interacted_items:
            negative_item = random.randrange(num_items)
        sampled_negative_items.append(negative_item)

    return (
        torch.tensor(sampled_users, dtype=torch.long, device=device),
        torch.tensor(sampled_positive_items, dtype=torch.long, device=device),
        torch.tensor(sampled_negative_items, dtype=torch.long, device=device),
    )


def train_epoch(
    model: HybridLightGCN,
    graph: Data,
    user_features: torch.Tensor,
    movie_features: torch.Tensor,
    interactions: dict[str, torch.Tensor],
    history: dict[str, object],
    optimizer: optim.Optimizer,
    args: argparse.Namespace,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad()

    node_embeddings = model(user_features, movie_features, graph)
    user_embeddings, item_embeddings, context_embeddings = model.split_embeddings(node_embeddings)

    rating_logits = model.raw_scores(
        user_embeddings,
        item_embeddings,
        interactions["user_ids"],
        interactions["item_ids"],
        context_embeddings=context_embeddings,
        context_ids=interactions["context_ids"],
    )
    predicted_ratings = model.logits_to_ratings(rating_logits)

    rating_weights = 1.0 + 0.75 * (interactions["ratings"] >= args.positive_threshold).float()
    rating_weights = rating_weights + 0.35 * (interactions["ratings"] <= args.negative_threshold).float()
    rating_loss = (
        F.smooth_l1_loss(predicted_ratings, interactions["ratings"], reduction="none") * rating_weights
    ).mean()

    bpr_user_ids, bpr_positive_item_ids, bpr_negative_item_ids = sample_bpr_triplets(
        history=history,
        num_items=model.num_items,
        device=user_features.device,
        sample_size=args.bpr_samples_per_epoch,
        hard_negative_ratio=args.hard_negative_ratio,
    )

    if bpr_user_ids.numel():
        positive_logits = model.raw_scores(user_embeddings, item_embeddings, bpr_user_ids, bpr_positive_item_ids)
        negative_logits = model.raw_scores(user_embeddings, item_embeddings, bpr_user_ids, bpr_negative_item_ids)
        bpr_loss = -F.logsigmoid(positive_logits - negative_logits).mean()
    else:
        bpr_loss = rating_loss.new_zeros(())

    regularization_loss = 0.5 * (user_embeddings.pow(2).mean() + item_embeddings.pow(2).mean())
    total_loss = rating_loss + args.bpr_weight * bpr_loss + args.embedding_reg * regularization_loss
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
    optimizer.step()

    train_mae = torch.mean(torch.abs(predicted_ratings - interactions["ratings"])).item()
    train_rmse = torch.sqrt(torch.mean((predicted_ratings - interactions["ratings"]) ** 2)).item()
    return {
        "loss": float(total_loss.item()),
        "rating_loss": float(rating_loss.item()),
        "bpr_loss": float(bpr_loss.item()),
        "mae": float(train_mae),
        "rmse": float(train_rmse),
    }


@torch.no_grad()
def evaluate_explicit(
    model: HybridLightGCN,
    graph: Data,
    user_features: torch.Tensor,
    movie_features: torch.Tensor,
    interactions: dict[str, torch.Tensor],
) -> tuple[dict[str, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    model.eval()
    node_embeddings = model(user_features, movie_features, graph)
    user_embeddings, item_embeddings, context_embeddings = model.split_embeddings(node_embeddings)
    logits = model.raw_scores(
        user_embeddings,
        item_embeddings,
        interactions["user_ids"],
        interactions["item_ids"],
        context_embeddings=context_embeddings,
        context_ids=interactions["context_ids"],
    )
    predicted_ratings = model.logits_to_ratings(logits)
    mae = torch.mean(torch.abs(predicted_ratings - interactions["ratings"])).item()
    rmse = torch.sqrt(torch.mean((predicted_ratings - interactions["ratings"]) ** 2)).item()
    return {"mae": float(mae), "rmse": float(rmse)}, (user_embeddings, item_embeddings, context_embeddings)


@torch.no_grad()
def evaluate_ranking(
    model: HybridLightGCN,
    graph: Data,
    user_features: torch.Tensor,
    movie_features: torch.Tensor,
    seen_items_by_user: list[set[int]],
    target_items_by_user: list[set[int]],
    eval_k: int,
    batch_size: int = 128,
) -> dict[str, float]:
    model.eval()
    node_embeddings = model(user_features, movie_features, graph)
    user_embeddings, item_embeddings, _ = model.split_embeddings(node_embeddings)

    user_bias = model.user_bias.weight.squeeze(-1)
    item_bias = model.item_bias.weight.squeeze(-1)

    eval_users = [uid for uid, targets in enumerate(target_items_by_user) if targets]
    if not eval_users:
        return {"recall": 0.0, "ndcg": 0.0, "users": 0}

    recall_scores: list[float] = []
    ndcg_scores: list[float] = []
    item_bias_row = item_bias.unsqueeze(0)

    for offset in range(0, len(eval_users), batch_size):
        batch_users = eval_users[offset : offset + batch_size]
        batch_user_ids = torch.tensor(batch_users, dtype=torch.long, device=user_features.device)
        score_matrix = user_embeddings[batch_user_ids] @ item_embeddings.T
        score_matrix = score_matrix + user_bias[batch_user_ids].unsqueeze(1)
        score_matrix = score_matrix + item_bias_row

        for row_idx, user_id in enumerate(batch_users):
            seen_items = seen_items_by_user[user_id]
            if seen_items:
                seen_tensor = torch.tensor(list(seen_items), dtype=torch.long, device=score_matrix.device)
                score_matrix[row_idx, seen_tensor] = -1e9

        top_items = torch.topk(score_matrix, k=min(eval_k, model.num_items), dim=1).indices.cpu().tolist()
        for row_idx, user_id in enumerate(batch_users):
            targets = target_items_by_user[user_id]
            target_count = len(targets)
            hits = [1 if item_id in targets else 0 for item_id in top_items[row_idx]]
            recall = float(sum(hits) / target_count)
            dcg = sum(hit / np.log2(rank + 2.0) for rank, hit in enumerate(hits))
            ideal_hits = min(target_count, eval_k)
            idcg = sum(1.0 / np.log2(rank + 2.0) for rank in range(ideal_hits))
            ndcg = float(dcg / idcg) if idcg > 0.0 else 0.0
            recall_scores.append(recall)
            ndcg_scores.append(ndcg)

    return {
        "recall": float(np.mean(recall_scores)) if recall_scores else 0.0,
        "ndcg": float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        "users": len(recall_scores),
    }


def evaluate_epoch(
    model: HybridLightGCN,
    graph: Data,
    user_features: torch.Tensor,
    movie_features: torch.Tensor,
    explicit_interactions: dict[str, torch.Tensor],
    seen_items_by_user: list[set[int]],
    ranking_targets: list[set[int]],
    eval_k: int,
) -> dict[str, float]:
    explicit_metrics, _ = evaluate_explicit(
        model=model, graph=graph,
        user_features=user_features, movie_features=movie_features,
        interactions=explicit_interactions,
    )
    ranking_metrics = evaluate_ranking(
        model=model, graph=graph,
        user_features=user_features, movie_features=movie_features,
        seen_items_by_user=seen_items_by_user,
        target_items_by_user=ranking_targets,
        eval_k=eval_k,
    )
    return {
        "mae": explicit_metrics["mae"],
        "rmse": explicit_metrics["rmse"],
        "recall": ranking_metrics["recall"],
        "ndcg": ranking_metrics["ndcg"],
        "ranking_users": ranking_metrics["users"],
    }


def checkpoint_score(metrics: dict[str, float]) -> tuple[float, float, float]:
    return (metrics["ndcg"], metrics["recall"], -metrics["mae"])


def compute_movie_popularity(
    ratings: pd.DataFrame, num_items: int, positive_threshold: float
) -> torch.Tensor:
    popularity = (
        ratings[ratings["rating"] >= positive_threshold]["movie_id"]
        .value_counts()
        .reindex(range(num_items), fill_value=0)
        .to_numpy(dtype=np.float32)
    )
    popularity = popularity / max(float(popularity.max()), 1.0)
    return torch.tensor(popularity, dtype=torch.float32)


# ─────────────────────────────────────────────
# Main export pipeline
# ─────────────────────────────────────────────

def export_artifacts(args: argparse.Namespace) -> dict[str, object]:
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MovieLens-1M...")
    users, movies, ratings = load_movielens_1m(Path(args.data_dir))
    users, movies, ratings = remap_ids(users, movies, ratings)
    ratings = add_temporal_features(ratings)

    print(f"Users: {len(users)} | Movies: {len(movies)} | Ratings: {len(ratings)}")

    train_ratings, val_ratings, test_ratings, user_features, movie_features = preprocess_data_1m(
        users=users,
        movies=movies,
        ratings=ratings,
        device=device,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(f"Train: {len(train_ratings)} | Val: {len(val_ratings)} | Test: {len(test_ratings)}")
    print(f"user_feature_dim={user_features.shape[1]} | item_feature_dim={movie_features.shape[1]}")

    num_users = user_features.shape[0]
    num_items = movie_features.shape[0]
    num_contexts = int(ratings["time_of_day"].nunique())
    print(f"num_users={num_users} | num_items={num_items} | num_contexts={num_contexts}")

    print("Building training graph...")
    train_graph = create_propagation_graph(
        ratings=train_ratings,
        movie_features=movie_features,
        num_users=num_users,
        num_items=num_items,
        num_contexts=num_contexts,
        device=device,
        positive_threshold=args.positive_threshold,
        item_knn_k=args.item_knn_k,
        item_similarity_threshold=args.item_similarity_threshold,
        max_item_graph_edges=args.max_item_graph_edges,
        user_item_graph_weight=args.user_item_graph_weight,
        context_graph_weight=args.context_graph_weight,
        item_graph_weight=args.item_graph_weight,
    )
    print(f"Graph edges: {train_graph.edge_index.shape[1]}")

    train_interactions = build_interaction_tensors(train_ratings, device=device)
    val_interactions = (
        build_interaction_tensors(val_ratings, device=device) if not val_ratings.empty else train_interactions
    )
    test_interactions = build_interaction_tensors(test_ratings, device=device)

    train_history = build_user_histories(
        train_ratings, num_users=num_users,
        positive_threshold=args.positive_threshold,
        negative_threshold=args.negative_threshold,
    )
    val_targets = build_positive_targets(val_ratings, num_users=num_users, positive_threshold=args.positive_threshold)

    model = HybridLightGCN(
        num_users=num_users,
        num_items=num_items,
        num_contexts=num_contexts,
        user_feature_dim=user_features.shape[1],
        item_feature_dim=movie_features.shape[1],
        embedding_dim=args.embedding_dim,
        num_layers=args.num_layers,
        edge_dropout=args.edge_dropout,
    ).to(device)
    model.initialize_priors(train_ratings=train_ratings, positive_threshold=args.positive_threshold)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)

    best_state_dict = None
    best_epoch = 0
    best_val_metrics: dict[str, float] | None = None
    epochs_without_improvement = 0

    print(f"\nTraining for up to {args.epochs} epochs (early stopping patience={args.early_stopping_patience})...")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(
            model=model, graph=train_graph,
            user_features=user_features, movie_features=movie_features,
            interactions=train_interactions, history=train_history,
            optimizer=optimizer, args=args,
        )
        scheduler.step()

        if not val_ratings.empty:
            current_val_metrics = evaluate_epoch(
                model=model, graph=train_graph,
                user_features=user_features, movie_features=movie_features,
                explicit_interactions=val_interactions,
                seen_items_by_user=train_history["interacted_by_user"],
                ranking_targets=val_targets,
                eval_k=args.eval_k,
            )
        else:
            current_val_metrics = {
                "mae": train_metrics["mae"],
                "rmse": train_metrics["rmse"],
                "recall": 0.0,
                "ndcg": 0.0,
                "ranking_users": 0,
            }

        is_better = best_val_metrics is None or checkpoint_score(current_val_metrics) > checkpoint_score(best_val_metrics)
        if is_better:
            best_state_dict = {name: t.detach().cpu() for name, t in model.state_dict().items()}
            best_epoch = epoch
            best_val_metrics = current_val_metrics
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % args.log_every == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d} | "
                f"loss={train_metrics['loss']:.4f} "
                f"rating={train_metrics['rating_loss']:.4f} "
                f"bpr={train_metrics['bpr_loss']:.4f} "
                f"train_mae={train_metrics['mae']:.4f} "
                f"val_ndcg@{args.eval_k}={current_val_metrics['ndcg']:.4f} "
                f"val_recall@{args.eval_k}={current_val_metrics['recall']:.4f} "
                f"val_mae={current_val_metrics['mae']:.4f}"
            )

        if epoch >= args.min_epochs and epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping at epoch {epoch:03d} after {epochs_without_improvement} stagnant epochs.")
            break

    if best_state_dict is None or best_val_metrics is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state_dict)

    # Refit on train+val
    refit_ratings = pd.concat([train_ratings, val_ratings], ignore_index=True) if not val_ratings.empty else train_ratings.copy()
    refit_graph = create_propagation_graph(
        ratings=refit_ratings,
        movie_features=movie_features,
        num_users=num_users, num_items=num_items, num_contexts=num_contexts, device=device,
        positive_threshold=args.positive_threshold,
        item_knn_k=args.item_knn_k,
        item_similarity_threshold=args.item_similarity_threshold,
        max_item_graph_edges=args.max_item_graph_edges,
        user_item_graph_weight=args.user_item_graph_weight,
        context_graph_weight=args.context_graph_weight,
        item_graph_weight=args.item_graph_weight,
    )
    refit_interactions = build_interaction_tensors(refit_ratings, device=device)
    refit_history = build_user_histories(
        refit_ratings, num_users=num_users,
        positive_threshold=args.positive_threshold, negative_threshold=args.negative_threshold,
    )

    if args.refit_epochs > 0 and not refit_ratings.empty:
        print(f"\nRefitting on train+val for {args.refit_epochs} epochs...")
        refit_optimizer = optim.AdamW(model.parameters(), lr=args.lr * args.refit_lr_factor, weight_decay=args.weight_decay)
        for refit_epoch in range(1, args.refit_epochs + 1):
            refit_metrics = train_epoch(
                model=model, graph=refit_graph,
                user_features=user_features, movie_features=movie_features,
                interactions=refit_interactions, history=refit_history,
                optimizer=refit_optimizer, args=args,
            )
            if refit_epoch % max(1, min(args.refit_epochs, 5)) == 0 or refit_epoch == args.refit_epochs:
                print(f"Refit {refit_epoch:02d}/{args.refit_epochs} | loss={refit_metrics['loss']:.4f} mae={refit_metrics['mae']:.4f}")

    test_targets = build_positive_targets(test_ratings, num_users=num_users, positive_threshold=args.positive_threshold)
    test_metrics = evaluate_epoch(
        model=model, graph=refit_graph,
        user_features=user_features, movie_features=movie_features,
        explicit_interactions=test_interactions,
        seen_items_by_user=refit_history["interacted_by_user"],
        ranking_targets=test_targets,
        eval_k=args.eval_k,
    )
    print(f"\nTest metrics: MAE={test_metrics['mae']:.4f} RMSE={test_metrics['rmse']:.4f} "
          f"Recall@{args.eval_k}={test_metrics['recall']:.4f} NDCG@{args.eval_k}={test_metrics['ndcg']:.4f}")

    # Build full graph for final embeddings export
    full_graph = create_propagation_graph(
        ratings=ratings,
        movie_features=movie_features,
        num_users=num_users, num_items=num_items, num_contexts=num_contexts, device=device,
        positive_threshold=args.positive_threshold,
        item_knn_k=args.item_knn_k,
        item_similarity_threshold=args.item_similarity_threshold,
        max_item_graph_edges=args.max_item_graph_edges,
        user_item_graph_weight=args.user_item_graph_weight,
        context_graph_weight=args.context_graph_weight,
        item_graph_weight=args.item_graph_weight,
    )

    model.eval()
    with torch.no_grad():
        node_embeddings = model(user_features, movie_features, full_graph)
        _, item_embeddings, _ = model.split_embeddings(node_embeddings)
        movie_embeddings = item_embeddings.detach().cpu().to(torch.float32)
        movie_bias = model.item_bias.weight.detach().cpu().squeeze(-1).to(torch.float32)

    movie_metadata = build_movie_metadata_1m(movies)
    movie_popularity = compute_movie_popularity(ratings, num_items=num_items, positive_threshold=args.positive_threshold)

    # ─── Lưu files ───
    checkpoint_path = output_dir / "gcn_1m_checkpoint.pt"
    bundle_path = output_dir / "gcn_1m_recommender_bundle.pt"
    summary_path = output_dir / "gcn_1m_training_summary.json"

    metrics = {
        "best_epoch": int(best_epoch),
        f"val_recall@{args.eval_k}": float(best_val_metrics["recall"]),
        f"val_ndcg@{args.eval_k}": float(best_val_metrics["ndcg"]),
        "val_mae": float(best_val_metrics["mae"]),
        "val_rmse": float(best_val_metrics["rmse"]),
        f"test_recall@{args.eval_k}": float(test_metrics["recall"]),
        f"test_ndcg@{args.eval_k}": float(test_metrics["ndcg"]),
        "test_mae": float(test_metrics["mae"]),
        "test_rmse": float(test_metrics["rmse"]),
        "test_ranking_users": int(test_metrics["ranking_users"]),
    }

    training_config = {
        "embedding_dim": int(args.embedding_dim),
        "num_layers": int(args.num_layers),
        "lr": float(args.lr),
        "positive_threshold": float(args.positive_threshold),
        "negative_threshold": float(args.negative_threshold),
        "item_knn_k": int(args.item_knn_k),
        "item_similarity_threshold": float(args.item_similarity_threshold),
        "bpr_weight": float(args.bpr_weight),
        "bpr_samples_per_epoch": int(args.bpr_samples_per_epoch),
        "eval_k": int(args.eval_k),
        "source": "movielens-1m",
    }

    torch.save(
        {
            "model_class": "HybridLightGCN",
            "state_dict": {name: t.detach().cpu() for name, t in model.state_dict().items()},
            "num_users": int(num_users),
            "num_items": int(num_items),
            "num_contexts": int(num_contexts),
            "user_feature_dim": int(user_features.shape[1]),
            "item_feature_dim": int(movie_features.shape[1]),
            "embedding_dim": int(args.embedding_dim),
            "num_layers": int(args.num_layers),
            "metrics": metrics,
            "training_config": training_config,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        checkpoint_path,
    )
    print(f"Checkpoint saved -> {checkpoint_path}")

    torch.save(
        {
            "bundle_version": 2,
            "source": "movielens-1m",
            "model_class": "HybridLightGCN",
            "embedding_dim": int(args.embedding_dim),
            "movie_embeddings": movie_embeddings,
            "movie_bias": movie_bias,
            "movie_popularity": movie_popularity,
            "movies": movie_metadata,
            "metrics": metrics,
            "training_config": training_config,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        bundle_path,
    )
    print(f"Bundle saved -> {bundle_path}")

    summary = {
        "checkpoint_path": str(checkpoint_path),
        "bundle_path": str(bundle_path),
        "metrics": metrics,
        "num_users": int(num_users),
        "num_movies": int(num_items),
        "embedding_dim": int(args.embedding_dim),
        "device": str(device),
        "epochs_run": int(best_epoch),
        "refit_epochs": int(args.refit_epochs),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary saved -> {summary_path}")
    return summary


# ---------------------------------------------
# CLI
# ---------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and export HybridLightGCN on MovieLens-1M."
    )
    parser.add_argument("--data-dir",  default=str(REPO_ROOT / "ml-1m"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "artifacts" / "gcn_1m"))

    # Training
    parser.add_argument("--epochs",        type=int,   default=60)
    parser.add_argument("--embedding-dim", type=int,   default=96)
    parser.add_argument("--num-layers",    type=int,   default=3)
    parser.add_argument("--lr",            type=float, default=1.0e-3)
    parser.add_argument("--weight-decay",  type=float, default=1e-5)
    parser.add_argument("--edge-dropout",  type=float, default=0.08)

    # Loss
    parser.add_argument("--bpr-weight",            type=float, default=0.75)
    parser.add_argument("--embedding-reg",          type=float, default=5e-4)
    parser.add_argument("--grad-clip",              type=float, default=5.0)
    parser.add_argument("--bpr-samples-per-epoch",  type=int,   default=16384)
    parser.add_argument("--hard-negative-ratio",    type=float, default=0.7)

    # Thresholds
    parser.add_argument("--positive-threshold",        type=float, default=4.0)
    parser.add_argument("--negative-threshold",        type=float, default=2.0)

    # Graph
    parser.add_argument("--item-knn-k",               type=int,   default=12)
    parser.add_argument("--item-similarity-threshold", type=float, default=0.35)
    parser.add_argument("--max-item-graph-edges",      type=int,   default=20000)
    parser.add_argument("--user-item-graph-weight",    type=float, default=1.0)
    parser.add_argument("--context-graph-weight",      type=float, default=0.35)
    parser.add_argument("--item-graph-weight",         type=float, default=0.4)

    # Splits & eval
    parser.add_argument("--val-ratio",               type=float, default=0.1)
    parser.add_argument("--test-ratio",              type=float, default=0.1)
    parser.add_argument("--eval-k",                  type=int,   default=10)

    # Early stopping + refit
    parser.add_argument("--min-epochs",                type=int,   default=10)
    parser.add_argument("--early-stopping-patience",   type=int,   default=10)
    parser.add_argument("--refit-epochs",              type=int,   default=0)
    parser.add_argument("--refit-lr-factor",           type=float, default=0.35)

    # Misc
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--log-every",  type=int, default=5)
    parser.add_argument("--force-cpu",  action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = export_artifacts(args)
    print("\n=== EXPORT COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
