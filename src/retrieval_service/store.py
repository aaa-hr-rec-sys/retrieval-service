"""CV embedding storage for retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class EmbeddingStoreError(RuntimeError):
    """Raised when CV embeddings cannot be loaded or validated."""


@dataclass(frozen=True)
class CvEmbeddingStore:
    cv_ids: np.ndarray
    cv_embeddings: np.ndarray

    @property
    def cv_count(self) -> int:
        return int(self.cv_embeddings.shape[0])

    @property
    def embedding_dim(self) -> int:
        return int(self.cv_embeddings.shape[1])


def _embedding_to_matrix(df: pd.DataFrame, column: str = "embedding") -> np.ndarray:
    if column not in df.columns:
        raise EmbeddingStoreError(f"Expected column {column}")
    if df.empty:
        raise EmbeddingStoreError("CV embeddings table is empty")

    lengths = df[column].map(len)
    if lengths.nunique() != 1:
        raise EmbeddingStoreError(
            f"Found embeddings with different dimensions: {lengths.value_counts().head()}"
        )
    return np.vstack(df[column].to_numpy()).astype("float32", copy=False)


def load_cv_embedding_store(path: str | Path) -> CvEmbeddingStore:
    """Load CV ids and embeddings from parquet or npy artifact path.

    Supported formats:
    - `cv_embeddings.parquet` with columns `cv_id_hash`, `embedding`
    - `cv_embeddings.npy` plus sibling `cv_ids.parquet`
    """
    path = Path(path)
    if not path.exists():
        raise EmbeddingStoreError(f"CV embeddings file does not exist: {path}")

    if path.suffix == ".npy":
        ids_path = path.with_name("cv_ids.parquet")
        ids_df = pd.read_parquet(ids_path)
        if "cv_id_hash" not in ids_df.columns:
            raise EmbeddingStoreError(f"{ids_path} must contain cv_id_hash")
        matrix = np.load(path).astype("float32", copy=False)
        cv_ids = ids_df["cv_id_hash"].astype(str).to_numpy()
    else:
        df = pd.read_parquet(path)
        if "cv_id_hash" not in df.columns:
            raise EmbeddingStoreError(f"{path} must contain cv_id_hash")
        if df["cv_id_hash"].isna().any():
            raise EmbeddingStoreError("cv_id_hash contains null values")
        if df["cv_id_hash"].duplicated().any():
            raise EmbeddingStoreError("cv_id_hash contains duplicate values")
        matrix = _embedding_to_matrix(df)
        cv_ids = df["cv_id_hash"].astype(str).to_numpy()

    if matrix.ndim != 2:
        raise EmbeddingStoreError("CV embeddings must be a 2D matrix")
    if len(cv_ids) != matrix.shape[0]:
        raise EmbeddingStoreError("CV id count must match CV embedding rows")
    if matrix.shape[0] == 0:
        raise EmbeddingStoreError("CV embeddings matrix is empty")

    return CvEmbeddingStore(
        cv_ids=cv_ids,
        cv_embeddings=np.ascontiguousarray(matrix, dtype=np.float32),
    )


__all__ = ["CvEmbeddingStore", "EmbeddingStoreError", "load_cv_embedding_store"]
