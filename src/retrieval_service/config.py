"""Runtime configuration for the standalone retrieval service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RetrievalSettings:
    cv_embeddings_path: Path = Path("data/aaa-out/cv_embeddings.parquet")
    model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    encode_batch_size: int = 8
    max_top_k: int = 500


def load_settings() -> RetrievalSettings:
    return RetrievalSettings(
        cv_embeddings_path=Path(
            os.getenv("CV_EMBEDDINGS_PATH", "data/aaa-out/cv_embeddings.parquet")
        ),
        model_name=os.getenv("RETRIEVAL_MODEL_NAME", "Qwen/Qwen3-Embedding-0.6B"),
        encode_batch_size=int(os.getenv("RETRIEVAL_ENCODE_BATCH_SIZE", "8")),
        max_top_k=int(os.getenv("RETRIEVAL_MAX_TOP_K", "500")),
    )


__all__ = ["RetrievalSettings", "load_settings"]
