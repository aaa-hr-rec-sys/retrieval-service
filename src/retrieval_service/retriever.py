"""Embedding creation and exact dot-product retrieval."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from retrieval_service.schemas import (
    RetrievalCandidate,
    RetrievalResponse,
    VacancyFields,
)
from retrieval_service.store import CvEmbeddingStore


VACANCY_PROMPT_COLUMNS = [
    "vacancy_text",
    "profession",
    "group_profession",
    "business_category",
    "sfera",
    "experience",
    "schedule",
    "employment_type",
    "education_level",
]

VACANCY_EMBEDDING_INSTRUCTION = "Match this job vacancy to candidate resumes"


class VacancyEmbedder(Protocol):
    def embed(self, vacancy: VacancyFields) -> np.ndarray:
        """Create one normalized vacancy embedding."""


def make_vacancy_prompt(vacancy: VacancyFields) -> str:
    payload = vacancy.model_dump()
    lines = []
    for column in VACANCY_PROMPT_COLUMNS:
        value = payload.get(column)
        if column == "vacancy_text" and not value:
            continue
        lines.append(f"{column}: {value}")
    return f"Instruct: {VACANCY_EMBEDDING_INSTRUCTION}\nQuery: " + "\n".join(lines)


class SentenceTransformerVacancyEmbedder:
    """Lazy wrapper around SentenceTransformers for vacancy embeddings."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 8,
        normalize_embeddings: bool = True,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, vacancy: VacancyFields) -> np.ndarray:
        prompt = make_vacancy_prompt(vacancy)
        embedding = self._load_model().encode(
            [prompt],
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding[0], dtype=np.float32)


def top_k_by_dot_product(
    query_embedding: np.ndarray,
    cv_embeddings: np.ndarray,
    cv_ids: np.ndarray,
    top_k: int,
) -> list[RetrievalCandidate]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if cv_embeddings.ndim != 2:
        raise ValueError("cv_embeddings must be a 2D matrix")

    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    if query.shape[0] != cv_embeddings.shape[1]:
        raise ValueError(
            "Vacancy embedding dimension does not match CV embeddings: "
            f"query={query.shape[0]}, cv={cv_embeddings.shape[1]}"
        )
    if len(cv_ids) != cv_embeddings.shape[0]:
        raise ValueError("cv_ids length must match cv_embeddings rows")

    k_eff = min(int(top_k), cv_embeddings.shape[0])
    scores = cv_embeddings @ query

    if k_eff == len(scores):
        candidate_idx = np.arange(len(scores))
    else:
        candidate_idx = np.argpartition(-scores, kth=k_eff - 1)[:k_eff]

    candidate_scores = scores[candidate_idx]
    order = np.lexsort((candidate_idx, -candidate_scores))
    top_idx = candidate_idx[order]
    top_scores = candidate_scores[order]

    return [
        RetrievalCandidate(
            cv_id_hash=str(cv_ids[cv_pos]),
            embedding_score=float(score),
            embedding_rank=rank,
        )
        for rank, (cv_pos, score) in enumerate(zip(top_idx, top_scores), start=1)
    ]


class RetrievalEngine:
    """Runtime stage 1 engine used by the FastAPI service."""

    def __init__(
        self,
        store: CvEmbeddingStore,
        embedder: VacancyEmbedder,
        max_top_k: int = 500,
    ):
        self.store = store
        self.embedder = embedder
        self.max_top_k = max_top_k

    def retrieve(
        self,
        vacancy: VacancyFields,
        top_k: int = 500,
        job_id: str | None = None,
    ) -> RetrievalResponse:
        if top_k > self.max_top_k:
            raise ValueError(f"top_k must be <= {self.max_top_k}")

        vacancy_embedding = self.embedder.embed(vacancy)
        candidates = top_k_by_dot_product(
            query_embedding=vacancy_embedding,
            cv_embeddings=self.store.cv_embeddings,
            cv_ids=self.store.cv_ids,
            top_k=top_k,
        )
        return RetrievalResponse(
            job_id=job_id,
            embedding_dim=int(np.asarray(vacancy_embedding).reshape(-1).shape[0]),
            candidates=candidates,
        )


__all__ = [
    "RetrievalEngine",
    "SentenceTransformerVacancyEmbedder",
    "VACANCY_EMBEDDING_INSTRUCTION",
    "VACANCY_PROMPT_COLUMNS",
    "VacancyEmbedder",
    "make_vacancy_prompt",
    "top_k_by_dot_product",
]
