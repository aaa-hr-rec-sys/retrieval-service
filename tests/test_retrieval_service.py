from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from retrieval_service.app import create_app
from retrieval_service.config import RetrievalSettings
from retrieval_service.retriever import (
    RetrievalEngine,
    make_vacancy_prompt,
    top_k_by_dot_product,
)
from retrieval_service.schemas import VacancyFields
from retrieval_service.store import CvEmbeddingStore


class FakeEmbedder:
    def __init__(self, embedding: list[float]):
        self.embedding = np.array(embedding, dtype=np.float32)

    def embed(self, vacancy: VacancyFields) -> np.ndarray:
        return self.embedding


def make_vacancy() -> dict[str, str]:
    return {
        "vacancy_text": "Нужен python developer",
        "profession": "python developer",
        "group_profession": "it",
        "business_category": "office",
        "sfera": "software",
        "experience": "has experience",
        "schedule": "full day",
        "employment_type": "full",
        "education_level": "higher",
    }


def make_engine() -> RetrievalEngine:
    store = CvEmbeddingStore(
        cv_ids=np.array(["cv_1", "cv_2", "cv_3"]),
        cv_embeddings=np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.6, 0.8, 0.0],
            ],
            dtype=np.float32,
        ),
    )
    return RetrievalEngine(
        store=store,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        max_top_k=500,
    )


def test_make_vacancy_prompt_contains_fields():
    prompt = make_vacancy_prompt(VacancyFields(**make_vacancy()))

    assert prompt.startswith("Instruct:")
    assert "vacancy_text: Нужен python developer" in prompt
    assert "profession: python developer" in prompt
    assert "education_level: higher" in prompt


def test_top_k_by_dot_product_orders_candidates():
    candidates = top_k_by_dot_product(
        query_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        cv_embeddings=make_engine().store.cv_embeddings,
        cv_ids=make_engine().store.cv_ids,
        top_k=2,
    )

    assert [item.cv_id_hash for item in candidates] == ["cv_1", "cv_3"]
    assert [item.embedding_rank for item in candidates] == [1, 2]
    assert [item.embedding_score for item in candidates] == [1.0, 0.6000000238418579]


def test_retrieval_service_api_returns_candidates():
    settings = RetrievalSettings(
        cv_embeddings_path="unused.parquet",
        model_name="fake-model",
        max_top_k=500,
    )
    app = create_app(settings=settings, engine=make_engine())

    with TestClient(app) as client:
        ready = client.get("/ready")
        response = client.post(
            "/retrieve",
            json={
                "job_id": "job-1",
                "top_k": 2,
                "vacancy": make_vacancy(),
            },
        )

    assert ready.status_code == 200
    assert ready.json()["cv_count"] == 3
    assert response.status_code == 200
    payload = response.json()
    assert payload["job_id"] == "job-1"
    assert payload["embedding_dim"] == 3
    assert [item["cv_id_hash"] for item in payload["candidates"]] == ["cv_1", "cv_3"]
