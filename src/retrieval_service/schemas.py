"""HTTP schemas for the standalone retrieval service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class VacancyFields(BaseModel):
    """Vacancy fields accepted from backend/frontend orchestrator."""

    vacancy_text: str = Field(default="")
    profession: str = Field(..., min_length=1)
    group_profession: str = Field(..., min_length=1)
    business_category: str = Field(..., min_length=1)
    sfera: str = Field(..., min_length=1)
    experience: str = Field(..., min_length=1)
    schedule: str = Field(..., min_length=1)
    employment_type: str = Field(..., min_length=1)
    education_level: str = Field(..., min_length=1)

    @field_validator("*", mode="before")
    @classmethod
    def strip_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value


class RetrievalRequest(BaseModel):
    """Backend -> retrieval service request."""

    job_id: str | None = Field(default=None)
    vacancy: VacancyFields
    top_k: int = Field(default=500, ge=1, le=500)

    @field_validator("job_id", mode="before")
    @classmethod
    def strip_job_id(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value


class RetrievalCandidate(BaseModel):
    """One retrieved CV candidate."""

    cv_id_hash: str
    embedding_score: float
    embedding_rank: int


class RetrievalResponse(BaseModel):
    """Retrieval service -> backend response."""

    job_id: str | None = None
    embedding_dim: int
    candidates: list[RetrievalCandidate]


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    cv_count: int
    embedding_dim: int
    model_name: str
    cv_embeddings_path: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


__all__ = [
    "ErrorBody",
    "ErrorResponse",
    "HealthResponse",
    "ReadyResponse",
    "RetrievalCandidate",
    "RetrievalRequest",
    "RetrievalResponse",
    "VacancyFields",
]
