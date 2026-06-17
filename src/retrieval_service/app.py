"""FastAPI app for the standalone retrieval service."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from retrieval_service.config import RetrievalSettings, load_settings
from retrieval_service.retriever import (
    RetrievalEngine,
    SentenceTransformerVacancyEmbedder,
    VacancyEmbedder,
)
from retrieval_service.schemas import (
    HealthResponse,
    ReadyResponse,
    RetrievalRequest,
    RetrievalResponse,
)
from retrieval_service.store import EmbeddingStoreError, load_cv_embedding_store


def _error_response(
    http_status: int,
    code: str,
    message: str,
    details: Any | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=http_status,
        content=jsonable_encoder(
            {
                "error": {
                    "code": code,
                    "message": message,
                    "details": details,
                }
            }
        ),
    )


def _build_engine(
    settings: RetrievalSettings,
    embedder: VacancyEmbedder | None = None,
) -> RetrievalEngine:
    store = load_cv_embedding_store(settings.cv_embeddings_path)
    return RetrievalEngine(
        store=store,
        embedder=embedder
        or SentenceTransformerVacancyEmbedder(
            model_name=settings.model_name,
            batch_size=settings.encode_batch_size,
        ),
        max_top_k=settings.max_top_k,
    )


def create_app(
    settings: RetrievalSettings | None = None,
    engine: RetrievalEngine | None = None,
    embedder: VacancyEmbedder | None = None,
) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            try:
                app.state.engine = _build_engine(app.state.settings, app.state.embedder)
                app.state.load_error = None
            except EmbeddingStoreError as exc:
                app.state.load_error = str(exc)
        yield

    app = FastAPI(
        title="Vacancy Retrieval Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.embedder = embedder
    app.state.load_error = None

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "validation_error",
            "Invalid request body",
            exc.errors(),
        )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadyResponse)
    async def ready():
        retrieval_engine: RetrievalEngine | None = app.state.engine
        if retrieval_engine is None:
            return _error_response(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "service_not_ready",
                "CV embeddings are not loaded",
                app.state.load_error,
            )
        return ReadyResponse(
            status="ready",
            cv_count=retrieval_engine.store.cv_count,
            embedding_dim=retrieval_engine.store.embedding_dim,
            model_name=app.state.settings.model_name,
            cv_embeddings_path=str(app.state.settings.cv_embeddings_path),
        )

    @app.post("/retrieve", response_model=RetrievalResponse)
    async def retrieve(request: RetrievalRequest):
        retrieval_engine: RetrievalEngine | None = app.state.engine
        if retrieval_engine is None:
            return _error_response(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "service_not_ready",
                "CV embeddings are not loaded",
                app.state.load_error,
            )

        try:
            return await asyncio.to_thread(
                retrieval_engine.retrieve,
                vacancy=request.vacancy,
                top_k=request.top_k,
                job_id=request.job_id,
            )
        except ValueError as exc:
            return _error_response(
                status.HTTP_400_BAD_REQUEST,
                "bad_request",
                str(exc),
            )
        except Exception as exc:  # pragma: no cover - service boundary
            return _error_response(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "retrieval_error",
                "Retrieval failed",
                str(exc),
            )

    return app


app = create_app()


__all__ = ["app", "create_app"]
