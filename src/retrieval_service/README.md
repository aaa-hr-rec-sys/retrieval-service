# Retrieval Service

Standalone async FastAPI service for stage 1:

```text
vacancy fields -> vacancy embedding -> top-500 CV ids by dot product
```

## Run Locally

```bash
export PYTHONPATH=src
export CV_EMBEDDINGS_PATH=../aaa-out/cv_embeddings.parquet
uvicorn retrieval_service.app:app --host 127.0.0.1 --port 8000
```

## API

```bash
curl -X POST http://127.0.0.1:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "job-1",
    "top_k": 500,
    "vacancy": {
      "vacancy_text": "Нужен аналитик",
      "profession": "аналитик",
      "group_profession": "ИТ специалисты",
      "business_category": "Офисные",
      "sfera": "информационные технологии",
      "experience": "более 1 года",
      "schedule": "фиксированный",
      "employment_type": "полная занятость",
      "education_level": "высшее"
    }
  }'
```

Response:

```json
{
  "job_id": "job-1",
  "embedding_dim": 1024,
  "candidates": [
    {
      "cv_id_hash": "string",
      "embedding_score": 0.0,
      "embedding_rank": 1
    }
  ]
}
```

## Docker

Build from repository root:

```bash
docker build -f src/retrieval_service/Dockerfile -t vacancy-retrieval-service .
```

Run with mounted embeddings:

```bash
docker run --rm -p 8000:8000 \
  -v "$PWD/../aaa-out:/app/data:ro" \
  -e CV_EMBEDDINGS_PATH=/app/data/cv_embeddings.parquet \
  vacancy-retrieval-service
```
