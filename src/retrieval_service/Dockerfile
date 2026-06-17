FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    CV_EMBEDDINGS_PATH=/app/data/cv_embeddings.parquet \
    RETRIEVAL_MODEL_NAME=Qwen/Qwen3-Embedding-0.6B \
    RETRIEVAL_MAX_TOP_K=500

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src

EXPOSE 8000

CMD ["uvicorn", "retrieval_service.app:app", "--host", "0.0.0.0", "--port", "8000"]
