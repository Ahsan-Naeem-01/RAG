# Build context: repo root
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 \
    MODEL_CACHE=/models PYTHONPATH=/app/common SERVICE_NAME=embedding
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY services/embedding/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ENV EMBED_MODEL=${EMBED_MODEL}
# bake the model into the image -> fast, offline-capable scale-out
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBED_MODEL}', cache_dir='/models')"
COPY common/ragcommon /app/common/ragcommon
COPY services/embedding/app /app/app
RUN useradd -m app && chown -R app /models /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
