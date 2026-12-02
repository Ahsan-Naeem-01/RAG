# Build context: repo root. One image, three roles: api | worker | cli
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 PYTHONPATH=/app/common:/app \
    HF_HOME=/models/hf SERVICE_NAME=ingestion
RUN apt-get update && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY services/ingestion/requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
# bake tokenizer (token-accurate chunking) so the container works offline
RUN python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('${EMBED_MODEL}')"
COPY common/ragcommon /app/common/ragcommon
COPY services/ingestion/app /app/app
# dataset snapshot + pre-extracted OCR text (OCR is slow; done once offline, reproducible)
COPY data/raw /data/raw
COPY data/extracted /data/extracted
RUN useradd -m app && mkdir -p /uploads /cache && chown -R app /app /models /uploads /cache
USER app
EXPOSE 8000 9100
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
