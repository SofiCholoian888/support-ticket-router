# Image for the hierarchical intent-classification API.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONPATH=/app/src \
    SUPPORT_ROUTER_HOME=/app \
    SUPPORT_ROUTER_MODELS_DIR=/app/models

WORKDIR /app

# Сначала зависимости: этот слой пересобирается, только когда меняется список пакетов.
COPY requirements-api.txt .
RUN --mount=type=secret,id=pip_ca \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi && \
    pip install -r requirements-api.txt

COPY src ./src
COPY data/metadata ./data/metadata
COPY models/intent_classifier.joblib models/intent_classifier_meta.json ./models/

RUN chmod -R a+rX /app/src /app/data /app/models && useradd --create-home --uid 10001 router
USER router

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "support_router.api:app", "--host", "0.0.0.0", "--port", "8000"]
