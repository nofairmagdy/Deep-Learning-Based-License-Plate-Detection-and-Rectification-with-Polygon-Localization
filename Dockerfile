# syntax=docker/dockerfile:1
# API image: FastAPI + ONNX Runtime on CPU. No PyTorch, no model weights, no OCR model.
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt requirements-aws.txt ./
ARG INSTALL_AWS_EXTRAS=true
RUN pip install -r requirements.txt \
 && if [ "$INSTALL_AWS_EXTRAS" = "true" ]; then pip install -r requirements-aws.txt; fi

FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/opt/venv/bin:$PATH" \
    ALPR_DATABASE_URL=sqlite:////app/data/alpr.db ALPR_STORAGE_DIR=/app/data/images
RUN groupadd --system --gid 10001 alpr && useradd --system --uid 10001 --gid alpr --home /app alpr
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY dashboard ./dashboard
RUN mkdir -p /app/data /app/models && chown -R alpr:alpr /app/data /app/models
USER alpr
EXPOSE 8000
VOLUME ["/app/data"]
# Liveness only: the container is healthy when the process answers. Model/OCR
# readiness is reported by GET /health and checked by the load balancer.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3).status == 200 else 1)"
# One worker per container: models are loaded once per process; scale with more containers.
CMD ["uvicorn", "app.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
