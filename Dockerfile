# Multi-stage build keeps the final image lean. The builder stage compiles
# wheels (fastembed pulls onnxruntime which has C++ deps); the runtime stage
# carries only the installed site-packages.
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# Install build deps. We keep this list minimal — fastembed wheels are
# prebuilt for linux/amd64 and linux/arm64 so we usually don't need a compiler.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY gateway/ ./gateway/
COPY README.md ./

RUN pip install --prefix=/install ".[otel]"

# ---- runtime ----
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # fastembed caches ONNX models here; mounting a volume avoids re-downloads.
    FASTEMBED_CACHE_PATH=/app/models

# curl is for the compose healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app

COPY --from=builder /install /usr/local
COPY gateway/ ./gateway/
COPY config/ ./config/

RUN mkdir -p /app/models && chown -R app:app /app
USER app

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8080/health/live || exit 1

# uvicorn with a single worker — horizontal scaling is the deployment story,
# not in-process worker count. README has the "why not gunicorn -w N" note.
CMD ["uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
