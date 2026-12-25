# syntax=docker/dockerfile:1.7
# One image, two processes (API and UI), selected by the compose `command`.
# - slim base, multi-stage: no compilers or uv in the final image
# - CPU-only torch from the hashed, pinned lockfile
# - models pre-downloaded at the pinned revisions; runtime is fully offline
# - non-root user; no secrets in any layer (.env is in .dockerignore, config comes from env)

ARG PYTHON_IMAGE=python:3.11-slim-bookworm

# ----------------------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/hf \
    HF_HUB_DISABLE_TELEMETRY=1

RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
# Hashes in requirements.txt are verified: a tampered package fails the build.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip sync --python /opt/venv/bin/python --torch-backend cpu /tmp/requirements.txt

WORKDIR /build
COPY app ./app
COPY scripts/download_models.py ./scripts/download_models.py
RUN /opt/venv/bin/python scripts/download_models.py

# ----------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    DATA_DIR=/app/data \
    HOME=/tmp \
    LOG_JSON=true

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
COPY app ./app
COPY ui ./ui
COPY scripts/__init__.py scripts/check_gemini.py ./scripts/
COPY .streamlit ./.streamlit
RUN mkdir -p /app/data && chown app:app /app/data

USER app
EXPOSE 8000 8501
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# --proxy-headers trusts X-Forwarded-For only from FORWARDED_ALLOW_IPS (default 127.0.0.1).
CMD ["uvicorn", "app.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
