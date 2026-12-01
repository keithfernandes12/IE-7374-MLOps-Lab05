# syntax=docker/dockerfile:1

# Base image pinned by exact tag AND digest: the tag says what it is, the digest guarantees
# every build starts from the same bytes even if the tag is re-pushed upstream.
ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# ---------- stage 1: install dependencies into a virtual environment ----------
FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the requirements first, so this slow layer is reused when just the code changes
COPY requirements.txt .
RUN pip install -r requirements.txt && pip check

# ---------- stage 2: small runtime image ----------
FROM ${PYTHON_IMAGE} AS runtime

ARG GIT_SHA=unknown
ARG IMAGE_VERSION=dev

LABEL org.opencontainers.image.title="lab5-trainer" \
      org.opencontainers.image.description="Reproducible Random Forest training job (IE 7374 MLOps Lab 5, Docker Lab 1)" \
      org.opencontainers.image.source="https://github.com/keithfernandes12/IE-7374-MLOps-Lab05" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${IMAGE_VERSION}"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GIT_SHA=${GIT_SHA} \
    IMAGE_VERSION=${IMAGE_VERSION} \
    OUTPUT_DIR=/app/artifacts

# Fixed, non-root user. A fixed UID makes it easy to give the user write access to a mounted folder.
# Not --system: system accounts must have a UID below 1000, and useradd warns about 10001.
# A real home directory, because HOME points there and some libraries write caches to it.
RUN groupadd --gid 10001 trainer \
 && useradd --uid 10001 --gid trainer --create-home --shell /usr/sbin/nologin trainer

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/ ./
RUN mkdir -p /app/artifacts && chown trainer:trainer /app/artifacts

USER trainer

# ENTRYPOINT + empty CMD: `docker run image --n-estimators 200` passes flags straight to train.py
ENTRYPOINT ["python", "train.py"]
CMD []
