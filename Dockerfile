# syntax=docker/dockerfile:1
# Street Annotator: one container = API + background jobs + built web UI.

# ---- 1. build the React UI ------------------------------------------------
FROM node:20.18-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. runtime -------------------------------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    # Ultralytics writes settings/fonts here; keep it out of the read-only parts of the image.
    YOLO_CONFIG_DIR=/tmp/ultralytics HOME=/home/app
# OpenCV (pulled in by Ultralytics) needs these shared libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# CPU-only PyTorch (the default wheels bundle ~2 GB of CUDA libraries).
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY backend/ backend/
COPY ml/ ml/
COPY configs/ configs/
RUN pip install ".[ml,postgres]"

# Bake the default detector weights into the image (no download on first pre-label).
RUN mkdir -p /app/models && curl -fsSL -o /app/models/yolo11n.pt \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

COPY --from=ui /ui/dist frontend/dist

RUN useradd --create-home --uid 1000 app && mkdir -p /var/data && chown app /var/data /app/models

ENV ANNOTATOR_DATA_DIR=/var/data \
    ANNOTATOR_YOLO_WEIGHTS=/app/models/yolo11n.pt \
    ANNOTATOR_PRODUCTION=1 \
    PORT=10000
EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fsS http://127.0.0.1:${PORT}/api/health || exit 1
# Exactly one worker: background jobs run in-process and SQLite has a single writer.
# Start as root only to take ownership of the mounted disk, then run as the unprivileged user.
CMD ["sh", "-c", "chown app:app \"$ANNOTATOR_DATA_DIR\" && exec setpriv --reuid=app --regid=app --init-groups uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
