# OMNIVIS: single-container image (UI + API on one port).
# Full PyTorch build (needs ≥2 GB RAM: a VM, Oracle Cloud free ARM, HF Spaces). For Render free use Dockerfile.lite.
#   docker build -t omnivis . && docker run -p 7860:7860 omnivis

# ── Stage 1: build the React UI ──────────────────────────────
FROM node:20-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ── Stage 2: Python runtime (CPU) ────────────────────────────
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

# Spaces run containers as uid 1000.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/home/user/.cache/torch \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics \
    OMNIVIS_ALLOW_PRIVATE_URLS=0 \
    OMNIVIS_MAX_UPLOAD_MB=50 \
    OMNIVIS_IMGSZ=480 \
    PORT=7860
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image ~2 GB smaller than the CUDA build.
RUN pip install --upgrade pip \
 && pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY --chown=user backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY --chown=user backend/ backend/
COPY --chown=user deploy/ deploy/
COPY --from=ui --chown=user /ui/dist frontend/dist
# The app writes its SQLite DB, uploads and reports under backend/.
RUN chown user:user /home/user/app /home/user/app/backend

USER user
RUN python deploy/prefetch_models.py

WORKDIR /home/user/app/backend
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s \
    CMD curl -fs http://localhost:${PORT}/api/health || exit 1
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT} --ws-max-size 16777216 --proxy-headers --forwarded-allow-ips='*'"]
