# Build from the repository root so the committed evaluation results ship with the image:
#   docker build -f backend/Dockerfile -t bhashascribe-backend .
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# Hugging Face Spaces run containers as uid 1000.
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /home/user/app

COPY --chown=user backend/pyproject.toml backend/uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Bake the model into the image so a cold start does not wait on a download.
ARG MODEL_ID=rahulmandal11/bhashascribe-whisper-small-ct2
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}')"

COPY --chown=user backend/app ./app
COPY --chown=user evaluation/results/*.json ./results/

# Audio is decoded with PyAV, whose wheels bundle the FFmpeg libraries, so no
# system ffmpeg is needed. Feedback goes to /tmp: Spaces have no persistent disk.
ENV BHASHASCRIBE_MODEL_ID=${MODEL_ID} \
    BHASHASCRIBE_BENCHMARKS_DIR=/home/user/app/results \
    BHASHASCRIBE_FEEDBACK_DIR=/tmp/feedback \
    HF_HUB_OFFLINE=1

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/v1/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
