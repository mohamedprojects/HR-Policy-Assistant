# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
# 1) Start from a small official Linux image that already has Python 3.11
FROM python:3.11-slim

# 2) Python settings for containers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# 3) Install dependencies FIRST (this layer is cached until requirements.txt changes)
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# 4) Download the embedding model at build time, so the container doesn't download it at startup
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# 5) Copy the application code
COPY . .

# 6) Don't run as root: create a normal user that owns only what it needs
RUN useradd --create-home appuser \
 && mkdir -p /app/uploads /app/data /app/storage \
 && chown -R appuser:appuser /app/uploads /app/data /app/storage /app/.cache
USER appuser

# 7) Document the port, add a health check, and define the start command
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]