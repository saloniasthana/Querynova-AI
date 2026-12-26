# QueryNova AI - Streamlit app image
#
#   docker build -t querynova-ai .
#   docker run --rm -p 8501:8501 -e DATABASE_URL=... -e GROQ_API_KEY=... -e GROQ_MODEL=... querynova-ai
#   (or simply: docker compose up --build)
#
# Secrets are never baked into the image: they arrive as environment variables at runtime.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the app needs at runtime (see .dockerignore)
COPY app ./app
COPY data/schema_descriptions.yaml ./data/schema_descriptions.yaml
COPY .streamlit ./.streamlit

# Download the embedding model now (~130 MB), so containers start fast and offline-ready
RUN python -c "from app.retrieval.embeddings import get_model; get_model()"

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f\"http://localhost:{os.getenv('PORT', '8501')}/_stcore/health\", timeout=4)"

# Build the FAISS index at start-up (it reads category values from the database),
# then serve. PORT is set by hosts such as Render / Cloud Run; default 8501.
CMD ["sh", "-c", "python -m app.retrieval.build_index && exec streamlit run app/ui/streamlit_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
