# ---------------------------------------------------------------------------
# Stage 1: build the React frontend into static files
# ---------------------------------------------------------------------------
FROM node:22-slim AS frontend

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# FastAPI serves index.html at "/" and the assets under /static
RUN npm run build -- --base=/static/

# ---------------------------------------------------------------------------
# Stage 2: Python backend, serving the API + built frontend
# ---------------------------------------------------------------------------
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_DIR=/app/.fastembed_cache

WORKDIR /app

COPY pyproject.toml ./
COPY *.py alembic.ini ./
COPY alembic ./alembic
RUN pip install --no-cache-dir ".[postgres]"

# Download the embedding model and build the FAISS index at build time, so the container
# starts ready: embedding the whole spec at runtime can take minutes on a small CPU share
RUN python -c "from rag import _get_store; _get_store()"

COPY --from=frontend /frontend/dist ./static

# Run as non-root; /app must be writable for the FAISS index and spec cache
RUN useradd --create-home app \
    && mkdir -p faiss_index \
    && chown -R app /app
USER app

EXPOSE 8000
# Hosts like Render pass the port to listen on in $PORT; 8000 otherwise
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
