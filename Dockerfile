# Pinned by digest so a rebuild produces the same base image.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    REPOLENS_DATA_DIR=/app/data \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# git clones repositories; curl backs the healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt ./requirements.txt

# CPU-only torch: the default index pulls ~4 GB of CUDA wheels that a
# CPU-only container never uses. The version range matches the pin in
# requirements.txt, so the second install does not replace this wheel with a
# CUDA build from PyPI.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.4,<2.16" \
    && pip install --no-cache-dir -r requirements.txt

COPY app/streamlit_app.py app/workspace.py app/vectorstore.py app/textsplit.py \
     app/interpreter.py app/theme.py app/history.py app/repofiles.py app/cli.py \
     app/routing.py ./

# Run as a non-root user with a writable data directory for clones and index.
RUN useradd --create-home --uid 10001 repolens \
    && mkdir -p /app/data/repos /app/data/vectorstore \
    && chown -R repolens:repolens /app
USER repolens

VOLUME ["/app/data"]
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
