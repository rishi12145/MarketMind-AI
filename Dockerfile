FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY backend backend
COPY frontend frontend
COPY datasets datasets
COPY sources sources
COPY evaluation evaluation
RUN mkdir -p /data
ENV MARKET_DB=/data/marketmind.sqlite3 \
    MARKET_V2_DB=/data/marketmind_v2.sqlite3 \
    MARKET_RESEARCH_DB=/data/research.sqlite3 \
    MARKET_QDRANT_DIR=/data/qdrant \
    MARKET_ML_CACHE=/data/ml_cache \
    MARKET_SECRET_KEY_FILE=/data/marketmind_secret.key
VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/v2/health', timeout=4)" || exit 1
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8765"]
