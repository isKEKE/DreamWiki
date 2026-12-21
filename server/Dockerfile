FROM python:3.12-slim

ARG PIP_INDEX_URL=https://pypi.org/simple

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=UTC \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL}

RUN apt-get update \
    && apt-get install -y --no-install-recommends git openssh-client curl ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY embeddings.py indexer.py session_digester.py health_xray.py quarantine.py connectors.py dream_worker.py server.py ./
COPY static ./static

EXPOSE 8788
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8788"]
