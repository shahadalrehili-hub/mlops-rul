# Edge inference service for the RUL model.
# Build from the repository root after running `python3 -m edge.fetch_model`:
#   docker build -f edge/Dockerfile -t rul-edge:<version> .

FROM python:3.13-slim

# OpenMP runtime required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies (separate layer, cached across code changes)
COPY build/edge-model/image-requirements.txt edge/requirements.txt ./
RUN pip install --no-cache-dir -r image-requirements.txt -r requirements.txt

# Application code
COPY p7 p7
COPY mlops mlops
COPY edge edge

# Production model, fetched from the MLflow registry at build time
COPY build/edge-model /model

# Runtime defaults; EDGE_NAME is overridden per node at deployment
ENV MODEL_URI=/model \
    MQTT_BROKER=192.168.64.1 \
    EDGE_NAME=edge1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

EXPOSE 8000
CMD ["python", "-m", "edge.service"]
