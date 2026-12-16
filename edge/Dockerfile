# Edge inference service for a rul-release version.
# Build from the repository root after `python3 -m edge.fetch_model --version <N>`:
#   docker build -f edge/Dockerfile -t rul-edge:v<N> .

FROM python:3.13-slim

# OpenMP runtime required by LightGBM and XGBoost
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

# Release fetched from the MLflow registry at build time
COPY build/edge-model /model

# Runtime defaults; EDGE_NAME is set per node at deployment
ENV MODEL_DIR=/model \
    MQTT_BROKER=192.168.64.1 \
    EDGE_NAME=edge1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

EXPOSE 8000
CMD ["python", "-m", "edge.service"]
