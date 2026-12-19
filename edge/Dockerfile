
FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY build/edge-model/image-requirements.txt edge/requirements.txt ./
RUN pip install --no-cache-dir -r image-requirements.txt -r requirements.txt

COPY p7 p7
COPY mlops mlops
COPY edge edge

COPY build/edge-model /model

ENV MODEL_DIR=/model \
    MQTT_BROKER=192.168.64.1 \
    EDGE_NAME=edge1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

EXPOSE 8000
CMD ["python", "-m", "edge.service"]
