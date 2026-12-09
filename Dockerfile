# syntax=docker/dockerfile:1

# ============================================================
# STAGE 1: BUILD LLAMA.CPP WITH CUDA
# Optimized for NVIDIA L40S (SM 89)
# ============================================================

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS llama-builder

ARG DEBIAN_FRONTEND=noninteractive
ARG LLAMA_CPP_REF=79fb307792c43ed312ca512b27d16d77305c3a5f
ARG CUDA_ARCHITECTURES=89
ARG BUILD_JOBS=2

RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    bash \
    tini \
    libgomp1 \
    libstdc++6 \
    libssl3 \
    libffi8 \
    libsqlite3-0 \
    libbz2-1.0 \
    liblzma5 \
    zlib1g \
    libreadline8 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir "cmake>=3.28,<4"

WORKDIR /src

RUN git init llama.cpp \
    && cd llama.cpp \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin "${LLAMA_CPP_REF}" \
    && git checkout FETCH_HEAD \
    && git submodule update --init --recursive

RUN cmake -S /src/llama.cpp -B /src/llama.cpp/build \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_CURL=OFF \
    && cmake --build /src/llama.cpp/build \
       --target llama-server \
       --parallel "${BUILD_JOBS}"


# ============================================================
# STAGE 2: CUDA PRODUCTION RUNTIME
# ============================================================

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:/opt/llama/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/llama/bin:/usr/local/cuda/lib64" \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    bash \
    tini \
    libgomp1 \
    libstdc++6 \
    libssl3 \
    libffi8 \
    libsqlite3-0 \
    libbz2-1.0 \
    liblzma5 \
    zlib1g \
    libreadline8 \
    && rm -rf /var/lib/apt/lists/*


# ============================================================
# INSTALL PYTHON 3.12 AND DEPENDENCIES
# ============================================================

COPY --from=ghcr.io/astral-sh/uv:0.9.18 \
    /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/python-install

RUN uv python install 3.12 \
    && uv venv --python 3.12 /opt/venv

WORKDIR /app

COPY requirements.txt .

RUN uv pip install \
    --python /opt/venv/bin/python \
    --no-cache \
    -r requirements.txt


# ============================================================
# COPY CUDA INFERENCE ENGINE
# ============================================================

COPY --from=llama-builder \
    /src/llama.cpp/build/bin/ /opt/llama/bin/

RUN test -x /opt/llama/bin/llama-server \
    && python --version \
    && python -c "import fastapi, uvicorn, httpx, pydantic"


# ============================================================
# APPLICATION ENVIRONMENT
# ============================================================

ENV UNIGURU_ENVIRONMENT=production \
    INFERENCE_GATEWAY_HOST=0.0.0.0 \
    INFERENCE_GATEWAY_PORT=8001 \
    INFERENCE_RUNTIME_MODE=cuda \
    INFERENCE_REQUIRE_GPU=true \
    INFERENCE_ALLOW_CPU_FALLBACK=false \
    LLAMA_SERVER_URL=http://127.0.0.1:8080 \
    LLAMA_SERVER_BIN=/opt/llama/bin/llama-server \
    UNIGURU_MODELS_DIR=/models \
    UNIGURU_GGUF_MODEL_PATH=/models/active/model.gguf \
    MODEL_INFERENCE_BACKEND=llama.cpp \
    MODEL_QUANTIZATION=Q4_K_M \
    MODEL_GPU_LAYERS=99 \
    MODEL_CONTEXT_LENGTH=4096 \
    MODEL_MAX_GENERATION_TOKENS=1024 \
    MODEL_MAX_CONCURRENT_GENERATIONS=1 \
    MODEL_QUEUE_CAPACITY=16 \
    MODEL_INFERENCE_THREADS=2 \
    MODEL_MAX_INFERENCE_THREADS=4 \
    MODEL_UPDATE_ENABLED=false \
    MODEL_UPDATE_STARTUP_CHECK=false \
    MODEL_AUTO_DEPLOY_ENABLED=false \
    INFERENCE_QUEUE_WAIT_TIMEOUT_SECONDS=25 \
    INFERENCE_GENERATION_TIMEOUT_SECONDS=145 \
    INFERENCE_MIN_AVAILABLE_MEMORY_MB=2048

COPY inference/ ./inference/
COPY scripts/ ./scripts/
COPY deploy/model_release_manifest.json ./deploy/model_release_manifest.json

RUN test -f /app/inference/gateway.py \
    && test -f /app/scripts/provision_model.py \
    && test -f /app/deploy/model_release_manifest.json \
    && python -c "from inference.gateway import app; print(app.title)"


# ============================================================
# EMBEDDED STARTUP SCRIPT
# No external entrypoint.sh required
# ============================================================

RUN <<'DOCKER_SCRIPT'
cat > /usr/local/bin/uniguru-entrypoint <<'BASH_SCRIPT'
#!/usr/bin/env bash

set -Eeuo pipefail

cd /app

export INFERENCE_AUTH_REQUIRED=true
export INFERENCE_RUNTIME_MODE=cuda
export INFERENCE_REQUIRE_GPU=true
export INFERENCE_ALLOW_CPU_FALLBACK=false

export MODEL_UPDATE_ENABLED=false
export MODEL_UPDATE_STARTUP_CHECK=false
export MODEL_AUTO_DEPLOY_ENABLED=false

export UNIGURU_GGUF_MODEL_PATH="${UNIGURU_MODELS_DIR}/active/model.gguf"
export LLAMA_SERVER_URL="http://127.0.0.1:8080"

LLAMA_PID=""
GATEWAY_PID=""

cleanup() {
    trap - EXIT TERM INT

    if [ -n "$GATEWAY_PID" ]; then
        kill -TERM "$GATEWAY_PID" 2>/dev/null || true
        wait "$GATEWAY_PID" 2>/dev/null || true
    fi

    if [ -n "$LLAMA_PID" ]; then
        kill -TERM "$LLAMA_PID" 2>/dev/null || true
        wait "$LLAMA_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

echo "=========================================="
echo " UniGuru LLM - Yotta Shakti GPU Runtime"
echo "=========================================="

# ------------------------------------------------------------
# 1. VALIDATE API KEY
# ------------------------------------------------------------

if [ -z "${INFERENCE_GATEWAY_API_KEY:-}" ]; then
    echo "ERROR: INFERENCE_GATEWAY_API_KEY is required."
    exit 1
fi

# ------------------------------------------------------------
# 2. VALIDATE NVIDIA GPU
# ------------------------------------------------------------

echo "[1/5] Checking NVIDIA GPU..."

if ! nvidia-smi -L; then
    echo "ERROR: NVIDIA GPU is not available."
    exit 1
fi

# ------------------------------------------------------------
# 3. VALIDATE MODEL STORAGE
# ------------------------------------------------------------

echo "[2/5] Checking model storage..."

mkdir -p "$UNIGURU_MODELS_DIR"

if [ ! -w "$UNIGURU_MODELS_DIR" ]; then
    echo "ERROR: Model storage is not writable."
    exit 1
fi

# ------------------------------------------------------------
# 4. PROVISION AND VERIFY MODEL
# ------------------------------------------------------------

echo "[3/5] Provisioning approved GGUF model..."

python scripts/provision_model.py \
    --manifest deploy/model_release_manifest.json \
    --models-root "$UNIGURU_MODELS_DIR"

python - <<'PYTHON_SCRIPT'
import json
import os
from pathlib import Path
from scripts.provision_model import validate_gguf_artifact

manifest = json.loads(
    Path("deploy/model_release_manifest.json").read_text()
)

validate_gguf_artifact(
    Path(os.environ["UNIGURU_GGUF_MODEL_PATH"]),
    manifest["expected_size_bytes"],
    manifest["sha256"]
)

print("Model SHA-256 and GGUF verification passed.")
PYTHON_SCRIPT

# ------------------------------------------------------------
# 5. START CUDA LLAMA-SERVER
# ------------------------------------------------------------

echo "[4/5] Starting CUDA llama-server..."

llama-server \
    --model "$UNIGURU_GGUF_MODEL_PATH" \
    --alias uniguru-qwen2.5-7b-edu \
    --host 127.0.0.1 \
    --port 8080 \
    --n-gpu-layers "$MODEL_GPU_LAYERS" \
    --ctx-size "$MODEL_CONTEXT_LENGTH" \
    --threads "$MODEL_INFERENCE_THREADS" \
    --parallel "$MODEL_MAX_CONCURRENT_GENERATIONS" \
    --jinja \
    --cont-batching &

LLAMA_PID=$!

echo "Waiting for llama-server readiness..."

READY=false

for ((i=1; i<=120; i++)); do

    if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
        echo "ERROR: llama-server exited unexpectedly."
        exit 1
    fi

    if curl -fsS --max-time 3 \
        http://127.0.0.1:8080/health >/dev/null 2>&1; then

        READY=true
        break
    fi

    sleep 5
done

if [ "$READY" != "true" ]; then
    echo "ERROR: Model loading timeout."
    exit 1
fi

echo "CUDA inference server is ready."

# ------------------------------------------------------------
# 6. START FASTAPI GATEWAY
# ------------------------------------------------------------

echo "[5/5] Starting FastAPI gateway..."

python -m uvicorn inference.gateway:app \
    --host 0.0.0.0 \
    --port 8001 \
    --workers 1 \
    --timeout-graceful-shutdown 30 &

GATEWAY_PID=$!

echo "UniGuru LLM gateway started on port 8001."

# Stop container if either process exits
wait -n "$LLAMA_PID" "$GATEWAY_PID" || true

echo "ERROR: An inference process has stopped."
exit 1

BASH_SCRIPT

chmod 755 /usr/local/bin/uniguru-entrypoint
DOCKER_SCRIPT


# ============================================================
# NON-ROOT RUNTIME USER
# ============================================================

RUN groupadd --system --gid 10001 app \
    && useradd --system \
       --uid 10001 \
       --gid app \
       --home-dir /app \
       --shell /usr/sbin/nologin app \
    && mkdir -p /models \
    && chown -R app:app /app /models

ENV HOME=/app

USER 10001:10001

EXPOSE 8001


# ============================================================
# HEALTH CHECK
# ============================================================

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=900s \
    --retries=5 \
    CMD curl -fsS --max-time 7 \
        http://127.0.0.1:8001/ready || exit 1


# ============================================================
# START CONTAINER
# ============================================================

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/uniguru-entrypoint"]
