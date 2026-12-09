# UniGuru LLM — Independent Inference Service

UniGuru LLM is the standalone Python inference gateway and model-lifecycle service for UniGuru's fine-tuned Qwen 2.5 7B model. It is separated from the main `bhiv-uniguru` application repository so model serving, quantization, hardware scaling, and model updates deploy independently of the frontend, RAG pipeline, and databases, and can be reused by other authorized backend services.

> **Ownership Boundary:** This repository delivers the Python FastAPI inference gateway (`inference/`), model provisioning/verification (`scripts/provision_model.py`, `deploy/model_release_manifest.json`), runtime readiness logic, and API contract. **DevOps exclusively owns all containerization, image builds/publication, and Shakti Studio BYOC infrastructure.**

---

## A. Project Overview

```text
UniGuru Application (bhiv-uniguru) / External Backends
  └─► SharedLLMClient (server-side only)
        └─► HTTP + Bearer Auth (INFERENCE_GATEWAY_API_KEY)
              └─► UniGuru LLM FastAPI Gateway (inference.gateway:app, :8001)
                    └─► BoundedInferenceScheduler (FIFO queue, concurrency gate)
                          └─► llama.cpp (llama-server, :8080)
                                └─► Qwen 2.5 7B Instruct Fine-Tuned GGUF (Q4_K_M)
```

---

## B. Model Information

Verified from [deploy/model_release_manifest.json](deploy/model_release_manifest.json):

| Attribute | Value |
|---|---|
| **Model ID (API)** | `uniguru-qwen2.5-7b-edu` |
| **Release ID** | `production-v002` (`status: approved`) |
| **Base Model** | `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`) |
| **Hugging Face Repository** | `csshivamverma54/uniguru-qwen2.5-7b-multidomain-v002` |
| **HF Commit Revision** | `c49b4fd8591619c0dc071613cfa9cd66d3dbd62e` |
| **Artifact Filename** | `qwen25_multidomain_v002_q4_k_m.gguf` |
| **Format & Quantization** | GGUF `Q4_K_M` (`gguf_architecture: qwen2`) |
| **Expected File Size** | `4,683,073,632` bytes (~`4.36 GiB`) |
| **Expected SHA-256** | `f40c4e50df8cf74b6408238a088091fca14fb7d01c88c31bbaeb9374471dffd5` |
| **Context Length** | `4096` tokens |
| **Minimum Free Disk (Updater)** | `15.0 GB` default (`MODEL_UPDATE_MIN_FREE_DISK_GB`) |

**Why GGUF + `llama.cpp` are retained:** The fine-tuned multidomain v002 release is already packaged, checksum-verified, and validated as a `Q4_K_M` GGUF artifact. Retaining `llama.cpp` (`llama-server`) avoids re-quantization or model-weight changes and supports both CPU fallback and CUDA GPU acceleration (`--n-gpu-layers`) behind the same OpenAI-compatible HTTP contract.

---

## C. Repository Structure

| Path | Responsibility |
|---|---|
| `inference/gateway.py` | **Canonical FastAPI gateway** (`/health`, `/ready`, `/v1/models`, `/v1/chat/completions`, `/generate`, `/metrics`, `/admin/model-update/*`), Bearer auth, `BoundedInferenceScheduler`, SSE streaming, and graceful lifespan drain. |
| `inference/gateway_config.py` | Strictly validated `CpuInferenceConfig.from_env()` loader for CPU/CUDA runtime modes, timeouts, queue bounds, and HF updater settings. |
| `inference/model_updater.py` | Automated Hugging Face release resolver, SHA-256/GGUF validator, single-instance drain/swap/smoke-test activator, and rollback manager. |
| `inference/resource_monitor.py` | Host/cgroup v1/v2 memory, swap, CPU quota, PSI, and disk probes for memory-pressure backpressure and thread clamping. |
| `inference/llama_controller.py` | Narrowly-scoped restart controller helper (`LLAMA_CONTAINER_NAME` allowlist). |
| `inference/serve_local_llm.py`, `llm_inference.py`, `compare_models.py` | Legacy local PyTorch/Transformers utilities (not used by the canonical `gateway` + `llama-server` serving path). |
| `deploy/model_release_manifest.json` | Approved production model release manifest and SHA-256 checksum. |
| `scripts/provision_model.py` | CLI tool to download, verify SHA-256 + GGUF header, atomically activate `/models/active/model.gguf`, and roll back releases. |
| `tests/` | Unit and integration tests (`test_runtime_readiness_and_shutdown.py`, `test_resource_and_model_updater.py`, `test_provision_vm_model.py`). |
| `docs/` | DevOps handoff, API integration, configuration, and troubleshooting guides. |

---

## D. Architecture

```mermaid
flowchart LR
    Client["Application Backend (SharedLLMClient)"] -->|POST /v1/chat/completions + Bearer| GW["FastAPI Gateway (inference.gateway:app :8001)"]
    GW --> Auth["_verify_bearer_auth (hmac.compare_digest)"]
    Auth --> Res["resource_monitor + ModelUpdater"]
    Res --> Sched["BoundedInferenceScheduler (FIFO Queue)"]
    Sched -->|HTTP /v1/chat/completions| Llama["llama-server (llama.cpp :8080)"]
    Llama --> Model["/models/active/model.gguf (Qwen2.5-7B Q4_K_M)"]
    GW -.->|Runtime=cuda only| GPU["nvidia-smi -L Readiness Probe"]
```

- **Authentication:** Constant-time `hmac.compare_digest` Bearer check (`INFERENCE_GATEWAY_API_KEY`) when `INFERENCE_AUTH_REQUIRED=true`.
- **Runtime Selection:** `INFERENCE_RUNTIME_MODE=cuda` (default) requires `nvidia-smi -L` on `/ready` (`INFERENCE_REQUIRE_GPU=true`, `MODEL_GPU_LAYERS=99`) and fails clearly with `503` if GPU is unavailable. Setting `INFERENCE_ALLOW_CPU_FALLBACK=true` (or `INFERENCE_RUNTIME_MODE=auto`) permits explicit CPU fallback and reports `effective_runtime: "cpu"` and `gpu_fallback_used: true`. `INFERENCE_RUNTIME_MODE=cpu` skips all NVIDIA checks (`gpu_available: null`).
- **Resource Monitoring:** Fails closed (`503`) if free/available memory drops below `INFERENCE_MIN_AVAILABLE_MEMORY_MB` (`2048 MB` default) or PSI/memory pressure is critical.

---

## E. Model Lifecycle

1. **Provisioning (Explicit Command):** Run `scripts/provision_model.py` to read `deploy/model_release_manifest.json`, download `qwen25_multidomain_v002_q4_k_m.gguf` from Hugging Face, verify exact byte size + SHA-256 + `GGUF` magic header, and atomically update `<models-root>/active/model.gguf`. *(Automatic HF background updates in `ModelUpdater` are controlled by `MODEL_UPDATE_ENABLED` and `HF_MODEL_REPOSITORY`.)*
2. **Runtime Startup (`llama-server`):** DevOps's runtime launches `llama-server` pointing at `/models/active/model.gguf` on `LLAMA_SERVER_URL` (default `http://127.0.0.1:8080`).
3. **Gateway Startup (`uvicorn`):** `inference.gateway:app` initializes `httpx.AsyncClient` and probes `llama-server` `/health` + `/v1/models` on `/ready`.
4. **Serving & Graceful Shutdown:** Requests pass auth, memory probe, and `BoundedInferenceScheduler`. On shutdown (`SIGTERM`), lifespan exit calls `await scheduler.pause_and_drain(timeout=15.0)` before closing the upstream client.

---

## F. API Documentation

Base URL (default host/port): `http://<GATEWAY_HOST>:8001`

| Endpoint | Auth | Purpose | Status Codes |
|---|---|---|---|
| `GET /health` | Public | Liveness + upstream `llama-server`, `model_present`, `model_loaded`, `inference_ready`, `runtime_mode`, `gpu_available`, queue stats. | `200` |
| `GET /ready` | Public | Readiness gate for load balancers/probes. Checks updater, drain state, model file, memory, GPU (if `cuda`), `llama-server`, and loaded model. | `200`, `503` |
| `GET /v1/models` | Bearer | Lists `uniguru-qwen2.5-7b-edu`, backend, quantization, `context_length`, and `ready`. | `200`, `401`, `503` |
| `POST /v1/chat/completions` | Bearer | OpenAI-compatible chat completions (`model`, `messages`, `max_tokens`/`max_new_tokens`, `temperature`, `top_p`, `stream` SSE). | `200`, `401`, `413`, `422`, `429`, `499`, `502`, `503`, `504` |
| `POST /generate` | Bearer | Legacy compatibility wrapper returning `{"answer", "response", "model"}` (or SSE if `stream=true`). | `200`, `400`, `401`, `413`, `429`, `502`, `503`, `504` |

### Constraints & Defaults (`gateway_config.py` / `gateway.py`)
- **Max Request Body:** `262,144` bytes (`INFERENCE_MAX_REQUEST_BYTES`, returns `HTTP 413`).
- **Max Messages:** `64` messages; `content` max `120,000` chars.
- **Max Output Tokens:** Clamped to `min(requested, MODEL_MAX_GENERATION_TOKENS)` (default `1024`, max `8192`).
- **Scheduler:** `MODEL_MAX_CONCURRENT_GENERATIONS=1`, `MODEL_QUEUE_CAPACITY=16` (`HTTP 429` on overflow), `INFERENCE_QUEUE_WAIT_TIMEOUT_SECONDS=25.0` (`HTTP 503` on queue timeout), `INFERENCE_GENERATION_TIMEOUT_SECONDS=145.0` (`HTTP 504` on timeout), `INFERENCE_CONNECT_TIMEOUT_SECONDS=3.0`.

### Example `POST /v1/chat/completions`
```json
// Request
{
  "model": "uniguru-qwen2.5-7b-edu",
  "messages": [{"role": "user", "content": "What is Python?"}],
  "max_tokens": 256,
  "temperature": 0.2,
  "stream": false
}
```
```json
// Response (200 OK, proxied from llama-server)
{
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Python is a high-level programming language..."}
    }
  ]
}
```

---

## G. Configuration Reference

See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) for the complete table of all environment variables from `inference/gateway_config.py` and `.env.example`.

---

## H. Local Development and Software Testing

*(Software testing only — infrastructure and containerization are owned by DevOps.)*

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run unit & integration test suite (no GPU or live llama-server required)
python -m pytest tests/ -q

# Verify gateway import
python -c "from inference.gateway import app; print(app.title)"

# Provision model to a local directory (requires network + HF repo access)
python scripts/provision_model.py \
  --manifest deploy/model_release_manifest.json \
  --models-root ./models

# Start gateway locally (requires llama-server running on LLAMA_SERVER_URL)
export INFERENCE_GATEWAY_API_KEY="local-dev-key"
export UNIGURU_GGUF_MODEL_PATH="./models/active/model.gguf"
python -m uvicorn inference.gateway:app --host 127.0.0.1 --port 8001 --workers 1
```
