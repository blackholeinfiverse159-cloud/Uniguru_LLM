# UniGuru LLM Inference Service — Ownership & API Handoff

**Model Artifact:** `qwen25_multidomain_v002_q4_k_m.gguf` (`production-v002`, `uniguru-qwen2.5-7b-edu`, SHA-256 `f40c4e50df8cf74b6408238a088091fca14fb7d01c88c31bbaeb9374471dffd5`)  
**Target GPU Hardware:** `1 × NVIDIA L40S 48 GB` (Shakti Studio BYOC)

## Ownership Boundary
- **DevOps Exclusively Owns:** All containerization (`Dockerfile`s, Compose files, `.dockerignore`), Docker image builds and registry publication, and Shakti Studio BYOC infrastructure configuration (GPU drivers, CUDA runtime images, volume mounts, ingress, TLS, and secret injection).
- **Our Deliverable:** The independently maintained Python FastAPI inference service (`inference/`), model provisioning/checksum verification (`scripts/provision_model.py`, `deploy/model_release_manifest.json`), runtime-specific CPU/CUDA readiness logic, and its documented HTTP API contract.

## API Contract
- **Entrypoint:** `uvicorn inference.cpu_gateway:app --host 0.0.0.0 --port 8001 --workers 1`
- **Authentication:** `Authorization: Bearer <INFERENCE_GATEWAY_API_KEY>` (`hmac.compare_digest()`) on `/v1/models`, `/v1/chat/completions`, `/generate`, `/metrics`, `/admin/*`.
- **Endpoints:** `GET /health`, `GET /ready`, `GET /v1/models`, `POST /v1/chat/completions` (JSON + SSE `stream=true`), `POST /generate`.

## Runtime-Specific Readiness & Lifecycle
- **CPU Mode (`INFERENCE_RUNTIME_MODE=cpu`):** Skips all NVIDIA/CUDA checks (`gpu_available: null`) and runs without NVIDIA dependencies.
- **CUDA Mode (`INFERENCE_RUNTIME_MODE=cuda`):** `/ready` verifies `nvidia-smi -L` succeeds when `INFERENCE_REQUIRE_GPU=true`, alongside model artifact existence and upstream `llama-server` readiness.
- **Graceful Shutdown:** FastAPI lifespan exit calls `scheduler.pause_and_drain(timeout=15.0)` before closing upstream HTTP connections.
