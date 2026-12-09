# DevOps Deployment Handoff — UniGuru LLM (`uniguru-llm`)

> **Ownership Boundary:** DevOps exclusively owns containerization, image builds/publication, GPU/CUDA runtime provisioning, networking, TLS, secrets, and Shakti Studio BYOC infrastructure. Development owns the Python FastAPI gateway (`inference/`), model provisioning scripts (`scripts/provision_model.py`), manifest (`deploy/model_release_manifest.json`), and application integration (`bhiv-uniguru`).

---

## A. Deployment Objective

Deploy the independent Python inference service (`inference.gateway:app` + `llama.cpp` `llama-server`) on **Shakti Studio BYOC** targeting **1 × NVIDIA L40S (48 GB VRAM)**, serving the existing `uniguru-qwen2.5-7b-edu` (`production-v002`, GGUF `Q4_K_M`) release over an authenticated HTTP endpoint.

---

## B. Deployment Requirements (`DEVOPS CONFIRMATION REQUIRED`)

| Area | Requirement / Application Expectation | Status |
|---|---|---|
| **NVIDIA Driver & CUDA** | Host NVIDIA driver compatible with CUDA-enabled `llama.cpp` (`llama-server`) and `nvidia-smi -L` accessible inside the gateway runtime when `INFERENCE_RUNTIME_MODE=cuda`. | `DEVOPS CONFIRMATION REQUIRED` |
| **llama.cpp CUDA Build** | `llama-server` compiled with CUDA (`GGML_CUDA`) supporting `--n-gpu-layers` (e.g. `99` for full L40S offload), `--ctx-size 4096`, `--jinja`, `--cont-batching`. | `DEVOPS CONFIRMATION REQUIRED` |
| **GPU Visibility & VRAM** | `1 × NVIDIA L40S 48 GB` visible to both `llama-server` and gateway (`nvidia-smi -L` returns exit code 0 with non-empty stdout). | `DEVOPS CONFIRMATION REQUIRED` |
| **Model Storage & Persistence** | Persistent host/network volume mounted at `UNIGURU_MODELS_DIR` (e.g. `/var/lib/uniguru/models` or `/models`) containing `active/model.gguf` (~4.36 GiB, plus >=15 GB free space for updates/rollback). | `DEVOPS CONFIRMATION REQUIRED` |
| **Network & Ingress** | Gateway listens on `INFERENCE_GATEWAY_HOST:INFERENCE_GATEWAY_PORT` (`0.0.0.0:8001` default). `llama-server` is internal-only (`LLAMA_SERVER_URL`, default `http://127.0.0.1:8080`). | `DEVOPS CONFIRMATION REQUIRED` |
| **External Endpoint & TLS** | HTTPS/TLS termination in front of `:8001` (for `bhiv-uniguru` `QWEN_GATEWAY_BASE_URL`); must preserve `Authorization: Bearer ...` headers and disable buffering for SSE streaming. | `DEVOPS CONFIRMATION REQUIRED` |
| **API Key Management** | Inject `INFERENCE_GATEWAY_API_KEY` via secret store (`INFERENCE_AUTH_REQUIRED=true`). Never bake keys into images or logs. | `DEVOPS CONFIRMATION REQUIRED` |
| **Health & Readiness Probes** | Liveness: `GET /health` (`200`). Readiness: `GET /ready` (`200` when ready, `503` otherwise). | Verified in code |
| **Shutdown & Restart** | Send `SIGTERM` to `uvicorn` (`inference.gateway:app`); lifespan exit calls `scheduler.pause_and_drain(timeout=15.0)` before closing `httpx.AsyncClient`. | Verified in code |
| **Logs & Monitoring** | Collect stdout/stderr logs (`uniguru.inference.*`) and optionally poll `GET /metrics` (Bearer-authenticated). Gateway logs never emit prompts or API keys. | Verified in code |

---

## C. Runtime Architecture

- **Gateway Process:** `python -m uvicorn inference.gateway:app --host 0.0.0.0 --port 8001 --workers 1` (`--workers 1` is required so the in-process `BoundedInferenceScheduler` FIFO queue and `ModelUpdater` state remain coherent).
- **Upstream `llama-server`:** Runs alongside or in a peer container on `LLAMA_SERVER_URL`, exposing `/health`, `/v1/models`, and `/v1/chat/completions`.
- **CPU vs. CUDA Selection:**
  - `INFERENCE_RUNTIME_MODE=cuda` (default): Requires GPU (`INFERENCE_REQUIRE_GPU=true`, `MODEL_GPU_LAYERS=99`). `/ready` returns `503` if `nvidia-smi -L` fails.
  - `INFERENCE_RUNTIME_MODE=auto` (or `INFERENCE_ALLOW_CPU_FALLBACK=true`): Prefers CUDA, falls back to CPU if GPU is unavailable, and explicitly reports `effective_runtime: "cpu"` and `gpu_fallback_used: true`.
  - `INFERENCE_RUNTIME_MODE=cpu`: Explicit CPU mode. Skips all NVIDIA checks (`gpu_available: null` on `/health`).
- **Engine Recommendation:** Retain `qwen25_multidomain_v002_q4_k_m.gguf` and `llama.cpp` (`llama-server`) with CUDA offload rather than switching engines or re-quantizing.

---

## D. Model Provisioning

Keep model weights **outside** container images on persistent storage:

1. **Manifest:** [deploy/model_release_manifest.json](deploy/model_release_manifest.json)
   - Repo: `csshivamverma54/uniguru-qwen2.5-7b-multidomain-v002`
   - Revision: `c49b4fd8591619c0dc071613cfa9cd66d3dbd62e`
   - File: `qwen25_multidomain_v002_q4_k_m.gguf` (`4,683,073,632` bytes)
   - SHA-256: `f40c4e50df8cf74b6408238a088091fca14fb7d01c88c31bbaeb9374471dffd5`
2. **Command (Run once per volume / release update):**
   ```bash
   python scripts/provision_model.py \
     --manifest deploy/model_release_manifest.json \
     --models-root /var/lib/uniguru/models
   ```
   - `provision_model.py` validates size, SHA-256, and `GGUF` magic header, writes `<models-root>/active/model.gguf`, and records `active_release.json` (preserving previous release for `--rollback`).
3. **Pre-Start Check:** Verify `<models-root>/active/model.gguf` exists and matches SHA-256 before launching `llama-server` so restarts do not re-download from Hugging Face.

---

## E. Network and API Contract

- **Gateway Port:** `8001` (`INFERENCE_GATEWAY_PORT`).
- **Required Headers:** `Authorization: Bearer <INFERENCE_GATEWAY_API_KEY>` and `Content-Type: application/json`.
- **Timeout Alignment:** Gateway default total budget = `queue_wait (25s) + connect (3s) + generation (145s) = 173s`. Upstream proxies/load balancers should set read/idle timeouts `>= 180s` and disable proxy buffering for `text/event-stream` (`stream: true`).

---

## F. Deployment Acceptance Checklist

- [ ] GPU detected (`nvidia-smi -L` succeeds).
- [ ] CUDA runtime available to `llama-server` and gateway.
- [ ] `llama.cpp` CUDA backend operational (`llama-server` `/health` returns `200`).
- [ ] GGUF model present at `UNIGURU_GGUF_MODEL_PATH`.
- [ ] SHA-256 verified against `deploy/model_release_manifest.json`.
- [ ] Model loaded (`llama-server` `/v1/models` returns non-empty `data`).
- [ ] Gateway `GET /health` returns `200` with `"inference_ready": true`.
- [ ] Gateway `GET /ready` returns `200` with `"status": "ready"`.
- [ ] `GET /v1/models` returns `uniguru-qwen2.5-7b-edu`.
- [ ] Authenticated `POST /v1/chat/completions` succeeds.
- [ ] Missing/invalid API key returns `HTTP 401`.
- [ ] Streaming (`stream: true`) delivers SSE `data:` chunks end-to-end.
- [ ] Concurrent request queueing behaves cleanly (`429` / `503` on saturation, no crashes).
- [ ] Container restart preserves model volume without re-downloading.
- [ ] Logs contain zero API keys, Bearer tokens, or user prompts.

---

## G. DevOps Handoff Deliverables (Requested Back From DevOps)

1. Deployed HTTPS endpoint URL (`QWEN_GATEWAY_BASE_URL` for `bhiv-uniguru`).
2. Runtime mode & CUDA driver/runtime confirmation.
3. GPU detection output (`nvidia-smi -L` / model name).
4. Model provisioning & SHA-256 verification output.
5. `llama-server` model loading status.
6. `/health` and `/ready` responses.
7. Authentication configuration confirmation (`INFERENCE_AUTH_REQUIRED=true`).
8. Streaming (`stream: true`) verification output.
9. Persistent storage mount details.
10. Deployed Git commit SHA / release revision.
11. Any repository or configuration changes made by DevOps.
