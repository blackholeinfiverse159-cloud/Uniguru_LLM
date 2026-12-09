# UniGuru LLM — Troubleshooting Guide

This guide separates **Application-Level Issues** (owned by Development) from **Infrastructure & Runtime Issues** (owned by DevOps).

---

## 1. Model Provisioning & Loading

| Symptom | Owner | Diagnosis & Resolution |
|---|---|---|
| **Model download failure** (`provision_model.py` fails) | DevOps / Network | Check outbound HTTPS access to Hugging Face (`huggingface.co`), `HF_TOKEN` (if gated/rate-limited), and >=15 GB free disk space on `--models-root`. |
| **Checksum mismatch** (`validate_gguf_artifact` raises SHA-256 error) | DevOps / App | Re-run `scripts/provision_model.py --manifest deploy/model_release_manifest.json --models-root <dir>`. Confirm `sha256` matches `f40c4e50df8cf74b6408238a088091fca14fb7d01c88c31bbaeb9374471dffd5`. |
| **Model file missing** (`/ready` returns `503: Model artifact is not present`) | DevOps | Verify volume mount at `UNIGURU_MODELS_DIR` and confirm `UNIGURU_GGUF_MODEL_PATH` (`/models/active/model.gguf`) exists inside the gateway runtime. |
| **`llama.cpp` startup failure** | DevOps | Check `llama-server` logs for missing shared CUDA libraries, invalid `--ctx-size` / `--n-gpu-layers`, or unreadable `/models/active/model.gguf`. |
| **Model loading failure** (`/ready` returns `503: Upstream llama-server has not loaded a model`) | DevOps | `llama-server` `/health` returned 200/503 or `/v1/models` returned empty `data`. Wait for `LLAMA_READY_TIMEOUT_SECONDS` (`120s`) or inspect `llama-server` memory allocation. |

---

## 2. GPU & CUDA Issues (DevOps Infrastructure Scope)

| Symptom | Owner | Diagnosis & Resolution |
|---|---|---|
| **CUDA unavailable / GPU not detected** (`/ready` returns `503: CUDA GPU is required but unavailable`) | DevOps | `INFERENCE_RUNTIME_MODE=cuda` and `INFERENCE_REQUIRE_GPU=true` run `nvidia-smi -L`. Verify NVIDIA container runtime, host driver, and GPU device allocation. (For CPU-only nodes, set `INFERENCE_RUNTIME_MODE=cpu`.) |
| **Insufficient GPU memory** (`llama-server` OOM on load) | DevOps | Confirm `1 × NVIDIA L40S 48 GB` is allocated and not shared with other VRAM-heavy workloads (`Q4_K_M` 7B + 4096 ctx requires ~5–8 GB VRAM). |

---

## 3. Gateway Readiness, Auth & Networking

| Symptom | Owner | Diagnosis & Resolution |
|---|---|---|
| **Gateway readiness failure** (`503: Memory pressure critical`) | DevOps | Host/cgroup available RAM dropped below `INFERENCE_MIN_AVAILABLE_MEMORY_MB` (`2048 MB` default). Increase container memory limit or tune threshold. |
| **Authentication `HTTP 401`** (`Missing` or `Invalid inference gateway authorization token`) | DevOps / Caller | Confirm `INFERENCE_GATEWAY_API_KEY` matches on both caller (`bhiv-uniguru`) and gateway, and reverse proxy preserves `Authorization: Bearer ...`. |
| **Configuration `HTTP 503`** (`Inference gateway authentication key is not configured`) | DevOps | `INFERENCE_AUTH_REQUIRED=true` is set without `INFERENCE_GATEWAY_API_KEY` in the gateway environment. |
| **Network connectivity failure** (`ConnectTimeout` / `502 Upstream inference service unavailable`) | DevOps | Verify `LLAMA_SERVER_URL` (`http://uniguru-llama-server:8080` or `http://127.0.0.1:8080`) is reachable from the gateway, and `QWEN_GATEWAY_BASE_URL` is reachable from `bhiv-uniguru`. |

---

## 4. Queueing, Timeouts & Streaming

| Symptom | Owner | Diagnosis & Resolution |
|---|---|---|
| **Queue overflow (`HTTP 429`)** | App / DevOps | `queued_requests >= MODEL_QUEUE_CAPACITY` (`16`). Back off and retry, or increase `MODEL_MAX_CONCURRENT_GENERATIONS` (`--parallel`) if GPU VRAM/compute allows. |
| **Queue wait timeout (`HTTP 503`)** | App / DevOps | Request waited longer than `INFERENCE_QUEUE_WAIT_TIMEOUT_SECONDS` (`25.0s`). |
| **Generation timeout (`HTTP 504`)** | App / DevOps | Upstream `llama-server` exceeded `INFERENCE_GENERATION_TIMEOUT_SECONDS` (`145.0s`). Lower `max_tokens` or verify GPU offload (`--n-gpu-layers 99`). |
| **Streaming interruption** | DevOps / Caller | Ensure reverse proxies/load balancers disable response buffering (`X-Accel-Buffering: no`) and have idle read timeout `>= 180s`. |
