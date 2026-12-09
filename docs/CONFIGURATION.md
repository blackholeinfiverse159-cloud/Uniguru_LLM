# UniGuru LLM — Configuration Reference

All gateway settings are loaded and strictly validated by `CpuInferenceConfig.from_env()` in [inference/gateway_config.py](../inference/gateway_config.py). Never commit `.env` files or real credentials.

---

## 1. Gateway Server & Authentication

| Variable | Required | Default | Valid Values / Range | Security / Notes |
|---|---|---|---|---|
| `INFERENCE_GATEWAY_HOST` | No | `127.0.0.1` | Host/IP (`0.0.0.0` in service) | Bind address for Uvicorn. |
| `INFERENCE_GATEWAY_PORT` | No | `8001` | `1..65535` | HTTP port exposed by the gateway. |
| `INFERENCE_AUTH_REQUIRED` | Prod: Yes | `true` in prod or if key set | `true` / `false` | Must be `true` in production. |
| `INFERENCE_GATEWAY_API_KEY` | **Yes** | `""` | Non-empty secret string | Bearer token verified via `hmac.compare_digest`. Store in secret manager only. |
| `INFERENCE_MAX_REQUEST_BYTES` | No | `262144` (256 KiB) | `1024..4194304` | Protects gateway from oversized payloads (`HTTP 413`). |

---

## 2. Runtime Mode (CPU vs. CUDA)

| Variable | Required | Default | Valid Values / Range | Notes |
|---|---|---|---|---|
| `INFERENCE_RUNTIME_MODE` | No | `cuda` | `cuda` \| `cpu` \| `auto` | `cuda` (default) requires GPU unless fallback is enabled; `cpu` skips all NVIDIA checks; `auto` prefers GPU with CPU fallback. |
| `INFERENCE_REQUIRE_GPU` | No | `true` if `cuda` without fallback, else `false` | `true` / `false` | When `true`, `/ready` fails (`503`) if `nvidia-smi -L` fails. |
| `INFERENCE_ALLOW_CPU_FALLBACK` | No | `true` if `auto`, else `false` | `true` / `false` | When `true` and GPU is unavailable, reports `effective_runtime: "cpu"` and `gpu_fallback_used: true`. |
| `MODEL_GPU_LAYERS` | No | `99` if `cuda`/`auto`, else `0` | `-1..999` | GPU offload layer count passed to `llama-server --n-gpu-layers` (`-1` = auto-all). |

---

## 3. Upstream `llama.cpp` & Model Paths

| Variable | Required | Default | Valid Values / Range | Notes |
|---|---|---|---|---|
| `LLAMA_SERVER_URL` | No | `http://127.0.0.1:8080` | HTTP URL | Upstream `llama-server` base URL. |
| `LLAMA_RELOAD_URL` | No | `""` | HTTP URL | Optional `llama_controller` URL for automated restarts. |
| `LLAMA_READY_TIMEOUT_SECONDS` | No | `120.0` | `1.0..600.0` | Max wait for `llama-server /health` after reload. |
| `LLAMA_SERVER_BIN` | No | `llama-server` | Binary name/path | Executable name if invoked locally. |
| `UNIGURU_MODELS_DIR` | No | `/var/lib/uniguru/models` (prod) / `models/runtime` (dev) | Directory path | Persistent model storage root. |
| `UNIGURU_GGUF_MODEL_PATH` | No | `<UNIGURU_MODELS_DIR>/active/model.gguf` | File path | Active GGUF artifact checked by `/health` and `/ready`. |
| `MODEL_INFERENCE_BACKEND` | No | `llama.cpp` | `llama.cpp` | Inference engine identifier. |
| `MODEL_QUANTIZATION` | No | `Q4_K_M` | `Q4_K_M` \| `Q5_K_M` \| `Q8_0` | Quantization format metadata. |

---

## 4. Scheduler, Concurrency, Timeouts & Resources

| Variable | Required | Default | Valid Values / Range | Notes |
|---|---|---|---|---|
| `MODEL_INFERENCE_THREADS` (or `LLAMA_THREADS`) | No | `2` | `1..64` | Must not exceed `MODEL_MAX_INFERENCE_THREADS`. |
| `MODEL_MAX_INFERENCE_THREADS` | No | `4` | `1..64` | Upper clamp for CPU thread calculation. |
| `MODEL_MAX_CONCURRENT_GENERATIONS` (or `LLAMA_PARALLEL_SLOTS`) | No | `1` | `1..16` | Semaphore slots matching `llama-server --parallel`. |
| `MODEL_CONTEXT_LENGTH` (or `LLAMA_CONTEXT_SIZE`) | No | `4096` | `512..32768` | Context window reported by `/v1/models`. |
| `MODEL_MAX_GENERATION_TOKENS` (or `LLAMA_MAX_TOKENS`) | No | `1024` | `64..8192` | Hard ceiling applied to `max_tokens`. |
| `MODEL_QUEUE_CAPACITY` (or `INFERENCE_QUEUE_CAPACITY`) | No | `16` | `1..200` | Max queued waiters before `HTTP 429`. |
| `INFERENCE_QUEUE_WAIT_TIMEOUT_SECONDS` | No | `25.0` | `0.05..300.0` | Max queue wait before `HTTP 503`. |
| `INFERENCE_GENERATION_TIMEOUT_SECONDS` | No | `145.0` | `0.1..600.0` | Max upstream generation time before `HTTP 504`. |
| `INFERENCE_CONNECT_TIMEOUT_SECONDS` | No | `3.0` | `0.1..30.0` | TCP connect timeout to `llama-server`. |
| `INFERENCE_HEALTH_CHECK_INTERVAL_SECONDS` | No | `30` | `5..300` | Health probe interval metadata. |
| `INFERENCE_MIN_AVAILABLE_MEMORY_MB` | No | `2048` | `256..65536` | Memory-pressure cutoff for `503` backpressure. |

---

## 5. Automated Hugging Face Model Updater

| Variable | Required | Default | Valid Values / Range | Notes |
|---|---|---|---|---|
| `MODEL_UPDATE_ENABLED` | No | `true` | `true` / `false` | Background updater only runs if `HF_MODEL_REPOSITORY` is also non-empty. |
| `HF_MODEL_REPOSITORY` | No | `""` | HF repo ID | Empty disables background HF checks. |
| `HF_MODEL_CHANNEL` | No | `production` | Channel branch/tag | HF ref resolved by `ModelUpdater`. |
| `HF_MODEL_REVISION` | No | `""` | 40-char SHA | Optional pinned HF commit SHA. |
| `HF_TOKEN` | No | `""` | Secret token | Optional HF auth token; never logged. |
| `MODEL_UPDATE_INTERVAL_HOURS` | No | `24.0` | `0.01..720.0` | Polling interval. |
| `MODEL_UPDATE_STARTUP_CHECK` | No | `true` | `true` / `false` | Run update check at startup. |
| `MODEL_UPDATE_RETENTION_COUNT` | No | `3` | `1..20` | Retained historical releases. |
| `MODEL_UPDATE_RETRY_LIMIT` | No | `3` | `1..10` | Download/verification retry cap. |
| `MODEL_UPDATE_TIMEOUT_SECONDS` | No | `1800` | `30..14400` | Update operation timeout. |
| `MODEL_UPDATE_MIN_FREE_DISK_GB` | No | `15.0` | `1.0..500.0` | Free disk required before download. |
| `MODEL_AUTO_DEPLOY_ENABLED` | No | `true` | `true` / `false` | Auto-activate verified updates. |
| `MODEL_ROLLBACK_ENABLED` | No | `true` | `true` / `false` | Auto-rollback on smoke-test failure. |
| `MODEL_ALLOW_DUAL_MODEL_ACTIVATION` | No | `false` | `true` / `false` | Dual-model memory guard. |
