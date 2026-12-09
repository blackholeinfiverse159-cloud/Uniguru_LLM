"""
Configuration for UniGuru's Dedicated CPU Inference Gateway and Automated Model Updater.

All settings are environment-driven with strict startup validation.
No secrets or production IPs are hardcoded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


def _first_env(*names: str) -> Optional[str]:
    for name in names:
        raw = os.getenv(name)
        if raw is not None and str(raw).strip() != "":
            return str(raw).strip()
    return None


def _strict_int(names: tuple[str, ...], default: int, min_val: int, max_val: int) -> int:
    raw = _first_env(*names)
    if raw is None:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {names[0]}={raw!r}") from exc
    if val < min_val or val > max_val:
        raise ValueError(f"{names[0]}={val} is out of allowed range [{min_val}, {max_val}]")
    return val


def _strict_float(names: tuple[str, ...], default: float, min_val: float, max_val: float) -> float:
    raw = _first_env(*names)
    if raw is None:
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid float for {names[0]}={raw!r}") from exc
    if val < min_val or val > max_val:
        raise ValueError(f"{names[0]}={val} is out of allowed range [{min_val}, {max_val}]")
    return val


def _strict_bool(names: tuple[str, ...], default: bool) -> bool:
    raw = _first_env(*names)
    if raw is None:
        return default
    val = raw.lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {names[0]}={raw!r}; expected true/false")


@dataclass(frozen=True)
class CpuInferenceConfig:
    """Validated runtime configuration for CPU Inference Gateway, llama-server, and HF Updater."""

    # Inference & Resource Settings (conservative defaults for shared 4-vCPU VM)
    inference_backend: str
    quantization: str
    model_storage_dir: str
    model_path: str
    llama_server_url: str
    llama_reload_url: str
    llama_ready_timeout_seconds: float
    llama_server_bin: str
    cpu_threads: int
    max_cpu_threads: int
    parallel_slots: int
    context_length: int
    max_tokens: int
    queue_capacity: int
    queue_wait_timeout_seconds: float
    generation_timeout_seconds: float
    connect_timeout_seconds: float
    health_check_interval_seconds: int
    gateway_host: str
    gateway_port: int
    api_key: str
    auth_required: bool
    max_request_bytes: int
    min_available_memory_mb: int

    # Automated Hugging Face Model Updater Settings
    model_update_enabled: bool
    model_update_interval_hours: float
    model_update_startup_check: bool
    model_update_retention_count: int
    model_update_retry_limit: int
    model_update_timeout_seconds: int
    model_update_min_free_disk_gb: float
    model_auto_deploy_enabled: bool
    model_rollback_enabled: bool
    model_allow_dual_activation: bool
    hf_model_repository: str
    hf_model_channel: str
    hf_model_revision: str
    hf_token: str

    # Runtime-specific CPU / CUDA configuration (GPU-first default)
    runtime_mode: str = "cuda"
    require_gpu: bool = True
    allow_cpu_fallback: bool = False
    gpu_layers: int = 99

    @classmethod
    def from_env(cls) -> "CpuInferenceConfig":
        api_key = (_first_env("INFERENCE_GATEWAY_API_KEY") or "").strip()
        is_prod = os.getenv("UNIGURU_ENVIRONMENT", "").strip().lower() == "production"
        auth_default = is_prod or bool(api_key)

        cpu_threads = _strict_int(("MODEL_INFERENCE_THREADS", "LLAMA_THREADS"), 2, 1, 64)
        max_cpu_threads = _strict_int(("MODEL_MAX_INFERENCE_THREADS",), 4, 1, 64)
        if cpu_threads > max_cpu_threads:
            raise ValueError(
                f"MODEL_INFERENCE_THREADS ({cpu_threads}) cannot exceed MODEL_MAX_INFERENCE_THREADS ({max_cpu_threads})"
            )

        default_storage = (
            "/var/lib/uniguru/models" if is_prod else "models/runtime"
        )
        storage_dir = _first_env("UNIGURU_MODELS_DIR") or default_storage
        default_model_path = f"{storage_dir.rstrip('/')}/active/model.gguf"

        backend = _first_env("MODEL_INFERENCE_BACKEND") or "llama.cpp"
        if backend not in {"llama.cpp"}:
            raise ValueError(f"Unsupported MODEL_INFERENCE_BACKEND={backend!r}; expected 'llama.cpp'")

        quant = (_first_env("MODEL_QUANTIZATION") or "Q4_K_M").upper()
        if quant not in {"Q4_K_M", "Q5_K_M", "Q8_0"}:
            raise ValueError(f"Unsupported MODEL_QUANTIZATION={quant!r}")

        runtime_mode = (_first_env("INFERENCE_RUNTIME_MODE") or "cuda").lower()
        if runtime_mode not in {"cpu", "cuda", "auto"}:
            raise ValueError(
                f"Unsupported INFERENCE_RUNTIME_MODE={runtime_mode!r}; expected 'cuda', 'cpu', or 'auto'"
            )
        allow_cpu_fallback = _strict_bool(("INFERENCE_ALLOW_CPU_FALLBACK",), runtime_mode == "auto")
        require_gpu = _strict_bool(
            ("INFERENCE_REQUIRE_GPU",),
            runtime_mode == "cuda" and not allow_cpu_fallback,
        )
        gpu_layers = _strict_int(
            ("MODEL_GPU_LAYERS",),
            99 if runtime_mode in {"cuda", "auto"} else 0,
            -1,
            999,
        )

        return cls(
            inference_backend=backend,
            quantization=quant,
            model_storage_dir=storage_dir,
            model_path=_first_env("UNIGURU_GGUF_MODEL_PATH") or default_model_path,
            llama_server_url=(_first_env("LLAMA_SERVER_URL") or "http://127.0.0.1:8080").rstrip("/"),
            llama_reload_url=(_first_env("LLAMA_RELOAD_URL") or "").rstrip("/"),
            llama_ready_timeout_seconds=_strict_float(("LLAMA_READY_TIMEOUT_SECONDS",), 120.0, 1.0, 600.0),
            llama_server_bin=_first_env("LLAMA_SERVER_BIN") or "llama-server",
            cpu_threads=cpu_threads,
            max_cpu_threads=max_cpu_threads,
            parallel_slots=_strict_int(
                ("MODEL_MAX_CONCURRENT_GENERATIONS", "LLAMA_PARALLEL_SLOTS"), 1, 1, 16
            ),
            context_length=_strict_int(("MODEL_CONTEXT_LENGTH", "LLAMA_CONTEXT_SIZE"), 4096, 512, 32768),
            max_tokens=_strict_int(("MODEL_MAX_GENERATION_TOKENS", "LLAMA_MAX_TOKENS"), 1024, 64, 8192),
            queue_capacity=_strict_int(("MODEL_QUEUE_CAPACITY", "INFERENCE_QUEUE_CAPACITY"), 16, 1, 200),
            queue_wait_timeout_seconds=_strict_float(
                ("INFERENCE_QUEUE_WAIT_TIMEOUT_SECONDS",), 25.0, 0.05, 300.0
            ),
            generation_timeout_seconds=_strict_float(
                ("INFERENCE_GENERATION_TIMEOUT_SECONDS",), 145.0, 0.1, 600.0
            ),
            connect_timeout_seconds=_strict_float(("INFERENCE_CONNECT_TIMEOUT_SECONDS",), 3.0, 0.1, 30.0),
            health_check_interval_seconds=_strict_int(
                ("INFERENCE_HEALTH_CHECK_INTERVAL_SECONDS",), 30, 5, 300
            ),
            gateway_host=_first_env("INFERENCE_GATEWAY_HOST") or "127.0.0.1",
            gateway_port=_strict_int(("INFERENCE_GATEWAY_PORT",), 8001, 1, 65535),
            api_key=api_key,
            auth_required=_strict_bool(("INFERENCE_AUTH_REQUIRED",), auth_default),
            max_request_bytes=_strict_int(("INFERENCE_MAX_REQUEST_BYTES",), 262144, 1024, 4194304),
            min_available_memory_mb=_strict_int(("INFERENCE_MIN_AVAILABLE_MEMORY_MB",), 2048, 256, 65536),
            runtime_mode=runtime_mode,
            require_gpu=require_gpu,
            allow_cpu_fallback=allow_cpu_fallback,
            gpu_layers=gpu_layers,
            model_update_enabled=_strict_bool(("MODEL_UPDATE_ENABLED",), True),
            model_update_interval_hours=_strict_float(("MODEL_UPDATE_INTERVAL_HOURS",), 24.0, 0.01, 720.0),
            model_update_startup_check=_strict_bool(("MODEL_UPDATE_STARTUP_CHECK",), True),
            model_update_retention_count=_strict_int(("MODEL_UPDATE_RETENTION_COUNT",), 3, 1, 20),
            model_update_retry_limit=_strict_int(("MODEL_UPDATE_RETRY_LIMIT",), 3, 1, 10),
            model_update_timeout_seconds=_strict_int(("MODEL_UPDATE_TIMEOUT_SECONDS",), 1800, 30, 14400),
            model_update_min_free_disk_gb=_strict_float(("MODEL_UPDATE_MIN_FREE_DISK_GB",), 15.0, 1.0, 500.0),
            model_auto_deploy_enabled=_strict_bool(("MODEL_AUTO_DEPLOY_ENABLED",), True),
            model_rollback_enabled=_strict_bool(("MODEL_ROLLBACK_ENABLED",), True),
            model_allow_dual_activation=_strict_bool(("MODEL_ALLOW_DUAL_MODEL_ACTIVATION",), False),
            hf_model_repository=_first_env("HF_MODEL_REPOSITORY") or "",
            hf_model_channel=_first_env("HF_MODEL_CHANNEL") or "production",
            hf_model_revision=_first_env("HF_MODEL_REVISION") or "",
            hf_token=_first_env("HF_TOKEN") or "",
        )


def build_llama_server_args(cfg: CpuInferenceConfig, *, use_gpu: Optional[bool] = None) -> list[str]:
    """Build canonical llama-server CLI arguments reflecting CPU or CUDA GPU offloading."""
    gpu_active = (cfg.runtime_mode in {"cuda", "auto"} and cfg.gpu_layers != 0) if use_gpu is None else bool(use_gpu)
    args = [
        "--model",
        cfg.model_path,
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--threads",
        str(cfg.cpu_threads),
        "--parallel",
        str(cfg.parallel_slots),
        "--ctx-size",
        str(cfg.context_length),
        "--jinja",
        "--cont-batching",
    ]
    args.extend(["--n-gpu-layers", str(cfg.gpu_layers) if gpu_active else "0"])
    return args
