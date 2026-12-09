"""
UniGuru Inference Gateway for llama.cpp (`llama-server`).

Provides:
- Bounded FIFO request queueing with conservative single-generation default (1).
- Runtime resource discovery & memory-pressure backpressure (cgroup v1/v2, /proc/meminfo, swap, PSI).
- Safe single-instance drain + model activation + automatic rollback via ModelUpdater (24h HF checks).
- Bearer-token authentication for internal service-to-service calls.
- OpenAI-compatible `/v1/chat/completions` (streaming SSE & non-streaming) + `/generate`.
- Never logs prompts, document contents, or tokens/credentials.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from inference.gateway_config import CpuInferenceConfig
from inference.model_updater import ModelUpdater
from inference.resource_monitor import clamp_inference_threads, collect_resource_snapshot

logger = logging.getLogger("uniguru.inference.gateway")


class ChatMessage(BaseModel):
    role: str = Field(..., min_length=1, max_length=32)
    content: str = Field(..., min_length=1, max_length=120000)


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = Field(default="uniguru-qwen2.5-7b-edu", max_length=128)
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=64)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=8192)
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=8192)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    stream: bool = False


class BoundedInferenceScheduler:
    """
    Bounded FIFO concurrency gate distinguishing queued waiters from active generations,
    with drain/pause support for safe single-instance model activation and rollback.
    """

    def __init__(self, max_concurrent: int, queue_capacity: int, queue_wait_timeout: float) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.queue_capacity = max(1, int(queue_capacity))
        self.queue_wait_timeout = max(0.01, float(queue_wait_timeout))
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._state_lock = asyncio.Lock()
        self._active = 0
        self._queued = 0
        self._draining = False
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self.metrics: Dict[str, Any] = {
            "requests_total": 0,
            "requests_succeeded": 0,
            "requests_failed": 0,
            "queue_overflows": 0,
            "queue_timeouts": 0,
            "inference_timeouts": 0,
            "client_cancellations": 0,
            "resource_rejections": 0,
            "last_inference_latency_ms": None,
            "last_tokens_per_sec": None,
            "model_load_duration_ms": None,
        }

    @property
    def active_generations(self) -> int:
        return self._active

    @property
    def queued_requests(self) -> int:
        return self._queued

    @property
    def is_draining(self) -> bool:
        return self._draining

    async def pause_and_drain(self, timeout: float = 30.0) -> None:
        async with self._state_lock:
            self._draining = True
        try:
            await asyncio.wait_for(self._idle_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Drain timeout reached with active=%d queued=%d", self._active, self._queued)

    async def resume(self) -> None:
        async with self._state_lock:
            self._draining = False

    async def acquire(self) -> float:
        t0 = time.perf_counter()
        async with self._state_lock:
            self.metrics["requests_total"] += 1
            if self._draining:
                raise HTTPException(status_code=503, detail="Inference service is updating model; please retry.")
            if self._queued >= self.queue_capacity:
                self.metrics["queue_overflows"] += 1
                raise HTTPException(
                    status_code=429,
                    detail="Inference queue is at capacity; please retry shortly.",
                )
            self._queued += 1

        acquired = False
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self.queue_wait_timeout)
            acquired = True
            async with self._state_lock:
                self._queued = max(0, self._queued - 1)
                self._active += 1
                self._idle_event.clear()
            return time.perf_counter() - t0
        except asyncio.TimeoutError as exc:
            async with self._state_lock:
                self._queued = max(0, self._queued - 1)
                self.metrics["queue_timeouts"] += 1
            raise HTTPException(
                status_code=503,
                detail="Inference queue wait timeout exceeded.",
            ) from exc
        except BaseException:
            if not acquired:
                async with self._state_lock:
                    self._queued = max(0, self._queued - 1)
            raise

    async def release(self) -> None:
        async with self._state_lock:
            self._active = max(0, self._active - 1)
            if self._active == 0:
                self._idle_event.set()
        self._semaphore.release()


def _verify_bearer_auth(request: Request, config: CpuInferenceConfig) -> None:
    if not config.auth_required:
        return
    if not config.api_key:
        raise HTTPException(status_code=503, detail="Inference gateway authentication key is not configured.")
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer authorization token.")
    supplied = auth_header[len("Bearer "):].strip()
    if not supplied or not hmac.compare_digest(supplied, config.api_key):
        raise HTTPException(status_code=401, detail="Invalid inference gateway authorization token.")


def _default_gpu_probe() -> bool:
    """Check GPU availability via nvidia-smi when CUDA/auto runtime mode probes for GPU."""
    if not shutil.which("nvidia-smi"):
        return False
    try:
        proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=3, check=False)
        return proc.returncode == 0 and bool((proc.stdout or "").strip())
    except Exception:
        return False


def _evaluate_runtime(cfg: CpuInferenceConfig, gpu_probe_fn: Any = None) -> tuple[str, Optional[bool], bool]:
    """Return (effective_runtime, gpu_available, gpu_fallback_used) without masking GPU failures."""
    if cfg.runtime_mode == "cpu":
        return "cpu", None, False
    gpu_available = bool((gpu_probe_fn or _default_gpu_probe)())
    if gpu_available:
        return "cuda", True, False
    if cfg.allow_cpu_fallback and not cfg.require_gpu:
        return "cpu", False, True
    return "cuda", False, False


def create_gateway_app(
    config: Optional[CpuInferenceConfig] = None,
    resource_probe_fn: Any = None,
    gpu_probe_fn: Any = None,
) -> FastAPI:
    cfg = config or CpuInferenceConfig.from_env()
    raw_probe_fn = resource_probe_fn or (
        lambda: collect_resource_snapshot(
            model_storage_path=cfg.model_storage_dir,
            min_available_memory_mb=cfg.min_available_memory_mb,
        )
    )

    def probe_fn():
        try:
            return raw_probe_fn()
        except Exception as exc:
            logger.error("Resource monitor probe failed (%s); failing closed", type(exc).__name__)
            from inference.resource_monitor import ResourceSnapshot
            return ResourceSnapshot(
                host_total_memory_bytes=None,
                host_available_memory_bytes=0,
                host_free_memory_bytes=0,
                swap_total_bytes=None,
                swap_free_bytes=None,
                swap_used_bytes=None,
                swap_used_ratio=None,
                cgroup_version="unknown",
                cgroup_memory_limit_bytes=None,
                cgroup_memory_usage_bytes=None,
                effective_memory_limit_bytes=None,
                effective_available_memory_bytes=0,
                host_logical_cpus=1,
                cgroup_cpu_quota_cores=None,
                effective_cpu_cores=1.0,
                process_rss_bytes=None,
                psi_memory_some_avg10=None,
                psi_memory_full_avg10=None,
                disk_total_bytes=None,
                disk_free_bytes=None,
                memory_pressure_critical=True,
                pressure_reason=f"resource_probe_failed:{type(exc).__name__}",
            )
    scheduler = BoundedInferenceScheduler(
        max_concurrent=cfg.parallel_slots,
        queue_capacity=cfg.queue_capacity,
        queue_wait_timeout=cfg.queue_wait_timeout_seconds,
    )

    async def _reload_llama_server(model_path: Path) -> bool:
        client: Optional[httpx.AsyncClient] = getattr(gateway_app.state, "http_client", None)
        if client is None:
            return False
        if cfg.llama_reload_url:
            headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
            try:
                resp = await client.post(
                    f"{cfg.llama_reload_url}/control/restart",
                    headers=headers,
                    timeout=30.0,
                )
                if resp.status_code != 200:
                    logger.error("llama-controller restart returned HTTP %s", resp.status_code)
                    return False
            except Exception as exc:
                logger.error("Failed to reach llama-controller: %s", type(exc).__name__)
                return False

        # Poll llama-server /health until ready or timeout
        deadline = time.monotonic() + cfg.llama_ready_timeout_seconds
        while time.monotonic() < deadline:
            try:
                h = await client.get(f"{cfg.llama_server_url}/health", timeout=cfg.connect_timeout_seconds)
                if h.status_code == 200:
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.5)
        logger.error("Timed out waiting for llama-server readiness after reload")
        return False

    async def _smoke_test_upstream() -> bool:
        client: Optional[httpx.AsyncClient] = getattr(gateway_app.state, "http_client", None)
        if client is None:
            return False
        try:
            h = await client.get(f"{cfg.llama_server_url}/health", timeout=cfg.connect_timeout_seconds)
            if h.status_code != 200:
                return False
            try:
                h_json = h.json()
                if isinstance(h_json, dict) and str(h_json.get("status", "ok")).lower() != "ok":
                    return False
            except Exception:
                pass
            m = await client.get(f"{cfg.llama_server_url}/v1/models", timeout=cfg.connect_timeout_seconds)
            if m.status_code == 200:
                m_json = m.json()
                data = m_json.get("data") if isinstance(m_json, dict) else None
                if not (isinstance(data, list) and len(data) > 0):
                    return False
            elif m.status_code != 404:
                return False
            r = await client.post(
                f"{cfg.llama_server_url}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 4, "temperature": 0.0},
                timeout=min(30.0, cfg.generation_timeout_seconds),
            )
            return r.status_code == 200
        except Exception:
            return False

    updater = ModelUpdater(
        config=cfg,
        scheduler=scheduler,
        reload_model_fn=_reload_llama_server,
        smoke_test_fn=_smoke_test_upstream,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        timeout = httpx.Timeout(
            connect=cfg.connect_timeout_seconds,
            read=cfg.generation_timeout_seconds,
            write=10.0,
            pool=5.0,
        )
        app_instance.state.http_client = httpx.AsyncClient(timeout=timeout)

        async def _updater_loop() -> None:
            if cfg.model_update_startup_check:
                try:
                    await updater.check_and_update()
                except Exception as exc:
                    logger.warning("Startup model update check failed: %s", type(exc).__name__)
            interval_sec = max(60.0, cfg.model_update_interval_hours * 3600.0)
            while True:
                await asyncio.sleep(interval_sec)
                try:
                    await updater.check_and_update()
                except Exception as exc:
                    logger.warning("Scheduled model update check failed: %s", type(exc).__name__)

        bg_task: Optional[asyncio.Task] = None
        if cfg.model_update_enabled and cfg.hf_model_repository:
            bg_task = asyncio.create_task(_updater_loop())
        app_instance.state.updater_task = bg_task
        yield
        await scheduler.pause_and_drain(timeout=15.0)
        if bg_task is not None:
            bg_task.cancel()
            try:
                await bg_task
            except asyncio.CancelledError:
                pass
        client: Optional[httpx.AsyncClient] = getattr(app_instance.state, "http_client", None)
        if client is not None:
            await client.aclose()

    gateway_app = FastAPI(
        title="UniGuru Inference Gateway",
        description="Bounded-concurrency inference gateway for llama.cpp (llama-server) with HF auto-updater.",
        lifespan=lifespan,
    )
    gateway_app.state.config = cfg
    gateway_app.state.scheduler = scheduler
    gateway_app.state.updater = updater
    gateway_app.state.probe_fn = probe_fn

    @gateway_app.middleware("http")
    async def enforce_request_size(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > cfg.max_request_bytes:
                    return JSONResponse(status_code=413, content={"detail": "Request payload too large."})
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
        return await call_next(request)

    async def _probe_llama_state(client: Optional[httpx.AsyncClient]) -> tuple[bool, bool]:
        """Return (llama_server_running, model_loaded)."""
        if client is None:
            return False, False
        try:
            h = await client.get(f"{cfg.llama_server_url}/health", timeout=min(2.0, cfg.connect_timeout_seconds))
            if h.status_code != 200:
                return (h.status_code == 503), False
            health_ok = True
            try:
                h_json = h.json()
                if isinstance(h_json, dict) and str(h_json.get("status", "ok")).lower() != "ok":
                    health_ok = False
            except Exception:
                pass
            if not health_ok:
                return True, False
            # Confirm model is loaded via /v1/models when supported by llama-server
            try:
                m = await client.get(f"{cfg.llama_server_url}/v1/models", timeout=min(2.0, cfg.connect_timeout_seconds))
                if m.status_code == 200:
                    m_json = m.json()
                    data = m_json.get("data") if isinstance(m_json, dict) else None
                    return True, isinstance(data, list) and len(data) > 0
                if m.status_code == 404:
                    return True, True
                return True, False
            except Exception:
                return True, True
        except Exception:
            return False, False

    @gateway_app.get("/health")
    async def health(request: Request) -> Dict[str, Any]:
        model_exists = bool(cfg.model_path and os.path.isfile(cfg.model_path))
        snap = probe_fn()
        client: Optional[httpx.AsyncClient] = getattr(request.app.state, "http_client", None)
        llama_running, model_loaded = await _probe_llama_state(client)
        controller_reachable: Optional[bool] = None
        if cfg.llama_reload_url and client is not None:
            try:
                cr = await client.get(f"{cfg.llama_reload_url}/control/health", timeout=min(2.0, cfg.connect_timeout_seconds))
                controller_reachable = cr.status_code == 200
            except Exception:
                controller_reachable = False
        effective_runtime, gpu_available, gpu_fallback_used = _evaluate_runtime(cfg, gpu_probe_fn)
        gpu_blocked = (effective_runtime == "cuda" and cfg.require_gpu and gpu_available is False)
        inference_ready = (
            model_exists
            and llama_running
            and model_loaded
            and not snap.memory_pressure_critical
            and not scheduler.is_draining
            and not updater.is_degraded
            and not gpu_blocked
        )
        return {
            "status": "degraded" if (updater.is_degraded or gpu_blocked) else "ok",
            "configured_runtime": cfg.runtime_mode,
            "runtime_mode": effective_runtime,
            "effective_runtime": effective_runtime,
            "gpu_available": gpu_available,
            "gpu_fallback_used": gpu_fallback_used,
            "gpu_layers": cfg.gpu_layers if effective_runtime == "cuda" else 0,
            "gateway_healthy": True,
            "controller_reachable": controller_reachable,
            "llama_server_running": llama_running,
            "llama_server_reachable": llama_running,
            "model_present": model_exists,
            "model_loaded": model_loaded,
            "inference_ready": inference_ready,
            "memory_pressure_critical": snap.memory_pressure_critical,
            "active_generations": scheduler.active_generations,
            "queued_requests": scheduler.queued_requests,
            "max_concurrent": scheduler.max_concurrent,
            "queue_capacity": scheduler.queue_capacity,
            "updater_status": updater.get_status().get("deployment_status"),
            "updater_degraded": updater.is_degraded,
        }

    @gateway_app.get("/ready")
    async def ready(request: Request) -> Dict[str, Any]:
        if updater.is_degraded:
            raise HTTPException(status_code=503, detail="Inference gateway is degraded after failed rollback.")
        if scheduler.is_draining:
            raise HTTPException(status_code=503, detail="Inference gateway is draining for model update.")
        model_exists = bool(cfg.model_path and os.path.isfile(cfg.model_path))
        if not model_exists:
            raise HTTPException(status_code=503, detail="Model artifact is not present.")
        snap = probe_fn()
        if snap.memory_pressure_critical:
            raise HTTPException(status_code=503, detail=f"Memory pressure critical: {snap.pressure_reason}")
        effective_runtime, gpu_available, gpu_fallback_used = _evaluate_runtime(cfg, gpu_probe_fn)
        if effective_runtime == "cuda" and cfg.require_gpu and not gpu_available:
            raise HTTPException(
                status_code=503,
                detail=(
                    "CUDA GPU is required (INFERENCE_RUNTIME_MODE=cuda) but unavailable; "
                    "ensure NVIDIA driver/GPU is accessible or set INFERENCE_RUNTIME_MODE=cpu / INFERENCE_ALLOW_CPU_FALLBACK=true."
                ),
            )
        client: httpx.AsyncClient = request.app.state.http_client
        llama_running, model_loaded = await _probe_llama_state(client)
        if not llama_running:
            raise HTTPException(status_code=503, detail="Upstream llama-server is unreachable.")
        if not model_loaded:
            raise HTTPException(status_code=503, detail="Upstream llama-server has not loaded a model.")
        return {
            "status": "ready",
            "configured_runtime": cfg.runtime_mode,
            "runtime_mode": effective_runtime,
            "effective_runtime": effective_runtime,
            "gpu_available": gpu_available,
            "gpu_fallback_used": gpu_fallback_used,
            "gpu_layers": cfg.gpu_layers if effective_runtime == "cuda" else 0,
            "inference_ready": True,
            "model_loaded": True,
            "active_generations": scheduler.active_generations,
            "active_release_id": updater.get_status().get("active_release_id"),
        }

    @gateway_app.get("/v1/models")
    async def list_models(request: Request) -> Dict[str, Any]:
        _verify_bearer_auth(request, cfg)
        client: Optional[httpx.AsyncClient] = getattr(request.app.state, "http_client", None)
        reachable, loaded = await _probe_llama_state(client)
        return {
            "object": "list",
            "data": [
                {
                    "id": "uniguru-qwen2.5-7b-edu",
                    "object": "model",
                    "owned_by": "uniguru",
                    "backend": cfg.inference_backend,
                    "quantization": cfg.quantization,
                    "context_length": cfg.context_length,
                    "ready": bool(reachable and loaded and not updater.is_degraded),
                    "active_release_id": updater.get_status().get("active_release_id"),
                }
            ],
        }

    @gateway_app.get("/metrics")
    async def metrics(request: Request) -> Dict[str, Any]:
        _verify_bearer_auth(request, cfg)
        snap = probe_fn()
        eff_threads = clamp_inference_threads(cfg.cpu_threads, cfg.max_cpu_threads, snap)
        return {
            "active_generations": scheduler.active_generations,
            "queued_requests": scheduler.queued_requests,
            "max_concurrent": scheduler.max_concurrent,
            "queue_capacity": scheduler.queue_capacity,
            "effective_inference_threads": eff_threads,
            "effective_cpu_cores": snap.effective_cpu_cores,
            "effective_memory_limit_bytes": snap.effective_memory_limit_bytes,
            "effective_available_memory_bytes": snap.effective_available_memory_bytes,
            "memory_pressure_critical": snap.memory_pressure_critical,
            "updater": updater.get_status(),
            **scheduler.metrics,
        }

    @gateway_app.get("/admin/model-update/status")
    async def admin_update_status(request: Request) -> Dict[str, Any]:
        _verify_bearer_auth(request, cfg)
        return updater.get_status()

    @gateway_app.post("/admin/model-update/check")
    async def admin_update_check(request: Request) -> Dict[str, Any]:
        _verify_bearer_auth(request, cfg)
        return await updater.check_and_update()

    @gateway_app.post("/admin/model-update/rollback")
    async def admin_update_rollback(request: Request) -> Dict[str, Any]:
        _verify_bearer_auth(request, cfg)
        return await updater.rollback_to_previous()

    def _build_upstream_payload(body: ChatCompletionRequest) -> Dict[str, Any]:
        tokens = min(body.max_tokens or body.max_new_tokens or cfg.max_tokens, cfg.max_tokens)
        return {
            "model": body.model or "uniguru-qwen2.5-7b-edu",
            "messages": [{"role": m.role, "content": m.content} for m in body.messages],
            "max_tokens": tokens,
            "temperature": body.temperature,
            "top_p": body.top_p,
            "stream": body.stream,
        }

    @gateway_app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request):
        _verify_bearer_auth(request, cfg)
        if updater.is_degraded:
            raise HTTPException(status_code=503, detail="Inference gateway is degraded; manual recovery required.")
        snap = probe_fn()
        if snap.memory_pressure_critical:
            scheduler.metrics["resource_rejections"] += 1
            logger.warning("Rejecting inference request due to memory pressure: %s", snap.pressure_reason)
            raise HTTPException(status_code=503, detail="Inference paused under memory pressure; please retry.")

        req_id = f"inf_{uuid.uuid4().hex[:10]}"
        t_req = time.perf_counter()
        client: httpx.AsyncClient = request.app.state.http_client
        upstream_url = f"{cfg.llama_server_url}/v1/chat/completions"
        upstream_payload = _build_upstream_payload(body)

        logger.info("Inference request received id=%s model=%s stream=%s", req_id, upstream_payload["model"], body.stream)
        try:
            wait_sec = await scheduler.acquire()
        except HTTPException as exc:
            total_ms = (time.perf_counter() - t_req) * 1000.0
            category = "queue_wait" if exc.status_code == 503 and "queue wait" in str(exc.detail).lower() else "queue_rejected"
            logger.warning(
                "Inference queue failed id=%s status=%d timeout_category=%s total_ms=%.1f",
                req_id,
                exc.status_code,
                category,
                total_ms,
            )
            raise
        t_gen = time.perf_counter()
        total_budget_sec = cfg.queue_wait_timeout_seconds + cfg.connect_timeout_seconds + cfg.generation_timeout_seconds
        deadline = t_req + total_budget_sec
        logger.info("Inference queue acquired id=%s queue_wait_ms=%.1f", req_id, wait_sec * 1000.0)

        if body.stream:
            async def _stream_proxy() -> AsyncIterator[bytes]:
                try:
                    stream_connect_timeout = max(0.01, deadline - time.perf_counter())
                    async with client.stream(
                        "POST",
                        upstream_url,
                        json=upstream_payload,
                        timeout=httpx.Timeout(
                            connect=min(cfg.connect_timeout_seconds, stream_connect_timeout),
                            read=stream_connect_timeout,
                            write=10.0,
                            pool=5.0,
                        ),
                    ) as resp:
                        if resp.status_code >= 400:
                            scheduler.metrics["requests_failed"] += 1
                            err_chunk = json.dumps({"error": {"message": f"Upstream inference error ({resp.status_code})"}})
                            yield f"data: {err_chunk}\n\n".encode("utf-8")
                            return
                        line_iter = resp.aiter_lines().__aiter__()
                        while True:
                            rem = deadline - time.perf_counter()
                            if rem <= 0:
                                raise asyncio.TimeoutError("Total request deadline exceeded during stream")
                            try:
                                line = await asyncio.wait_for(line_iter.__anext__(), timeout=rem)
                            except StopAsyncIteration:
                                break
                            if await request.is_disconnected():
                                scheduler.metrics["client_cancellations"] += 1
                                logger.info("Inference stream cancelled by client (%s)", req_id)
                                return
                            if not line:
                                continue
                            yield (line + "\n\n").encode("utf-8")
                        scheduler.metrics["requests_succeeded"] += 1
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    scheduler.metrics["inference_timeouts"] += 1
                    scheduler.metrics["requests_failed"] += 1
                    logger.warning(
                        "Inference stream timed out id=%s timeout_category=stream_deadline queue_wait_ms=%.1f total_ms=%.1f",
                        req_id,
                        wait_sec * 1000.0,
                        (time.perf_counter() - t_req) * 1000.0,
                    )
                    err_chunk = json.dumps({"error": {"message": "Inference generation timed out"}})
                    yield f"data: {err_chunk}\n\n".encode("utf-8")
                except Exception as exc:
                    scheduler.metrics["requests_failed"] += 1
                    logger.warning("Inference stream error (%s): %s", req_id, type(exc).__name__)
                    err_chunk = json.dumps({"error": {"message": "Inference stream failed"}})
                    yield f"data: {err_chunk}\n\n".encode("utf-8")
                finally:
                    elapsed_ms = (time.perf_counter() - t_gen) * 1000.0
                    scheduler.metrics["last_inference_latency_ms"] = round(elapsed_ms, 2)
                    await scheduler.release()
                    logger.info("Inference stream finished id=%s queue_wait_ms=%.1f total_ms=%.1f", req_id, wait_sec * 1000.0, elapsed_ms)

            return StreamingResponse(
                _stream_proxy(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            if await request.is_disconnected():
                scheduler.metrics["client_cancellations"] += 1
                total_ms = (time.perf_counter() - t_req) * 1000.0
                logger.warning(
                    "Inference client disconnected before upstream start id=%s status=499 queue_wait_ms=%.1f total_ms=%.1f",
                    req_id,
                    wait_sec * 1000.0,
                    total_ms,
                )
                raise HTTPException(status_code=499, detail="Client disconnected before inference started.")
            logger.info("Upstream inference started id=%s", req_id)
            remaining_sec = deadline - time.perf_counter()
            if remaining_sec <= 0:
                raise asyncio.TimeoutError("Total request deadline exceeded before upstream call")
            resp = await asyncio.wait_for(
                client.post(upstream_url, json=upstream_payload),
                timeout=remaining_sec,
            )
            if resp.status_code >= 400:
                scheduler.metrics["requests_failed"] += 1
                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                total_ms = (time.perf_counter() - t_req) * 1000.0
                logger.warning(
                    "Upstream inference error id=%s status=502 upstream_status=%d timeout_category=upstream_http_error queue_wait_ms=%.1f gen_ms=%.1f total_ms=%.1f",
                    req_id,
                    resp.status_code,
                    wait_sec * 1000.0,
                    gen_ms,
                    total_ms,
                )
                raise HTTPException(status_code=502, detail=f"Upstream inference returned HTTP {resp.status_code}.")
            data = resp.json()
            elapsed_ms = (time.perf_counter() - t_gen) * 1000.0
            total_ms = (time.perf_counter() - t_req) * 1000.0
            scheduler.metrics["last_inference_latency_ms"] = round(elapsed_ms, 2)
            usage = data.get("usage") if isinstance(data, dict) else None
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int) and elapsed_ms > 0:
                scheduler.metrics["last_tokens_per_sec"] = round(usage["completion_tokens"] / (elapsed_ms / 1000.0), 2)
            scheduler.metrics["requests_succeeded"] += 1
            logger.info(
                "Inference completed id=%s status=200 queue_wait_ms=%.1f gen_ms=%.1f total_ms=%.1f",
                req_id,
                wait_sec * 1000.0,
                elapsed_ms,
                total_ms,
            )
            return data
        except HTTPException:
            raise
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            scheduler.metrics["inference_timeouts"] += 1
            scheduler.metrics["requests_failed"] += 1
            gen_ms = (time.perf_counter() - t_gen) * 1000.0
            total_ms = (time.perf_counter() - t_req) * 1000.0
            logger.warning(
                "Upstream inference timed out id=%s status=504 timeout_category=generation_timeout error_type=%s queue_wait_ms=%.1f gen_ms=%.1f total_ms=%.1f",
                req_id,
                type(exc).__name__,
                wait_sec * 1000.0,
                gen_ms,
                total_ms,
            )
            raise HTTPException(status_code=504, detail="Inference generation timed out.") from exc
        except Exception as exc:
            scheduler.metrics["requests_failed"] += 1
            gen_ms = (time.perf_counter() - t_gen) * 1000.0
            total_ms = (time.perf_counter() - t_req) * 1000.0
            logger.warning(
                "Inference request failed id=%s status=502 timeout_category=upstream_connection_error error_type=%s queue_wait_ms=%.1f gen_ms=%.1f total_ms=%.1f",
                req_id,
                type(exc).__name__,
                wait_sec * 1000.0,
                gen_ms,
                total_ms,
            )
            raise HTTPException(status_code=502, detail="Upstream inference service unavailable.") from exc
        finally:
            await scheduler.release()

    @gateway_app.post("/generate")
    async def generate_compat(request: Request):
        _verify_bearer_auth(request, cfg)
        try:
            raw = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Malformed JSON request body.") from exc
        if not isinstance(raw, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        messages = raw.get("messages")
        if not messages:
            prompt = str(raw.get("query") or raw.get("prompt") or "").strip()
            if not prompt:
                raise HTTPException(status_code=400, detail="messages, query, or prompt is required.")
            messages = [{"role": "user", "content": prompt}]

        chat_req = ChatCompletionRequest(
            model=str(raw.get("model") or "uniguru-qwen2.5-7b-edu"),
            messages=[ChatMessage(**m) for m in messages],
            max_tokens=raw.get("max_tokens") or raw.get("max_new_tokens"),
            temperature=float(raw.get("temperature", 0.2)),
            top_p=float(raw.get("top_p", 0.9)),
            stream=bool(raw.get("stream", False)),
        )
        result = await chat_completions(chat_req, request)
        if isinstance(result, StreamingResponse):
            return result
        text = ""
        choices = result.get("choices") if isinstance(result, dict) else None
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "").strip()
        return {"answer": text, "response": text, "model": chat_req.model}

    return gateway_app


app = create_gateway_app()
