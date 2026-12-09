from pathlib import Path
from unittest import mock

import os

from fastapi.testclient import TestClient

from inference.gateway import create_gateway_app
from inference.gateway_config import CpuInferenceConfig, build_llama_server_args
from inference.resource_monitor import ResourceSnapshot


def _ok_snapshot() -> ResourceSnapshot:
    return ResourceSnapshot(
        host_total_memory_bytes=16 * 1024**3,
        host_available_memory_bytes=8 * 1024**3,
        host_free_memory_bytes=8 * 1024**3,
        swap_total_bytes=0,
        swap_free_bytes=0,
        swap_used_bytes=0,
        swap_used_ratio=0.0,
        cgroup_version="v2",
        cgroup_memory_limit_bytes=None,
        cgroup_memory_usage_bytes=None,
        effective_memory_limit_bytes=None,
        effective_available_memory_bytes=8 * 1024**3,
        host_logical_cpus=4,
        cgroup_cpu_quota_cores=None,
        effective_cpu_cores=4.0,
        process_rss_bytes=None,
        psi_memory_some_avg10=None,
        psi_memory_full_avg10=None,
        disk_total_bytes=100 * 1024**3,
        disk_free_memory_bytes=None if False else 50 * 1024**3,
        memory_pressure_critical=False,
        pressure_reason=None,
    ) if False else ResourceSnapshot(
        host_total_memory_bytes=16 * 1024**3,
        host_available_memory_bytes=8 * 1024**3,
        host_free_memory_bytes=8 * 1024**3,
        swap_total_bytes=0,
        swap_free_bytes=0,
        swap_used_bytes=0,
        swap_used_ratio=0.0,
        cgroup_version="v2",
        cgroup_memory_limit_bytes=None,
        cgroup_memory_usage_bytes=None,
        effective_memory_limit_bytes=None,
        effective_available_memory_bytes=8 * 1024**3,
        host_logical_cpus=4,
        cgroup_cpu_quota_cores=None,
        effective_cpu_cores=4.0,
        process_rss_bytes=None,
        psi_memory_some_avg10=None,
        psi_memory_full_avg10=None,
        disk_total_bytes=100 * 1024**3,
        disk_free_bytes=50 * 1024**3,
        memory_pressure_critical=False,
        pressure_reason=None,
    )


def _make_cfg(
    tmp_path: Path,
    runtime_mode: str,
    require_gpu: bool,
    allow_cpu_fallback: bool = False,
) -> CpuInferenceConfig:
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"gguf-stub")
    return CpuInferenceConfig(
        inference_backend="llama.cpp",
        quantization="Q4_K_M",
        model_storage_dir=str(tmp_path),
        model_path=str(model_file),
        llama_server_url="http://127.0.0.1:8080",
        llama_reload_url="",
        llama_ready_timeout_seconds=10.0,
        llama_server_bin="llama-server",
        cpu_threads=2,
        max_cpu_threads=4,
        parallel_slots=1,
        context_length=4096,
        max_tokens=1024,
        queue_capacity=4,
        queue_wait_timeout_seconds=5.0,
        generation_timeout_seconds=10.0,
        connect_timeout_seconds=2.0,
        health_check_interval_seconds=30,
        gateway_host="127.0.0.1",
        gateway_port=8001,
        api_key="test-gateway-key",
        auth_required=True,
        max_request_bytes=262144,
        min_available_memory_mb=256,
        model_update_enabled=False,
        model_update_interval_hours=24.0,
        model_update_startup_check=False,
        model_update_retention_count=3,
        model_update_retry_limit=3,
        model_update_timeout_seconds=60,
        model_update_min_free_disk_gb=1.0,
        model_auto_deploy_enabled=False,
        model_rollback_enabled=False,
        model_allow_dual_activation=False,
        hf_model_repository="",
        hf_model_channel="production",
        hf_model_revision="",
        hf_token="",
        runtime_mode=runtime_mode,
        require_gpu=require_gpu,
        allow_cpu_fallback=allow_cpu_fallback,
        gpu_layers=99 if runtime_mode == "cuda" else 0,
    )


def test_cpu_mode_skips_gpu_check_and_reports_ready(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, runtime_mode="cpu", require_gpu=False)
    gpu_probe = mock.Mock(return_value=False)
    app = create_gateway_app(config=cfg, resource_probe_fn=_ok_snapshot, gpu_probe_fn=gpu_probe)

    async def _ok_llama(_client):
        return True, True

    with TestClient(app) as client:
        ok_resp = mock.MagicMock(status_code=200)
        ok_resp.json.return_value = {"status": "ok", "data": [{"id": "uniguru-qwen2.5-7b-edu"}]}
        with mock.patch.object(app.state.http_client, "get", return_value=ok_resp):
            h = client.get("/health")
            r = client.get("/ready")
    assert h.status_code == 200
    assert h.json()["runtime_mode"] == "cpu"
    assert h.json()["gpu_available"] is None
    assert r.status_code == 200
    gpu_probe.assert_not_called()


def test_cuda_mode_requires_gpu_for_readiness(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, runtime_mode="cuda", require_gpu=True)
    app = create_gateway_app(config=cfg, resource_probe_fn=_ok_snapshot, gpu_probe_fn=lambda: False)
    with TestClient(app) as client:
        ok_resp = mock.MagicMock(status_code=200)
        ok_resp.json.return_value = {"status": "ok", "data": [{"id": "uniguru-qwen2.5-7b-edu"}]}
        with mock.patch.object(app.state.http_client, "get", return_value=ok_resp):
            r = client.get("/ready")
            h = client.get("/health")
    assert r.status_code == 503
    assert "GPU" in r.json()["detail"]
    assert h.json()["runtime_mode"] == "cuda"
    assert h.json()["gpu_available"] is False
    assert h.json()["status"] == "degraded"
    assert h.json()["inference_ready"] is False


def test_from_env_defaults_to_cuda_gpu() -> None:
    env_keys = (
        "INFERENCE_RUNTIME_MODE",
        "INFERENCE_ALLOW_CPU_FALLBACK",
        "INFERENCE_REQUIRE_GPU",
        "MODEL_GPU_LAYERS",
    )
    saved = {k: os.environ.pop(k, None) for k in env_keys}
    try:
        cfg = CpuInferenceConfig.from_env()
        assert cfg.runtime_mode == "cuda"
        assert cfg.require_gpu is True
        assert cfg.allow_cpu_fallback is False
        assert cfg.gpu_layers == 99
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_cuda_mode_with_gpu_available_reports_cuda_ready(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, runtime_mode="cuda", require_gpu=True)
    app = create_gateway_app(config=cfg, resource_probe_fn=_ok_snapshot, gpu_probe_fn=lambda: True)
    with TestClient(app) as client:
        ok_resp = mock.MagicMock(status_code=200)
        ok_resp.json.return_value = {"status": "ok", "data": [{"id": "uniguru-qwen2.5-7b-edu"}]}
        with mock.patch.object(app.state.http_client, "get", return_value=ok_resp):
            r = client.get("/ready")
            h = client.get("/health")
    assert r.status_code == 200
    assert r.json()["effective_runtime"] == "cuda"
    assert r.json()["gpu_available"] is True
    assert r.json()["gpu_fallback_used"] is False
    assert h.json()["status"] == "ok"
    assert h.json()["inference_ready"] is True


def test_cuda_mode_with_cpu_fallback_allowed_reports_cpu_when_gpu_missing(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, runtime_mode="cuda", require_gpu=False, allow_cpu_fallback=True)
    app = create_gateway_app(config=cfg, resource_probe_fn=_ok_snapshot, gpu_probe_fn=lambda: False)
    with TestClient(app) as client:
        ok_resp = mock.MagicMock(status_code=200)
        ok_resp.json.return_value = {"status": "ok", "data": [{"id": "uniguru-qwen2.5-7b-edu"}]}
        with mock.patch.object(app.state.http_client, "get", return_value=ok_resp):
            r = client.get("/ready")
            h = client.get("/health")
    assert r.status_code == 200
    assert r.json()["effective_runtime"] == "cpu"
    assert r.json()["gpu_fallback_used"] is True
    assert r.json()["gpu_available"] is False
    assert h.json()["effective_runtime"] == "cpu"
    assert h.json()["gpu_fallback_used"] is True


def test_build_llama_server_args_passes_gpu_layers(tmp_path: Path) -> None:
    cuda_cfg = _make_cfg(tmp_path, runtime_mode="cuda", require_gpu=True)
    cuda_args = build_llama_server_args(cuda_cfg)
    assert "--n-gpu-layers" in cuda_args
    assert cuda_args[cuda_args.index("--n-gpu-layers") + 1] == "99"

    cpu_args = build_llama_server_args(cuda_cfg, use_gpu=False)
    assert cpu_args[cpu_args.index("--n-gpu-layers") + 1] == "0"
