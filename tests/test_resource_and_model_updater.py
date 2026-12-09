"""
Automated tests for Runtime Resource Discovery, Hugging Face Model Updater,
GGUF Validation, Single-Instance Activation, and Automatic Rollback.
Uses small fixtures and mocks — never downloads or loads the real 7B model.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from inference.gateway_config import CpuInferenceConfig
from inference.model_updater import ModelUpdater, ReleaseManifest, validate_gguf_file
from inference.resource_monitor import (
    can_activate_dual_models,
    clamp_inference_threads,
    collect_resource_snapshot,
)


def _make_gguf_bytes(payload: bytes = b"uniguru-qwen-fixture") -> bytes:
    return b"GGUF" + struct.pack("<I", 3) + payload


def _make_config(tmp_path: Path, **overrides) -> CpuInferenceConfig:
    base = dict(
        inference_backend="llama.cpp",
        quantization="Q4_K_M",
        model_storage_dir=str(tmp_path / "models"),
        model_path=str(tmp_path / "models" / "active" / "model.gguf"),
        llama_server_url="http://127.0.0.1:8080",
        llama_server_bin="llama-server",
        cpu_threads=2,
        max_cpu_threads=4,
        parallel_slots=1,
        context_length=4096,
        max_tokens=1024,
        queue_capacity=16,
        queue_wait_timeout_seconds=30.0,
        generation_timeout_seconds=120.0,
        connect_timeout_seconds=3.0,
        health_check_interval_seconds=30,
        gateway_host="127.0.0.1",
        gateway_port=8001,
        api_key="internal-test-key",
        auth_required=True,
        max_request_bytes=262144,
        min_available_memory_mb=2048,
        model_update_enabled=True,
        model_update_interval_hours=24.0,
        model_update_startup_check=True,
        model_update_retention_count=3,
        model_update_retry_limit=3,
        model_update_timeout_seconds=1800,
        model_update_min_free_disk_gb=1.0,
        model_auto_deploy_enabled=True,
        model_rollback_enabled=True,
        model_allow_dual_activation=False,
        hf_model_repository="bhiv/uniguru-qwen-prod",
        hf_model_channel="production",
        hf_model_revision="",
        hf_token="hf_test_readonly",
        llama_reload_url="",
        llama_ready_timeout_seconds=5.0,
    )
    base.update(overrides)
    return CpuInferenceConfig(**base)


# ---------------------------------------------------------------------------
# 1. Config Validation
# ---------------------------------------------------------------------------

def test_config_validation_rejects_invalid_values(monkeypatch):
    monkeypatch.setenv("MODEL_INFERENCE_THREADS", "8")
    monkeypatch.setenv("MODEL_MAX_INFERENCE_THREADS", "4")
    with pytest.raises(ValueError):
        CpuInferenceConfig.from_env()

    monkeypatch.setenv("MODEL_INFERENCE_THREADS", "not-an-int")
    with pytest.raises(ValueError):
        CpuInferenceConfig.from_env()


# ---------------------------------------------------------------------------
# 2. Resource Detection (Host, Cgroup v2, Cgroup v1, Missing, Pressure)
# ---------------------------------------------------------------------------

def test_resource_detection_cgroup_v2_and_thread_clamping(tmp_path):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "pressure").mkdir(parents=True)
    cg = tmp_path / "cgroup"
    cg.mkdir()

    (proc / "meminfo").write_text(
        "MemTotal:       66060288 kB\nMemFree:         3984588 kB\nMemAvailable:   40894464 kB\n"
        "SwapTotal:       3774873 kB\nSwapFree:         419430 kB\n",
        encoding="utf-8",
    )
    (proc / "cpuinfo").write_text("processor\t: 0\nprocessor\t: 1\nprocessor\t: 2\nprocessor\t: 3\n", encoding="utf-8")
    (proc / "self" / "status").write_text("VmRSS:\t  524288 kB\n", encoding="utf-8")
    (proc / "pressure" / "memory").write_text("some avg10=1.20 avg60=0.50\nfull avg10=0.10 avg60=0.05\n", encoding="utf-8")

    # Cgroup v2: 31.34 GiB limit, 10 GiB used, 2.0 CPU quota
    (cg / "memory.max").write_text(str(int(31.34 * 1024**3)), encoding="utf-8")
    (cg / "memory.current").write_text(str(10 * 1024**3), encoding="utf-8")
    (cg / "cpu.max").write_text("200000 100000\n", encoding="utf-8")

    snap = collect_resource_snapshot(model_storage_path=tmp_path, proc_root=proc, cgroup_root=cg)
    assert snap.cgroup_version == "v2"
    assert snap.host_logical_cpus == 4
    assert snap.effective_cpu_cores == 2.0
    assert snap.effective_memory_limit_bytes == int(31.34 * 1024**3)
    assert snap.memory_pressure_critical is False
    assert clamp_inference_threads(4, 4, snap) == 2
    assert can_activate_dual_models(5 * 1024**3, snap, allow_dual_activation=False) is False


def test_resource_detection_cgroup_v1_low_memory_and_missing_psi(tmp_path):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    cg = tmp_path / "cgroup"
    (cg / "memory").mkdir(parents=True)
    (cg / "cpu").mkdir(parents=True)

    (proc / "meminfo").write_text(
        "MemTotal:       8388608 kB\nMemFree:         200000 kB\nMemAvailable:    524288 kB\n"
        "SwapTotal:      1048576 kB\nSwapFree:         10000 kB\n",
        encoding="utf-8",
    )
    (proc / "cpuinfo").write_text("processor\t: 0\nprocessor\t: 1\n", encoding="utf-8")
    (cg / "memory" / "memory.limit_in_bytes").write_text(str(4 * 1024**3), encoding="utf-8")
    (cg / "memory" / "memory.usage_in_bytes").write_text(str(3900 * 1024**2), encoding="utf-8")
    (cg / "cpu" / "cpu.cfs_quota_us").write_text("150000\n", encoding="utf-8")
    (cg / "cpu" / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")

    snap = collect_resource_snapshot(model_storage_path=tmp_path, proc_root=proc, cgroup_root=cg)
    assert snap.cgroup_version == "v1"
    assert snap.psi_memory_full_avg10 is None
    assert snap.effective_cpu_cores == 1.5
    assert snap.memory_pressure_critical is True
    assert snap.swap_used_ratio > 0.95


def test_resource_detection_missing_cgroup_files(tmp_path):
    snap = collect_resource_snapshot(
        model_storage_path=tmp_path,
        proc_root=tmp_path / "no_proc",
        cgroup_root=tmp_path / "no_cg",
    )
    assert snap.cgroup_version == "none"
    assert snap.host_logical_cpus >= 1
    assert snap.disk_free_bytes is not None


# ---------------------------------------------------------------------------
# 3. Manifest, Checksum, GGUF Validation & Updater Flows
# ---------------------------------------------------------------------------

class _FakeHFClient:
    def __init__(
        self,
        manifest_dict,
        gguf_bytes,
        sha="a" * 40,
        fail_auth=False,
        fail_net=False,
        channel_pointer=None,
        tag_shas=None,
    ):
        self.manifest_dict = manifest_dict
        self.gguf_bytes = gguf_bytes
        self.sha = sha
        self.fail_auth = fail_auth
        self.fail_net = fail_net
        self.channel_pointer = channel_pointer
        self.tag_shas = tag_shas or {}
        self.download_revisions = []

    def model_info(self, repo_id, revision, token=None):
        if self.fail_auth:
            raise PermissionError("401 Unauthorized")
        if self.fail_net:
            raise ConnectionError("Network unreachable")
        return SimpleNamespace(sha=self.tag_shas.get(revision, self.sha))

    def hf_hub_download(self, repo_id, filename, revision, local_dir, token=None):
        self.download_revisions.append((filename, revision))
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        if filename == "channel_pointer.json":
            if self.channel_pointer is None:
                raise FileNotFoundError("channel_pointer.json not present")
            p.write_text(json.dumps(self.channel_pointer), encoding="utf-8")
        elif filename == "release_manifest.json":
            p.write_text(json.dumps(self.manifest_dict), encoding="utf-8")
        else:
            p.write_bytes(self.gguf_bytes)
        return str(p)


def _valid_manifest(gguf_bytes: bytes, release_id: str = "production-v001"):
    return {
        "release_id": release_id,
        "hf_repo_id": "bhiv/uniguru-qwen-prod",
        "base_model": "Qwen/Qwen2.5-7B-Instruct",
        "base_model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "adapter_ref": "qwen25_multidomain_v002/stage1",
        "gguf_filename": "uniguru-qwen2.5-7b-q4_k_m.gguf",
        "gguf_architecture": "qwen2",
        "quantization": "Q4_K_M",
        "expected_size_bytes": len(gguf_bytes),
        "sha256": hashlib.sha256(gguf_bytes).hexdigest(),
        "tokenizer_compatibility": "Qwen2Tokenizer",
        "context_length": 4096,
        "created_at": "2026-12-02T00:00:00Z",
        "status": "approved",
    }


def test_manifest_and_gguf_validation_errors(tmp_path):
    bad = _valid_manifest(_make_gguf_bytes(), release_id="checkpoint-14750")
    with pytest.raises(ValueError):
        ReleaseManifest.from_dict(bad)

    f = tmp_path / "bad.gguf"
    f.write_bytes(b"NOT_GGUF_DATA")
    with pytest.raises(ValueError):
        validate_gguf_file(f, len(b"NOT_GGUF_DATA"), hashlib.sha256(b"NOT_GGUF_DATA").hexdigest())


def test_updater_activation_skip_rollback_and_retention(tmp_path):
    cfg = _make_config(tmp_path, model_update_retention_count=2)
    b1 = _make_gguf_bytes(b"v1")
    m1 = _valid_manifest(b1, "production-v001")

    async def _ok_reload(path):
        return True

    async def _ok_smoke():
        return True

    hf1 = _FakeHFClient(m1, b1, sha="1" * 40)
    updater = ModelUpdater(cfg, reload_model_fn=_ok_reload, smoke_test_fn=_ok_smoke, hf_client=hf1)

    res1 = asyncio.run(updater.check_and_update())
    assert res1["status"] == "activated"
    assert updater.get_status()["active_release_id"] == "production-v001"

    # Re-running with same release is skipped (up_to_date)
    res_same = asyncio.run(updater.check_and_update())
    assert res_same["status"] == "up_to_date"

    # New release v2 fails smoke test -> automatic rollback to v1 & cooldown blocks immediate retry
    b2 = _make_gguf_bytes(b"v2")
    m2 = _valid_manifest(b2, "production-v002")
    hf2 = _FakeHFClient(m2, b2, sha="2" * 40)
    updater._hf_client = hf2

    smoke_results = [False, True]

    async def _fail_v2_pass_v1():
        return smoke_results.pop(0) if smoke_results else True

    updater._smoke_test_fn = _fail_v2_pass_v1
    res2 = asyncio.run(updater.check_and_update())
    assert res2["status"] == "rolled_back"
    assert updater.get_status()["active_release_id"] == "production-v001"
    assert updater.get_status()["rollback_status"] == "completed"

    # Repeated check for v2 is blocked by cooldown
    res2_retry = asyncio.run(updater.check_and_update())
    assert res2_retry["status"] == "skipped"
    assert res2_retry["reason"] == "release_blocked_after_failures"

    # Restart recovery: new updater instance loads persisted state
    updater_restarted = ModelUpdater(cfg, reload_model_fn=_ok_reload, smoke_test_fn=_ok_smoke, hf_client=hf1)
    assert updater_restarted.get_status()["active_release_id"] == "production-v001"


def test_updater_checksum_network_and_auth_failures(tmp_path):
    cfg = _make_config(tmp_path)
    b1 = _make_gguf_bytes(b"real")
    m1 = _valid_manifest(b1)

    # Incorrect checksum (corrupt download)
    hf_bad = _FakeHFClient(m1, _make_gguf_bytes(b"corr"))
    up1 = ModelUpdater(cfg, hf_client=hf_bad)
    r_bad = asyncio.run(up1.check_and_update())
    assert r_bad["status"] == "failed"

    # Auth failure
    hf_auth = _FakeHFClient(m1, b1, fail_auth=True)
    up2 = ModelUpdater(_make_config(tmp_path / "u2"), hf_client=hf_auth)
    r_auth = asyncio.run(up2.check_and_update())
    assert r_auth["status"] == "failed"

    # Network failure
    hf_net = _FakeHFClient(m1, b1, fail_net=True)
    up3 = ModelUpdater(_make_config(tmp_path / "u3"), hf_client=hf_net)
    r_net = asyncio.run(up3.check_and_update())
    assert r_net["status"] == "failed"



# ---------------------------------------------------------------------------
# 4. Channel Discovery, Immutable SHA Pinning, Controller & Rollback Failure
# ---------------------------------------------------------------------------

def test_channel_pointer_discovery_and_immutable_sha_pinning(tmp_path):
    cfg = _make_config(tmp_path)
    b1 = _make_gguf_bytes(b"v2-channel")
    m1 = _valid_manifest(b1, "production-v002")
    channel_sha = "c" * 40
    tag_sha = "d" * 40

    hf = _FakeHFClient(
        m1,
        b1,
        sha=channel_sha,
        channel_pointer={"release_tag": "production-v002", "status": "approved"},
        tag_shas={"production-v002": tag_sha},
    )
    updater = ModelUpdater(cfg, hf_client=hf)
    res = asyncio.run(updater.check_and_update())
    assert res["status"] == "activated"
    assert res["commit_sha"] == tag_sha
    assert ("uniguru-qwen2.5-7b-q4_k_m.gguf", tag_sha) in hf.download_revisions

    # Invalid channel pointer is rejected
    hf_bad_ptr = _FakeHFClient(
        m1,
        b1,
        sha=channel_sha,
        channel_pointer={"release_tag": "checkpoint-14750", "status": "approved"},
    )
    up2 = ModelUpdater(_make_config(tmp_path / "badptr"), hf_client=hf_bad_ptr)
    res_bad = asyncio.run(up2.check_and_update())
    assert res_bad["status"] == "failed"


def test_rollback_failure_marks_gateway_degraded(tmp_path):
    from fastapi.testclient import TestClient
    from inference.cpu_gateway import create_gateway_app
    from inference.resource_monitor import ResourceSnapshot

    cfg = _make_config(tmp_path)
    ok_snap = ResourceSnapshot(
        host_total_memory_bytes=64 * 1024**3,
        host_available_memory_bytes=32 * 1024**3,
        host_free_memory_bytes=10 * 1024**3,
        swap_total_bytes=4 * 1024**3,
        swap_free_bytes=3 * 1024**3,
        swap_used_bytes=1 * 1024**3,
        swap_used_ratio=0.25,
        cgroup_version="v2",
        cgroup_memory_limit_bytes=None,
        cgroup_memory_usage_bytes=None,
        effective_memory_limit_bytes=64 * 1024**3,
        effective_available_memory_bytes=32 * 1024**3,
        host_logical_cpus=4,
        cgroup_cpu_quota_cores=None,
        effective_cpu_cores=4.0,
        process_rss_bytes=100 * 1024**2,
        psi_memory_some_avg10=0.0,
        psi_memory_full_avg10=0.0,
        disk_total_bytes=200 * 1024**3,
        disk_free_bytes=100 * 1024**3,
        memory_pressure_critical=False,
        pressure_reason="ok",
    )
    app = create_gateway_app(cfg, resource_probe_fn=lambda: ok_snap)
    updater = app.state.updater

    # Simulate v1 active, then v2 fails reload AND rollback reload also fails
    updater._state["active_release_id"] = "production-v001"
    updater._state["active_commit_sha"] = "1" * 40
    b2 = _make_gguf_bytes(b"v2-fail")
    m2 = _valid_manifest(b2, "production-v002")
    updater._hf_client = _FakeHFClient(m2, b2, sha="2" * 40)

    async def _always_fail_reload(path):
        return False

    updater._reload_model_fn = _always_fail_reload
    res = asyncio.run(updater.check_and_update())
    assert res["status"] == "degraded"
    assert updater.is_degraded is True

    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "degraded"
        assert h["inference_ready"] is False
        assert client.get("/ready").status_code == 503


def test_llama_controller_auth_and_restart():
    from fastapi.testclient import TestClient
    from inference.llama_controller import create_controller_app

    restarted = []
    ctrl = create_controller_app(
        api_key="ctrl-secret",
        target_container="uniguru-llama-server",
        restart_fn=lambda name: restarted.append(name) or True,
    )
    with TestClient(ctrl) as client:
        assert client.get("/control/health").status_code == 200
        assert client.post("/control/restart").status_code == 401
        r = client.post("/control/restart", headers={"Authorization": "Bearer ctrl-secret"})
        assert r.status_code == 200
        assert restarted == ["uniguru-llama-server"]


def test_llama_controller_security_and_timeouts():
    import subprocess
    from fastapi.testclient import TestClient
    from inference.llama_controller import create_controller_app, validate_container_name

    # Command injection / invalid / non-allowlisted container names rejected
    for bad in ("uniguru-llama-server; rm -rf /", "../evil", "other-container", "uniguru-api"):
        with pytest.raises(ValueError):
            validate_container_name(bad)

    def _timeout_restart(name):
        raise subprocess.TimeoutExpired(cmd=["docker", "restart", name], timeout=60)

    ctrl = create_controller_app(api_key="ctrl-secret", restart_fn=_timeout_restart)
    with TestClient(ctrl) as client:
        # Reject command arguments / query params
        assert client.post(
            "/control/restart?target=evil",
            headers={"Authorization": "Bearer ctrl-secret"},
        ).status_code == 400
        assert client.post(
            "/control/restart",
            headers={"Authorization": "Bearer ctrl-secret"},
            json={"container": "evil"},
        ).status_code == 400
        # Timeout returns 504
        assert client.post(
            "/control/restart",
            headers={"Authorization": "Bearer ctrl-secret"},
        ).status_code == 504


def test_channel_pointer_url_rejection_and_manifest_consistency(tmp_path):
    cfg = _make_config(tmp_path)
    b1 = _make_gguf_bytes(b"consistent")
    m1 = _valid_manifest(b1, "production-v003")
    channel_sha = "c" * 40
    tag_sha = "e" * 40

    # Pointer with external URL is rejected
    hf_url = _FakeHFClient(
        m1,
        b1,
        sha=channel_sha,
        channel_pointer={"release_tag": "production-v003", "status": "approved", "url": "https://evil.example/model.gguf"},
        tag_shas={"production-v003": tag_sha},
    )
    assert asyncio.run(ModelUpdater(_make_config(tmp_path / "url"), hf_client=hf_url).check_and_update())["status"] == "failed"

    # Pointer release_tag != manifest release_id is rejected
    hf_mismatch = _FakeHFClient(
        _valid_manifest(b1, "production-v002"),
        b1,
        sha=channel_sha,
        channel_pointer={"release_tag": "production-v003", "status": "approved"},
        tag_shas={"production-v003": tag_sha},
    )
    assert asyncio.run(ModelUpdater(_make_config(tmp_path / "mm"), hf_client=hf_mismatch).check_and_update())["status"] == "failed"

    # Both release_manifest.json and GGUF are downloaded at the exact same tag_sha
    hf_ok = _FakeHFClient(
        m1,
        b1,
        sha=channel_sha,
        channel_pointer={"release_tag": "production-v003", "status": "approved"},
        tag_shas={"production-v003": tag_sha},
    )
    res = asyncio.run(ModelUpdater(cfg, hf_client=hf_ok).check_and_update())
    assert res["status"] == "activated"
    assert ("release_manifest.json", tag_sha) in hf_ok.download_revisions
    assert ("uniguru-qwen2.5-7b-q4_k_m.gguf", tag_sha) in hf_ok.download_revisions


def test_gateway_readiness_requires_loaded_model_not_just_health_200(tmp_path):
    from fastapi.testclient import TestClient
    from inference.cpu_gateway import create_gateway_app
    from inference.resource_monitor import ResourceSnapshot

    cfg = _make_config(tmp_path)
    model_file = Path(cfg.model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(_make_gguf_bytes())

    ok_snap = ResourceSnapshot(
        host_total_memory_bytes=64 * 1024**3,
        host_available_memory_bytes=32 * 1024**3,
        host_free_memory_bytes=10 * 1024**3,
        swap_total_bytes=4 * 1024**3,
        swap_free_bytes=3 * 1024**3,
        swap_used_bytes=1 * 1024**3,
        swap_used_ratio=0.25,
        cgroup_version="v2",
        cgroup_memory_limit_bytes=None,
        cgroup_memory_usage_bytes=None,
        effective_memory_limit_bytes=64 * 1024**3,
        effective_available_memory_bytes=32 * 1024**3,
        host_logical_cpus=4,
        cgroup_cpu_quota_cores=None,
        effective_cpu_cores=4.0,
        process_rss_bytes=100 * 1024**2,
        psi_memory_some_avg10=0.0,
        psi_memory_full_avg10=0.0,
        disk_total_bytes=200 * 1024**3,
        disk_free_bytes=100 * 1024**3,
        memory_pressure_critical=False,
        pressure_reason="ok",
    )
    app = create_gateway_app(cfg, resource_probe_fn=lambda: ok_snap)

    with TestClient(app) as client:
        async def _fake_get(url, timeout=None):
            res = MagicMock()
            if url.endswith("/health"):
                res.status_code = 200
                res.json.return_value = {"status": "ok"}
            elif url.endswith("/v1/models"):
                res.status_code = 200
                res.json.return_value = {"data": []}  # No model loaded yet!
            return res

        app.state.http_client.get = _fake_get
        h = client.get("/health").json()
        assert h["gateway_healthy"] is True
        assert h["llama_server_running"] is True
        assert h["model_loaded"] is False
        assert h["inference_ready"] is False
        assert client.get("/ready").status_code == 503


def test_resource_monitor_failure_fails_closed(tmp_path):
    from fastapi.testclient import TestClient
    from inference.cpu_gateway import create_gateway_app

    cfg = _make_config(tmp_path)
    model_file = Path(cfg.model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(_make_gguf_bytes())

    def _broken_probe():
        raise RuntimeError("simulated /proc read failure")

    app = create_gateway_app(cfg, resource_probe_fn=_broken_probe)
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["memory_pressure_critical"] is True
        assert h["inference_ready"] is False
        assert client.get("/ready").status_code == 503
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 503


def test_release_integrity_failures_preserve_active_model(tmp_path):
    cfg = _make_config(tmp_path)
    b1 = _make_gguf_bytes(b"active-v1")
    m1 = _valid_manifest(b1, "production-v001")
    updater = ModelUpdater(cfg, hf_client=_FakeHFClient(m1, b1, sha="1" * 40))
    assert asyncio.run(updater.check_and_update())["status"] == "activated"

    # 1. Missing/invalid commit SHA from HF model_info
    updater._hf_client = _FakeHFClient(m1, b1, sha="not-a-sha")
    assert asyncio.run(updater.check_and_update())["status"] == "failed"
    assert updater.get_status()["active_release_id"] == "production-v001"

    # 2. Unapproved release status
    b2 = _make_gguf_bytes(b"v2-unapproved")
    m2_unapproved = _valid_manifest(b2, "production-v002")
    m2_unapproved["status"] = "pending"
    updater._hf_client = _FakeHFClient(m2_unapproved, b2, sha="2" * 40)
    assert asyncio.run(updater.check_and_update())["status"] == "failed"
    assert updater.get_status()["active_release_id"] == "production-v001"

    # 3. Wrong file size
    m2_bad_size = _valid_manifest(b2, "production-v003")
    m2_bad_size["expected_size_bytes"] = len(b2) + 100
    updater._hf_client = _FakeHFClient(m2_bad_size, b2, sha="3" * 40)
    assert asyncio.run(updater.check_and_update())["status"] == "failed"
    assert updater.get_status()["active_release_id"] == "production-v001"

    # 4. Channel pointer changing mid-resolution still pins downloads to resolved SHAs
    b4 = _make_gguf_bytes(b"v4-pinned")
    m4 = _valid_manifest(b4, "production-v004")
    chan_sha_1 = "a" * 40
    tag_sha_4 = "f" * 40

    class _MutatingChannelHF(_FakeHFClient):
        def __init__(self):
            super().__init__(
                m4,
                b4,
                sha=chan_sha_1,
                channel_pointer={"release_tag": "production-v004", "status": "approved"},
                tag_shas={"production-v004": tag_sha_4},
            )
            self.calls = 0

        def model_info(self, repo_id, revision, token=None):
            self.calls += 1
            if revision == "production" and self.calls > 1:
                return SimpleNamespace(sha="9" * 40)  # simulated concurrent push
            return super().model_info(repo_id, revision, token=token)

    mut_hf = _MutatingChannelHF()
    updater._hf_client = mut_hf
    res4 = asyncio.run(updater.check_and_update())
    assert res4["status"] == "activated"
    assert ("channel_pointer.json", chan_sha_1) in mut_hf.download_revisions
    assert ("release_manifest.json", tag_sha_4) in mut_hf.download_revisions
    assert ("uniguru-qwen2.5-7b-q4_k_m.gguf", tag_sha_4) in mut_hf.download_revisions
