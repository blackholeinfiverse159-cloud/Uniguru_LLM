import hashlib
import json
import struct
from pathlib import Path

import pytest
import yaml

from scripts.provision_model import (
    provision_model,
    rewrite_gateway_image,
    rollback_model,
    validate_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fake_gguf_bytes(payload: bytes = b"uniguru-gguf-payload") -> bytes:
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    return header + payload


def test_repo_manifest_consistency():
    manifest_path = REPO_ROOT / "deploy" / "model_release_manifest.json"
    manifest = validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
    assert manifest["hf_repo_id"] == "csshivamverma54/uniguru-qwen2.5-7b-multidomain-v002"
    assert manifest["hf_revision"] == "c49b4fd8591619c0dc071613cfa9cd66d3dbd62e"
    assert manifest["release_id"] == "production-v002"
    assert manifest["status"] == "approved"


def test_manifest_rejects_unapproved_and_moving_ref():
    base = json.loads((REPO_ROOT / "deploy" / "model_release_manifest.json").read_text(encoding="utf-8"))
    unapproved = {**base, "status": "pending"}
    with pytest.raises(ValueError, match="not approved"):
        validate_manifest(unapproved)

    moving_ref = {**base, "hf_revision": "main"}
    with pytest.raises(ValueError, match="40-char commit SHA"):
        validate_manifest(moving_ref)


def test_provision_idempotency_rejection_and_rollback(tmp_path: Path):
    models_root = tmp_path / "models"
    v2_bytes = _fake_gguf_bytes(b"v002")
    v2_sha = hashlib.sha256(v2_bytes).hexdigest()
    v2_manifest = tmp_path / "manifest_v2.json"
    v2_manifest.write_text(
        json.dumps(
            {
                "model_id": "uniguru-qwen2.5-7b-edu",
                "release_id": "production-v002",
                "hf_repo_id": "csshivamverma54/uniguru-qwen2.5-7b-multidomain-v002",
                "hf_revision": "c" * 40,
                "gguf_filename": "model.gguf",
                "expected_size_bytes": len(v2_bytes),
                "sha256": v2_sha,
                "quantization": "Q4_K_M",
                "gguf_architecture": "qwen2",
                "status": "approved",
            }
        ),
        encoding="utf-8",
    )

    calls = {"count": 0}

    def _dl_v2(url: str, dest: Path) -> None:
        calls["count"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(v2_bytes)

    res1 = provision_model(v2_manifest, models_root, download_fn=_dl_v2)
    assert res1["changed"] is True
    assert calls["count"] == 1

    # Second run with identical revision+sha256 must skip download
    res2 = provision_model(v2_manifest, models_root, download_fn=_dl_v2)
    assert res2["changed"] is False
    assert calls["count"] == 1

    # Bad download (wrong SHA256 or non-GGUF) must fail and preserve v002 active model
    v3_bad_manifest = tmp_path / "manifest_v3_bad.json"
    v3_bad_manifest.write_text(
        json.dumps(
            {
                "model_id": "uniguru-qwen2.5-7b-edu",
                "release_id": "production-v003",
                "hf_repo_id": "csshivamverma54/uniguru-qwen2.5-7b-multidomain-v002",
                "hf_revision": "d" * 40,
                "gguf_filename": "model.gguf",
                "expected_size_bytes": 10,
                "sha256": "0" * 64,
                "quantization": "Q4_K_M",
                "gguf_architecture": "qwen2",
                "status": "approved",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        provision_model(v3_bad_manifest, models_root, download_fn=lambda u, d: (d.parent.mkdir(parents=True, exist_ok=True), d.write_bytes(b"NOT_GGUF_0")))

    active_meta = json.loads((models_root / "active" / "active_release.json").read_text(encoding="utf-8"))
    assert active_meta["release_id"] == "production-v002"

    # Valid v003 upgrade + rollback back to v002
    v3_bytes = _fake_gguf_bytes(b"v003-valid")
    v3_manifest = tmp_path / "manifest_v3.json"
    v3_manifest.write_text(
        json.dumps(
            {
                "model_id": "uniguru-qwen2.5-7b-edu",
                "release_id": "production-v003",
                "hf_repo_id": "csshivamverma54/uniguru-qwen2.5-7b-multidomain-v002",
                "hf_revision": "e" * 40,
                "gguf_filename": "model.gguf",
                "expected_size_bytes": len(v3_bytes),
                "sha256": hashlib.sha256(v3_bytes).hexdigest(),
                "quantization": "Q4_K_M",
                "gguf_architecture": "qwen2",
                "status": "approved",
            }
        ),
        encoding="utf-8",
    )
    res3 = provision_model(v3_manifest, models_root, download_fn=lambda u, d: (d.parent.mkdir(parents=True, exist_ok=True), d.write_bytes(v3_bytes)))
    assert res3["changed"] is True
    assert res3["release_id"] == "production-v003"

    rb = rollback_model(models_root)
    assert rb["release_id"] == "production-v002"
    active_after_rb = json.loads((models_root / "active" / "active_release.json").read_text(encoding="utf-8"))
    assert active_after_rb["release_id"] == "production-v002"



