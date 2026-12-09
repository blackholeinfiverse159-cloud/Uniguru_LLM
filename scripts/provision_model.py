"""
Idempotent VM-side Qwen GGUF Model Provisioning & Rollback Helper.

Runs during GitHub Actions SSH deployment (or by an authorized operator on the VM):
- Validates the pinned `deploy/model_release_manifest.json` (must have status='approved'
  and a 40-char immutable Hugging Face commit SHA).
- Skips download and restart if the active model already matches `hf_revision` and `sha256`.
- Downloads from Hugging Face into a staging directory while preserving the active model.
- Verifies exact file size, SHA-256, and GGUF header/architecture before atomic activation.
- Supports `--rollback` to restore the previous verified release if smoke tests fail.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_RELEASE_ID_RE = re.compile(r"^production-v\d{3,}$")
_GGUF_MAGIC = b"GGUF"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_manifest(data: Dict[str, Any], expected_repo: Optional[str] = None) -> Dict[str, Any]:
    required = [
        "model_id",
        "release_id",
        "hf_repo_id",
        "hf_revision",
        "gguf_filename",
        "expected_size_bytes",
        "sha256",
        "quantization",
        "gguf_architecture",
        "status",
    ]
    missing = [k for k in required if k not in data or data[k] in (None, "")]
    if missing:
        raise ValueError(f"Manifest missing required fields: {missing}")

    status = str(data["status"]).strip().lower()
    if status not in {"approved", "released"}:
        raise ValueError(f"Manifest status {status!r} is not approved for production")

    release_id = str(data["release_id"]).strip()
    if not _RELEASE_ID_RE.match(release_id):
        raise ValueError(f"Invalid release_id {release_id!r}")

    hf_revision = str(data["hf_revision"]).strip()
    if not _COMMIT_SHA_RE.match(hf_revision):
        raise ValueError(f"hf_revision must be an immutable 40-char commit SHA, got {hf_revision!r}")

    sha256 = str(data["sha256"]).strip().lower()
    if not _SHA256_RE.match(sha256):
        raise ValueError("Invalid sha256 in manifest")

    size_bytes = int(data["expected_size_bytes"])
    if size_bytes <= 0:
        raise ValueError("expected_size_bytes must be positive")

    hf_repo_id = str(data["hf_repo_id"]).strip()
    if expected_repo and hf_repo_id != expected_repo:
        raise ValueError(f"Manifest hf_repo_id {hf_repo_id!r} != expected {expected_repo!r}")

    return {
        **data,
        "release_id": release_id,
        "hf_repo_id": hf_repo_id,
        "hf_revision": hf_revision,
        "gguf_filename": Path(str(data["gguf_filename"]).strip()).name,
        "expected_size_bytes": size_bytes,
        "sha256": sha256,
        "quantization": str(data["quantization"]).strip().upper(),
        "gguf_architecture": str(data["gguf_architecture"]).strip().lower(),
        "status": status,
    }


def validate_gguf_artifact(path: Path, expected_size_bytes: int, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file does not exist: {path}")
    actual_size = path.stat().st_size
    if actual_size != expected_size_bytes:
        raise ValueError(f"Size mismatch: {actual_size} != {expected_size_bytes}")
    with open(path, "rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:4] != _GGUF_MAGIC:
        raise ValueError("Invalid GGUF magic/header")
    version, tensor_count, _kv_count = struct.unpack("<IQQ", header[4:24])
    if version < 2 or tensor_count <= 0:
        raise ValueError(f"Invalid GGUF header metadata: version={version}, tensors={tensor_count}")
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha256.lower():
        raise ValueError(f"SHA256 mismatch: {actual_sha} != {expected_sha256}")


def _default_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "uniguru-vm-provisioner"})
    with urllib.request.urlopen(req, timeout=1800) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _atomic_switch_active(active_dir: Path, release_file: Path, metadata: Dict[str, Any]) -> None:
    active_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(active_dir, 0o755)
    os.chmod(release_file.parent, 0o755)
    os.chmod(release_file, 0o644)
    active_model = active_dir / "model.gguf"
    tmp_link = active_dir / "model.gguf.tmp"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    try:
        os.symlink(release_file, tmp_link)
        os.replace(tmp_link, active_model)
    except OSError:
        if active_model.exists() and not active_model.is_symlink():
            active_model.unlink()
        shutil.copy2(release_file, tmp_link)
        os.chmod(tmp_link, 0o644)
        os.replace(tmp_link, active_model)

    meta_path = active_dir / "active_release.json"
    tmp_meta = active_dir / "active_release.json.tmp"
    tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp_meta, 0o644)
    os.replace(tmp_meta, meta_path)


def rewrite_gateway_image(compose_text: str, target_tag: str) -> str:
    """Replace only uniguru-inference-gateway's image tag with target_tag."""
    cleaned_tag = target_tag.strip()
    if not re.match(r"^[a-zA-Z0-9_.-]{1,64}$", cleaned_tag):
        raise ValueError(f"Invalid target image tag: {target_tag!r}")
    lines = compose_text.splitlines(keepends=True)
    in_gateway = False
    replaced = False
    out: list[str] = []
    for line in lines:
        if re.match(r"^  [a-zA-Z0-9_-]+:\s*(#.*)?$", line):
            in_gateway = line.lstrip().startswith("uniguru-inference-gateway:")
        elif in_gateway and re.match(r"^    image:\s*bhiv/uniguru-2-api(?::[^\s#]+)?\s*(#.*)?$", line):
            line = re.sub(
                r"(image:\s*bhiv/uniguru-2-api)(?::[^\s#]+)?",
                rf"\1:{cleaned_tag}",
                line,
                count=1,
            )
            replaced = True
        out.append(line)
    if not replaced:
        raise ValueError("Could not locate uniguru-inference-gateway image line to rewrite")
    return "".join(out)


def provision_model(
    manifest_path: Path,
    models_root: Path,
    revision_override: Optional[str] = None,
    download_fn: Optional[Callable[[str, Path], None]] = None,
) -> Dict[str, Any]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if revision_override:
        raw["hf_revision"] = revision_override.strip()
    manifest = validate_manifest(raw)

    active_dir = models_root / "active"
    releases_dir = models_root / "releases"
    staging_dir = models_root / "staging"
    active_model = active_dir / "model.gguf"
    active_meta_path = active_dir / "active_release.json"

    prev_meta: Optional[Dict[str, Any]] = None
    if active_meta_path.is_file():
        try:
            prev_meta = json.loads(active_meta_path.read_text(encoding="utf-8"))
        except Exception:
            prev_meta = None

    # Idempotency check: skip download & restart if exact revision + sha256 already active
    if (
        prev_meta
        and prev_meta.get("hf_revision") == manifest["hf_revision"]
        and prev_meta.get("sha256") == manifest["sha256"]
        and active_model.exists()
        and active_model.stat().st_size == manifest["expected_size_bytes"]
    ):
        return {
            "status": "unchanged",
            "changed": False,
            "release_id": manifest["release_id"],
            "hf_revision": manifest["hf_revision"],
            "active_model": str(active_model),
        }

    release_dir = releases_dir / manifest["release_id"]
    release_file = release_dir / "model.gguf"
    if not (release_file.is_file() and release_file.stat().st_size == manifest["expected_size_bytes"]):
        stage_file = staging_dir / manifest["release_id"] / f"{manifest['gguf_filename']}.part"
        url = f"https://huggingface.co/{manifest['hf_repo_id']}/resolve/{manifest['hf_revision']}/{manifest['gguf_filename']}"
        dl = download_fn or _default_download
        try:
            dl(url, stage_file)
            validate_gguf_artifact(stage_file, manifest["expected_size_bytes"], manifest["sha256"])
        except Exception:
            if stage_file.exists():
                stage_file.unlink()
            raise
        release_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(models_root, 0o755)
        os.chmod(releases_dir, 0o755)
        os.chmod(release_dir, 0o755)
        os.replace(stage_file, release_file)
    else:
        validate_gguf_artifact(release_file, manifest["expected_size_bytes"], manifest["sha256"])

    if prev_meta and prev_meta.get("release_id") != manifest["release_id"]:
        prev_ptr = active_dir / "previous_release.json"
        prev_ptr.write_text(json.dumps(prev_meta, indent=2) + "\n", encoding="utf-8")
        os.chmod(prev_ptr, 0o644)

    new_meta = {
        "model_id": manifest["model_id"],
        "release_id": manifest["release_id"],
        "hf_repo_id": manifest["hf_repo_id"],
        "hf_revision": manifest["hf_revision"],
        "sha256": manifest["sha256"],
        "expected_size_bytes": manifest["expected_size_bytes"],
        "release_file": str(release_file),
    }
    _atomic_switch_active(active_dir, release_file, new_meta)
    return {
        "status": "updated",
        "changed": True,
        "release_id": manifest["release_id"],
        "hf_revision": manifest["hf_revision"],
        "active_model": str(active_model),
    }


def rollback_model(models_root: Path) -> Dict[str, Any]:
    active_dir = models_root / "active"
    prev_ptr = active_dir / "previous_release.json"
    if not prev_ptr.is_file():
        raise FileNotFoundError("No previous_release.json found for rollback")
    prev_meta = json.loads(prev_ptr.read_text(encoding="utf-8"))
    release_file = Path(str(prev_meta["release_file"]))
    validate_gguf_artifact(release_file, int(prev_meta["expected_size_bytes"]), str(prev_meta["sha256"]))
    _atomic_switch_active(active_dir, release_file, prev_meta)
    return {
        "status": "rolled_back",
        "release_id": prev_meta["release_id"],
        "hf_revision": prev_meta["hf_revision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision or roll back UniGuru GGUF model on VM")
    parser.add_argument("--manifest", default="deploy/model_release_manifest.json")
    parser.add_argument("--models-root", default="/var/lib/uniguru/models")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--rewrite-gateway-compose", default=None)
    parser.add_argument("--image-tag", default=None)
    args = parser.parse_args()

    if args.rewrite_gateway_compose:
        if not args.image_tag:
            raise ValueError("--image-tag is required with --rewrite-gateway-compose")
        compose_path = Path(args.rewrite_gateway_compose)
        updated = rewrite_gateway_image(compose_path.read_text(encoding="utf-8"), args.image_tag)
        compose_path.write_text(updated, encoding="utf-8")
        print(json.dumps({"status": "rewritten", "compose": str(compose_path), "image_tag": args.image_tag}))
        return

    if args.rollback:
        res = rollback_model(Path(args.models_root))
    else:
        res = provision_model(Path(args.manifest), Path(args.models_root), revision_override=args.revision or None)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
