"""
Automated Hugging Face Production Model Updater, Validator, Activator & Rollback Manager.

Policy:
- Resolves a stable production channel (`HF_MODEL_CHANNEL`, default 'production') via Hugging Face
  repository metadata (`model_info`) to an authoritative immutable commit SHA.
- Optional `channel_pointer.json` on the channel ref may point to an immutable release tag
  (`production-vNNN`), which is then resolved to its own immutable commit SHA.
- Never trusts an untrusted manifest's commit_sha as download authority, and never deploys
  arbitrary training checkpoints.
- Never logs HF_TOKEN or sensitive user data.
- Protects active and rollback releases; defaults to single-instance safe drain + swap + restart + smoke test.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from inference.gateway_config import CpuInferenceConfig
from inference.resource_monitor import can_activate_dual_models, collect_resource_snapshot

logger = logging.getLogger("uniguru.inference.model_updater")

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_RELEASE_ID_RE = re.compile(r"^production-v\d{3,}$")
_GGUF_MAGIC = b"GGUF"


@dataclass(frozen=True)
class ReleaseManifest:
    release_id: str
    hf_repo_id: str
    base_model: str
    base_model_revision: str
    adapter_ref: str
    gguf_filename: str
    gguf_architecture: str
    quantization: str
    expected_size_bytes: int
    sha256: str
    tokenizer_compatibility: str
    context_length: int
    created_at: str
    status: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReleaseManifest":
        required = [
            "release_id",
            "hf_repo_id",
            "base_model",
            "base_model_revision",
            "adapter_ref",
            "gguf_filename",
            "gguf_architecture",
            "quantization",
            "expected_size_bytes",
            "sha256",
            "tokenizer_compatibility",
            "context_length",
            "created_at",
            "status",
        ]
        missing = [k for k in required if k not in data or data[k] in (None, "")]
        if missing:
            raise ValueError(f"Invalid manifest: missing required fields {missing}")

        release_id = str(data["release_id"]).strip()
        if not _RELEASE_ID_RE.match(release_id):
            raise ValueError(f"Invalid release_id {release_id!r}; expected 'production-vNNN'")

        sha256 = str(data["sha256"]).strip().lower()
        if not _SHA256_RE.match(sha256):
            raise ValueError("Invalid sha256 checksum format in manifest")

        status = str(data["status"]).strip().lower()
        if status not in {"approved", "released"}:
            raise ValueError(f"Release status {status!r} is not approved for production deployment")

        size_bytes = int(data["expected_size_bytes"])
        if size_bytes <= 0:
            raise ValueError("expected_size_bytes must be positive")

        ctx_len = int(data["context_length"])
        if ctx_len < 512:
            raise ValueError("context_length must be >= 512")

        return cls(
            release_id=release_id,
            hf_repo_id=str(data["hf_repo_id"]).strip(),
            base_model=str(data["base_model"]).strip(),
            base_model_revision=str(data["base_model_revision"]).strip(),
            adapter_ref=str(data["adapter_ref"]).strip(),
            gguf_filename=Path(str(data["gguf_filename"]).strip()).name,
            gguf_architecture=str(data["gguf_architecture"]).strip(),
            quantization=str(data["quantization"]).strip().upper(),
            expected_size_bytes=size_bytes,
            sha256=sha256,
            tokenizer_compatibility=str(data["tokenizer_compatibility"]).strip(),
            context_length=ctx_len,
            created_at=str(data["created_at"]).strip(),
            status=status,
        )


def validate_gguf_file(
    file_path: Path,
    expected_size_bytes: int,
    expected_sha256: str,
) -> None:
    if not file_path.is_file():
        raise FileNotFoundError(f"Candidate GGUF file not found: {file_path}")

    actual_size = file_path.stat().st_size
    if actual_size != expected_size_bytes:
        raise ValueError(f"Size mismatch: expected {expected_size_bytes} bytes, got {actual_size}")

    with open(file_path, "rb") as f:
        header = f.read(8)
        if len(header) < 8 or header[:4] != _GGUF_MAGIC:
            raise ValueError("Invalid GGUF header magic bytes")
        version = struct.unpack("<I", header[4:8])[0]
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF format version: {version}")

    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual_sha = h.hexdigest().lower()
    if actual_sha != expected_sha256.lower():
        raise ValueError(f"SHA-256 checksum mismatch: expected {expected_sha256[:12]}..., got {actual_sha[:12]}...")


class ModelUpdater:
    """
    Manages scheduled 24-hour Hugging Face release checks, immutable commit resolution,
    validation, safe single-instance activation, automatic rollback, and 3-release retention.
    """

    def __init__(
        self,
        config: CpuInferenceConfig,
        scheduler: Any = None,
        reload_model_fn: Optional[Callable[[Path], Awaitable[bool]]] = None,
        smoke_test_fn: Optional[Callable[[], Awaitable[bool]]] = None,
        hf_client: Any = None,
    ) -> None:
        self.config = config
        self.scheduler = scheduler
        self._reload_model_fn = reload_model_fn
        self._smoke_test_fn = smoke_test_fn
        self._hf_client = hf_client

        self.root = Path(config.model_storage_dir)
        self.releases_dir = self.root / "releases"
        self.staging_dir = self.root / "staging"
        self.active_dir = self.root / "active"
        self.logs_dir = self.root / "logs"
        self.state_path = self.root / "deployment-state.json"

        self._update_lock = asyncio.Lock()
        self._state = self._load_or_init_state()

    @property
    def is_degraded(self) -> bool:
        return self._state.get("deployment_status") == "degraded_rollback_failed"

    def ensure_layout(self) -> None:
        for d in (self.releases_dir, self.staging_dir, self.active_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _default_state(self) -> Dict[str, Any]:
        return {
            "active_release_id": None,
            "active_commit_sha": None,
            "previous_release_id": None,
            "previous_commit_sha": None,
            "candidate_release_id": None,
            "deployment_status": "idle",
            "last_checked_at": None,
            "last_successful_update": None,
            "last_failed_update": None,
            "failure_reason": None,
            "rollback_status": "none",
            "failed_releases": {},
            "release_history": [],
        }

    def _load_or_init_state(self) -> Dict[str, Any]:
        if self.state_path.is_file():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged = self._default_state()
                    merged.update(data)
                    return merged
            except Exception as exc:
                logger.warning("Corrupt deployment-state.json (%s); reinitializing state", type(exc).__name__)
        return self._default_state()

    def _persist_state(self, state: Optional[Dict[str, Any]] = None) -> None:
        self.ensure_layout()
        payload = state if state is not None else self._state
        tmp_path = self.state_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_path)

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.config.model_update_enabled,
            "interval_hours": self.config.model_update_interval_hours,
            "channel": self.config.hf_model_channel,
            "active_release_id": self._state.get("active_release_id"),
            "active_commit_sha": self._state.get("active_commit_sha"),
            "previous_release_id": self._state.get("previous_release_id"),
            "candidate_release_id": self._state.get("candidate_release_id"),
            "deployment_status": self._state.get("deployment_status"),
            "degraded": self.is_degraded,
            "last_checked_at": self._state.get("last_checked_at"),
            "last_successful_update": self._state.get("last_successful_update"),
            "last_failed_update": self._state.get("last_failed_update"),
            "failure_reason": self._state.get("failure_reason"),
            "rollback_status": self._state.get("rollback_status"),
        }

    def _get_hf_api(self):
        if self._hf_client is not None:
            return self._hf_client
        from huggingface_hub import HfApi
        return HfApi(token=self.config.hf_token or None)

    def _resolve_approved_release(self) -> Optional[Tuple[ReleaseManifest, str]]:
        """
        Resolve production channel -> authoritative immutable commit SHA via Hugging Face metadata,
        then fetch and validate release_manifest.json pinned to that exact SHA.
        """
        repo_id = self.config.hf_model_repository
        if not repo_id:
            return None
        api = self._get_hf_api()
        channel_ref = self.config.hf_model_revision or self.config.hf_model_channel or "production"
        info = api.model_info(repo_id=repo_id, revision=channel_ref, token=self.config.hf_token or None)
        resolved_sha = str(getattr(info, "sha", "") or "").strip()
        if not _COMMIT_SHA_RE.match(resolved_sha):
            raise ValueError(f"Could not resolve authoritative 40-char commit SHA for ref {channel_ref!r}")

        # Optional channel_pointer.json on channel_ref pointing to immutable release tag (e.g. production-v002)
        pointer_stage = self.staging_dir / "_channel"
        pointer_stage.mkdir(parents=True, exist_ok=True)
        expected_release_id: Optional[str] = None
        try:
            pointer_file = api.hf_hub_download(
                repo_id=repo_id,
                filename="channel_pointer.json",
                revision=resolved_sha,
                local_dir=str(pointer_stage),
                token=self.config.hf_token or None,
            )
            ptr_raw = json.loads(Path(pointer_file).read_text(encoding="utf-8"))
            if not isinstance(ptr_raw, dict):
                raise ValueError("Invalid channel_pointer.json: expected JSON object")
            # Reject arbitrary repo/URL redirections in channel pointer
            for forbidden_key in ("url", "download_url", "mirror_url"):
                if forbidden_key in ptr_raw:
                    raise ValueError(f"Invalid channel_pointer.json: forbidden field {forbidden_key!r}")
            ptr_repo = ptr_raw.get("hf_repo_id") or ptr_raw.get("repo_id")
            if ptr_repo is not None and str(ptr_repo).strip() != repo_id:
                raise ValueError(f"channel_pointer.json repo mismatch: {ptr_repo!r} != {repo_id!r}")
            ptr_status = str(ptr_raw.get("status", "")).strip().lower()
            release_tag = str(ptr_raw.get("release_tag", "")).strip()
            if ptr_status not in {"approved", "released"} or not _RELEASE_ID_RE.match(release_tag):
                raise ValueError(f"Invalid channel_pointer.json: status={ptr_status!r}, release_tag={release_tag!r}")
            expected_release_id = release_tag
            tag_info = api.model_info(repo_id=repo_id, revision=release_tag, token=self.config.hf_token or None)
            tag_sha = str(getattr(tag_info, "sha", "") or "").strip()
            if not _COMMIT_SHA_RE.match(tag_sha):
                raise ValueError(f"Could not resolve immutable SHA for release_tag {release_tag!r}")
            resolved_sha = tag_sha
        except FileNotFoundError:
            pass
        except Exception as exc:
            # Only ignore missing optional channel_pointer.json from HF Hub (EntryNotFoundError / 404);
            # fail closed on malformed or unapproved channel_pointer.json
            if "404" not in str(exc) and "EntryNotFound" not in type(exc).__name__ and "NotFound" not in type(exc).__name__:
                raise

        manifest_stage = self.staging_dir / "_manifest"
        manifest_stage.mkdir(parents=True, exist_ok=True)
        manifest_local = api.hf_hub_download(
            repo_id=repo_id,
            filename="release_manifest.json",
            revision=resolved_sha,
            local_dir=str(manifest_stage),
            token=self.config.hf_token or None,
        )
        raw = json.loads(Path(manifest_local).read_text(encoding="utf-8"))
        manifest = ReleaseManifest.from_dict(raw)
        if expected_release_id is not None and manifest.release_id != expected_release_id:
            raise ValueError(
                f"Manifest release_id {manifest.release_id!r} != channel_pointer release_tag {expected_release_id!r}"
            )
        if manifest.hf_repo_id != repo_id:
            raise ValueError(f"Manifest hf_repo_id {manifest.hf_repo_id!r} != configured {repo_id!r}")
        if manifest.quantization != self.config.quantization:
            raise ValueError(f"Manifest quantization {manifest.quantization!r} != configured {self.config.quantization!r}")
        return manifest, resolved_sha

    def _is_release_blocked(self, release_id: str) -> bool:
        entry = self._state.get("failed_releases", {}).get(release_id)
        if not entry:
            return False
        attempts = int(entry.get("attempts", 0))
        if attempts >= self.config.model_update_retry_limit:
            return True
        cooldown_until = float(entry.get("cooldown_until", 0.0))
        return time.time() < cooldown_until

    def _record_failure(self, release_id: Optional[str], reason: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        self._state["last_failed_update"] = now_iso
        self._state["failure_reason"] = reason
        self._state["deployment_status"] = "failed"
        if release_id:
            failed = self._state.setdefault("failed_releases", {})
            prev = failed.get(release_id, {"attempts": 0})
            attempts = int(prev.get("attempts", 0)) + 1
            cooldown = min(86400.0, 3600.0 * (2 ** (attempts - 1)))
            failed[release_id] = {
                "attempts": attempts,
                "last_error": reason,
                "cooldown_until": time.time() + cooldown,
            }
        self._persist_state()

    def _set_active_release_pointer(self, release_id: str, gguf_path: Path) -> None:
        self.active_dir.mkdir(parents=True, exist_ok=True)
        active_model = self.active_dir / "model.gguf"
        tmp_link = self.active_dir / "model.gguf.tmp"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        try:
            os.symlink(gguf_path, tmp_link)
            os.replace(tmp_link, active_model)
        except OSError:
            pointer_file = self.active_dir / "active_release.json"
            tmp_ptr = self.active_dir / "active_release.json.tmp"
            tmp_ptr.write_text(
                json.dumps({"release_id": release_id, "model_path": str(gguf_path.resolve())}, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_ptr, pointer_file)
            if active_model.exists() and not active_model.is_symlink():
                active_model.unlink()
            shutil.copy2(gguf_path, tmp_link)
            os.replace(tmp_link, active_model)

    def _enforce_retention(self) -> None:
        protected = {
            r for r in (self._state.get("active_release_id"), self._state.get("previous_release_id")) if r
        }
        history = list(self._state.get("release_history", []))
        keep = set(protected)
        for rid in reversed(history):
            if len(keep) >= self.config.model_update_retention_count + len(protected):
                break
            keep.add(rid)
        if self.releases_dir.is_dir():
            for d in self.releases_dir.iterdir():
                if d.is_dir() and d.name not in keep:
                    shutil.rmtree(d, ignore_errors=True)

    async def _activate_release(self, release_id: str, commit_sha: str, gguf_path: Path) -> bool:
        snapshot = collect_resource_snapshot(
            model_storage_path=self.root,
            min_available_memory_mb=self.config.min_available_memory_mb,
        )
        dual_ok = can_activate_dual_models(
            candidate_size_bytes=gguf_path.stat().st_size,
            snapshot=snapshot,
            allow_dual_activation=self.config.model_allow_dual_activation,
        )
        prev_id = self._state.get("active_release_id")
        prev_sha = self._state.get("active_commit_sha")
        logger.info("Activation started release=%s sha=%s dual_mode=%s", release_id, commit_sha[:12], dual_ok)

        drained = False
        if not dual_ok and self.scheduler is not None:
            drained = True
            await self.scheduler.pause_and_drain(timeout=30.0)

        rollback_failed = False
        try:
            self._set_active_release_pointer(release_id, gguf_path)
            if self._reload_model_fn is not None:
                ok = await self._reload_model_fn(gguf_path)
                if not ok:
                    raise RuntimeError("Inference process failed to start/load candidate model")
            if self._smoke_test_fn is not None:
                smoke_ok = await self._smoke_test_fn()
                if not smoke_ok:
                    raise RuntimeError("Candidate model failed readiness smoke test")

            if prev_id and prev_id != release_id:
                self._state["previous_release_id"] = prev_id
                self._state["previous_commit_sha"] = prev_sha
            self._state["active_release_id"] = release_id
            self._state["active_commit_sha"] = commit_sha
            self._state["candidate_release_id"] = None
            self._state["deployment_status"] = "active"
            self._state["last_successful_update"] = datetime.now(timezone.utc).isoformat()
            self._state["failure_reason"] = None
            self._state["rollback_status"] = "none"
            history = self._state.setdefault("release_history", [])
            if release_id not in history:
                history.append(release_id)
            self._persist_state()
            self._enforce_retention()
            logger.info("Activation completed release=%s", release_id)
            return True
        except Exception as exc:
            logger.error("Activation failed release=%s error=%s", release_id, exc)
            self._record_failure(release_id, str(exc))
            if self.config.model_rollback_enabled and prev_id:
                rb_ok = await self._rollback_internal(prev_id, prev_sha)
                if not rb_ok:
                    rollback_failed = True
            return False
        finally:
            if drained and self.scheduler is not None and not rollback_failed:
                await self.scheduler.resume()

    async def _rollback_internal(self, target_release_id: str, target_commit_sha: Optional[str] = None) -> bool:
        logger.warning("Rollback started target_release=%s", target_release_id)
        self._state["rollback_status"] = "in_progress"
        self._persist_state()
        target_dir = self.releases_dir / target_release_id
        gguf_files = list(target_dir.glob("*.gguf")) if target_dir.is_dir() else []
        if not gguf_files:
            self._state["deployment_status"] = "degraded_rollback_failed"
            self._state["rollback_status"] = "failed_missing_artifact"
            self._persist_state()
            logger.error("Rollback failed: missing GGUF for %s", target_release_id)
            return False
        try:
            self._set_active_release_pointer(target_release_id, gguf_files[0])
            if self._reload_model_fn is not None:
                ok = await self._reload_model_fn(gguf_files[0])
                if not ok:
                    raise RuntimeError("Inference process failed to start during rollback")
            if self._smoke_test_fn is not None:
                smoke_ok = await self._smoke_test_fn()
                if not smoke_ok:
                    raise RuntimeError("Rollback target failed readiness smoke test")
            self._state["active_release_id"] = target_release_id
            if target_commit_sha:
                self._state["active_commit_sha"] = target_commit_sha
            self._state["candidate_release_id"] = None
            self._state["deployment_status"] = "rolled_back"
            self._state["rollback_status"] = "completed"
            self._persist_state()
            logger.info("Rollback completed target_release=%s", target_release_id)
            return True
        except Exception as exc:
            self._state["deployment_status"] = "degraded_rollback_failed"
            self._state["rollback_status"] = f"failed: {exc}"
            self._persist_state()
            logger.error("Rollback failed (gateway degraded): %s", exc)
            return False

    async def rollback_to_previous(self) -> Dict[str, Any]:
        async with self._update_lock:
            prev_id = self._state.get("previous_release_id")
            prev_sha = self._state.get("previous_commit_sha")
            if not prev_id:
                return {"success": False, "reason": "No previous known-good release recorded."}
            drained = False
            if self.scheduler is not None:
                drained = True
                await self.scheduler.pause_and_drain(timeout=30.0)
            ok = False
            try:
                ok = await self._rollback_internal(prev_id, prev_sha)
                return {
                    "success": ok,
                    "active_release_id": self._state.get("active_release_id"),
                    "deployment_status": self._state.get("deployment_status"),
                }
            finally:
                if drained and self.scheduler is not None and ok:
                    await self.scheduler.resume()

    async def check_and_update(self) -> Dict[str, Any]:
        if not self.config.model_update_enabled:
            logger.info("Update skipped: MODEL_UPDATE_ENABLED=false")
            return {"status": "skipped", "reason": "disabled"}

        if self._update_lock.locked():
            logger.info("Update skipped: previous update check already running")
            return {"status": "skipped", "reason": "overlap_prevented"}

        async with self._update_lock:
            self._state["last_checked_at"] = datetime.now(timezone.utc).isoformat()
            self._persist_state()
            logger.info("Update check started repo=%s channel=%s", self.config.hf_model_repository or "(unset)", self.config.hf_model_channel)

            if not self.config.hf_model_repository:
                logger.info("Update skipped: HF_MODEL_REPOSITORY is not configured")
                return {"status": "skipped", "reason": "hf_repo_not_configured"}

            try:
                resolved = self._resolve_approved_release()
            except Exception as exc:
                logger.warning("Manifest/channel resolution failed: %s", exc)
                self._record_failure(None, f"manifest_error: {exc}")
                return {"status": "failed", "reason": str(exc)}

            if resolved is None:
                return {"status": "up_to_date"}

            manifest, resolved_sha = resolved

            if (
                self._state.get("active_release_id") == manifest.release_id
                and self._state.get("active_commit_sha") == resolved_sha
            ):
                logger.info("No new release available (active=%s sha=%s)", manifest.release_id, resolved_sha[:12])
                return {"status": "up_to_date", "release_id": manifest.release_id, "commit_sha": resolved_sha}

            if self._is_release_blocked(manifest.release_id):
                logger.warning("Update skipped: release %s is in failure cooldown or exceeded retries", manifest.release_id)
                return {"status": "skipped", "reason": "release_blocked_after_failures", "release_id": manifest.release_id}

            logger.info("New release detected release=%s sha=%s", manifest.release_id, resolved_sha[:12])
            self._state["candidate_release_id"] = manifest.release_id
            self._state["deployment_status"] = "downloading"
            self._persist_state()

            snap = collect_resource_snapshot(model_storage_path=self.root)
            min_bytes = max(
                int(self.config.model_update_min_free_disk_gb * (1024 ** 3)),
                manifest.expected_size_bytes + 2 * (1024 ** 3),
            )
            if snap.disk_free_bytes is not None and snap.disk_free_bytes < min_bytes:
                reason = f"insufficient_disk_space: free={snap.disk_free_bytes} < required={min_bytes}"
                logger.error("Resource constraint detected: %s", reason)
                self._record_failure(manifest.release_id, reason)
                return {"status": "failed", "reason": reason}

            stage_dir = self.staging_dir / manifest.release_id
            stage_dir.mkdir(parents=True, exist_ok=True)
            try:
                logger.info("Candidate download started release=%s sha=%s", manifest.release_id, resolved_sha[:12])
                api = self._get_hf_api()
                downloaded = api.hf_hub_download(
                    repo_id=manifest.hf_repo_id,
                    filename=manifest.gguf_filename,
                    revision=resolved_sha,
                    local_dir=str(stage_dir),
                    token=self.config.hf_token or None,
                )
                logger.info("Download completed release=%s", manifest.release_id)
                cand_file = Path(downloaded)
                validate_gguf_file(cand_file, manifest.expected_size_bytes, manifest.sha256)
                logger.info("Checksum and GGUF validation passed release=%s", manifest.release_id)

                release_dir = self.releases_dir / manifest.release_id
                release_dir.mkdir(parents=True, exist_ok=True)
                final_gguf = release_dir / manifest.gguf_filename
                shutil.move(str(cand_file), str(final_gguf))
                manifest_record = asdict(manifest)
                manifest_record["resolved_commit_sha"] = resolved_sha
                (release_dir / "release_manifest.json").write_text(
                    json.dumps(manifest_record, indent=2), encoding="utf-8"
                )
            except Exception as exc:
                shutil.rmtree(stage_dir, ignore_errors=True)
                self._record_failure(manifest.release_id, f"validation_or_download_failed: {exc}")
                return {"status": "failed", "reason": str(exc)}
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

            if not self.config.model_auto_deploy_enabled:
                self._state["deployment_status"] = "staged_ready"
                self._persist_state()
                return {"status": "staged", "release_id": manifest.release_id, "commit_sha": resolved_sha}

            ok = await self._activate_release(manifest.release_id, resolved_sha, final_gguf)
            return {
                "status": "activated" if ok else ("degraded" if self.is_degraded else "rolled_back"),
                "release_id": manifest.release_id,
                "commit_sha": resolved_sha,
                "active_release_id": self._state.get("active_release_id"),
            }
