"""
Narrowly-scoped Restart Controller for `uniguru-llama-server`.

Security design:
- Runs as a dedicated minimal helper rather than mounting `/var/run/docker.sock`
  into `uniguru-inference-gateway`.
- Only permits restarting a single allowlisted container (`LLAMA_CONTAINER_NAME`).
- Rejects arbitrary container names, commands, or request payloads.
- Protected by Bearer-token authentication (`INFERENCE_GATEWAY_API_KEY`).
- Never logs authentication tokens or secrets.
"""
from __future__ import annotations

import hmac
import logging
import os
import re
import subprocess
from typing import Callable, Dict, Optional

from fastapi import FastAPI, HTTPException, Request

logger = logging.getLogger("uniguru.inference.llama_controller")

_CONTAINER_NAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")
_ALLOWED_CONTAINERS = frozenset({"uniguru-llama-server"})


def validate_container_name(name: str, allowlist: Optional[frozenset[str]] = None) -> str:
    cleaned = (name or "").strip()
    if not _CONTAINER_NAME_RE.match(cleaned) or ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid LLAMA_CONTAINER_NAME: {name!r}")
    allowed = allowlist if allowlist is not None else _ALLOWED_CONTAINERS
    if cleaned not in allowed:
        raise ValueError(f"Container {cleaned!r} is not in allowlist {sorted(allowed)}")
    return cleaned


def create_controller_app(
    api_key: Optional[str] = None,
    target_container: Optional[str] = None,
    restart_fn: Optional[Callable[[str], bool]] = None,
    allowlist: Optional[frozenset[str]] = None,
    restart_timeout_seconds: float = 60.0,
) -> FastAPI:
    expected_key = (api_key if api_key is not None else os.getenv("INFERENCE_GATEWAY_API_KEY", "")).strip()
    raw_container = target_container if target_container is not None else os.getenv("LLAMA_CONTAINER_NAME", "uniguru-llama-server")
    container = validate_container_name(raw_container, allowlist=allowlist)

    def _default_restart(name: str) -> bool:
        proc = subprocess.run(
            ["docker", "restart", name],
            capture_output=True,
            text=True,
            timeout=restart_timeout_seconds,
            check=False,
        )
        return proc.returncode == 0

    do_restart = restart_fn or _default_restart
    ctrl_app = FastAPI(title="UniGuru Llama Restart Controller")

    def _check_auth(request: Request) -> None:
        if not expected_key:
            raise HTTPException(status_code=503, detail="Controller authentication key is not configured.")
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer authorization token.")
        supplied = auth[len("Bearer "):].strip()
        if not supplied or not hmac.compare_digest(supplied, expected_key):
            raise HTTPException(status_code=401, detail="Invalid authorization token.")

    @ctrl_app.get("/control/health")
    def control_health() -> Dict[str, str]:
        return {"status": "ok", "target": container}

    @ctrl_app.post("/control/restart")
    async def control_restart(request: Request) -> Dict[str, str]:
        _check_auth(request)
        raw_body = await request.body()
        if raw_body and raw_body.strip() not in (b"", b"{}"):
            raise HTTPException(status_code=400, detail="Restart endpoint does not accept command arguments.")
        if request.query_params:
            raise HTTPException(status_code=400, detail="Restart endpoint does not accept query parameters.")
        try:
            ok = do_restart(container)
        except subprocess.TimeoutExpired as exc:
            logger.error("Restart timed out for container=%s", container)
            raise HTTPException(status_code=504, detail=f"Restart timed out for {container}.") from exc
        except OSError as exc:
            logger.error("Restart execution error for container=%s: %s", container, type(exc).__name__)
            raise HTTPException(status_code=502, detail=f"Restart failed for {container}.") from exc
        if not ok:
            logger.error("Restart returned non-zero status for container=%s", container)
            raise HTTPException(status_code=500, detail=f"Failed to restart {container}.")
        logger.info("Successfully restarted container=%s", container)
        return {"status": "restarted", "target": container}

    return ctrl_app


app = create_controller_app()
