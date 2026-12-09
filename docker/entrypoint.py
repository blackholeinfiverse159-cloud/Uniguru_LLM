#!/usr/bin/env python3
"""Start llama-server when a model is mounted, then run the FastAPI gateway."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from inference.gateway_config import CpuInferenceConfig, build_llama_server_args

cfg = CpuInferenceConfig.from_env()
llama: subprocess.Popen[bytes] | None = None

def stop_children(*_args: object) -> None:
    for process in (llama, gateway):
        if process is not None and process.poll() is None:
            process.terminate()
    for process in (llama, gateway):
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
    raise SystemExit(0)

model_path = Path(cfg.model_path)
if model_path.is_file():
    use_gpu = cfg.runtime_mode != "cpu" and cfg.gpu_layers != 0
    llama = subprocess.Popen([cfg.llama_server_bin, *build_llama_server_args(cfg, use_gpu=use_gpu)])
else:
    print(f"Model not found at {model_path}; starting gateway only. Inference stays unavailable until a GGUF model is mounted.", flush=True)

gateway = subprocess.Popen([
    sys.executable, "-m", "uvicorn", "inference.gateway:app",
    "--host", cfg.gateway_host, "--port", str(cfg.gateway_port), "--workers", "1",
])
signal.signal(signal.SIGTERM, stop_children)
signal.signal(signal.SIGINT, stop_children)

while True:
    gateway_status = gateway.poll()
    if gateway_status is not None:
        if llama is not None and llama.poll() is None:
            llama.terminate()
            llama.wait(timeout=15)
        raise SystemExit(gateway_status)
    if llama is not None and llama.poll() is not None:
        print(f"llama-server exited with status {llama.returncode}", file=sys.stderr, flush=True)
        gateway.terminate()
        gateway.wait(timeout=15)
        raise SystemExit(llama.returncode or 1)
    time.sleep(0.5)
