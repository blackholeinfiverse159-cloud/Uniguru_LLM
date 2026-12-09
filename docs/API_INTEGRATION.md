# UniGuru LLM — API Integration Guide

This guide explains how backend applications (including `bhiv-uniguru` via `SharedLLMClient` and external services) integrate with UniGuru LLM over HTTP.

> **Security Rule:** **Never** expose `INFERENCE_GATEWAY_API_KEY` in browser JavaScript, React `VITE_*` variables, or client-side apps. Always call the gateway from a server-side backend.

---

## 1. Client Environment Variables

| Variable | Required | Example | Purpose |
|---|---|---|---|
| `QWEN_GATEWAY_BASE_URL` | Yes | `https://llm.internal.example.com` | Base URL of the deployed UniGuru LLM gateway (without trailing `/v1/chat/completions`, or full endpoint URL). |
| `INFERENCE_GATEWAY_API_KEY` | Yes | `<server-secret>` | Bearer token sent in `Authorization: Bearer ...` header. |
| `QWEN_MODEL_NAME` | No | `uniguru-qwen2.5-7b-edu` | Target model ID (defaults to `uniguru-qwen2.5-7b-edu`). |

---

## 2. Health & Readiness Checks

- **`GET /health`**: Returns gateway status, `runtime_mode`, `gpu_available`, `llama_server_running`, `model_loaded`, `inference_ready`, and queue counters.
- **`GET /ready`**: Returns `200 {"status": "ready", ...}` when safe to send inference traffic, or `503` if degraded, draining, missing model/GPU, or under memory pressure.

---

## 3. Non-Streaming Completion (`httpx`)

```python
import os
import httpx

BASE_URL = os.environ["QWEN_GATEWAY_BASE_URL"].rstrip("/")
API_KEY = os.environ["INFERENCE_GATEWAY_API_KEY"]
MODEL = os.getenv("QWEN_MODEL_NAME", "uniguru-qwen2.5-7b-edu")

timeout = httpx.Timeout(connect=5.0, read=180.0, write=10.0, pool=5.0)
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}
payload = {
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": "What is Python?"},
    ],
    "max_tokens": 512,
    "temperature": 0.2,
    "top_p": 0.9,
    "stream": False,
}

with httpx.Client(timeout=timeout) as client:
    resp = client.post(f"{BASE_URL}/v1/chat/completions", headers=headers, json=payload)
    if resp.status_code == 401:
        raise RuntimeError("Gateway authentication failed (check INFERENCE_GATEWAY_API_KEY).")
    if resp.status_code == 429:
        raise RuntimeError("Inference queue is full; retry with backoff.")
    if resp.status_code in (502, 503, 504):
        raise RuntimeError(f"Inference unavailable or timed out (HTTP {resp.status_code}).")
    resp.raise_for_status()
    answer = resp.json()["choices"][0]["message"]["content"].strip()
    print(answer)
```

---

## 4. Streaming SSE Completion (`httpx`)

```python
import json
import os
import httpx

BASE_URL = os.environ["QWEN_GATEWAY_BASE_URL"].rstrip("/")
API_KEY = os.environ["INFERENCE_GATEWAY_API_KEY"]
MODEL = os.getenv("QWEN_MODEL_NAME", "uniguru-qwen2.5-7b-edu")

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}
payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Explain gravity briefly."}],
    "max_tokens": 256,
    "temperature": 0.2,
    "stream": True,
}

with httpx.Client(timeout=httpx.Timeout(connect=5.0, read=180.0, write=10.0, pool=5.0)) as client:
    with client.stream("POST", f"{BASE_URL}/v1/chat/completions", headers=headers, json=payload) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if "error" in chunk:
                raise RuntimeError(chunk["error"].get("message", "Stream error"))
            delta = (chunk.get("choices") or [{}])[0].get("delta", {})
            if delta.get("content"):
                print(delta["content"], end="", flush=True)
```

---

## 5. Error Handling, Timeouts & Retries

- **Timeouts:** Default gateway budget is `25s` queue wait + `3s` connect + `145s` generation = `173s`. Configure client read timeout `>= 180s`.
- **Retries:** Retry at most once (with jittered backoff) on transient `429`, `502`, `503`, `504`, or `ConnectTimeout`. **Never** retry `401` (auth), `413` (payload > 256 KiB), or `422` (validation), and **never** retry mid-stream once tokens have started arriving.
