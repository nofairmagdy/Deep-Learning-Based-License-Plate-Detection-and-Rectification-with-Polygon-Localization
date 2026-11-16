"""A stand-in for Ollama used ONLY for load-testing the API layer without a GPU.

It implements the two endpoints the service calls (/api/generate, /api/tags) with
the documented response shape, waits STUB_DELAY_MS, and returns a fixed plate.
Numbers measured against this stub say nothing about Qwen2.5-VL latency or accuracy.

    STUB_DELAY_MS=0 uvicorn benchmarks.stub_ollama:app --port 11435
"""

from __future__ import annotations

import asyncio
import math
import os

from fastapi import FastAPI, Request

app = FastAPI()
DELAY = float(os.getenv("STUB_DELAY_MS", "0")) / 1e3
TOKENS = [("IN", 0.98), ("-", 0.999), ("AB", 0.97), (" ", 0.999), ("1234", 0.96)]


@app.get("/api/tags")
async def tags() -> dict:
    return {"models": [{"name": os.getenv("ALPR_OLLAMA_MODEL", "qwen2.5vl:3b")}]}


@app.post("/api/generate")
async def generate(request: Request) -> dict:
    body = await request.json()
    await asyncio.sleep(DELAY)
    out = {
        "model": body.get("model", "stub"),
        "response": "".join(t for t, _ in TOKENS),
        "done": True,
        "done_reason": "stop",
        "total_duration": int(DELAY * 1e9),
    }
    if body.get("logprobs"):
        out["logprobs"] = [{"token": t, "logprob": math.log(p), "bytes": list(t.encode())} for t, p in TOKENS]
    return out
