"""OpenAI-compatible mock LLM for infrastructure load/fault testing (no API cost, no rate limits).
Latency and failure rate are configurable at runtime via POST /admin."""
from __future__ import annotations

import asyncio
import os
import random
import re

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

app = FastAPI(title="Mock LLM", version="1.0")
STATE = {
    "latency_ms": float(os.getenv("MOCK_LATENCY_MS", "800")),
    "jitter_ms": float(os.getenv("MOCK_JITTER_MS", "200")),
    "failure_rate": float(os.getenv("MOCK_FAILURE_RATE", "0")),
    "status_code": int(os.getenv("MOCK_FAILURE_STATUS", "503")),
}


class Admin(BaseModel):
    latency_ms: float | None = None
    jitter_ms: float | None = None
    failure_rate: float | None = None
    status_code: int | None = None


@app.post("/admin")
def admin(a: Admin) -> dict:
    STATE.update({k: v for k, v in a.model_dump().items() if v is not None})
    return STATE


@app.post("/v1/chat/completions")
async def chat(body: dict):
    await asyncio.sleep(max(0.0, random.gauss(STATE["latency_ms"], STATE["jitter_ms"])) / 1000)
    if random.random() < STATE["failure_rate"]:
        return JSONResponse({"error": {"message": "mock upstream failure"}}, status_code=STATE["status_code"])
    user = body["messages"][-1]["content"]
    # crude but deterministic: quote the first sentence of excerpt [1]
    m = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n|\Z)", user, re.S)
    answer = (m.group(1).strip().split(". ")[0][:300] + " [1]") if m else "INSUFFICIENT_CONTEXT"
    pt, ct = len(user) // 4, len(answer) // 4
    return {
        "id": "mock-1", "object": "chat.completion", "model": body.get("model", "mock"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **STATE}
