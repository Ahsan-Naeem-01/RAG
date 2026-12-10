"""Generation service: prompt -> LLM API (OpenAI-compatible: Groq / OpenAI / Gemini / mock) with
timeouts, bounded retries, token + cost accounting and graceful failure."""
from __future__ import annotations

import os
import socket
import time

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from ragcommon.config import get_settings
from ragcommon.logging_setup import setup_logging
from ragcommon.metrics import LLM_CALLS, LLM_COST, LLM_TOKENS, StageTimer, instrument_app
from ragcommon.prompting import CONTEXT_MAX_CHARS as DEFAULT_CONTEXT_MAX_CHARS
from ragcommon.prompting import PROMPT_VERSION, build_messages, cited_indices, is_abstention, normalize_citations

S = get_settings()
log = setup_logging("generation", S.log_level)
app = FastAPI(title="Generation Service", version="1.0")
instrument_app(app, "generation")

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "mock": (os.getenv("MOCK_LLM_URL", "http://mock-llm:8000/v1"), None),
}
PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")
BASE_URL = os.getenv("LLM_BASE_URL") or PROVIDERS[PROVIDER][0]
_key_env = PROVIDERS[PROVIDER][1]
API_KEY = os.getenv(_key_env, "").strip() if _key_env else "mock"  # strip: CRLF/space in .env breaks the header
TIMEOUT = float(os.getenv("LLM_TIMEOUT_S", "30"))
RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
PRICE_IN = float(os.getenv("LLM_PRICE_INPUT_PER_M", "0.05"))
PRICE_OUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_M", "0.08"))
# Provider-cached prompt tokens are billed at a discount (OpenAI: gpt-6-luna $0.01 vs $0.10). Unset = no discount.
PRICE_CACHED = float(os.getenv("LLM_PRICE_CACHED_INPUT_PER_M") or PRICE_IN)
_temp = os.getenv("LLM_TEMPERATURE", "0.0").strip()
TEMPERATURE = float(_temp) if _temp else None  # empty = not sent (OpenAI reasoning models accept only the default)
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1500"))  # reasoning models count hidden reasoning tokens here too
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "").strip()  # e.g. "low"; empty = not sent
CONTEXT_MAX_CHARS = int(os.getenv("CONTEXT_MAX_CHARS", str(DEFAULT_CONTEXT_MAX_CHARS)))  # cap on excerpt text in the prompt

if not API_KEY:
    log.error("LLM API key missing", extra={"provider": PROVIDER, "env_var": _key_env})

client = httpx.AsyncClient(limits=httpx.Limits(max_connections=100, max_keepalive_connections=20))


class GenerateRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    contexts: list[dict] = Field(default_factory=list)
    model: str | None = None


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    cited: list[int]
    model: str
    provider: str
    usage: dict
    cost_usd: float
    latency_ms: float
    attempts: int
    replica: str


class LLMError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"LLM HTTP {status}: {body[:200]}")
        self.status = status


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return isinstance(exc, LLMError) and exc.status in (408, 429, 500, 502, 503, 504)


def request_body(model: str, messages: list[dict]) -> dict:
    # OpenAI replaced max_tokens with max_completion_tokens (required by its reasoning models)
    body = {"model": model, "messages": messages,
            ("max_completion_tokens" if PROVIDER == "openai" else "max_tokens"): MAX_TOKENS}
    if TEMPERATURE is not None:
        body["temperature"] = TEMPERATURE
    if REASONING_EFFORT:
        body["reasoning_effort"] = REASONING_EFFORT
        if PROVIDER == "groq":
            body["include_reasoning"] = False  # keep reasoning text out of the answer
    return body


async def call_llm(messages: list[dict], model: str) -> tuple[dict, int]:
    attempts = 0
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(max(1, RETRIES)),
        wait=wait_exponential_jitter(initial=0.5, max=8),
        retry=retry_if_exception(_retryable),
        reraise=True,
    ):
        with attempt:
            attempts = attempt.retry_state.attempt_number
            if attempts > 1:
                LLM_CALLS.labels(model, "retry").inc()
                log.warning("LLM retry", extra={"attempt": attempts, "model": model})
            r = await client.post(
                f"{BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json=request_body(model, messages),
                timeout=TIMEOUT,
            )
            if r.status_code != 200:
                raise LLMError(r.status_code, r.text)
            return r.json(), attempts
    raise RuntimeError("unreachable")  # pragma: no cover


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    model = req.model or MODEL
    messages = build_messages(req.question, req.contexts, CONTEXT_MAX_CHARS)
    t0 = time.perf_counter()
    try:
        with StageTimer("llm"):
            data, attempts = await call_llm(messages, model)
    except (LLMError, httpx.TimeoutException, httpx.TransportError) as exc:
        LLM_CALLS.labels(model, "error").inc()
        log.error("LLM API failure", extra={"provider": PROVIDER, "model": model, "error": str(exc)[:300]})
        status = 429 if isinstance(exc, LLMError) and exc.status == 429 else 503
        raise HTTPException(status, "LLM service temporarily unavailable, please retry later")
    latency = time.perf_counter() - t0
    LLM_CALLS.labels(model, "ok").inc()

    answer = normalize_citations((data.get("choices") or [{}])[0].get("message", {}).get("content", "") or "")
    usage = data.get("usage") or {}
    pt, ct = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    cached = min(pt, int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0))  # part of pt
    cost = (pt - cached) / 1e6 * PRICE_IN + cached / 1e6 * PRICE_CACHED + ct / 1e6 * PRICE_OUT
    LLM_TOKENS.labels("prompt", model).inc(pt)
    LLM_TOKENS.labels("prompt_cached", model).inc(cached)
    LLM_TOKENS.labels("completion", model).inc(ct)
    LLM_COST.labels(model).inc(cost)
    abstained = is_abstention(answer)
    log.info("generated", extra={"model": model, "prompt_version": PROMPT_VERSION, "prompt_tokens": pt, "cached_tokens": cached,
                                 "completion_tokens": ct, "cost_usd": round(cost, 6), "abstained": abstained,
                                 "latency_ms": round(latency * 1000, 1), "attempts": attempts})
    return GenerateResponse(
        answer=answer.strip(), abstained=abstained, cited=cited_indices(answer, len(req.contexts)),
        model=model, provider=PROVIDER, usage={"prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct},
        cost_usd=cost, latency_ms=round(latency * 1000, 1), attempts=attempts, replica=socket.gethostname(),
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if API_KEY else "degraded", "provider": PROVIDER, "model": MODEL, "prompt_version": PROMPT_VERSION,
            "api_key_configured": bool(API_KEY), "replica": socket.gethostname()}
