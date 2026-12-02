"""Inter-service HTTP with timeouts, bounded exponential-backoff retries and request-id propagation."""
from __future__ import annotations

import logging

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from .logging_setup import request_id_var

log = logging.getLogger(__name__)


class ServiceError(RuntimeError):
    def __init__(self, service: str, message: str, status: int = 503):
        super().__init__(f"{service}: {message}")
        self.service = service
        self.status = status


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return False


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    payload: dict,
    *,
    service: str,
    retries: int = 3,
    timeout: float = 30.0,
) -> dict:
    headers = {"x-request-id": request_id_var.get()}
    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max(1, retries)),
            wait=wait_exponential_jitter(initial=0.2, max=4),
            retry=retry_if_exception(_retryable),
            reraise=True,
        ):
            with attempt:
                if attempt.retry_state.attempt_number > 1:
                    log.warning("retrying downstream call", extra={"target": service, "attempt": attempt.retry_state.attempt_number})
                r = await client.post(url, json=payload, headers=headers, timeout=timeout)
                r.raise_for_status()
                return r.json()
    except httpx.HTTPStatusError as exc:
        raise ServiceError(service, f"HTTP {exc.response.status_code}: {exc.response.text[:200]}",
                           502 if exc.response.status_code >= 500 else exc.response.status_code) from exc
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise ServiceError(service, f"unavailable ({type(exc).__name__})", 503) from exc
    raise ServiceError(service, "unreachable")  # pragma: no cover
