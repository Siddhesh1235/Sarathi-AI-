"""Shared HTTP plumbing for providers: one pooled client, uniform error mapping."""

from __future__ import annotations

import httpx

from sarathi.core.exceptions import LLMProviderError

_client: httpx.AsyncClient | None = None


def http_client(timeout: float = 30.0) -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0),
                                    limits=httpx.Limits(max_connections=100, max_keepalive_connections=20))
    return _client


async def close_http_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def raise_for_status(provider: str, response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    retryable = response.status_code in (408, 409, 429) or response.status_code >= 500
    body = response.text[:500]
    raise LLMProviderError(provider, f"HTTP {response.status_code}: {body}", retryable=retryable)
