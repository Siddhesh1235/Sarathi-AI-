"""LLM Gateway - single entry point for every model call.

Responsibilities
* provider chain with automatic fail-over (e.g. Azure OpenAI -> Gemini -> OpenAI)
* retries with exponential backoff + jitter, per-provider circuit breaker
* PII redaction of citizen content *before* it leaves PCMC infrastructure (DPDP)
* prompt logging + token accounting for the AI usage dashboard (RFP 5.4.11, 5.4.14)
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import replace
from functools import lru_cache
import uuid

from fastapi import openapi
from fastapi import openapi
from rpds import List

from sarathi.core.config import Settings, get_settings
from sarathi.core.exceptions import AllProvidersFailedError, LLMProviderError
from sarathi.core.logging import get_logger
from sarathi.governance.audit import AuditService
from sarathi.governance.pii import redact_pii
from sarathi.llm.base import ChatMessage, ImagePart, LLMProvider, LLMResponse, ToolSpec
from sarathi.llm.prompts import PromptRegistry, get_prompt_registry
from sarathi.llm.providers.anthropic_provider import AnthropicProvider
from sarathi.llm.providers.azure_openai_provider import AzureOpenAIProvider
from sarathi.llm.providers.gemini_provider import GeminiProvider
from sarathi.llm.providers.openai_provider import OpenAIProvider

log = get_logger(__name__)


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, reset_seconds: float = 60.0):
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def open(self) -> bool:
        if self.opened_at is None:
            return False
        if time.monotonic() - self.opened_at > self.reset_seconds:
            self.opened_at, self.failures = None, 0  # half-open: allow a trial call
            return False
        return True

    def record_success(self) -> None:
        self.failures, self.opened_at = 0, None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()


def build_provider(name: str, settings: Settings) -> LLMProvider | None:
    t = settings.llm_timeout_seconds
    factories = {
        "openai": lambda: OpenAIProvider(settings.openai, t),
        "azure_openai": lambda: AzureOpenAIProvider(settings.azure_openai, t),
        "gemini": lambda: GeminiProvider(settings.gemini, t),
        "anthropic": lambda: AnthropicProvider(settings.anthropic, t),
    }
    if name == "local":
        return None
    if name not in factories:
        raise ValueError(f"Unknown LLM provider '{name}'. Choose from {sorted(factories)} or 'local'.")
    return factories[name]()


class LLMGateway:
    def __init__(
        self,
        settings: Settings | None = None,
        providers: list[LLMProvider] | None = None,
        audit: AuditService | None = None,
        prompts: PromptRegistry | None = None,
    ):
        self.settings = settings or get_settings()
        if providers is None:
            providers = [p for n in self.settings.provider_chain if (p := build_provider(n, self.settings))]
        self.providers = [p for p in providers if p.configured]
        for p in providers:
            if not p.configured:
                log.warning("LLM provider '%s' listed but not configured - skipped", p.name)
        self.audit = audit or AuditService()
        self.prompts = prompts or get_prompt_registry()
        self._breakers = {p.name: CircuitBreaker() for p in self.providers}

    @property
    def enabled(self) -> bool:
        return bool(self.providers)

    # ------------------------------------------------------------------ chat
    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        purpose: str,
        prompt_version: str = "adhoc",
        tools: list[ToolSpec] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        redact: bool = True,
    ) -> LLMResponse:
        if not self.enabled:
            raise AllProvidersFailedError("No LLM provider configured (running in local/deterministic mode)")

        safe_messages = [
            replace(m, content=redact_pii(m.content).text) if redact and m.role in ("user", "tool") else m
            for m in messages
        ]
        prompt_text = "\n".join(f"[{m.role}] {m.content}" for m in safe_messages)
        temperature = self.settings.llm_temperature if temperature is None else temperature
        max_tokens = max_tokens or self.settings.llm_max_output_tokens

        errors: list[str] = []
        for provider in self.providers:
            breaker = self._breakers[provider.name]
            if breaker.open:
                errors.append(f"{provider.name}: circuit open")
                continue
            for attempt in range(self.settings.llm_max_retries + 1):
                started = time.perf_counter()
                try:
                    response = await provider.chat(safe_messages, tools=tools, json_mode=json_mode,
                                                   temperature=temperature, max_tokens=max_tokens)
                except LLMProviderError as exc:
                    latency = int((time.perf_counter() - started) * 1000)
                    self.audit.log_llm_call(provider=provider.name, model=provider.chat_model, purpose=purpose,
                                            prompt_version=prompt_version, prompt=prompt_text, response="",
                                            input_tokens=0, output_tokens=0, latency_ms=latency,
                                            success=False, error=str(exc))
                    errors.append(str(exc))
                    if not exc.retryable or attempt == self.settings.llm_max_retries:
                        breaker.record_failure()
                        break
                    await asyncio.sleep(min(8.0, (2**attempt) * 0.5 + random.random() * 0.3))  # noqa: S311
                    continue
                latency = int((time.perf_counter() - started) * 1000)
                breaker.record_success()
                self.audit.log_llm_call(provider=provider.name, model=response.model or provider.chat_model,
                                        purpose=purpose, prompt_version=prompt_version, prompt=prompt_text,
                                        response=response.text or str([tc.name for tc in response.tool_calls]),
                                        input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                                        latency_ms=latency, success=True)
                log.info("llm call ok", extra={"provider": provider.name, "latency_ms": latency,
                                               "event": purpose})
                return response
        raise AllProvidersFailedError("; ".join(errors) or "all providers unavailable")

    async def run_prompt(
        self,
        prompt_id: str,
        *,
        images: list[ImagePart] | None = None,
        max_tokens: int | None = None,
        **variables: object,
    ) -> LLMResponse:
        tpl = self.prompts.get(prompt_id)
        system, user = tpl.render(**variables)
        messages = [ChatMessage("system", system), ChatMessage("user", user, images=images or [])]
        return await self.chat(messages, purpose=tpl.id, prompt_version=tpl.version, json_mode=tpl.json_output,
                               temperature=tpl.temperature, max_tokens=max_tokens or tpl.max_tokens)

    # ----------------------------------------------------- other modalities
    async def _first_capable(self, method: str, *args):
        errors = []
        for provider in self.providers:
            try:
                return await getattr(provider, method)(*args)
            except NotImplementedError:
                continue
            except LLMProviderError as exc:
                errors.append(str(exc))
        raise AllProvidersFailedError(f"no provider could {method}: {errors}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._first_capable("embed", texts)

    async def transcribe(self, audio: bytes, mime_type: str, language: str | None = None) -> str:
        return await self._first_capable("transcribe", audio, mime_type, language)

    async def synthesize(self, text: str, language: str) -> tuple[bytes, str]:
        return await self._first_capable("synthesize", text, language)


@lru_cache
def get_gateway() -> LLMGateway:
    return LLMGateway()


