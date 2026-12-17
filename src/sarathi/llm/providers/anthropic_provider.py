"""Anthropic Claude provider (Messages API) - an 'equivalent enterprise-grade' model option."""

from __future__ import annotations

import base64

import httpx

from sarathi.core.config import AnthropicSettings
from sarathi.core.exceptions import LLMProviderError
from sarathi.llm.base import ChatMessage, LLMProvider, LLMResponse, ToolCall
from sarathi.llm.http import http_client, raise_for_status


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, settings: AnthropicSettings, timeout: float = 30.0):
        self.s = settings
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.s.api_key)

    @property
    def chat_model(self) -> str:
        return self.s.chat_model

    @staticmethod
    def _messages(messages: list[ChatMessage]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        out: list[dict] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)  # consecutive tool results share one user turn
                else:
                    out.append({"role": "user", "content": [block]})
                continue
            blocks: list[dict] = []
            for img in m.images:
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": img.mime_type,
                                                           "data": base64.b64encode(img.data).decode()}})
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
            out.append({"role": "assistant" if m.role == "assistant" else "user",
                        "content": blocks or [{"type": "text", "text": "."}]})
        return system, out

    async def chat(self, messages, *, tools=None, json_mode=False, temperature=0.2, max_tokens=800):
        system, msgs = self._messages(messages)
        if json_mode:
            system = (system + "\n\nRespond with a single valid JSON object only, no prose.").strip()
        payload: dict = {"model": self.chat_model, "max_tokens": max_tokens, "temperature": temperature,
                         "messages": msgs}
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                                for t in tools]
        headers = {"x-api-key": self.s.api_key, "anthropic-version": "2023-06-01"}
        try:
            resp = await http_client(self.timeout).post(f"{self.s.base_url.rstrip('/')}/messages",
                                                        json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMProviderError(self.name, f"transport error: {exc}") from exc
        raise_for_status(self.name, resp)
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        calls = [ToolCall(id=b["id"], name=b["name"], arguments=b.get("input") or {})
                 for b in data.get("content", []) if b.get("type") == "tool_use"]
        usage = data.get("usage", {})
        return LLMResponse(text=text, provider=self.name, model=data.get("model", self.chat_model),
                           tool_calls=calls, input_tokens=usage.get("input_tokens", 0),
                           output_tokens=usage.get("output_tokens", 0),
                           finish_reason=data.get("stop_reason", ""))
