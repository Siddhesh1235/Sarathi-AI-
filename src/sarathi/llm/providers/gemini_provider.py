"""Google Gemini provider (generateContent / embedContent REST API)."""

from __future__ import annotations

import base64
import json

import httpx

from sarathi.core.config import GeminiSettings
from sarathi.core.exceptions import LLMProviderError
from sarathi.llm.base import ChatMessage, LLMProvider, LLMResponse, ToolCall
from sarathi.llm.http import http_client, raise_for_status


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, settings: GeminiSettings, timeout: float = 30.0):
        self.s = settings
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.s.api_key)

    @property
    def chat_model(self) -> str:
        return self.s.chat_model

    async def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.s.base_url.rstrip('/')}/{path}"
        try:
            resp = await http_client(self.timeout).post(url, json=payload,
                                                        headers={"x-goog-api-key": self.s.api_key})
        except httpx.HTTPError as exc:
            raise LLMProviderError(self.name, f"transport error: {exc}") from exc
        raise_for_status(self.name, resp)
        return resp.json()

    @staticmethod
    def _contents(messages: list[ChatMessage]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        contents: list[dict] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                try:
                    payload = json.loads(m.content)
                except json.JSONDecodeError:
                    payload = {"result": m.content}
                if not isinstance(payload, dict):
                    payload = {"result": payload}
                contents.append({"role": "user", "parts": [
                    {"functionResponse": {"name": m.name or "tool", "response": payload}}]})
                continue
            parts: list[dict] = []
            if m.content:
                parts.append({"text": m.content})
            for img in m.images:
                parts.append({"inlineData": {"mimeType": img.mime_type,
                                             "data": base64.b64encode(img.data).decode()}})
            for tc in m.tool_calls:
                parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
            contents.append({"role": "model" if m.role == "assistant" else "user", "parts": parts or [{"text": ""}]})
        return system, contents

    async def chat(self, messages, *, tools=None, json_mode=False, temperature=0.2, max_tokens=800):
        system, contents = self._contents(messages)
        payload: dict = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            "safetySettings": [
                {"category": c, "threshold": "BLOCK_MEDIUM_AND_ABOVE"}
                for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                          "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
            ],
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": [
                {"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools]}]
        elif json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        data = await self._post(f"models/{self.chat_model}:generateContent", payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError(self.name, f"no candidates (blocked?): {data.get('promptFeedback')}",
                                   retryable=False)
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        calls = [ToolCall(id=f"call_{i}", name=p["functionCall"]["name"], arguments=p["functionCall"].get("args", {}))
                 for i, p in enumerate(parts) if "functionCall" in p]
        usage = data.get("usageMetadata", {})
        return LLMResponse(text=text, provider=self.name, model=self.chat_model, tool_calls=calls,
                           input_tokens=usage.get("promptTokenCount", 0),
                           output_tokens=usage.get("candidatesTokenCount", 0),
                           finish_reason=candidates[0].get("finishReason", ""))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        model = f"models/{self.s.embedding_model}"
        data = await self._post(f"{model}:batchEmbedContents", {
            "requests": [{"model": model, "content": {"parts": [{"text": t}]}} for t in texts]})
        return [e["values"] for e in data.get("embeddings", [])]

    async def transcribe(self, audio: bytes, mime_type: str, language: str | None = None) -> str:
        hint = f" The speaker most likely uses language code '{language}'." if language else ""
        payload = {"contents": [{"role": "user", "parts": [
            {"text": "Transcribe this voice note verbatim in its original language and script. "
                     "Return only the transcript." + hint},
            {"inlineData": {"mimeType": mime_type.split(';')[0], "data": base64.b64encode(audio).decode()}},
        ]}], "generationConfig": {"temperature": 0.0}}
        data = await self._post(f"models/{self.chat_model}:generateContent", payload)
        parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()
