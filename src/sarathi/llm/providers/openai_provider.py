"""OpenAI provider (Chat Completions, Embeddings, Whisper STT, TTS) over REST."""

from __future__ import annotations

import base64
import json

import httpx

from sarathi.core.config import OpenAISettings
from sarathi.core.exceptions import LLMProviderError
from sarathi.llm.base import ChatMessage, LLMProvider, LLMResponse, ToolCall, ToolSpec
from sarathi.llm.http import http_client, raise_for_status

_TTS_VOICE = {"mr": "nova", "hi": "nova", "en": "alloy"}


def to_openai_messages(messages: list[ChatMessage]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            continue
        item: dict = {"role": m.role}
        if m.images:
            parts: list[dict] = [{"type": "text", "text": m.content}]
            for img in m.images:
                b64 = base64.b64encode(img.data).decode()
                parts.append({"type": "image_url", "image_url": {"url": f"data:{img.mime_type};base64,{b64}"}})
            item["content"] = parts
        else:
            item["content"] = m.content
        if m.tool_calls:
            item["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)}}
                for tc in m.tool_calls
            ]
        out.append(item)
    return out


def parse_openai_response(provider: str, data: dict) -> LLMResponse:
    try:
        choice = data["choices"][0]
    except (KeyError, IndexError) as exc:
        raise LLMProviderError(provider, f"malformed response: {data}") from exc
    msg = choice.get("message", {})
    calls = []
    for tc in msg.get("tool_calls") or []:
        try:
            args = json.loads(tc["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        calls.append(ToolCall(id=tc["id"], name=tc["function"]["name"], arguments=args))
    usage = data.get("usage", {})
    return LLMResponse(
        text=msg.get("content") or "",
        provider=provider,
        model=data.get("model", ""),
        tool_calls=calls,
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        finish_reason=choice.get("finish_reason", ""),
    )


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, settings: OpenAISettings, timeout: float = 30.0):
        self.s = settings
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.s.api_key)

    @property
    def chat_model(self) -> str:
        return self.s.chat_model

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.s.api_key}"}

    def _url(self, path: str, deployment: str | None = None) -> str:
        return f"{self.s.base_url.rstrip('/')}/{path}"

    async def _post(self, path: str, payload: dict, deployment: str | None = None) -> dict:
        try:
            resp = await http_client(self.timeout).post(self._url(path, deployment), json=payload,
                                                        headers=self._headers())
        except httpx.HTTPError as exc:
            raise LLMProviderError(self.name, f"transport error: {exc}") from exc
        raise_for_status(self.name, resp)
        return resp.json()

    async def chat(self, messages, *, tools=None, json_mode=False, temperature=0.2, max_tokens=800):
        payload: dict = {
            "model": self.chat_model,
            "messages": to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [_tool(t) for t in tools]
        if json_mode and not tools:
            payload["response_format"] = {"type": "json_object"}
        data = await self._post("chat/completions", payload, deployment="chat")
        return parse_openai_response(self.name, data)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        data = await self._post("embeddings", {"model": self.s.embedding_model, "input": texts},
                                deployment="embedding")
        return [row["embedding"] for row in sorted(data["data"], key=lambda r: r["index"])]

    async def transcribe(self, audio: bytes, mime_type: str, language: str | None = None) -> str:
        ext = {"audio/ogg": "ogg", "audio/mpeg": "mp3", "audio/mp4": "m4a", "audio/wav": "wav"}.get(
            mime_type.split(";")[0], "ogg")
        files = {"file": (f"voice.{ext}", audio, mime_type)}
        form = {"model": self.s.stt_model}
        if language:
            form["language"] = language
        try:
            resp = await http_client(self.timeout).post(self._url("audio/transcriptions"), data=form,
                                                        files=files, headers=self._headers())
        except httpx.HTTPError as exc:
            raise LLMProviderError(self.name, f"transport error: {exc}") from exc
        raise_for_status(self.name, resp)
        return resp.json().get("text", "")

    async def synthesize(self, text: str, language: str) -> tuple[bytes, str]:
        payload = {"model": self.s.tts_model, "input": text, "voice": _TTS_VOICE.get(language, "alloy"),
                   "response_format": "opus"}
        try:
            resp = await http_client(self.timeout).post(self._url("audio/speech"), json=payload,
                                                        headers=self._headers())
        except httpx.HTTPError as exc:
            raise LLMProviderError(self.name, f"transport error: {exc}") from exc
        raise_for_status(self.name, resp)
        return resp.content, "audio/ogg"


def _tool(t: ToolSpec) -> dict:
    return {"type": "function", "function": {"name": t.name, "description": t.description,
                                             "parameters": t.parameters}}
