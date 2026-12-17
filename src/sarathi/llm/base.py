"""Provider-neutral data contracts for chat, tools, embeddings, speech and vision."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ImagePart:
    data: bytes
    mime_type: str = "image/jpeg"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatMessage:
    role: str  # system | user | assistant | tool
    content: str = ""
    images: list[ImagePart] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant -> tools
    tool_call_id: str | None = None  # tool -> assistant
    name: str | None = None  # tool name for role=tool


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = ""

    def json(self) -> dict[str, Any]:
        return parse_json_loose(self.text)


def parse_json_loose(text: str) -> dict[str, Any]:
    """Parse JSON from model output, tolerating ```json fences and leading prose."""
    if not text:
        return {}
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else {"value": value}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
    return {}


class LLMProvider(ABC):
    """A concrete model vendor. Optional capabilities raise ``NotImplementedError``."""

    name: str = "base"

    @property
    @abstractmethod
    def configured(self) -> bool: ...

    @property
    @abstractmethod
    def chat_model(self) -> str: ...

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: list[ToolSpec] | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> LLMResponse: ...

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError(f"{self.name} does not provide embeddings")

    async def transcribe(self, audio: bytes, mime_type: str, language: str | None = None) -> str:
        raise NotImplementedError(f"{self.name} does not provide speech-to-text")

    async def synthesize(self, text: str, language: str) -> tuple[bytes, str]:
        raise NotImplementedError(f"{self.name} does not provide text-to-speech")
