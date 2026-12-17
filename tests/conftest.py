"""Test fixtures: isolated data dir + DB per test session module, deterministic (no network)."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import deque

import pytest

_TMP = tempfile.mkdtemp(prefix="sarathi-test-")
os.environ.update({
    "SARATHI_DATA_DIR": _TMP,
    "SARATHI_ENV": "test",
    "SARATHI_LLM_PROVIDERS": "local",
    "SARATHI_EMBEDDING_PROVIDER": "local",
    "SARATHI_VECTOR_STORE": "local",
    "SARATHI_ADMIN_API_KEYS": "admin-key:admin,op-key:operator,analyst-key:analyst",
    "WHATSAPP_APP_SECRET": "",
    "WHATSAPP_ACCESS_TOKEN": "",
})

from sarathi.llm.base import LLMProvider, LLMResponse  # noqa: E402


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP, ignore_errors=True)


class ScriptedProvider(LLMProvider):
    """Fake LLM: returns queued responses (or raises queued exceptions) and records calls."""

    def __init__(self, name: str = "scripted", responses=None):
        self.name = name
        self.queue = deque(responses or [])
        self.calls: list = []

    @property
    def configured(self) -> bool:
        return True

    @property
    def chat_model(self) -> str:
        return f"{self.name}-model"

    async def chat(self, messages, *, tools=None, json_mode=False, temperature=0.2, max_tokens=800):
        self.calls.append({"messages": messages, "tools": tools, "json_mode": json_mode, "max_tokens": max_tokens})
        item = self.queue.popleft() if self.queue else LLMResponse(text="{}", provider=self.name, model="m")
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return LLMResponse(text=item, provider=self.name, model="m", input_tokens=10, output_tokens=5)
        return item


@pytest.fixture(scope="session")
def container():
    """One fully wired container (local AI mode) shared by integration tests."""
    import asyncio

    from sarathi.container import Container

    c = Container()
    asyncio.run(c.startup())
    return c
