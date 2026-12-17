"""Azure OpenAI provider - same wire format as OpenAI, deployment-scoped URLs."""

from __future__ import annotations

from sarathi.core.config import AzureOpenAISettings, OpenAISettings
from sarathi.llm.providers.openai_provider import OpenAIProvider


class AzureOpenAIProvider(OpenAIProvider):
    name = "azure_openai"

    def __init__(self, settings: AzureOpenAISettings, timeout: float = 30.0):
        super().__init__(OpenAISettings(api_key=settings.api_key), timeout)
        self.az = settings

    @property
    def configured(self) -> bool:
        return bool(self.az.endpoint and self.az.api_key and self.az.chat_deployment)

    @property
    def chat_model(self) -> str:
        return self.az.chat_deployment

    def _headers(self) -> dict[str, str]:
        return {"api-key": self.az.api_key}

    def _url(self, path: str, deployment: str | None = None) -> str:
        name = self.az.embedding_deployment if deployment == "embedding" else self.az.chat_deployment
        return (f"{self.az.endpoint.rstrip('/')}/openai/deployments/{name}/{path}"
                f"?api-version={self.az.api_version}")

    async def transcribe(self, audio, mime_type, language=None):
        raise NotImplementedError("Configure Azure AI Speech or OpenAI for STT")

    async def synthesize(self, text, language):
        raise NotImplementedError("Configure Azure AI Speech or OpenAI for TTS")
