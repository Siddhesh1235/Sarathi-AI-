"""Centralised, typed configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config"


class OpenAISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPENAI_", env_file=".env", extra="ignore")
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    stt_model: str = "whisper-1"
    tts_model: str = "tts-1"


class AzureOpenAISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AZURE_OPENAI_", env_file=".env", extra="ignore")
    endpoint: str = ""
    api_key: str = ""
    api_version: str = "2024-10-21"
    chat_deployment: str = ""
    embedding_deployment: str = ""


class GeminiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GEMINI_", env_file=".env", extra="ignore")
    api_key: str = ""
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    chat_model: str = "gemini-2.5-flash"
    embedding_model: str = "text-embedding-004"


class AnthropicSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ANTHROPIC_", env_file=".env", extra="ignore")
    api_key: str = ""
    base_url: str = "https://api.anthropic.com/v1"
    chat_model: str = "claude-sonnet-5-5"


class WhatsAppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WHATSAPP_", env_file=".env", extra="ignore")
    api_base: str = "https://graph.facebook.com/v21.0"
    phone_number_id: str = ""
    access_token: str = ""
    app_secret: str = ""
    verify_token: str = "change-me-verify-token"  # noqa: S105 - placeholder, must be overridden via env


class QdrantSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QDRANT_", env_file=".env", extra="ignore")
    url: str = "http://localhost:6333"
    api_key: str = ""
    collection: str = "sarathi_kb"


class IntegrationSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PCMC_", env_file=".env", extra="ignore")
    grievance_api_base: str = ""
    property_tax_api_base: str = ""
    water_billing_api_base: str = ""
    rts_api_base: str = ""
    payment_gateway_base: str = ""
    integration_api_key: str = ""


class Settings(BaseSettings):
    """Top-level application settings (prefix ``SARATHI_``)."""

    model_config = SettingsConfigDict(env_prefix="SARATHI_", env_file=".env", extra="ignore")

    env: str = "development"
    log_level: str = "INFO"
    data_dir: Path = PROJECT_ROOT / "var"
    database_url: str = ""
    default_language: str = "mr"
    supported_languages: list[str] = Field(default_factory=lambda: ["mr", "en", "hi"])

    admin_api_keys: str = "change-me-admin:admin"
    # HMAC key for pseudonymous citizen references. Rotate only with a re-keying migration.
    citizen_hash_secret: str = "dev-only-citizen-hash-secret"  # noqa: S105 - must be overridden in production

    llm_providers: str = "local"
    embedding_provider: str = "local"
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    llm_max_output_tokens: int = 800

    vector_store: str = "local"
    kb_serve_unapproved: bool = True
    # Passages sent to the LLM. Each passage is paid for twice (answer + grounding judge), so keep
    # it small; re-check hit@k with scripts/evaluate.py when the knowledge base grows.
    rag_top_k: int = 3
    # Minimum calibrated relevance for a passage to be used. Tune per embedding model with
    # scripts/evaluate.py (local hash embeddings: noise floor ~0.23, relevant >= 0.35).
    rag_min_relevance: float = 0.3

    grounding_min_score: float = 0.35
    intent_min_confidence: float = 0.55
    duplicate_similarity: float = 0.82
    duplicate_radius_meters: float = 250.0
    duplicate_window_hours: int = 72

    session_ttl_minutes: int = 30
    session_max_turns: int = 12

    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    azure_openai: AzureOpenAISettings = Field(default_factory=AzureOpenAISettings)
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    whatsapp: WhatsAppSettings = Field(default_factory=WhatsAppSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    integrations: IntegrationSettings = Field(default_factory=IntegrationSettings)

    @field_validator("data_dir")
    @classmethod
    def _ensure_data_dir(cls, value: Path) -> Path:
        value = Path(value)
        if not value.is_absolute():
            value = PROJECT_ROOT / value
        value.mkdir(parents=True, exist_ok=True)
        return value

    # ---- derived helpers -------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.env.lower() == "production"

    @property
    def provider_chain(self) -> list[str]:
        return [p.strip().lower() for p in self.llm_providers.split(",") if p.strip()]

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.data_dir / 'sarathi.sqlite3').as_posix()}"

    @property
    def api_key_roles(self) -> dict[str, str]:
        pairs: dict[str, str] = {}
        for item in self.admin_api_keys.split(","):
            if ":" in item:
                key, role = item.split(":", 1)
                pairs[key.strip()] = role.strip()
        return pairs

    def validate_for_production(self) -> list[str]:
        """Fail-fast checks so an insecure configuration can never go live."""
        problems = []
        if not self.is_production:
            return problems
        if self.citizen_hash_secret.startswith("dev-only") or len(self.citizen_hash_secret) < 32:
            problems.append("SARATHI_CITIZEN_HASH_SECRET must be a random secret of >= 32 chars")
        if "change-me" in self.admin_api_keys:
            problems.append("SARATHI_ADMIN_API_KEYS still contains placeholder keys")
        if not self.whatsapp.app_secret:
            problems.append("WHATSAPP_APP_SECRET is required (webhook signature verification)")
        if self.whatsapp.verify_token.startswith("change-me"):
            problems.append("WHATSAPP_VERIFY_TOKEN still has the placeholder value")
        if self.kb_serve_unapproved:
            problems.append("SARATHI_KB_SERVE_UNAPPROVED must be false in production")
        return problems

    @property
    def serve_unapproved_kb(self) -> bool:
        # Hard rule: production never serves unapproved content (AI governance).
        return self.kb_serve_unapproved and not self.is_production


@lru_cache
def get_settings() -> Settings:
    return Settings()
