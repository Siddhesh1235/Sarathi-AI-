"""Composition root: builds and wires every service once (dependency injection).

Swapping a component (e.g. Qdrant for the local vector store, Azure for OpenAI) is a
configuration change handled here - business logic depends only on interfaces.
"""

from __future__ import annotations

from sarathi.agents.agent import SarathiAgent
from sarathi.agents.tools import build_tool_registry
from sarathi.analytics.service import AnalyticsService
from sarathi.channels.whatsapp import WhatsAppClient
from sarathi.conversation.handoff import HandoffService
from sarathi.conversation.models import Media
from sarathi.conversation.orchestrator import Orchestrator
from sarathi.conversation.session import SessionStore
from sarathi.core.config import Settings, get_settings
from sarathi.core.logging import get_logger
from sarathi.gis.service import GISService
from sarathi.governance.audit import AuditService
from sarathi.governance.moderation import ModerationService
from sarathi.grievance.service import GrievanceService
from sarathi.integrations.pcmc import PCMCServices, get_pcmc_services
from sarathi.knowledge.service import KnowledgeBaseService
from sarathi.knowledge.vector_store import LocalVectorStore, QdrantVectorStore, VectorStore
from sarathi.llm.embeddings import Embedder, get_embedder
from sarathi.llm.gateway import LLMGateway
from sarathi.llm.prompts import get_prompt_registry
from sarathi.nlp.intent import IntentClassifier
from sarathi.rag.pipeline import RAGPipeline
from sarathi.translation.service import TranslationService, get_catalog
from sarathi.vision.service import DocumentAIService
from sarathi.voice.service import VoiceService

log = get_logger(__name__)


class Container:
    def __init__(self, settings: Settings | None = None, gateway: LLMGateway | None = None,
                 embedder: Embedder | None = None, vector_store: VectorStore | None = None,
                 integrations: PCMCServices | None = None):
        self.settings = settings or get_settings()
        self.audit = AuditService()
        self.prompts = get_prompt_registry()
        self.gateway = gateway or LLMGateway(self.settings, audit=self.audit, prompts=self.prompts)
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or self._build_vector_store()
        self.catalog = get_catalog()
        self.moderation = ModerationService()
        self.gis = GISService()
        self.integrations = integrations or get_pcmc_services()

        self.kb = KnowledgeBaseService(self.embedder, self.vector_store, self.settings)
        self.rag = RAGPipeline(self.kb, self.gateway, self.settings)
        self.intents = IntentClassifier(self.embedder, self.gateway, min_confidence=self.settings.intent_min_confidence)
        self.grievance = GrievanceService(self.embedder, self.gateway, self.gis, self.integrations, self.settings)
        self.voice = VoiceService(self.gateway)
        self.vision = DocumentAIService(self.gateway)
        self.translator = TranslationService(self.gateway)
        self.analytics = AnalyticsService(self.gis, self.gateway)
        self.handoff = HandoffService(self.gateway)
        self.sessions = SessionStore(self.settings.session_ttl_minutes, self.settings.session_max_turns,
                                     self.settings.default_language)
        self.whatsapp = WhatsAppClient(self.settings.whatsapp)
        self.tools = build_tool_registry(self)
        self.agent = SarathiAgent(self.gateway, self.tools, self.moderation)
        self.orchestrator = Orchestrator(self)

    def _build_vector_store(self) -> VectorStore:
        if self.settings.vector_store == "qdrant":
            return QdrantVectorStore(self.settings.qdrant, getattr(self.embedder, "dim", 0), self.embedder)
        return LocalVectorStore(self.settings.data_dir / "vector_index", self.embedder.id)

    async def media_loader(self, media: Media) -> bytes | None:
        if media.data:
            return media.data
        if media.media_id:
            try:
                return await self.whatsapp.download_media(media.media_id)
            except Exception:
                log.exception("media download failed")
        return None

    async def startup(self) -> None:
        await self.kb.initialize()
        await self.intents.warmup()
        log.info("Sarathi AI ready | llm=%s | embeddings=%s | vector_store=%s | providers=%s",
                 self.gateway.enabled, self.embedder.id, type(self.vector_store).__name__,
                 [p.name for p in self.gateway.providers])
