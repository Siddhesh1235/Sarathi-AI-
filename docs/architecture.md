# Solution Architecture — Sarathi AI Engine

## 1. Context

```mermaid
flowchart LR
    C[Citizen<br/>WhatsApp / Web] -->|Meta Cloud API via BSP| WH[Webhook<br/>HMAC verified]
    WH --> ORCH
    W[Web chat UI] --> CHAT[/api/v1/chat/] --> ORCH
    subgraph PCMC["PCMC Data Centre / Cloud"]
      ORCH[Dialog Orchestrator]
      ORCH --> NLP[NLP engine<br/>language · intent · entities · sentiment]
      ORCH --> GOV[AI Governance<br/>moderation · PII · grounding · audit]
      ORCH --> WF[Workflows<br/>grievance · lookups · survey · facility]
      ORCH --> RAG[RAG pipeline] --> KB[(Knowledge base<br/>Postgres)]
      RAG --> VDB[(Vector DB<br/>Qdrant)]
      ORCH --> AG[Tool-calling agent] --> TOOLS[Tool registry]
      TOOLS --> INT[PCMC connectors]
      MCP[MCP server] --> TOOLS
      WF --> GRV[Grievance AI<br/>triage · duplicates · escalation]
      GRV --> GIS[GIS service]
      ORCH --> VOICE[Voice STT/TTS]
      ORCH --> VIS[Document & image AI]
      AN[Analytics & predictive insights] --> DB[(Postgres)]
      GW[LLM Gateway<br/>fail-over · retries · circuit breaker · redaction · logging]
    end
    NLP & RAG & AG & GRV & VOICE & VIS --> GW
    GW -->|PII-redacted HTTPS| LLM[Azure OpenAI / Gemini / OpenAI / Anthropic]
    INT --> SYS[GMS · Property Tax · Water Billing · RTS · Payment Gateway · GIS]
```

## 2. Design principles

1. **Deterministic where it matters, generative where it helps.** Transactional journeys (complaint registration, status, dues, payments) are explicit workflows backed by PCMC systems. The LLM handles language understanding, open questions, summaries and triage. It is never the source of record.
2. **No unverified facts.** Every generated answer passes the grounding checks; numbers must match the sources exactly (see `ai-governance.md`).
3. **Graceful degradation.** With no LLM configured (`SARATHI_LLM_PROVIDERS=local`) the bot keeps working using rules, local embeddings and extractive answers. When a provider fails, the gateway fails over to the next one; a circuit breaker isolates unhealthy providers.
4. **Provider independence.** Every model call goes through one gateway and PCMC-owned prompts. Vendors are adapters behind a single interface.
5. **Configuration over code.** Intents, grievance categories, SLAs, escalation matrix, moderation lexicons, document schemas, prompts, messages and GIS layers are YAML/GeoJSON files. New services and departments can be onboarded without code changes.
6. **Privacy by design (DPDP).** PII is redacted before LLM calls and logging; citizen IDs are keyed hashes; Aadhaar is kept as the last 4 digits only.

## 3. Message pipeline

| Step | Component | Notes |
|---|---|---|
| 1 | Webhook | HMAC signature check, de-duplication on message id, per-sender rate limit, immediate 200 response with background processing |
| 2 | Media normalisation | Voice → STT; image → vision triage (complaints); document → OCR/extraction; location → GIS |
| 3 | Safety | Emergency fast path (helpline numbers + P1 operator ticket), prompt-injection block, abuse handling |
| 4 | Language | Sticky auto-detection (Marathi, Hindi, English; Devanagari or romanised); an explicit citizen choice wins |
| 5 | Context | Active workflow → slot filling; otherwise entities + hybrid intent |
| 6 | Routing | Workflows, RAG, or the tool-calling agent |
| 7 | Post-processing | Output moderation, frustration-based handoff offer, citations footer |
| 8 | Audit | Redacted inbound/outbound turns, intent, sources, grounding score; LLM call log |

## 4. Code layout

```
src/sarathi/
├── core/           config, structured logging, security (RBAC), exceptions
├── db/             SQLAlchemy models and sessions (SQLite dev / PostgreSQL prod)
├── llm/            gateway, prompt registry, embeddings, vendor providers
├── nlp/            text utils, language, intent, entities, sentiment
├── knowledge/      chunking, BM25, vector stores, KB service (lifecycle and export)
├── rag/            retrieval-augmented generation pipeline
├── governance/     PII redaction, moderation, grounding (hallucination control), audit
├── agents/         tool registry (shared with MCP) and tool-calling agent
├── mcp/            Model Context Protocol server
├── conversation/   orchestrator, sessions, workflows UI, human handoff
├── grievance/      triage, duplicates, routing, escalation
├── gis/            ward mapping, routing, nearest facility, heatmaps, hotspots
├── voice/          speech-to-text / text-to-speech
├── vision/         OCR, document extraction and verification, complaint images
├── translation/    message catalogue and LLM translation
├── analytics/      dashboards, forecasting, SLA risk, surveys/NPS, recommendations
├── integrations/   PCMC system connectors (HTTP and sandbox)
├── channels/       WhatsApp Cloud API (parse, format, send, media)
├── api/            FastAPI routes
├── container.py    composition root (dependency injection)
└── main.py         app factory
config/   prompts · taxonomy · policies · i18n      (PCMC-owned configuration)
data/     knowledge_base seed · gis layers
evaluation/datasets   golden sets for quality gates
scripts/  evaluate.py · ingest_kb.py
tests/    unit · integration (97 tests)
docs/     architecture · RFP traceability · AI governance · data ownership · operations
```

## 5. Deployment

- **Containers:** `sarathi-api` (stateless FastAPI), `postgres`, `qdrant`. See `docker-compose.yml`.
- **Scaling:** the API is stateless apart from the conversation session store. That store is in-memory per process, so run **one worker per instance** with sticky routing by sender, or put a shared Redis store behind the `SessionStore` interface before scaling out horizontally.
- **DR:** Postgres streaming replica plus a Qdrant snapshot to the DR site. The vector index can always be rebuilt from the KB tables (`/api/v1/admin/kb/reindex`).
- **Scheduled jobs:** `POST /api/v1/ai/grievance/escalation-sweep` every 15 minutes (cron or Kubernetes CronJob); `scripts/evaluate.py` in CI on every prompt, KB or model change.
