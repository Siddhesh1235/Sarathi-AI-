# RFP Traceability Matrix — AI Scope

**RFP:** PCMC WhatsApp-based AI Sarathi (Technical, 03.12.26), Section 5 – Scope of Work
**Scope of this codebase:** the AI engine and its APIs. Every AI-related clause is listed below with where it is implemented and how it is verified.

Status legend: **Done** = implemented and covered by automated tests · **Done (config)** = implemented, needs PCMC data or credentials before go-live · **Interface** = connector/API implemented, final contract to be agreed in the SRS.

## 5.4.2 A — AI components

| RFP item | Implementation | Verification | Status |
|---|---|---|---|
| AI chatbot engine | `conversation/orchestrator.py` — the pipeline every message goes through | `tests/integration/test_conversations.py` | Done |
| NLP engine | `nlp/` — text, language, intent, entities, sentiment | `tests/unit/test_nlp.py`, `test_intent.py` | Done |
| Machine learning services | Embeddings (`llm/embeddings.py`), semantic intent classifier, forecasting (`analytics/forecasting.py`), similarity-based duplicate detection | unit + integration tests | Done |
| Prompt orchestration layer | `llm/prompts.py` (versioned YAML prompt library in `config/prompts/`) + `llm/gateway.py` | `test_llm_gateway.py::test_run_prompt_*` | Done |
| Agent framework | `agents/tools.py` (tool registry), `agents/agent.py` (tool-calling agent with grounding) | `test_ai_services.py::test_agent_*` | Done |
| MCP server architecture | `mcp/server.py` — read-only, non-personal tools over stdio (MCP SDK 2.x) | stdio client smoke test; `test_mcp_exposes_only_read_only_tools` | Done |
| Knowledge base engine | `knowledge/service.py` — draft → approved → archived lifecycle, versioning | `test_kb_lifecycle_edit_requires_reapproval` | Done |
| RAG framework | `rag/pipeline.py` — query rewrite, hybrid retrieval, grounded generation, verification, extractive fallback | `test_rag_*`, `scripts/evaluate.py` | Done |
| Vector database | `knowledge/vector_store.py` — local persistent store + self-hosted **Qdrant** adapter | KB tests | Done |

## 5.4.2 B — AI functions

| RFP item | Implementation | Status |
|---|---|---|
| Intent detection | Three layers: rules → embeddings → LLM (`nlp/intent.py`); taxonomy in `config/taxonomy/intents.yaml` | Done |
| Entity extraction | Exact-match patterns for IDs, plus LLM extraction for free text (`nlp/entities.py`, prompt `entity_extraction`) | Done |
| Context-aware conversations | `conversation/session.py` (turn memory, slots, workflows), `query_rewrite` prompt | Done |
| FAQ automation | RAG over the approved FAQ/KB; extractive answers when no LLM is configured | Done |
| Service discovery | Interactive menu, intent routing, `search_knowledge_base` tool | Done |
| Response generation | `rag_answer` + `sarathi_agent` prompts; human-reviewed i18n catalogue for system messages | Done |
| Sentiment analysis | `nlp/sentiment.py` (multilingual, clause-aware negation) + `sentiment_analysis` prompt | Done |
| Content moderation | `governance/moderation.py` (input and output) + `moderation_judge` prompt | Done |
| Duplicate complaint identification | `GrievanceService.find_duplicates` — semantic similarity + geo radius + time window; links reports and raises master priority | Done |
| AI-generated summaries | `grievance_triage` / `grievance_summary` / `conversation_summary` prompts | Done |
| Recommendation engine | `AnalyticsService.recommend_next` (intent co-occurrence, popularity fallback) | Done |
| Predictive insights | Complaint-volume forecast (Holt + weekly seasonality), SLA-breach risk ranking, hotspots | Done |
| OpenAI / Azure OpenAI / Gemini or equivalent | `llm/providers/` — OpenAI, Azure OpenAI, Gemini, Anthropic; fail-over chain set by `SARATHI_LLM_PROVIDERS` | Done (config) |

## 5.4.3 C — Citizen journeys (AI parts)

| Item | Implementation | Status |
|---|---|---|
| Menu navigation, interactive buttons | `conversation/ui.py`, `channels/whatsapp.py` (WhatsApp limits enforced) | Done |
| Forms and workflows | Slot-filling workflows: grievance, lookups, survey, facility | Done |
| Human handoff / live operator routing | `conversation/handoff.py` — AI summary for the operator, priority queue, governance API | Done |
| Multilingual conversations | Sticky auto-detection; citizen can override; Marathi/English/Hindi catalogue | Done |
| Webhook configuration | `api/routes/whatsapp.py` — verify token, HMAC signature check, de-duplication, rate limit | Done (config) |

## 5.4.4 – 5.4.7 Service modules

| Clause | Implementation | Status |
|---|---|---|
| 5.4.4 A Information services, facility locations, eligibility, RTS/RTI | RAG + `find_facilities` (GIS) + KB seed content | Done (content needs PCMC approval) |
| 5.4.4 B Application tracking (birth, death, marriage, property, trade, hoarding, hawker, future services) | `track_application` tool, lookup workflow, `integrations/pcmc.py` | Interface |
| 5.4.4 C Office information | `get_office_info` tool, `data/gis/offices.yaml` | Done (data to verify) |
| 5.4.5 A Text / voice / image / video / geo-location complaints | Orchestrator media handling + voice + vision | Done |
| 5.4.5 B Categorisation, prioritisation, department mapping, routing, escalation | `grievance/service.py` + `config/taxonomy/grievance_categories.yaml` | Done |
| 5.4.5 C Acknowledgement, status, updates, closure, feedback | Registration message, status lookup, GMS status webhook, automatic post-resolution survey | Done |
| 5.4.6 Payment information, secure links, status, receipts | Dues lookup → time-limited link → payment status tools | Interface |
| 5.4.7 A/B Surveys (multi-language, ward-wise, NPS/CSAT, post-grievance) | Survey workflow + `SurveyResponse` + post-grievance trigger | Done |
| 5.4.7 C Survey analytics (NPS, sentiment, ward and department insights, trends) | `AnalyticsService.survey_analytics`, `survey_ai_insights` | Done |

## 5.4.8 Knowledge base and ownership

| Item | Implementation | Status |
|---|---|---|
| FAQ / service / policy / circular / help repositories | `doc_type` field; admin API; `scripts/ingest_kb.py` bulk ingestion (md/txt/yaml/pdf) | Done |
| Continuous updates | Edit → draft → approve; incremental re-index | Done |
| **Prompt library ownership** | `config/prompts/*.yaml` (owner: PCMC, versioned) — see `docs/data-ownership.md` | Done |
| **Embeddings ownership** | Stored in PCMC-hosted vector DB; `GET /api/v1/admin/kb/export` | Done |
| **Vector DB ownership** | Self-hosted Qdrant or local store on PCMC infrastructure | Done |
| **Training datasets ownership** | `evaluation/datasets/`, taxonomy files, audit tables — all PCMC property | Done |

## 5.4.9 – 5.4.12

| Clause | Implementation | Status |
|---|---|---|
| 5.4.9 Marathi, English, more Indian languages | Detection, catalogue and prompts are language-parameterised; adding a language = catalogue entries | Done |
| 5.4.9 Speech-to-text, voice notes, text-to-speech | `voice/service.py` (Whisper / Gemini audio; OpenAI TTS), audio replies supported by the WhatsApp client | Done (config) |
| 5.4.9 Auto language detection, real-time translation | `nlp/language.py`, `translation/service.py` (cached, keeps IDs and numbers unchanged) | Done |
| 5.4.10 OCR, document reading, image understanding, extraction | `vision/service.py` — schema-driven LLM vision, Tesseract fallback, PDF text | Done |
| 5.4.10 Application document verification support | `DocumentAIService.verify` (fuzzy field matching; advisory only) | Done |
| 5.4.11 Hallucination control | `governance/grounding.py` + LLM fact-check + numeric grounding in the agent | Done |
| 5.4.11 Human escalation | Explicit request, frustration detection, emergency fast path, P1 complaints | Done |
| 5.4.11 Prompt logging, AI response audit trail | `LLMCallLog`, `Message` tables (PII-redacted); `/api/v1/governance/llm-calls` | Done |
| 5.4.11 Content moderation, safety controls | Input/output moderation, prompt-injection guard, emergency contacts | Done |
| 5.4.12 Location capture, geo-tagged complaints, ward/zone mapping, location-based routing | `gis/service.py` (GeoJSON layer) | Done (official layer needed) |
| 5.4.12 Heat maps, GIS analytics, asset mapping | `heatmap`, `hotspots`, facility registry | Done |

## 5.4.13 – 5.4.15, 5.3, 5.5

| Clause | Implementation | Status |
|---|---|---|
| 5.4.13 Integration with GMS, property tax, water billing, payment gateway | `integrations/pcmc.py` — HTTP adapters plus sandbox; sandbox is refused in production | Interface |
| 5.4.14 AI usage, grievance, survey, interaction dashboards; SLA monitoring; KPIs | `/api/v1/analytics/*` data APIs | Done (APIs) |
| 5.4.14 C RBAC, template/workflow configuration | API-key roles (`core/security.py`); YAML-driven taxonomy, prompts and messages | Done |
| 5.4.15 DPDP / IT Act: encryption, access control, audit logs | PII redaction before LLM calls and storage, Aadhaar last-4 only, hashed citizen IDs, RBAC, security headers, webhook HMAC | Done |
| 5.3 Continuous optimisation of AI responses | `scripts/evaluate.py` quality gates + golden datasets + prompt versioning | Done |
| 5.4.19 Expose all APIs to PCMC | OpenAPI at `/docs`; `/api/v1/ai/*` AI services | Done |
| 5.5.1.3 Application hosted in PCMC DC/Cloud; LLM consumed via secure APIs | `docker-compose.yml` (API + Postgres + Qdrant); only redacted LLM calls go outside | Done |

## Outside this codebase (non-AI parts of the RFP)

These items are part of the overall RFP but are not part of this AI engine. They use the APIs above:

- Web front-ends: the responsive citizen web UI, admin portal UI, operator console UI and dashboard visualisations. The back-end APIs for all of them are implemented here.
- WhatsApp BSP onboarding, number provisioning, template approvals (commercial and operational).
- CERT-In audit, VAPT, DC/DR provisioning, training delivery, onsite team.
