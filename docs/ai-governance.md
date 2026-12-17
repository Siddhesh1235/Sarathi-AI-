# AI Governance Framework (RFP 5.4.11)

Sarathi AI answers citizens on behalf of a government body. A wrong fee, deadline or phone number does real harm, so the system is built so that **unverified AI output never reaches a citizen**.

## 1. Hallucination control

| Layer | Mechanism | Code |
|---|---|---|
| Source restriction | Answers use only **approved** KB passages (production never serves draft or sample content) | `KnowledgeBaseService._servable_statuses` |
| Relevance gate | Passages below `SARATHI_RAG_MIN_RELEVANCE` are discarded; if none remain → "no verified information" plus an offer of a human operator | `RAGPipeline.retrieve` |
| Grounded prompting | `rag_answer` prompt: sources only, inline citations, `NO_ANSWER` when not covered | `config/prompts/conversation.yaml` |
| Lexical grounding | Each answer sentence must be supported by a source passage | `governance/grounding.py` |
| Numeric fact-check | Every number in an answer (fee, date, phone) must appear exactly in the sources or tool results | `grounding.py`, `agents/agent.py` |
| LLM fact-check | `grounding_judge` prompt can veto an answer | `RAGPipeline._generate` |
| Safe fallback | When an answer is withheld, the citizen gets verbatim (extractive) KB text or a handoff | `RAGPipeline._extractive` |
| Deterministic transactions | Status, dues and registrations come from PCMC systems through tools, never from the model | `agents/tools.py` |

## 2. Content moderation and safety

- **Input:** multilingual lexicons (abuse → warn; hate/sexual → block), prompt-injection patterns → block, and self-harm or emergency → immediate emergency numbers (112/101/108/100/14416) plus a P1 human ticket. Civic frustration is explicitly *allowed*.
- **Output:** generated text is screened for unsafe language and prompt leakage before sending.
- **Provider safety:** Gemini safety settings are set to `BLOCK_MEDIUM_AND_ABOVE`; system prompts forbid OTP/password collection, political opinions and legal advice.
- Lexicons live in `config/policies/moderation.yaml` and are maintained by the PCMC AI Governance Cell.

## 3. Human escalation

The system escalates to a human operator when:

1. the citizen asks ("operator", "अधिकाऱ्याशी बोलायचे आहे", or the button);
2. two consecutive negative-sentiment messages occur (the citizen is offered a handoff);
3. an emergency or self-harm signal is detected (automatic P1);
4. a grievance is triaged as P1 (life safety);
5. the agent decides via the `request_human_agent` tool.

Operators receive an **AI-generated summary**, so the citizen does not repeat themselves.

## 4. Prompt logging and AI audit trail

- `llm_call_logs`: provider, model, prompt id and version, redacted prompt and response, tokens, latency, success or error, correlation id.
- `messages`: every inbound and outbound turn with intent, confidence, handler, sources (citations), grounding score and moderation flags.
- Raw phone numbers are never stored in AI tables. Citizens are identified by a keyed HMAC-SHA256 reference (`SARATHI_CITIZEN_HASH_SECRET`), which cannot be brute-forced back to a phone number without the PCMC-held key.
- Production start-up refuses insecure configuration: placeholder keys, a missing webhook secret, or unapproved KB content being served (`Settings.validate_for_production`).
- Query through `GET /api/v1/governance/llm-calls` (role `auditor`/`admin`).

## 5. Privacy (DPDP Act 2023)

- Personal data is redacted **before** any external LLM call and before logging.
- Aadhaar numbers are detected with Verhoeff validation and masked to the last 4 digits, as UIDAI guidelines require.
- Document AI stores only the fields that are needed; `aadhaar_last4` only.
- Data stays in PCMC infrastructure; see `docs/data-ownership.md`.

## 6. Change control

| Change | Who approves | Gate |
|---|---|---|
| KB document | Department head (`kb:approve`) | Edits reset status to draft |
| Prompt | AI Governance Cell | Bump `version`; run `scripts/evaluate.py` (must PASS) |
| Taxonomy or thresholds | AI Governance Cell | `scripts/evaluate.py` + regression tests |
| LLM provider or model | IT Dept + Governance Cell | Evaluation run on the new provider; contract confirms no training on PCMC data |

## 7. Tunable thresholds

| Setting | Default | Meaning |
|---|---|---|
| `SARATHI_RAG_MIN_RELEVANCE` | 0.30 | Minimum passage relevance (re-tune per embedding model) |
| `SARATHI_GROUNDING_MIN_SCORE` | 0.35 | Minimum lexical support of an answer |
| `SARATHI_INTENT_MIN_CONFIDENCE` | 0.55 | Below this, the LLM intent classifier is consulted |
| `SARATHI_DUPLICATE_SIMILARITY` | 0.82 | Semantic threshold for duplicate complaints |
| `SARATHI_DUPLICATE_RADIUS_METERS` | 250 | Geo radius for duplicates |
| `SARATHI_DUPLICATE_WINDOW_HOURS` | 72 | Time window for duplicates |
