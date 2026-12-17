# Operations Runbook

## Local development

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,mcp]"
copy .env.example .env            # defaults run fully offline (local AI mode, sandbox integrations)
.\.venv\Scripts\python.exe -m uvicorn sarathi.main:create_app --factory --reload
# OpenAPI docs: http://127.0.0.1:8000/docs
```

Quality checks:

```powershell
.\.venv\Scripts\python.exe -m pytest              # 97 tests
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe scripts\evaluate.py    # AI quality gates (exit code 1 on FAIL)
```

## Enabling an LLM provider

Set the chain in `.env`; the first entry is primary and the rest are fail-over:

```
SARATHI_LLM_PROVIDERS=azure_openai,gemini
SARATHI_EMBEDDING_PROVIDER=azure_openai
AZURE_OPENAI_ENDPOINT=...   AZURE_OPENAI_API_KEY=...   AZURE_OPENAI_CHAT_DEPLOYMENT=...
GEMINI_API_KEY=...
```

After changing the **embedding** provider:

1. `POST /api/v1/admin/kb/reindex` (also happens automatically when the index's `embedder_id` differs).
2. Run `scripts/evaluate.py` and re-tune `SARATHI_RAG_MIN_RELEVANCE` until the quality gates pass.

## Going live — checklist

| # | Item | Owner |
|---|---|---|
| 1 | Generate `SARATHI_CITIZEN_HASH_SECRET`, admin API keys, `WHATSAPP_VERIFY_TOKEN`; set `WHATSAPP_APP_SECRET` | IT |
| 2 | `SARATHI_ENV=production`, `SARATHI_KB_SERVE_UNAPPROVED=false` (start-up refuses otherwise) | IT |
| 3 | Configure PCMC connectors (`PCMC_*_API_BASE`); agree endpoint contracts in SRS (`integrations/pcmc.py`) | IT + system owners |
| 4 | Replace `data/gis/wards.geojson` with the official PCMC ward layer (same property names) | GIS cell |
| 5 | Verify `data/gis/facilities.yaml` and `offices.yaml` (addresses, timings, contacts) | GAD |
| 6 | Department review and **approval** of every KB document; confirm SLA hours and escalation roles in `grievance_categories.yaml` against the Citizen Charter / RTS notifications | Departments |
| 7 | Confirm identifier formats (application, property, connection numbers) in `nlp/entities.py` | IT |
| 8 | WhatsApp BSP onboarding, number verification, message templates (utility/authentication) | Vendor + PCMC |
| 9 | Run `scripts/evaluate.py` with real UAT utterances added to `evaluation/datasets/` | Vendor |
| 10 | CERT-In empanelled security audit / VAPT | PCMC |

## Day-2 operations

| Task | How |
|---|---|
| Add or edit KB content | `POST /api/v1/admin/kb/documents` → `.../approve`; bulk: `python scripts/ingest_kb.py <folder> --doc-type circular --department "..."` |
| Add a new service/intent | Add it to `config/taxonomy/intents.yaml` (keywords + examples), add golden rows, run the evaluation |
| Add a grievance category | `config/taxonomy/grievance_categories.yaml` (department, SLA, keywords) |
| Change a prompt | Edit the YAML, bump `version`, run the evaluation, `POST /api/v1/governance/prompts/reload` |
| Operator queue | `GET /api/v1/governance/handoffs`, `PATCH /api/v1/governance/handoffs/{id}` |
| Audit AI behaviour | `GET /api/v1/governance/llm-calls?purpose=rag_answer` |
| AI usage / cost | `GET /api/v1/analytics/ai-usage` (tokens and calls by provider and purpose) |
| MCP for internal AI clients | `python -m sarathi.mcp.server` (stdio; read-only tools only) |

## Roles (`SARATHI_ADMIN_API_KEYS`)

| Role | Permissions |
|---|---|
| `admin` | everything |
| `kb_editor` | read/write KB (cannot approve) |
| `analyst` | dashboards, KB read |
| `operator` | handoff queue, AI services |
| `auditor` | prompt logs, prompts, dashboards |
