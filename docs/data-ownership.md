# AI Data and Asset Ownership

This document answers the RFP's open item in 5.4.8, *"Knowledge Base Ownership Missing Details — need explicit mention of prompt library, embeddings, vector DB and training dataset ownership"*.

## Principle

All AI assets created, configured or derived during the contract belong to **Pimpri Chinchwad Municipal Corporation (PCMC)**. They are stored on PCMC infrastructure (PCMC Data Centre or PCMC cloud tenancy). They can be exported at any time in open formats, without dependence on the vendor or on any single LLM provider.

## Asset register

| Asset | Where it lives | Format | Owner | How to export |
|---|---|---|---|---|
| Prompt library | `config/prompts/*.yaml` (versioned; `owner: PCMC` in each prompt) | YAML | PCMC | Source repository; `GET /api/v1/governance/prompts` |
| Intent, grievance and document taxonomies | `config/taxonomy/*.yaml` | YAML | PCMC | Source repository |
| Citizen message catalogue (mr/en/hi) | `config/i18n/messages.yaml` | YAML | PCMC | Source repository |
| Knowledge base documents (all versions and approvals) | `kb_documents` table | SQL / JSON | PCMC | `GET /api/v1/admin/kb/export` |
| Embeddings and chunks | PCMC-hosted vector DB (Qdrant or local store) | float vectors + JSON payload | PCMC | `GET /api/v1/admin/kb/export` (includes `embedder_id`) |
| Vector database | Self-hosted Qdrant container / volume in the PCMC DC | Qdrant snapshot | PCMC | Qdrant snapshot API, or the export above |
| Evaluation / training datasets | `evaluation/datasets/*.jsonl` and curated conversation samples | JSONL | PCMC | Source repository |
| Conversation and AI audit trail | `messages`, `llm_call_logs` tables (PII-redacted) | SQL | PCMC | DB backup; governance API |
| Grievance AI records, survey responses | `grievances`, `survey_responses` tables | SQL | PCMC | DB backup; analytics APIs |
| GIS layers (wards, facilities, offices) | `data/gis/` | GeoJSON / YAML | PCMC | Source repository |

## Model-provider independence

- No model is fine-tuned on citizen data by default. Behaviour is controlled by PCMC-owned prompts, taxonomies and the knowledge base, so switching providers (Azure OpenAI ↔ Gemini ↔ OpenAI ↔ others) is a configuration change.
- Before any message is sent to an external LLM, personal data is redacted (phone, Aadhaar, PAN, email, card, IFSC, voter ID). Enterprise API terms for the chosen provider must guarantee that inputs are not used for training. Confirm this in the provider contract.
- If the embedding model changes, the vector index is rebuilt from the PCMC-owned documents (`POST /api/v1/admin/kb/reindex`). The `embedder_id` stored with the index prevents incompatible vectors from being mixed.

## Exit and handover

At contract end, or on request, the vendor hands over: the source code, all YAML configuration, a DB dump, a vector DB snapshot or KB export, the evaluation datasets, and this register, updated.
