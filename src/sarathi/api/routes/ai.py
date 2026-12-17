"""AI services API - used by the operator console, department dashboards and other PCMC
applications ("Vendor shall expose all APIs to PCMC", RFP 5.4.19)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from sarathi.agents.tools import ToolContext
from sarathi.api.deps import get_container
from sarathi.container import Container
from sarathi.core.security import Principal, require
from sarathi.governance.pii import redact_pii
from sarathi.nlp.entities import extract_entities
from sarathi.nlp.language import detect_language
from sarathi.nlp.sentiment import analyze_sentiment

router = APIRouter(prefix="/api/v1/ai", tags=["ai-services"])


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class TranslateIn(TextIn):
    target_language: str = Field(pattern="^(mr|en|hi)$")


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    language: str = Field(default="en", pattern="^(mr|en|hi)$")


class GrievanceIn(BaseModel):
    description: str = Field(min_length=5, max_length=8000)
    latitude: float | None = None
    longitude: float | None = None
    ward: str | None = None


class VerifyIn(BaseModel):
    extracted: dict
    expected: dict


@router.post("/analyze")
async def analyze(body: TextIn, c: Container = Depends(get_container), _: Principal = Depends(require("ai:invoke"))):
    """One-shot NLP: language, intent, entities, sentiment, moderation, PII."""
    ents = extract_entities(body.text, c.gis.ward_names())
    intent = await c.intents.classify(body.text, ents)
    lang = detect_language(body.text)
    snt = analyze_sentiment(body.text)
    mod = c.moderation.moderate(body.text)
    pii = redact_pii(body.text)
    return {"language": {"code": lang.language, "script": lang.script, "confidence": lang.confidence},
            "intent": intent.__dict__, "entities": ents.values,
            "sentiment": {"label": snt.label, "score": snt.score, "urgency": snt.urgency},
            "moderation": {"action": mod.action.value, "flags": mod.flags}, "pii_found": pii.found,
            "redacted": pii.text}


@router.post("/translate")
async def translate(body: TranslateIn, c: Container = Depends(get_container),
                    _: Principal = Depends(require("ai:invoke"))):
    if not c.translator.available:
        raise HTTPException(503, "Translation requires an LLM provider to be configured")
    return {"translation": await c.translator.translate(body.text, body.target_language)}


@router.post("/ask")
async def ask(body: AskIn, c: Container = Depends(get_container), _: Principal = Depends(require("ai:invoke"))):
    """Grounded Q&A over the knowledge base with citations and grounding score."""
    ans = await c.rag.answer(body.question, body.language)
    return {"answer": ans.text, "found": ans.found, "method": ans.method, "grounding_score": ans.grounding_score,
            "sources": [{"doc_id": p.doc_id, "title": p.title, "score": p.score} for p in ans.sources]}


@router.post("/grievance/triage")
async def triage(body: GrievanceIn, c: Container = Depends(get_container),
                 _: Principal = Depends(require("ai:invoke"))):
    """Categorisation, prioritisation, department mapping, SLA, routing and duplicate check."""
    result = await c.grievance.triage(body.description)
    routing = c.gis.route(body.latitude, body.longitude, body.ward)
    dups = await c.grievance.find_duplicates(body.description, result.category, body.latitude, body.longitude,
                                             routing["ward"])
    return {"triage": result.__dict__, "routing": routing, "possible_duplicates": dups}


@router.post("/grievance/escalation-sweep")
async def escalation_sweep(c: Container = Depends(get_container), _: Principal = Depends(require("handoff:manage"))):
    """Run SLA escalation generation (schedule every 15 minutes via cron/K8s CronJob)."""
    return {"escalations": c.grievance.escalation_sweep()}


@router.post("/document/extract")
async def extract_document(document_type: str = Form("generic"), file: UploadFile = File(...),
                           c: Container = Depends(get_container), _: Principal = Depends(require("ai:invoke"))):
    data = await file.read()
    result = await c.vision.extract(data, file.content_type or "", document_type)
    return result.__dict__ | {"usable": result.usable}


@router.post("/document/verify")
async def verify_document(body: VerifyIn, c: Container = Depends(get_container),
                          _: Principal = Depends(require("ai:invoke"))):
    return c.vision.verify(body.extracted, body.expected)


@router.get("/tools")
async def list_tools(c: Container = Depends(get_container), _: Principal = Depends(require("ai:invoke"))):
    return [{"name": s.name, "description": s.description, "parameters": s.parameters} for s in c.tools.specs()]


@router.post("/tools/{name}")
async def invoke_tool(name: str, args: dict, c: Container = Depends(get_container),
                      p: Principal = Depends(require("ai:invoke"))):
    tool = c.tools.get(name)
    if tool is None:
        raise HTTPException(404, "unknown tool")
    if tool.citizen_scoped:
        raise HTTPException(403, "citizen-scoped tools can only run inside a citizen conversation")
    return await c.tools.call(name, ToolContext(citizen_ref=f"admin:{p.key_fingerprint}"), args)
