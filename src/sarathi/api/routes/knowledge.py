"""Knowledge Base administration (RFP 5.4.8) with approval workflow and data export."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from sarathi.api.deps import get_container
from sarathi.container import Container
from sarathi.core.security import Principal, require

router = APIRouter(prefix="/api/v1/admin/kb", tags=["knowledge-base"])

DOC_TYPES = "^(faq|service|policy|circular|help|scheme|facility|office)$"


class DocumentIn(BaseModel):
    id: str | None = Field(default=None, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    title: str = Field(min_length=3, max_length=255)
    doc_type: str = Field(pattern=DOC_TYPES)
    department: str | None = None
    language: str = Field(default="en", pattern="^(mr|en|hi)$")
    content: str = Field(min_length=20, max_length=100_000)
    keywords: list[str] = Field(default_factory=list, description="Marathi/Hindi/English search aliases")
    url: str | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


@router.get("/documents")
async def list_documents(status: str | None = None, doc_type: str | None = None,
                         c: Container = Depends(get_container), _: Principal = Depends(require("kb:read"))):
    return c.kb.list_documents(status, doc_type)


@router.get("/documents/{doc_id}")
async def get_document(doc_id: str, c: Container = Depends(get_container), _: Principal = Depends(require("kb:read"))):
    doc = c.kb.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "document not found")
    return doc


@router.post("/documents")
async def upsert_document(body: DocumentIn, c: Container = Depends(get_container),
                          p: Principal = Depends(require("kb:write"))):
    """Create or edit. Every change resets status to *draft* - it must be re-approved."""
    return await c.kb.upsert_document(body.model_dump(), editor=f"{p.role}{p.key_fingerprint}")


@router.post("/documents/{doc_id}/approve")
async def approve(doc_id: str, c: Container = Depends(get_container), p: Principal = Depends(require("kb:approve"))):
    doc = await c.kb.set_status(doc_id, "approved", actor=f"{p.role}{p.key_fingerprint}")
    if not doc:
        raise HTTPException(404, "document not found")
    return doc


@router.post("/documents/{doc_id}/archive")
async def archive(doc_id: str, c: Container = Depends(get_container), p: Principal = Depends(require("kb:approve"))):
    doc = await c.kb.set_status(doc_id, "archived", actor=f"{p.role}{p.key_fingerprint}")
    if not doc:
        raise HTTPException(404, "document not found")
    return doc


@router.post("/reindex")
async def reindex(c: Container = Depends(get_container), _: Principal = Depends(require("kb:approve"))):
    return await c.kb.reindex_all()


@router.post("/search")
async def search(body: SearchIn, c: Container = Depends(get_container), _: Principal = Depends(require("kb:read"))):
    """Retrieval test bench for KB editors (see what the AI would retrieve)."""
    return [p.__dict__ for p in await c.kb.search(body.query, top_k=body.top_k)]


@router.get("/export")
async def export(c: Container = Depends(get_container), _: Principal = Depends(require("kb:approve"))):
    """Complete handover package: documents, chunks, embeddings (PCMC data ownership)."""
    return await c.kb.export()
