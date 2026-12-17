from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text

from sarathi import __version__
from sarathi.api.deps import get_container
from sarathi.container import Container
from sarathi.db.session import db_session

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": __version__}


@router.get("/ready")
async def ready(c: Container = Depends(get_container)) -> dict:
    with db_session() as s:
        s.execute(text("SELECT 1"))
    return {"status": "ready", "llm_enabled": c.gateway.enabled,
            "llm_providers": [p.name for p in c.gateway.providers], "embedder": c.embedder.id,
            "vector_store": type(c.vector_store).__name__, "whatsapp_configured": c.whatsapp.configured,
            "integrations": type(c.integrations).__name__}
