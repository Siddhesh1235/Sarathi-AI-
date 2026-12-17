"""AI governance & operator console APIs (RFP 5.4.11): prompt logs, prompt library,
human handoff queue, and inbound status webhooks from the Grievance Management System."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from sarathi.api.deps import get_container
from sarathi.container import Container
from sarathi.conversation.models import OutboundMessage
from sarathi.core.security import Principal, require

router = APIRouter(prefix="/api/v1/governance", tags=["governance"])


class HandoffUpdate(BaseModel):
    status: str = Field(pattern="^(open|assigned|closed)$")
    assigned_to: str | None = Field(default=None, max_length=64)


class GrievanceStatusIn(BaseModel):
    grievance_id: str
    status: str = Field(pattern="^(registered|assigned|in_progress|resolved|closed|reopened|rejected)$")
    citizen_phone: str | None = Field(default=None, description="Needed only to send the WhatsApp update")


@router.get("/llm-calls")
async def llm_calls(limit: int = Query(100, ge=1, le=1000), purpose: str | None = None,
                    c: Container = Depends(get_container), _: Principal = Depends(require("audit:read"))):
    """Prompt logging / AI response audit trail (PII-redacted)."""
    return c.audit.recent_llm_calls(limit, purpose)


@router.get("/prompts")
async def prompts(c: Container = Depends(get_container), _: Principal = Depends(require("prompts:read"))):
    return c.prompts.list()


@router.post("/prompts/reload")
async def reload_prompts(c: Container = Depends(get_container), _: Principal = Depends(require("kb:approve"))):
    c.prompts.reload()
    return {"reloaded": len(c.prompts.list())}


@router.get("/handoffs")
async def handoffs(status: str = "open", c: Container = Depends(get_container),
                   _: Principal = Depends(require("handoff:manage"))):
    return c.handoff.list(status)


@router.patch("/handoffs/{ticket_id}")
async def update_handoff(ticket_id: str, body: HandoffUpdate, c: Container = Depends(get_container),
                         _: Principal = Depends(require("handoff:manage"))):
    if not c.handoff.update(ticket_id, body.status, body.assigned_to):
        raise HTTPException(404, "ticket not found")
    return {"ok": True}


@router.post("/grievance-status")
async def grievance_status_webhook(body: GrievanceStatusIn, c: Container = Depends(get_container),
                                   _: Principal = Depends(require("handoff:manage"))):
    """Called by the PCMC Grievance Management System on status change -> citizen update +
    automatic post-grievance satisfaction survey on resolution (RFP 5.4.5 C, 5.4.7 B)."""
    action = c.grievance.update_status(body.grievance_id, body.status)
    if action is None:
        raise HTTPException(404, "grievance not found")
    if body.citizen_phone and action["action"] == "post_grievance_survey":
        from sarathi.governance.audit import citizen_ref

        session = c.sessions.get_or_create(citizen_ref(body.citizen_phone), "whatsapp", action["language"])
        session.start_workflow("survey", stage="score", survey_id="post_grievance", score_type="csat",
                               grievance_id=body.grievance_id)
        text = c.catalog.get("post_grievance_survey", session.language, id=body.grievance_id)
        await c.whatsapp.send(body.citizen_phone, OutboundMessage(text=text))
    return action
