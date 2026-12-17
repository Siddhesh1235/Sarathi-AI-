"""Human escalation & live operator routing (RFP 5.4.3 C, 5.4.11).

On handoff the operator receives an AI-generated summary of the conversation so the
citizen never has to repeat themselves.
"""

from __future__ import annotations

from sqlalchemy import select

from sarathi.core.logging import get_logger
from sarathi.db.models import Conversation, HandoffTicket
from sarathi.db.session import db_session
from sarathi.governance.pii import redact_pii

log = get_logger(__name__)


class HandoffService:
    def __init__(self, gateway=None):
        self.gateway = gateway

    async def summarize(self, transcript: str) -> str:
        transcript = redact_pii(transcript).text
        if self.gateway is not None and self.gateway.enabled and transcript:
            try:
                return (await self.gateway.run_prompt("conversation_summary", transcript=transcript)).text.strip()
            except Exception:
                log.warning("handoff summary failed; using transcript tail", exc_info=True)
        return transcript[-600:]

    async def create(self, *, conversation_id: str, citizen_ref: str, reason: str, transcript: str,
                     language: str, priority: str = "P3") -> str:
        summary = await self.summarize(transcript)
        with db_session() as s:
            ticket = HandoffTicket(conversation_id=conversation_id, citizen_ref=citizen_ref, reason=reason,
                                   ai_summary=summary, language=language, priority=priority)
            s.add(ticket)
            conv = s.get(Conversation, conversation_id)
            if conv:
                conv.handed_off = True
            s.flush() 
            return ticket.id

    def list(self, status: str = "open", limit: int = 100) -> list[dict]:
        with db_session() as s:
            rows = s.scalars(select(HandoffTicket).where(HandoffTicket.status == status)
                             .order_by(HandoffTicket.priority, HandoffTicket.created_at).limit(limit))
            return [{"id": t.id, "conversation_id": t.conversation_id, "reason": t.reason, "priority": t.priority,
                     "language": t.language, "summary": t.ai_summary, "status": t.status,
                     "assigned_to": t.assigned_to, "created_at": t.created_at.isoformat()} for t in rows]

    def update(self, ticket_id: str, status: str, assigned_to: str | None = None) -> bool:
        with db_session() as s:
            t = s.get(HandoffTicket, ticket_id)
            if not t:
                return False
            t.status = status
            if assigned_to:
                t.assigned_to = assigned_to
            return True
