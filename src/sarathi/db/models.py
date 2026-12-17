"""ORM models. All data is owned by PCMC and hosted in PCMC DC/Cloud (RFP 5.5.1.3)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    channel: Mapped[str] = mapped_column(String(20), default="whatsapp")
    citizen_ref: Mapped[str] = mapped_column(String(64), index=True)  # hashed phone number
    language: Mapped[str] = mapped_column(String(8), default="mr")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    last_active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    handed_off: Mapped[bool] = mapped_column(Boolean, default=False)

    messages: Mapped[list[Message]] = relationship(back_populates="conversation", cascade="all,delete")


class Message(Base):
    """Every citizen/bot turn - the AI response audit trail (RFP 5.4.11)."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id"), index=True)
    direction: Mapped[str] = mapped_column(String(8))  # inbound | outbound
    message_type: Mapped[str] = mapped_column(String(20), default="text")
    text_redacted: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(8), default="mr")
    intent: Mapped[str | None] = mapped_column(String(48), nullable=True)
    intent_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    sentiment: Mapped[str | None] = mapped_column(String(16), nullable=True)
    entities: Mapped[dict] = mapped_column(JSON, default=dict)
    sources: Mapped[list] = mapped_column(JSON, default=list)  # KB citations
    grounding_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    moderation_flags: Mapped[list] = mapped_column(JSON, default=list)
    handler: Mapped[str | None] = mapped_column(String(48), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class LLMCallLog(Base):
    """Prompt logging (RFP 5.4.11): every model invocation, PII-redacted."""

    __tablename__ = "llm_call_logs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    correlation_id: Mapped[str] = mapped_column(String(64), default="-")
    provider: Mapped[str] = mapped_column(String(24))
    model: Mapped[str] = mapped_column(String(64))
    purpose: Mapped[str] = mapped_column(String(48))  # prompt template id
    prompt_version: Mapped[str] = mapped_column(String(16), default="1")
    prompt_redacted: Mapped[str] = mapped_column(Text)
    response_redacted: Mapped[str] = mapped_column(Text)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class KBDocument(Base):
    """Knowledge base document with approval workflow (RFP 5.4.8)."""

    __tablename__ = "kb_documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    title: Mapped[str] = mapped_column(String(255))
    doc_type: Mapped[str] = mapped_column(String(32))  # faq | service | policy | circular | help | facility | office
    department: Mapped[str | None] = mapped_column(String(64), nullable=True)
    language: Mapped[str] = mapped_column(String(8), default="en")
    content: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="draft")  # draft | approved | archived | sample
    version: Mapped[int] = mapped_column(Integer, default=1)
    approved_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class GrievanceRecord(Base):
    """AI view of a grievance: classification, priority, routing, duplicates (RFP 5.4.5)."""

    __tablename__ = "grievances"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)  # PCMC-GRV-YYYY-NNNNNN
    citizen_ref: Mapped[str] = mapped_column(String(64), index=True)
    description_redacted: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(8), default="mr")
    category: Mapped[str] = mapped_column(String(48), index=True)
    sub_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    department: Mapped[str] = mapped_column(String(64), index=True)
    priority: Mapped[str] = mapped_column(String(8))  # P1..P4
    priority_score: Mapped[float] = mapped_column(Float, default=0.0)
    sentiment: Mapped[str | None] = mapped_column(String(16), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    ward: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    zone: Mapped[str | None] = mapped_column(String(64), nullable=True)
    media: Mapped[list] = mapped_column(JSON, default=list)
    duplicate_of: Mapped[str | None] = mapped_column(String(40), nullable=True)
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="registered")
    sla_hours: Mapped[int] = mapped_column(Integer, default=72)
    escalation_level: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class HandoffTicket(Base):
    """Human escalation / live operator routing queue (RFP 5.4.3 C, 5.4.11)."""

    __tablename__ = "handoff_tickets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    conversation_id: Mapped[str] = mapped_column(String(32), index=True)
    citizen_ref: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(String(64))
    ai_summary: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(8), default="mr")
    priority: Mapped[str] = mapped_column(String(8), default="P3")
    status: Mapped[str] = mapped_column(String(16), default="open")  # open | assigned | closed
    assigned_to: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SurveyResponse(Base):
    """Survey / feedback answers for NPS, CSAT and sentiment analytics (RFP 5.4.7)."""

    __tablename__ = "survey_responses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    survey_id: Mapped[str] = mapped_column(String(64), index=True)
    citizen_ref: Mapped[str] = mapped_column(String(64))
    ward: Mapped[str | None] = mapped_column(String(64), nullable=True)
    department: Mapped[str | None] = mapped_column(String(64), nullable=True)
    score: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 0-10 NPS or 1-5 CSAT
    score_type: Mapped[str] = mapped_column(String(8), default="nps")
    comment_redacted: Mapped[str] = mapped_column(Text, default="")
    sentiment: Mapped[str | None] = mapped_column(String(16), nullable=True)
    sentiment_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    language: Mapped[str] = mapped_column(String(8), default="mr")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class ProcessedEvent(Base):
    """Idempotency for webhook deliveries (WhatsApp retries the same message id)."""

    __tablename__ = "processed_events"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
