"""Responsive web chat interface API (RFP 5.4.1 A) - same AI pipeline as WhatsApp."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from sarathi.api.deps import RateLimiter, get_container
from sarathi.container import Container
from sarathi.conversation.models import InboundMessage, Location, Media

router = APIRouter(prefix="/api/v1/chat", tags=["web-chat"])
_limiter = RateLimiter(rate_per_minute=30, burst=15)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    text: str = Field(default="", max_length=4000)
    interactive_id: str | None = Field(default=None, max_length=64)
    latitude: float | None = None
    longitude: float | None = None


class ChatResponse(BaseModel):
    replies: list[dict]
    language: str
    intent: str | None
    handler: str | None
    sources: list[dict]


def _response(turn) -> ChatResponse:
    return ChatResponse(replies=[r.to_dict() for r in turn.replies], language=turn.language, intent=turn.intent,
                        handler=turn.handler, sources=turn.sources)


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest, c: Container = Depends(get_container)) -> ChatResponse:
    if not _limiter.allow(req.session_id):
        raise HTTPException(429, "Too many messages - please wait a moment")
    msg = InboundMessage(channel="web", sender=f"web:{req.session_id}", message_id=uuid.uuid4().hex,
                         type="text", text=req.text, interactive_id=req.interactive_id)
    if req.latitude is not None and req.longitude is not None:
        msg.type, msg.location = "location", Location(req.latitude, req.longitude)
    if req.interactive_id:
        msg.type = "interactive"
    return _response(await c.orchestrator.handle(msg))


@router.post("/upload", response_model=ChatResponse)
async def upload(session_id: str = Form(...), caption: str = Form(""), file: UploadFile = File(...),
                 c: Container = Depends(get_container)) -> ChatResponse:
    if not _limiter.allow(session_id):
        raise HTTPException(429, "Too many messages - please wait a moment")
    data = await file.read()
    if len(data) > 16 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 16 MB)")
    mime = file.content_type or "application/octet-stream"
    kind = "audio" if mime.startswith("audio/") else "image" if mime.startswith("image/") else \
        "video" if mime.startswith("video/") else "document"
    msg = InboundMessage(channel="web", sender=f"web:{session_id}", message_id=uuid.uuid4().hex, type=kind,
                         text=caption, media=Media(mime_type=mime, data=data, caption=caption, filename=file.filename))
    return _response(await c.orchestrator.handle(msg))
