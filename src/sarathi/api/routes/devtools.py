"""Local WhatsApp simulator (development and test only - never mounted in production).

Messages go through the same code path as the real WhatsApp webhook: Meta-format payload ->
``parse_webhook`` -> orchestrator -> ``to_whatsapp_payload``. The simulator then renders the exact
Graph API payloads that production would send to Meta, so you can test end to end without a WhatsApp
number, BSP account or public URL.
"""

from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse

from sarathi.api.deps import get_container
from sarathi.channels.whatsapp import parse_webhook, to_whatsapp_payload
from sarathi.container import Container
from sarathi.conversation.models import InboundMessage, Media, TurnResult

router = APIRouter(prefix="/dev/whatsapp", tags=["dev-simulator"])
_PAGE = Path(__file__).resolve().parent.parent / "static" / "whatsapp_simulator.html"
MAX_MEDIA_BYTES = 16 * 1024 * 1024


def _outbound(to: str, turn: TurnResult) -> list[dict]:
    out = []
    for reply in turn.replies:
        if reply.type == "audio" and reply.audio:
            out.append({"messaging_product": "whatsapp", "to": to, "type": "audio",
                        "audio": {"mime_type": reply.audio_mime or "audio/ogg",
                                  "data_base64": base64.b64encode(reply.audio).decode()}})
        else:
            out.append(to_whatsapp_payload(to, reply))
    return out


def _turn_json(msg: InboundMessage, turn: TurnResult, elapsed_ms: float) -> dict:
    return jsonable_encoder({
        "inbound": {"message_id": msg.message_id, "type": msg.type, "text": msg.text,
                    "interactive_id": msg.interactive_id},
        "outbound": _outbound(msg.sender, turn),
        "debug": {"language": turn.language, "intent": turn.intent, "intent_confidence": turn.intent_confidence,
                  "handler": turn.handler, "sentiment": turn.sentiment, "entities": turn.entities,
                  "sources": turn.sources, "grounding_score": turn.grounding_score,
                  "moderation_flags": turn.moderation_flags, "handoff_ticket": turn.handoff_ticket,
                  "elapsed_ms": round(elapsed_ms, 1)},
    })


async def _run(c: Container, msg: InboundMessage) -> dict:
    started = time.perf_counter()
    turn = await c.orchestrator.handle(msg)
    return _turn_json(msg, turn, (time.perf_counter() - started) * 1000)


@router.get("", response_class=HTMLResponse, include_in_schema=False)
async def simulator_page() -> HTMLResponse:
    return HTMLResponse(_PAGE.read_text(encoding="utf-8"))


@router.get("/status")
async def status(c: Container = Depends(get_container)) -> dict:
    """Non-secret facts the simulator shows in its header (which providers, which mode)."""
    s = c.settings
    return {"environment": s.env, "whatsapp_configured": c.whatsapp.configured,
            "webhook_signature_required": bool(s.whatsapp.app_secret),
            "llm_providers": s.provider_chain, "embedding_provider": s.embedding_provider,
            "vector_store": s.vector_store}


@router.post("/webhook")
async def simulate_webhook(payload: dict, c: Container = Depends(get_container)) -> dict:
    """Accepts a Meta webhook payload and returns, per message, the Graph API payloads that would be sent."""
    messages = parse_webhook(payload)
    if not messages:
        raise HTTPException(422, "No supported messages in payload")
    return {"turns": [await _run(c, m) for m in messages]}


@router.post("/media")
async def simulate_media(sender: str = Form(..., alias="from", min_length=6, max_length=20),
                         caption: str = Form(""), file: UploadFile = File(...),
                         c: Container = Depends(get_container)) -> dict:
    """A media message as it looks after the webhook handler has downloaded it from Meta."""
    data = await file.read()
    if len(data) > MAX_MEDIA_BYTES:
        raise HTTPException(413, "File too large (max 16 MB, the WhatsApp limit)")
    mime = (file.content_type or "application/octet-stream").split(";")[0]
    kind = "audio" if mime.startswith("audio/") else "image" if mime.startswith("image/") else \
        "video" if mime.startswith("video/") else "document"
    msg = InboundMessage(channel="whatsapp", sender=sender, message_id=f"wamid.SIM{uuid.uuid4().hex}", type=kind,
                         text=caption, media=Media(mime_type=mime, data=data, media_id=f"SIM-{uuid.uuid4().hex[:12]}",
                                                   caption=caption, filename=file.filename))
    return {"turns": [await _run(c, msg)]}
