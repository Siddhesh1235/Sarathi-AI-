"""WhatsApp webhook (RFP 5.4.3 A - webhook configuration)."""

from __future__ import annotations

import json

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from sqlalchemy.exc import IntegrityError

from sarathi.api.deps import RateLimiter, get_container
from sarathi.channels.whatsapp import parse_webhook, verify_signature
from sarathi.container import Container
from sarathi.conversation.models import InboundMessage
from sarathi.core.logging import correlation_id, get_logger
from sarathi.db.models import ProcessedEvent
from sarathi.db.session import db_session

log = get_logger(__name__)
router = APIRouter(prefix="/webhooks/whatsapp", tags=["whatsapp"])
_limiter = RateLimiter(rate_per_minute=20, burst=10)


@router.get("")
async def verify(c: Container = Depends(get_container), mode: str = Query(alias="hub.mode", default=""),
                 token: str = Query(alias="hub.verify_token", default=""),
                 challenge: str = Query(alias="hub.challenge", default="")) -> Response:
    if mode == "subscribe" and token == c.settings.whatsapp.verify_token:
        return Response(content=challenge, media_type="text/plain")
    raise HTTPException(403, "verification failed")


def _first_delivery(message_id: str) -> bool:
    try:
        with db_session() as s:
            s.add(ProcessedEvent(id=f"wa:{message_id}"))
        return True
    except IntegrityError:
        return False


async def _process(c: Container, msg: InboundMessage, cid: str) -> None:
    correlation_id.set(cid)
    try:
        await c.whatsapp.mark_read(msg.message_id)
        turn = await c.orchestrator.handle(msg)
        for reply in turn.replies:
            await c.whatsapp.send(msg.sender, reply)
    except Exception:
        log.exception("failed to process WhatsApp message")


@router.post("")
async def receive(request: Request, background: BackgroundTasks, c: Container = Depends(get_container)) -> dict:
    body = await request.body()
    secret = c.settings.whatsapp.app_secret
    if secret or c.settings.is_production:
        if not verify_signature(secret, body, request.headers.get("X-Hub-Signature-256")):
            raise HTTPException(401, "invalid signature")
    else:
        log.warning("WHATSAPP_APP_SECRET not set - webhook signature NOT verified (dev only)")
    try:
        payload = json.loads(body or b"{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "invalid JSON") from exc

    accepted = 0
    for msg in parse_webhook(payload):
        if not _first_delivery(msg.message_id):
            continue  # Meta retries deliveries; process each message exactly once
        if not _limiter.allow(msg.sender):
            log.warning("rate limit exceeded for a sender - message dropped")
            continue
        background.add_task(_process, c, msg, correlation_id.get())
        accepted += 1
    # Always 200 quickly - Meta retries on slow/failed responses.
    return {"status": "accepted", "messages": accepted}
