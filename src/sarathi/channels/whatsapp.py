"""WhatsApp Business Cloud API channel (official API, via PCMC's BSP / Meta).

* ``verify_signature``   - X-Hub-Signature-256 HMAC check on every webhook delivery
* ``parse_webhook``      - Meta webhook JSON -> channel-neutral ``InboundMessage``s
* ``to_whatsapp_payload``- ``OutboundMessage`` -> Graph API payload, enforcing WhatsApp limits
* ``WhatsAppClient``     - send messages, mark read, download/upload media
"""

from __future__ import annotations

import hashlib
import hmac

import httpx

from sarathi.conversation.models import InboundMessage, Location, Media, OutboundMessage
from sarathi.core.config import WhatsAppSettings
from sarathi.core.logging import get_logger
from sarathi.nlp.text import truncate

log = get_logger(__name__)

LIMIT_TEXT = 4096
LIMIT_INTERACTIVE_BODY = 1024
LIMIT_BUTTON_TITLE = 20
LIMIT_ROW_TITLE = 24
LIMIT_ROW_DESC = 72
LIMIT_FOOTER = 60


def verify_signature(app_secret: str, body: bytes, header: str | None) -> bool:
    if not app_secret:
        return False
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.split("=", 1)[1])


def parse_webhook(payload: dict) -> list[InboundMessage]:
    messages: list[InboundMessage] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            names = {c.get("wa_id"): c.get("profile", {}).get("name") for c in value.get("contacts", [])}
            for m in value.get("messages", []):
                mtype = m.get("type")
                msg = InboundMessage(channel="whatsapp", sender=m["from"], message_id=m["id"], type=mtype or "text",
                                     profile_name=names.get(m["from"]))
                if mtype == "text":
                    msg.text = m["text"].get("body", "")
                elif mtype == "interactive":
                    inter = m.get("interactive", {})
                    reply = inter.get("button_reply") or inter.get("list_reply") or {}
                    msg.interactive_id, msg.text = reply.get("id"), reply.get("title", "")
                elif mtype == "button":  # quick-reply on a template message
                    msg.type, msg.interactive_id = "interactive", m["button"].get("payload")
                    msg.text = m["button"].get("text", "")
                elif mtype in ("audio", "voice"):
                    msg.type = "audio"
                    body = m.get("audio") or m.get("voice") or {}
                    msg.media = Media(mime_type=body.get("mime_type", "audio/ogg"), media_id=body.get("id"))
                elif mtype in ("image", "video", "document", "sticker"):
                    body = m.get(mtype, {})
                    msg.media = Media(mime_type=body.get("mime_type", ""), media_id=body.get("id"),
                                      caption=body.get("caption", ""), filename=body.get("filename"))
                    msg.text = body.get("caption", "")
                    if mtype == "sticker":
                        msg.type, msg.media = "text", None
                elif mtype == "location":
                    loc = m.get("location", {})
                    msg.location = Location(loc["latitude"], loc["longitude"], loc.get("name"), loc.get("address"))
                else:
                    log.info("unsupported WhatsApp message type: %s", mtype)
                    continue
                messages.append(msg)
    return messages


def to_whatsapp_payload(to: str, out: OutboundMessage) -> dict:
    base = {"messaging_product": "whatsapp", "recipient_type": "individual", "to": to}
    footer = {"footer": {"text": truncate(out.footer, LIMIT_FOOTER)}} if out.footer else {}
    if out.type == "buttons" and out.buttons:
        return {**base, "type": "interactive", "interactive": {
            "type": "button", "body": {"text": truncate(out.text, LIMIT_INTERACTIVE_BODY)}, **footer,
            "action": {"buttons": [
                {"type": "reply", "reply": {"id": b.id, "title": truncate(b.title, LIMIT_BUTTON_TITLE)}}
                for b in out.buttons[:3]]}}}
    if out.type == "list" and out.rows:
        return {**base, "type": "interactive", "interactive": {
            "type": "list", "body": {"text": truncate(out.text, LIMIT_TEXT)}, **footer,
            "action": {"button": truncate(out.list_button, LIMIT_BUTTON_TITLE), "sections": [{
                "title": "Sarathi AI",
                "rows": [{"id": r.id, "title": truncate(r.title, LIMIT_ROW_TITLE),
                          "description": truncate(r.description, LIMIT_ROW_DESC)} for r in out.rows[:10]]}]}}}
    if out.type == "location_request":
        return {**base, "type": "interactive", "interactive": {
            "type": "location_request_message", "body": {"text": truncate(out.text, LIMIT_INTERACTIVE_BODY)},
            "action": {"name": "send_location"}}}
    text = out.text + (f"\n\n_{out.footer}_" if out.footer else "")
    return {**base, "type": "text", "text": {"body": truncate(text, LIMIT_TEXT), "preview_url": "http" in text}}


class WhatsAppClient:
    def __init__(self, settings: WhatsAppSettings, timeout: float = 20.0):
        self.s = settings
        self.client = httpx.AsyncClient(timeout=timeout, headers={"Authorization": f"Bearer {settings.access_token}"})

    @property
    def configured(self) -> bool:
        return bool(self.s.access_token and self.s.phone_number_id)

    @property
    def _messages_url(self) -> str:
        return f"{self.s.api_base.rstrip('/')}/{self.s.phone_number_id}/messages"

    async def send(self, to: str, out: OutboundMessage) -> dict | None:
        if not self.configured:
            log.warning("WhatsApp not configured - outbound message dropped")
            return None
        if out.type == "audio" and out.audio:
            media_id = await self.upload_media(out.audio, out.audio_mime or "audio/ogg")
            payload = {"messaging_product": "whatsapp", "to": to, "type": "audio", "audio": {"id": media_id}}
        else:
            payload = to_whatsapp_payload(to, out)
        resp = await self.client.post(self._messages_url, json=payload)
        if resp.status_code >= 400:
            log.error("WhatsApp send failed: HTTP %s %s", resp.status_code, resp.text[:300])
            return None
        return resp.json()

    async def mark_read(self, message_id: str) -> None:
        if self.configured:
            await self.client.post(self._messages_url, json={"messaging_product": "whatsapp", "status": "read",
                                                             "message_id": message_id})

    async def download_media(self, media_id: str, max_bytes: int = 16 * 1024 * 1024) -> bytes | None:
        if not self.configured:
            return None
        meta = await self.client.get(f"{self.s.api_base.rstrip('/')}/{media_id}")
        if meta.status_code >= 400:
            log.error("media lookup failed: HTTP %s", meta.status_code)
            return None
        info = meta.json()
        if int(info.get("file_size", 0)) > max_bytes:
            log.warning("media %s too large (%s bytes)", media_id, info.get("file_size"))
            return None
        blob = await self.client.get(info["url"])
        return blob.content if blob.status_code < 400 else None

    async def upload_media(self, data: bytes, mime_type: str) -> str:
        resp = await self.client.post(f"{self.s.api_base.rstrip('/')}/{self.s.phone_number_id}/media",
                                      data={"messaging_product": "whatsapp", "type": mime_type},
                                      files={"file": ("reply.ogg", data, mime_type)})
        resp.raise_for_status()
        return resp.json()["id"]
