"""Channel-neutral message contracts (WhatsApp, web chat, operator console share these)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Media:
    mime_type: str
    data: bytes | None = None
    media_id: str | None = None  # WhatsApp media id (downloaded lazily)
    caption: str = ""
    filename: str | None = None


@dataclass
class Location:
    latitude: float
    longitude: float
    name: str | None = None
    address: str | None = None


@dataclass
class InboundMessage:
    channel: str  # whatsapp | web
    sender: str  # phone number (E.164) or web session id - hashed before storage
    message_id: str
    type: str = "text"  # text | audio | image | video | document | location | interactive
    text: str = ""
    media: Media | None = None
    location: Location | None = None
    interactive_id: str | None = None  # button / list reply id
    profile_name: str | None = None


@dataclass
class Button:
    id: str
    title: str  # <= 20 chars on WhatsApp


@dataclass
class ListRow:
    id: str
    title: str  # <= 24 chars
    description: str = ""  # <= 72 chars


@dataclass
class OutboundMessage:
    type: str = "text"  # text | buttons | list | location_request | audio
    text: str = ""
    buttons: list[Button] = field(default_factory=list)
    rows: list[ListRow] = field(default_factory=list)
    list_button: str = "Menu"
    header: str | None = None
    footer: str | None = None
    audio: bytes | None = None
    audio_mime: str | None = None

    def to_dict(self) -> dict:
        data = {"type": self.type, "text": self.text}
        if self.buttons:
            data["buttons"] = [{"id": b.id, "title": b.title} for b in self.buttons]
        if self.rows:
            data["rows"] = [{"id": r.id, "title": r.title, "description": r.description} for r in self.rows]
            data["list_button"] = self.list_button
        if self.footer:
            data["footer"] = self.footer
        return data


@dataclass
class TurnResult:
    """What the orchestrator decided for one inbound message (also used for audit)."""

    replies: list[OutboundMessage]
    language: str
    intent: str | None = None
    intent_confidence: float | None = None
    handler: str | None = None
    sentiment: str | None = None
    entities: dict = field(default_factory=dict)
    sources: list[dict] = field(default_factory=list)
    grounding_score: float | None = None
    moderation_flags: list[str] = field(default_factory=list)
    handoff_ticket: str | None = None
