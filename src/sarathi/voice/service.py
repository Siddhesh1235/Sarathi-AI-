"""Speech-to-text, text-to-speech and voice-note understanding (RFP 5.4.9 B).

WhatsApp voice notes arrive as OGG/Opus. They are transcribed through the gateway
(OpenAI Whisper / Gemini audio understanding, with fail-over), language-detected, then
processed exactly like typed text. Replies can optionally be returned as audio for
citizens who prefer listening (accessibility).
"""

from __future__ import annotations

from dataclasses import dataclass

from sarathi.core.logging import get_logger
from sarathi.nlp.language import detect_language

log = get_logger(__name__)
MAX_AUDIO_BYTES = 16 * 1024 * 1024  # WhatsApp audio limit


@dataclass
class Transcript:
    text: str
    language: str
    confidence: float


class VoiceService:
    def __init__(self, gateway):
        self.gateway = gateway

    @property
    def available(self) -> bool:
        return bool(self.gateway and self.gateway.enabled)

    async def transcribe(self, audio: bytes, mime_type: str, language_hint: str | None = None) -> Transcript | None:
        if not self.available or not audio or len(audio) > MAX_AUDIO_BYTES:
            return None
        try:
            text = (await self.gateway.transcribe(audio, mime_type, language_hint)).strip()
        except Exception:
            log.warning("speech-to-text failed", exc_info=True)
            return None
        if not text:
            return None
        lang = detect_language(text, default=language_hint or "mr")
        return Transcript(text=text, language=lang.language, confidence=lang.confidence)

    async def synthesize(self, text: str, language: str) -> tuple[bytes, str] | None:
        if not self.available:
            return None
        try:
            return await self.gateway.synthesize(text, language)
        except Exception:
            log.warning("text-to-speech failed", exc_info=True)
            return None
