"""Conversation context memory (RFP 5.4.2 B context-aware conversations).

Keeps a rolling window of turns, the active workflow + filled slots, language preference
and frustration signals per citizen. In-memory with TTL by default; the ``SessionStore``
interface allows a Redis-backed store for multi-instance deployments.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sarathi.db.models import Conversation
from sarathi.db.session import db_session


@dataclass
class Session:
    citizen_ref: str
    conversation_id: str
    channel: str
    language: str
    language_locked: bool = False  # citizen explicitly chose a language
    history: deque = field(default_factory=lambda: deque(maxlen=12))  # (role, text)
    workflow: str | None = None
    slots: dict = field(default_factory=dict)
    negative_streak: int = 0
    last_intent: str | None = None
    last_active: float = field(default_factory=time.time)
    is_new: bool = True

    def add_turn(self, role: str, text: str) -> None:
        if text:
            self.history.append((role, text[:600]))

    def history_text(self, last: int = 6, include_latest: bool = True) -> str:
        """Transcript of recent turns. With ``include_latest=False`` the citizen's current message is left
        out: use that for prompt *context* when the message itself is passed separately, so it is not
        sent (and paid for) twice, and an empty result means "first message, no context"."""
        turns = list(self.history)
        if not include_latest and turns and turns[-1][0] == "user":
            turns = turns[:-1]
        return "\n".join(f"{'Citizen' if r == 'user' else 'Sarathi'}: {t}" for r, t in turns[-last:])

    def start_workflow(self, name: str, **slots) -> None:
        self.workflow, self.slots = name, dict(slots)

    def end_workflow(self) -> None:
        self.workflow, self.slots = None, {}


class SessionStore:
    def __init__(self, ttl_minutes: int = 30, max_turns: int = 12, default_language: str = "mr"):
        self.ttl = ttl_minutes * 60
        self.max_turns = max_turns
        self.default_language = default_language
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get_or_create(self, citizen_ref: str, channel: str, language: str | None = None) -> Session:
        now = time.time()
        with self._lock:
            session = self._sessions.get(citizen_ref)
            if session and now - session.last_active <= self.ttl:
                session.last_active = now
                session.is_new = False
                return session
            # Expired or new: keep language preference across conversations.
            keep_lang = session.language if session and session.language_locked else None
            with db_session() as s:
                conv = Conversation(channel=channel, citizen_ref=citizen_ref,
                                    language=keep_lang or language or self.default_language)
                s.add(conv)
                s.flush()
                conv_id = conv.id
            session = Session(citizen_ref=citizen_ref, conversation_id=conv_id, channel=channel,
                              language=keep_lang or language or self.default_language,
                              language_locked=bool(keep_lang), history=deque(maxlen=self.max_turns))
            self._sessions[citizen_ref] = session
            return session

    def touch(self, session: Session) -> None:
        with db_session() as s:
            conv = s.get(Conversation, session.conversation_id)
            if conv:
                conv.last_active_at = datetime.now(timezone.utc)
                conv.language = session.language

    def purge_expired(self) -> int:
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._sessions.items() if now - v.last_active > self.ttl * 4]
            for k in expired:
                del self._sessions[k]
        return len(expired)
