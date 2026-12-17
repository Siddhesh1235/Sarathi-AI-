"""Prompt logging and AI response audit trail (RFP 5.4.11, 5.4.15)."""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timedelta, timezone

from sqlalchemy import case, func, select

from sarathi.core.logging import correlation_id, get_logger
from sarathi.db.models import LLMCallLog, Message
from sarathi.db.session import db_session
from sarathi.governance.pii import redact_pii

log = get_logger(__name__)


def citizen_ref(phone_or_id: str) -> str:
    """Pseudonymous, stable citizen reference (raw phone numbers are never stored in AI tables).

    Keyed HMAC-SHA256: phone numbers have a small search space, so a plain hash could be
    reversed by brute force; without the PCMC-held secret the reference cannot be linked back.
    """
    from sarathi.core.config import get_settings

    secret = get_settings().citizen_hash_secret.encode()
    key = phone_or_id
    if not phone_or_id.startswith("web:"):
        key = "".join(ch for ch in phone_or_id if ch.isdigit()).lstrip("0")
        if len(key) == 10:  # Indian mobile without country code -> same citizen as 91XXXXXXXXXX
            key = "91" + key
    return hmac.new(secret, key.encode(), hashlib.sha256).hexdigest()[:32]


class AuditService:
    def log_llm_call(
        self,
        *,
        provider: str,
        model: str,
        purpose: str,
        prompt_version: str,
        prompt: str,
        response: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        success: bool,
        error: str | None = None,
    ) -> None:
        try:
            with db_session() as s:
                s.add(LLMCallLog(
                    correlation_id=correlation_id.get(),
                    provider=provider,
                    model=model,
                    purpose=purpose,
                    prompt_version=prompt_version,
                    prompt_redacted=redact_pii(prompt).text[:20000],
                    response_redacted=redact_pii(response).text[:20000],
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    success=success,
                    error=error,
                ))
        except Exception:  # audit must never break a citizen conversation
            log.exception("failed to write LLM audit log")

    def recent_llm_calls(self, limit: int = 100, purpose: str | None = None) -> list[dict]:
        with db_session() as s:
            stmt = select(LLMCallLog).order_by(LLMCallLog.created_at.desc()).limit(limit)
            if purpose:
                stmt = stmt.where(LLMCallLog.purpose == purpose)
            return [
                {
                    "id": r.id, "at": r.created_at.isoformat(), "provider": r.provider, "model": r.model,
                    "purpose": r.purpose, "version": r.prompt_version, "tokens_in": r.input_tokens,
                    "tokens_out": r.output_tokens, "latency_ms": r.latency_ms, "success": r.success,
                    "prompt": r.prompt_redacted, "response": r.response_redacted, "error": r.error,
                }
                for r in s.scalars(stmt)
            ]

    def usage_summary(self, days: int = 30) -> dict:
        """AI usage dashboard data (RFP 5.4.14 A)."""
        since = datetime.now(timezone.utc) - timedelta(days=days)
        with db_session() as s:
            rows = s.execute(
                select(
                    LLMCallLog.provider, LLMCallLog.purpose, func.count(), func.sum(LLMCallLog.input_tokens),
                    func.sum(LLMCallLog.output_tokens), func.avg(LLMCallLog.latency_ms),
                    func.sum(case((LLMCallLog.success.is_(False), 1), else_=0)),
                )
                .where(LLMCallLog.created_at >= since)
                .group_by(LLMCallLog.provider, LLMCallLog.purpose)
            ).all()
            grounding = s.execute(
                select(func.avg(Message.grounding_score), func.count())
                .where(Message.grounding_score.is_not(None), Message.created_at >= since)
            ).one()
        return {
            "window_days": days,
            "by_provider_purpose": [
                {"provider": p, "purpose": pu, "calls": c, "input_tokens": int(ti or 0),
                 "output_tokens": int(to or 0), "avg_latency_ms": round(float(lat or 0), 1),
                 "failures": int(f or 0)}
                for p, pu, c, ti, to, lat, f in rows
            ],
            "avg_grounding_score": round(float(grounding[0] or 0), 3),
            "grounded_answers": grounding[1],
        }
