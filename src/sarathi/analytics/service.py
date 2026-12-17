"""Dashboards & analytics data services (RFP 5.4.14), predictive insights and
recommendation engine (RFP 5.4.2 B), survey analytics incl. NPS (RFP 5.4.7 C)."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, select

from sarathi.analytics.forecasting import holt_forecast
from sarathi.core.logging import get_logger
from sarathi.db.models import Conversation, GrievanceRecord, HandoffTicket, Message, SurveyResponse
from sarathi.db.session import db_session
from sarathi.gis.service import GISService
from sarathi.nlp.sentiment import analyze_sentiment
from sarathi.nlp.text import content_tokens

log = get_logger(__name__)
CLOSED = ("resolved", "closed")


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class AnalyticsService:
    def __init__(self, gis: GISService, gateway=None):
        self.gis = gis
        self.gateway = gateway

    # ------------------------------------------------ interaction dashboard
    def interaction_dashboard(self, days: int = 30) -> dict:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        with db_session() as s:
            convs = s.scalar(select(func.count()).select_from(Conversation)
                             .where(Conversation.started_at >= since)) or 0
            citizens = s.scalar(select(func.count(func.distinct(Conversation.citizen_ref)))
                                .where(Conversation.started_at >= since)) or 0
            inbound = s.execute(select(Message.intent, Message.language, Message.sentiment, Message.handler)
                                .where(Message.direction == "inbound", Message.created_at >= since)).all()
            handoffs = s.scalar(select(func.count()).select_from(HandoffTicket)
                                .where(HandoffTicket.created_at >= since)) or 0
            outbound = s.execute(select(Message.handler, Message.grounding_score)
                                 .where(Message.direction == "outbound", Message.created_at >= since)).all()
        no_answer = sum(1 for h, _ in outbound if h == "no_answer")
        return {
            "window_days": days, "conversations": convs, "unique_citizens": citizens,
            "messages_in": len(inbound), "handoffs": handoffs,
            "containment_rate": round(1 - handoffs / convs, 3) if convs else None,
            "no_answer_rate": round(no_answer / len(outbound), 3) if outbound else None,
            "by_intent": Counter(i for i, *_ in inbound if i).most_common(),
            "by_language": Counter(lang for _, lang, *_ in inbound).most_common(),
            "sentiment": Counter(snt for _, _, snt, _ in inbound if snt).most_common(),
        }

    # ------------------------------------------------- grievance dashboard
    def grievance_dashboard(self, days: int = 30) -> dict:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        now = datetime.now(timezone.utc)
        with db_session() as s:
            rows = list(s.scalars(select(GrievanceRecord).where(GrievanceRecord.created_at >= since)))
        by = lambda attr: Counter(getattr(g, attr) or "unmapped" for g in rows).most_common()  # noqa: E731
        closed = [g for g in rows if g.status in CLOSED and g.closed_at]
        within_sla = [g for g in closed
                      if (_aware(g.closed_at) - _aware(g.created_at)).total_seconds() / 3600 <= g.sla_hours]
        open_breached = [g for g in rows if g.status not in CLOSED and
                         (now - _aware(g.created_at)).total_seconds() / 3600 > g.sla_hours]
        avg_hours = (sum((_aware(g.closed_at) - _aware(g.created_at)).total_seconds() for g in closed)
                     / len(closed) / 3600) if closed else None
        return {
            "window_days": days, "total": len(rows), "duplicates_linked": sum(1 for g in rows if g.duplicate_of),
            "by_category": by("category"), "by_department": by("department"), "by_ward": by("ward"),
            "by_status": by("status"), "by_priority": by("priority"),
            "sla_compliance": round(len(within_sla) / len(closed), 3) if closed else None,
            "open_sla_breached": len(open_breached),
            "avg_resolution_hours": round(avg_hours, 1) if avg_hours is not None else None,
        }

    # -------------------------------------------------- predictive insights
    def grievance_forecast(self, days_history: int = 56, horizon: int = 7, by: str = "category") -> dict:
        since = (datetime.now(timezone.utc) - timedelta(days=days_history)).date()
        with db_session() as s:
            rows = s.execute(select(getattr(GrievanceRecord, by), GrievanceRecord.created_at)
                             .where(GrievanceRecord.created_at >= since)).all()
        series: dict[str, Counter] = defaultdict(Counter)
        for key, created in rows:
            series[key or "unmapped"][_aware(created).date()] += 1
        out = {}
        today = date.today()
        for key, counts in series.items():
            days = [since + timedelta(days=i) for i in range((today - since).days + 1)]
            values = [counts.get(d, 0) for d in days]
            fc = holt_forecast(values, horizon)
            recent = sum(values[-7:]) / 7 if values else 0
            out[key] = {**fc, "recent_daily_avg": round(recent, 2),
                        "trend": "rising" if sum(fc["forecast"]) / horizon > recent * 1.15 else
                                 "falling" if sum(fc["forecast"]) / horizon < recent * 0.85 else "stable"}
        return {"by": by, "horizon_days": horizon, "series": out}

    def sla_breach_risk(self, limit: int = 50) -> list[dict]:
        """Rank open grievances by breach risk: SLA elapsed, department backlog, priority."""
        now = datetime.now(timezone.utc)
        with db_session() as s:
            open_rows = list(s.scalars(select(GrievanceRecord).where(GrievanceRecord.status.not_in(CLOSED),
                                                                     GrievanceRecord.duplicate_of.is_(None))))
        backlog = Counter(g.department for g in open_rows)
        max_backlog = max(backlog.values(), default=1)
        risks = []
        for g in open_rows:
            elapsed = (now - _aware(g.created_at)).total_seconds() / 3600 / max(g.sla_hours, 1)
            risk = min(1.0, 0.6 * min(elapsed, 1.5) / 1.5 + 0.25 * backlog[g.department] / max_backlog
                       + 0.15 * g.priority_score)
            risks.append({"id": g.id, "department": g.department, "ward": g.ward, "priority": g.priority,
                          "sla_elapsed_pct": round(elapsed * 100), "risk": round(risk, 3)})
        return sorted(risks, key=lambda r: r["risk"], reverse=True)[:limit]

    def hotspots(self, days: int = 30, category: str | None = None, cell_m: float = 500.0) -> dict:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        with db_session() as s:
            stmt = select(GrievanceRecord.latitude, GrievanceRecord.longitude).where(
                GrievanceRecord.created_at >= since, GrievanceRecord.latitude.is_not(None))
            if category:
                stmt = stmt.where(GrievanceRecord.category == category)
            points = [(lat, lon) for lat, lon in s.execute(stmt).all()]
        return {"heatmap": self.gis.heatmap(points, cell_m), "hotspots": self.gis.hotspots(points, cell_m),
                "points": len(points)}

    # ----------------------------------------------------- survey analytics
    def record_survey_response(self, *, survey_id: str, citizen_ref: str, score: int | None, score_type: str,
                               comment: str, language: str, ward: str | None = None,
                               department: str | None = None) -> None:
        from sarathi.governance.pii import redact_pii

        sentiment = analyze_sentiment(comment) if comment else None
        with db_session() as s:
            s.add(SurveyResponse(survey_id=survey_id, citizen_ref=citizen_ref, score=score, score_type=score_type,
                                 comment_redacted=redact_pii(comment or "").text, language=language, ward=ward,
                                 department=department, sentiment=sentiment.label if sentiment else None,
                                 sentiment_score=sentiment.score if sentiment else None))

    def survey_analytics(self, survey_id: str | None = None, days: int = 90) -> dict:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        with db_session() as s:
            stmt = select(SurveyResponse).where(SurveyResponse.created_at >= since)
            if survey_id:
                stmt = stmt.where(SurveyResponse.survey_id == survey_id)
            rows = list(s.scalars(stmt))
        nps_scores = [r.score for r in rows if r.score_type == "nps" and r.score is not None]
        csat_scores = [r.score for r in rows if r.score_type == "csat" and r.score is not None]

        def nps(scores: list[int]) -> float | None:
            if not scores:
                return None
            promoters = sum(1 for x in scores if x >= 9)
            detractors = sum(1 for x in scores if x <= 6)
            return round(100 * (promoters - detractors) / len(scores), 1)

        by_ward: dict[str, list[int]] = defaultdict(list)
        by_dept: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            if r.score_type == "nps" and r.score is not None:
                by_ward[r.ward or "unknown"].append(r.score)
                by_dept[r.department or "general"].append(r.score)
        comments = [r.comment_redacted for r in rows if r.comment_redacted]
        theme_counts = Counter(t for c in comments for t in set(content_tokens(c)) if len(t) > 3)
        weekly: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            if r.score is not None and r.score_type == "nps":
                weekly[_aware(r.created_at).strftime("%G-W%V")].append(r.score)
        return {
            "responses": len(rows), "nps": nps(nps_scores),
            "csat_avg": round(sum(csat_scores) / len(csat_scores), 2) if csat_scores else None,
            "csat_satisfied_pct": round(100 * sum(1 for x in csat_scores if x >= 4) / len(csat_scores), 1)
            if csat_scores else None,
            "sentiment": Counter(r.sentiment for r in rows if r.sentiment).most_common(),
            "nps_by_ward": {w: nps(v) for w, v in by_ward.items()},
            "nps_by_department": {d: nps(v) for d, v in by_dept.items()},
            "nps_trend_weekly": {w: nps(v) for w, v in sorted(weekly.items())},
            "top_terms": theme_counts.most_common(15),
        }

    async def survey_ai_insights(self, survey_id: str, max_comments: int = 200) -> dict:
        """LLM theme extraction + executive summary (falls back to term frequency)."""
        with db_session() as s:
            comments = [c for (c,) in s.execute(select(SurveyResponse.comment_redacted)
                                                .where(SurveyResponse.survey_id == survey_id,
                                                       SurveyResponse.comment_redacted != "")
                                                .limit(max_comments)).all()]
        if not comments:
            return {"themes": [], "executive_summary": "No comments yet.", "recommended_actions": []}
        if self.gateway is not None and self.gateway.enabled:
            try:
                resp = await self.gateway.run_prompt("survey_insights", survey_name=survey_id,
                                                     comments="\n".join(f"- {c}" for c in comments),
                                                     max_tokens=1200)
                return resp.json()
            except Exception:
                log.warning("survey AI insights failed; returning term frequency", exc_info=True)
        terms = Counter(t for c in comments for t in set(content_tokens(c)) if len(t) > 3).most_common(8)
        return {"themes": [{"theme": t, "share": round(n / len(comments), 2)} for t, n in terms],
                "executive_summary": "LLM disabled - showing most frequent terms.", "recommended_actions": []}

    # -------------------------------------------------- recommendation engine
    def recommend_next(self, current_intent: str, citizen_ref: str | None = None, k: int = 2) -> list[str]:
        """Next-best-service recommendation via intent co-occurrence across conversations,
        excluding what the citizen already used; falls back to overall popularity."""
        since = datetime.now(timezone.utc) - timedelta(days=90)
        excluded = {current_intent, "greeting", "main_menu", "goodbye", "out_of_scope", "language_change",
                    "human_agent"}
        with db_session() as s:
            rows = s.execute(select(Message.conversation_id, Message.intent)
                             .where(Message.direction == "inbound", Message.intent.is_not(None),
                                    Message.created_at >= since)).all()
            used: set[str] = set()
            if citizen_ref:
                used = {i for (i,) in s.execute(
                    select(Message.intent).join(Conversation, Conversation.id == Message.conversation_id)
                    .where(Conversation.citizen_ref == citizen_ref, Message.intent.is_not(None))).all()}
        sessions: dict[str, set[str]] = defaultdict(set)
        for cid, intent in rows:
            sessions[cid].add(intent)
        co, popularity = Counter(), Counter()
        for intents in sessions.values():
            popularity.update(intents)
            if current_intent in intents:
                co.update(intents)
        ranked = [i for i, _ in (co.most_common() or popularity.most_common())
                  if i not in excluded and i not in used]
        return ranked[:k]
