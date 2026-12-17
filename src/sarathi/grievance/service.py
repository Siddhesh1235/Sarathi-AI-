"""Grievance AI: categorisation, prioritisation, department mapping, workflow routing,
duplicate identification, AI summaries and SLA-based escalation generation.

Decision layers (each auditable):
* rules     - configured multilingual keywords + P1 safety triggers
* semantic  - embedding similarity to category descriptions
* LLM       - ``grievance_triage`` prompt (when enabled); never overrides a safety trigger
* vision    - optional photo analysis contributes category evidence
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from sarathi.core.config import CONFIG_DIR, Settings
from sarathi.core.logging import get_logger
from sarathi.db.models import GrievanceRecord
from sarathi.db.session import db_session
from sarathi.gis.service import GISService, haversine_m
from sarathi.governance.pii import redact_pii
from sarathi.llm.embeddings import Embedder
from sarathi.nlp.sentiment import analyze_sentiment
from sarathi.nlp.text import normalize, split_sentences, truncate

log = get_logger(__name__)
PRIORITY_ORDER = ["P1", "P2", "P3", "P4"]
OPEN_STATUSES = ("registered", "assigned", "in_progress", "reopened", "queued_sync")


@dataclass
class TriageResult:
    category: str
    department: str
    priority: str
    priority_score: float
    sla_hours: int
    summary: str
    sub_category: str = ""
    safety_risk: bool = False
    confidence: float = 0.0
    method: str = "rules"
    sentiment: str = "neutral"
    signals: list[str] = field(default_factory=list)


def _more_urgent(a: str, b: str) -> str:
    return a if PRIORITY_ORDER.index(a) <= PRIORITY_ORDER.index(b) else b


def _bump(priority: str) -> str:
    return PRIORITY_ORDER[max(0, PRIORITY_ORDER.index(priority) - 1)]


class GrievanceService:
    def __init__(self, embedder: Embedder, gateway, gis: GISService, integrations, settings: Settings,
                 taxonomy_path: Path | None = None):
        self.embedder = embedder
        self.gateway = gateway
        self.gis = gis
        self.integrations = integrations
        self.settings = settings
        with open(taxonomy_path or CONFIG_DIR / "taxonomy" / "grievance_categories.yaml", encoding="utf-8") as fh:
            self.taxonomy = yaml.safe_load(fh)
        self.categories: dict[str, dict] = self.taxonomy["categories"]
        self.escalation_matrix: list[dict] = self.taxonomy["escalation_matrix"]
        self.sla_multiplier: dict[str, float] = self.taxonomy["priority_sla_multiplier"]
        self._p1 = [normalize(t) for t in self.taxonomy.get("p1_triggers", [])]
        self._cat_matrix: np.ndarray | None = None

    # -------------------------------------------------------------- triage
    async def _category_vectors(self) -> np.ndarray:
        if self._cat_matrix is None:
            texts = [f"{cid} {c['description']} {' '.join(map(str, c.get('keywords', [])))}"
                     for cid, c in self.categories.items()]
            self._cat_matrix = await self.embedder.embed(texts)
        return self._cat_matrix

    def _rule_category(self, text: str) -> tuple[str | None, int]:
        norm = normalize(text)
        best, best_hits = None, 0
        for cid, cat in self.categories.items():
            hits = sum(1 for kw in cat.get("keywords", []) if normalize(str(kw)) in norm)
            if hits > best_hits:
                best, best_hits = cid, hits
        return best, best_hits

    def effective_sla(self, category: str, priority: str) -> int:
        base = self.categories.get(category, self.categories["other"])["sla_hours"]
        return max(4, int(round(base * self.sla_multiplier.get(priority, 1.0))))

    async def triage(self, description: str, image_analysis: dict | None = None) -> TriageResult:
        signals: list[str] = []
        rule_cat, hits = self._rule_category(description)
        if rule_cat:
            signals.append(f"keywords:{rule_cat}x{hits}")

        sims = (await self._category_vectors()) @ (await self.embedder.embed_one(description))
        cat_ids = list(self.categories)
        sem_cat = cat_ids[int(np.argmax(sims))]
        sem_conf = float(np.max(sims))

        if rule_cat:
            category, confidence, method = rule_cat, min(0.95, 0.6 + 0.1 * hits), "rules"
        elif sem_conf >= 0.2:
            category, confidence, method = sem_cat, sem_conf, "semantic"
        else:
            category, confidence, method = "other", sem_conf, "default"

        if image_analysis and image_analysis.get("category") in self.categories and method != "rules":
            category, method = image_analysis["category"], "vision"
            signals.append(f"vision:{category}")

        sentiment = analyze_sentiment(description)
        norm = normalize(description)
        safety = any(t in norm for t in self._p1)
        priority = self.categories[category].get("default_priority", "P3")
        if safety:
            priority = "P1"
            signals.append("safety_trigger")
        elif sentiment.urgency == "high":
            priority = _bump(priority)
            signals.append("high_distress")
        if image_analysis and image_analysis.get("severity") == "high" and priority != "P1":
            priority = _bump(priority)
            signals.append("vision_severity_high")

        summary = truncate(split_sentences(description)[0] if description else "", 160)
        sub_category = ""

        if self.gateway is not None and self.gateway.enabled:
            llm = await self._llm_triage(description)
            if llm:
                signals.append("llm")
                if llm.get("category") in self.categories and float(llm.get("confidence", 0)) >= confidence:
                    category, confidence, method = llm["category"], float(llm["confidence"]), "llm"
                llm_priority = llm.get("priority") if llm.get("priority") in PRIORITY_ORDER else None
                if llm_priority:
                    # LLM may raise urgency; P1 additionally needs a safety signal.
                    if llm_priority == "P1" and not (llm.get("safety_risk") or safety):
                        llm_priority = "P2"
                    priority = _more_urgent(priority, llm_priority)
                safety = safety or bool(llm.get("safety_risk"))
                summary = llm.get("summary_en") or summary
                sub_category = llm.get("sub_category", "")

        base_score = {"P1": 0.95, "P2": 0.75, "P3": 0.5, "P4": 0.25}[priority]
        score = base_score + (0.05 if sentiment.label == "negative" else 0)
        return TriageResult(category=category, department=self.categories[category]["department"],
                            priority=priority, priority_score=round(min(score, 1.0), 3),
                            sla_hours=self.effective_sla(category, priority), summary=summary,
                            sub_category=sub_category, safety_risk=safety, confidence=round(confidence, 3),
                            method=method, sentiment=sentiment.label, signals=signals)

    async def _llm_triage(self, description: str) -> dict | None:
        catalogue = "\n".join(f"- {cid}: {c['description']}" for cid, c in self.categories.items())
        try:
            return (await self.gateway.run_prompt("grievance_triage", categories=catalogue,
                                                  description=description)).json()
        except Exception:
            log.warning("LLM grievance triage failed; using rules/semantic", exc_info=True)
            return None

    # ---------------------------------------------------------- duplicates
    async def find_duplicates(self, description: str, category: str, lat: float | None, lon: float | None,
                              ward: str | None, vector: np.ndarray | None = None) -> list[dict]:
        vector = vector if vector is not None else await self.embedder.embed_one(description)
        since = datetime.now(timezone.utc) - timedelta(hours=self.settings.duplicate_window_hours)
        with db_session() as s:
            candidates = list(s.scalars(
                select(GrievanceRecord).where(GrievanceRecord.category == category,
                                              GrievanceRecord.status.in_(OPEN_STATUSES),
                                              GrievanceRecord.duplicate_of.is_(None),
                                              GrievanceRecord.created_at >= since)))
        matches = []
        for g in candidates:
            if not g.embedding:
                continue
            sim = float(np.dot(vector, np.asarray(g.embedding, dtype=np.float32)))
            if lat is not None and lon is not None and g.latitude is not None and g.longitude is not None:
                dist = haversine_m(lat, lon, g.latitude, g.longitude)
                # Same category + very close location is strong evidence even with different wording.
                threshold = self.settings.duplicate_similarity - (0.25 if dist <= 50 else 0.0)
                if dist <= self.settings.duplicate_radius_meters and sim >= threshold:
                    matches.append({"id": g.id, "similarity": round(sim, 3), "distance_m": round(dist),
                                    "status": g.status})
            elif ward and g.ward == ward and sim >= self.settings.duplicate_similarity + 0.08:
                matches.append({"id": g.id, "similarity": round(sim, 3), "distance_m": None, "status": g.status})
        return sorted(matches, key=lambda m: m["similarity"], reverse=True)

    # ------------------------------------------------------------ register
    def _next_id(self, session) -> str:
        year = datetime.now(timezone.utc).year
        prefix = f"PCMC-GRV-{year}-"
        count = session.scalar(select(func.count()).select_from(GrievanceRecord)
                               .where(GrievanceRecord.id.like(f"{prefix}%"))) or 0
        return f"{prefix}{count + 1:06d}"

    async def register(self, *, citizen_ref: str, description: str, language: str, lat: float | None = None,
                       lon: float | None = None, locality_text: str | None = None, media: list | None = None,
                       triage: TriageResult | None = None, image_analysis: dict | None = None) -> dict:
        triage = triage or await self.triage(description, image_analysis)
        hint = None
        if locality_text and (area := self.gis.find_place_in_text(locality_text)):
            hint = area.ward
        routing = self.gis.route(lat, lon, hint)
        vector = await self.embedder.embed_one(description)
        duplicates = await self.find_duplicates(description, triage.category, lat, lon, routing["ward"], vector)
        duplicate_of = duplicates[0]["id"] if duplicates else None
        redacted = redact_pii(description).text

        for attempt in range(3):
            try:
                with db_session() as s:
                    gid = self._next_id(s)
                    record = GrievanceRecord(
                        id=gid, citizen_ref=citizen_ref, description_redacted=redacted, summary=triage.summary,
                        language=language, category=triage.category, sub_category=triage.sub_category,
                        department=triage.department, priority=triage.priority,
                        priority_score=triage.priority_score, sentiment=triage.sentiment,
                        latitude=lat, longitude=lon, ward=routing["ward"], zone=routing["zone"],
                        media=media or [], duplicate_of=duplicate_of, embedding=vector.tolist(),
                        sla_hours=triage.sla_hours,
                    )
                    s.add(record)
                    if duplicate_of:
                        master = s.get(GrievanceRecord, duplicate_of)
                        if master:  # every linked report raises the master's urgency
                            master.priority_score = min(1.0, master.priority_score + 0.05)
                            # autoflush includes the record just added in this count
                            linked = s.scalar(select(func.count()).select_from(GrievanceRecord)
                                              .where(GrievanceRecord.duplicate_of == duplicate_of)) or 0
                            if linked == 4 and master.priority != "P1":  # bump once at 5 reports
                                master.priority = _bump(master.priority)
                break
            except IntegrityError:
                if attempt == 2:
                    raise
        payload = {"id": gid, "category": triage.category, "department": triage.department,
                   "priority": triage.priority, "summary": triage.summary, "description": redacted,
                   "ward": routing["ward"], "zone": routing["zone"], "latitude": lat, "longitude": lon,
                   "locality": locality_text, "media": media or [], "duplicate_of": duplicate_of,
                   "sla_hours": triage.sla_hours, "language": language, "source": "sarathi_whatsapp"}
        try:
            external = await self.integrations.push_grievance(payload)
            log.info("grievance %s pushed to GMS as %s", gid, external)
        except Exception:
            log.exception("GMS push failed for %s - queued for retry", gid)
            with db_session() as s:
                s.get(GrievanceRecord, gid).status = "queued_sync"
        return {**payload, "triage": asdict(triage), "routing": routing, "duplicates": duplicates}

    # -------------------------------------------------------------- status
    def status(self, grievance_id: str) -> dict | None:
        gid = re.sub(r"\s+", "-", grievance_id.strip().upper())
        with db_session() as s:
            g = s.get(GrievanceRecord, gid)
            if not g:
                return None
            due = g.created_at.replace(tzinfo=g.created_at.tzinfo or timezone.utc) + timedelta(hours=g.sla_hours)
            return {"id": g.id, "category": g.category, "department": g.department, "status": g.status,
                    "priority": g.priority, "ward": g.ward, "created": g.created_at.date().isoformat(),
                    "due_by": due.isoformat(), "duplicate_of": g.duplicate_of, "summary": g.summary,
                    "escalation_level": g.escalation_level}

    def citizen_grievances(self, citizen_ref: str, limit: int = 5) -> list[dict]:
        with db_session() as s:
            rows = s.scalars(select(GrievanceRecord).where(GrievanceRecord.citizen_ref == citizen_ref)
                             .order_by(GrievanceRecord.created_at.desc()).limit(limit))
            return [{"id": g.id, "category": g.category, "status": g.status,
                     "created": g.created_at.date().isoformat()} for g in rows]

    def update_status(self, grievance_id: str, status: str) -> dict | None:
        """Called by the GMS webhook. Returns a follow-up action (e.g. post-grievance survey)."""
        with db_session() as s:
            g = s.get(GrievanceRecord, grievance_id)
            if not g:
                return None
            g.status = status
            if status in ("resolved", "closed"):
                g.closed_at = datetime.now(timezone.utc)
                return {"action": "post_grievance_survey", "citizen_ref": g.citizen_ref, "id": g.id,
                        "language": g.language}
        return {"action": "notify_status", "id": grievance_id}

    # ---------------------------------------------------------- escalation
    def escalation_sweep(self, now: datetime | None = None) -> list[dict]:
        """Generate escalations for grievances breaching SLA thresholds (run every 15 min)."""
        now = now or datetime.now(timezone.utc)
        events: list[dict] = []
        with db_session() as s:
            for g in s.scalars(select(GrievanceRecord).where(GrievanceRecord.status.in_(OPEN_STATUSES),
                                                             GrievanceRecord.duplicate_of.is_(None))):
                created = g.created_at if g.created_at.tzinfo else g.created_at.replace(tzinfo=timezone.utc)
                elapsed_pct = (now - created).total_seconds() / 3600 / max(g.sla_hours, 1) * 100
                due_level = max((e["level"] for e in self.escalation_matrix if elapsed_pct >= e["at_sla_pct"]),
                                default=0)
                if due_level > g.escalation_level:
                    g.escalation_level = due_level
                    role = next(e["role"] for e in self.escalation_matrix if e["level"] == due_level)
                    events.append({"id": g.id, "level": due_level, "escalate_to": role, "department": g.department,
                                   "ward": g.ward, "elapsed_pct_of_sla": round(elapsed_pct), "priority": g.priority})
        return events
