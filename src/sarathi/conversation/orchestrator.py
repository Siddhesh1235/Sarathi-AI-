"""Dialog orchestrator - the per-message AI pipeline.

    inbound ─► media normalisation (STT / OCR / vision)
            ─► input moderation & safety (emergency fast-path)
            ─► language detection (sticky, citizen can override)
            ─► active workflow? ──► slot filling (grievance, lookups, survey, facility)
            ─► entity extraction + hybrid intent detection
            ─► routing: deterministic workflows | RAG | tool-calling agent
            ─► output moderation, hallucination control
            ─► frustration detection ─► human handoff offer
            ─► audit trail (PII-redacted) + analytics signals

Deterministic workflows handle transactional journeys (reliable, testable, cheap); the LLM
agent handles open-ended questions. Without any LLM configured the bot remains fully
functional using rules, local embeddings and extractive RAG.
"""

from __future__ import annotations

import re

from sarathi.agents.tools import ToolContext
from sarathi.conversation.models import InboundMessage, Location, Media, OutboundMessage, TurnResult
from sarathi.conversation.session import Session
from sarathi.conversation.ui import UI
from sarathi.core.logging import get_logger
from sarathi.db.models import Message
from sarathi.db.session import db_session
from sarathi.governance.audit import citizen_ref as make_citizen_ref
from sarathi.governance.moderation import ModerationAction
from sarathi.governance.pii import redact_pii
from sarathi.nlp.entities import Entities, extract_entities
from sarathi.nlp.language import detect_language
from sarathi.nlp.sentiment import analyze_sentiment
from sarathi.nlp.text import content_tokens, normalize

log = get_logger(__name__)

_CANCEL = {"cancel", "stop", "रद्द", "radd", "थांबा", "exit", "0"}
_MENU = {"menu", "मेनू", "main menu", "मुख्य मेनू", "help", "मदत"}
_YES = {"yes", "y", "ho", "hoy", "होय", "हो", "हाँ", "haan", "ha", "ok", "okay", "confirm", "btn:yes"}
_NO = {"no", "n", "nahi", "नाही", "नहीं", "nako", "नको", "btn:no"}
_SKIP = {"skip", "वगळा", "छोड़ें", "btn:skip", "nahi", "नाही", "no"}
_ID_LIKE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9/ -]{3,30}$")
LOOKUP_PROMPTS = {"application": "ask_application_number", "property": "ask_property_id",
                  "water": "ask_connection_number", "payment": "ask_transaction_id", "grievance": "grievance_ask_id"}
LOOKUP_ENTITY = {"application": "application_number", "property": "property_id",
                 "water": "water_connection_number", "payment": "transaction_id", "grievance": "grievance_id"}


class Orchestrator:
    def __init__(self, c):
        self.c = c
        self.ui = UI(c.catalog)

    # ================================================================ entry
    async def handle(self, msg: InboundMessage) -> TurnResult:
        ref = make_citizen_ref(msg.sender)
        session = self.c.sessions.get_or_create(ref, msg.channel)
        turn = TurnResult(replies=[], language=session.language)
        try:
            await self._process(msg, session, turn)
        except Exception:
            log.exception("turn failed")
            turn.replies = [self.ui.text("error_generic", session.language)]
            turn.handler = "error"
        turn.language = session.language
        self._record_outbound(session, turn)
        self.c.sessions.touch(session)
        return turn

    # ============================================================ pipeline
    async def _process(self, msg: InboundMessage, session: Session, turn: TurnResult) -> None:
        text = (msg.text or "").strip()

        # ---- 1. media normalisation -----------------------------------
        if msg.type == "audio" and msg.media:
            audio = await self.c.media_loader(msg.media)
            transcript = await self.c.voice.transcribe(audio, msg.media.mime_type, session.language) if audio else None
            if not transcript:
                turn.replies.append(self.ui.text("voice_unavailable", session.language))
                turn.handler = "voice_unavailable"
                self._record_inbound(session, msg, "[voice note]", turn)
                return
            text = transcript.text
            if not session.language_locked:
                session.language = transcript.language
            turn.replies.append(self.ui.text("voice_heard", session.language, text=text[:300]))

        if msg.interactive_id:
            text = msg.interactive_id

        # ---- 2. safety & moderation -----------------------------------
        if text and not text.startswith(("menu:", "btn:", "lang:")):
            mod = self.c.moderation.moderate(text)
            turn.moderation_flags = mod.flags
            if mod.action == ModerationAction.EMERGENCY:
                self._detect_language(session, text)
                self._record_inbound(session, msg, text, turn)
                await self._emergency(session, text, turn)
                return
            if mod.action == ModerationAction.BLOCK:
                self._record_inbound(session, msg, text, turn)
                turn.replies.append(self.ui.text("blocked", session.language))
                turn.handler = "blocked"
                return
            if mod.action == ModerationAction.WARN and "abuse" in mod.flags:
                turn.replies.append(self.ui.text("abuse_warning", session.language))

        # ---- 3. language ---------------------------------------------
        if text:
            self._detect_language(session, text)

        # ---- 4. sentiment / entities ---------------------------------
        sentiment = analyze_sentiment(text) if text and not text.startswith(("menu:", "btn:", "lang:")) else None
        if sentiment:
            turn.sentiment = sentiment.label
            session.negative_streak = session.negative_streak + 1 if sentiment.label == "negative" else 0
        entities = extract_entities(text, self.c.gis.ward_names()) if text else Entities()
        turn.entities = entities.values

        self._record_inbound(session, msg, text or f"[{msg.type}]", turn)
        session.add_turn("user", text or f"[{msg.type}]")

        # ---- 5. global commands --------------------------------------
        norm = normalize(text)
        if text.startswith("lang:"):
            return self._set_language(session, text.split(":", 1)[1], turn)
        if norm in _MENU or text == "btn:menu":
            session.end_workflow()
            turn.replies.extend(self.ui.main_menu(session.language))
            turn.handler, turn.intent = "menu", "main_menu"
            return
        if session.workflow and (norm in _CANCEL or text == "btn:cancel"):
            session.end_workflow()
            turn.replies.append(self.ui.text("cancelled", session.language))
            turn.handler = "cancel"
            return
        if text == "btn:human":
            return await self._handoff(session, "citizen_request", turn)

        # ---- 6. active workflow --------------------------------------
        if session.workflow:
            consumed = await self._continue_workflow(session, msg, text, entities, turn)
            if consumed:
                self._post_process(session, turn)
                return

        # ---- 7. non-text without workflow ----------------------------
        if msg.type in ("image", "video") and msg.media:
            session.start_workflow("grievance", stage="description")
            await self._grievance_media(session, msg, turn)
            if msg.media.caption and len(content_tokens(msg.media.caption)) >= 3:
                session.slots["description"] = msg.media.caption
                session.slots["stage"] = "location"
                turn.replies.append(self.ui.location_request("grievance_ask_location", session.language))
            else:
                turn.replies.append(self.ui.text("grievance_ask_description", session.language))
            turn.handler, turn.intent = "grievance_media", "grievance_register"
            return
        if msg.type == "document" and msg.media:
            return await self._document(session, msg, turn)
        if msg.type == "location" and msg.location:
            session.start_workflow("facility", lat=msg.location.latitude, lon=msg.location.longitude)
            return await self._facility(session, Entities(), turn)

        # ---- 8. intent routing ---------------------------------------
        if text.startswith("menu:"):
            intent, confidence, method = text.split(":", 1)[1], 1.0, "menu"
        else:
            result = await self.c.intents.classify(text, entities, session.history_text(4, include_latest=False))
            intent, confidence, method = result.intent, result.confidence, result.method
        turn.intent, turn.intent_confidence = intent, confidence
        session.last_intent = intent
        log.info("intent resolved", extra={"intent": intent, "event": method})
        await self._route(intent, session, text, entities, turn)
        self._post_process(session, turn)

    # ============================================================= routing
    async def _route(self, intent: str, session: Session, text: str, entities: Entities, turn: TurnResult) -> None:
        lang = session.language
        if intent == "greeting":
            turn.replies.extend(self.ui.main_menu(lang, with_welcome=True))
        elif intent == "main_menu":
            turn.replies.extend(self.ui.main_menu(lang))
        elif intent == "language_change":
            turn.replies.append(self.ui.language_picker())
        elif intent == "goodbye":
            turn.replies.append(self.ui.text("goodbye", lang))
        elif intent == "human_agent":
            await self._handoff(session, "citizen_request", turn)
        elif intent == "application_status":
            await self._lookup(session, "application", entities, turn)
        elif intent == "grievance_status":
            if not entities.get("grievance_id"):  # default to the citizen's latest complaint
                mine = self.c.grievance.citizen_grievances(session.citizen_ref, 1)
                if mine:
                    entities.values["grievance_id"] = mine[0]["id"]
            await self._lookup(session, "grievance", entities, turn)
        elif intent == "property_tax":
            await self._lookup(session, "property", entities, turn)
        elif intent == "water_bill":
            await self._lookup(session, "water", entities, turn)
        elif intent == "payment_status":
            await self._lookup(session, "payment", entities, turn)
        elif intent == "grievance_register":
            await self._grievance_start(session, text, turn)
        elif intent == "survey_feedback":
            session.start_workflow("survey", stage="score", survey_id="general_nps")
            turn.replies.append(self.ui.text("survey_ask_score", lang))
        elif intent == "facility_locator":
            session.start_workflow("facility", facility_type=entities.get("facility_type"))
            await self._facility(session, entities, turn)
        else:  # service_info, office_info, out_of_scope, anything open-ended
            await self._answer(session, text, intent, turn)
        turn.handler = turn.handler or intent

    # ======================================================== workflows
    async def _continue_workflow(self, session: Session, msg: InboundMessage, text: str, entities: Entities,
                                 turn: TurnResult) -> bool:
        wf = session.workflow
        turn.intent = turn.intent or f"wf:{wf}"
        if wf == "lookup":
            return await self._lookup_continue(session, text, entities, turn)
        if wf == "grievance":
            return await self._grievance_continue(session, msg, text, turn)
        if wf == "survey":
            return self._survey_continue(session, text, turn)
        if wf == "facility":
            if msg.type == "location" and msg.location:
                session.slots.update(lat=msg.location.latitude, lon=msg.location.longitude)
            elif text:
                session.slots["locality"] = text
            await self._facility(session, entities, turn)
            return True
        session.end_workflow()
        return False

    # ---------------------------------------------------------- lookups
    async def _lookup(self, session: Session, kind: str, entities: Entities, turn: TurnResult) -> None:
        value = entities.get(LOOKUP_ENTITY[kind])
        if value:
            await self._lookup_execute(session, kind, value, turn)
        else:
            session.start_workflow("lookup", kind=kind, attempts=0)
            turn.replies.append(self.ui.text(LOOKUP_PROMPTS[kind], session.language))
            turn.handler = f"lookup_{kind}_ask"

    async def _lookup_continue(self, session: Session, text: str, entities: Entities, turn: TurnResult) -> bool:
        kind = session.slots["kind"]
        value = entities.get(LOOKUP_ENTITY[kind])
        if not value and _ID_LIKE.match(text or "") and any(ch.isdigit() for ch in text):
            value = text.strip().upper().replace(" ", "")
        if not value:
            session.slots["attempts"] = session.slots.get("attempts", 0) + 1
            if session.slots["attempts"] >= 2:  # citizen moved on - release the workflow
                session.end_workflow()
                return False
            turn.replies.append(self.ui.text(LOOKUP_PROMPTS[kind], session.language))
            turn.handler = f"lookup_{kind}_reask"
            return True
        session.end_workflow()
        await self._lookup_execute(session, kind, value, turn)
        return True

    async def _lookup_execute(self, session: Session, kind: str, value: str, turn: TurnResult) -> None:
        lang, svc = session.language, self.c.integrations
        turn.handler = f"lookup_{kind}"
        if kind == "application":
            r = await svc.application_status(value)
            turn.replies.append(self.ui.text("application_status_result", lang, number=value, service=r["service"],
                                             status=r["status"], updated=r["updated"], remarks=r.get("remarks", ""))
                                if r else self.ui.text("application_not_found", lang, number=value))
        elif kind == "grievance":
            r = self.c.grievance.status(value)
            if not r:
                turn.replies.append(self.ui.text("grievance_not_found", lang, id=value))
            else:
                eta = f"⏱ {r['due_by'][:16].replace('T', ' ')}" if r["status"] not in ("resolved", "closed") else ""
                turn.replies.append(self.ui.text("grievance_status_result", lang, id=r["id"],
                                                 category=r["category"].replace("_", " ").title(),
                                                 status=r["status"].replace("_", " ").title(),
                                                 department=r["department"], created=r["created"], eta=eta))
        elif kind in ("property", "water"):
            r = await (svc.property_dues(value) if kind == "property" else svc.water_dues(value))
            if not r:
                turn.replies.append(self.ui.text("record_not_found", lang, id=value))
                return
            amount = r.get("amount", 0) or 0
            if kind == "property":
                turn.replies.append(self.ui.text("property_dues", lang, id=value, owner=r.get("owner", "-"),
                                                 amount=f"{amount:,.2f}", due_date=r.get("due_date", "-")))
            else:
                turn.replies.append(self.ui.text("water_dues", lang, id=value, amount=f"{amount:,.2f}",
                                                 period=r.get("period", "-"), due_date=r.get("due_date", "-")))
            if amount > 0:
                link = await svc.create_payment_link("property_tax" if kind == "property" else "water_bill",
                                                     value, amount)
                turn.replies.append(self.ui.text("payment_link", lang, url=link["url"],
                                                 minutes=link.get("expires_minutes", 30)))
            else:
                turn.replies.append(self.ui.text("no_dues", lang))
        elif kind == "payment":
            r = await svc.payment_status(value)
            if not r:
                turn.replies.append(self.ui.text("record_not_found", lang, id=value))
            else:
                turn.replies.append(self.ui.text("payment_status_result", lang, id=value, status=r["status"],
                                                 amount=f"{r.get('amount', 0):,.2f}", date=r.get("date", "-"),
                                                 receipt=r.get("receipt_url") or ""))

    # -------------------------------------------------------- grievance
    async def _grievance_start(self, session: Session, text: str, turn: TurnResult) -> None:
        session.start_workflow("grievance", stage="description")
        # If the opening message already describes the problem, don't ask again.
        if text and not text.startswith("menu:") and len(content_tokens(text)) >= 3:
            session.slots["description"] = text
            if place := self.c.gis.find_place_in_text(text):
                session.slots["locality"] = place.ward
            session.slots["stage"] = "location"
            turn.replies.append(self.ui.location_request("grievance_ask_location", session.language))
        else:
            turn.replies.append(self.ui.text("grievance_ask_description", session.language))
        turn.handler = "grievance_start"

    async def _grievance_media(self, session: Session, msg: InboundMessage, turn: TurnResult) -> None:
        media = msg.media
        session.slots.setdefault("media", []).append({"media_id": media.media_id, "mime": media.mime_type})
        if msg.type == "image":
            data = await self.c.media_loader(media)
            if data:
                analysis = await self.c.vision.analyze_complaint_image(data, media.mime_type, media.caption,
                                                                       self.c.grievance.categories)
                if analysis:
                    session.slots["image_analysis"] = analysis

    async def _grievance_continue(self, session: Session, msg: InboundMessage, text: str, turn: TurnResult) -> bool:
        lang, slots = session.language, session.slots
        stage = slots.get("stage", "description")
        turn.intent = "grievance_register"

        if msg.type in ("image", "video") and msg.media:
            await self._grievance_media(session, msg, turn)
            if stage == "photo":
                return await self._grievance_confirm(session, turn)
            if stage == "description" and msg.media.caption:
                text = msg.media.caption
            elif stage == "description":
                turn.replies.append(self.ui.text("grievance_ask_description", lang))
                return True

        if stage == "description":
            if not text or len(content_tokens(text)) < 2:
                turn.replies.append(self.ui.text("grievance_ask_description", lang))
                return True
            slots["description"] = text
            slots["stage"] = "location"
            turn.replies.append(self.ui.location_request("grievance_ask_location", lang))
            turn.handler = "grievance_description"
            return True

        if stage == "location":
            if msg.type == "location" and msg.location:
                slots.update(lat=msg.location.latitude, lon=msg.location.longitude,
                             locality=msg.location.address or msg.location.name or slots.get("locality"))
            elif text and normalize(text) not in _SKIP:
                slots["locality"] = text
            slots["stage"] = "photo"
            if slots.get("media"):
                return await self._grievance_confirm(session, turn)
            turn.replies.append(self.ui.buttons(self.ui.t("grievance_ask_photo", lang), lang, ["skip", "cancel"]))
            turn.handler = "grievance_location"
            return True

        if stage == "photo":
            return await self._grievance_confirm(session, turn)

        if stage == "confirm":
            answer = normalize(text)
            if answer in _YES:
                return await self._grievance_register(session, turn)
            if answer in _NO:
                session.end_workflow()
                turn.replies.append(self.ui.text("grievance_cancelled", lang))
                turn.handler = "grievance_cancelled"
                return True
            turn.replies.append(self.ui.buttons(self.ui.t("grievance_confirm", lang, **slots["confirm_view"]),
                                                lang, ["yes", "no"]))
            return True
        return False

    async def _grievance_confirm(self, session: Session, turn: TurnResult) -> bool:
        slots, lang = session.slots, session.language
        triage = await self.c.grievance.triage(slots["description"], slots.get("image_analysis"))
        slots["triage"] = triage
        slots["stage"] = "confirm"
        location = slots.get("locality") or (f"{slots['lat']:.5f}, {slots['lon']:.5f}" if slots.get("lat") else "-")
        view = {"category": triage.category.replace("_", " ").title(), "department": triage.department,
                "location": location, "summary": triage.summary[:200]}
        slots["confirm_view"] = view
        turn.replies.append(self.ui.buttons(self.ui.t("grievance_confirm", lang, **view), lang, ["yes", "no"]))
        turn.handler = "grievance_confirm"
        return True

    async def _grievance_register(self, session: Session, turn: TurnResult) -> bool:
        slots, lang = session.slots, session.language
        result = await self.c.grievance.register(
            citizen_ref=session.citizen_ref, description=slots["description"], language=lang,
            lat=slots.get("lat"), lon=slots.get("lon"), locality_text=slots.get("locality"),
            media=slots.get("media"), triage=slots.get("triage"), image_analysis=slots.get("image_analysis"))
        session.end_workflow()
        turn.replies.append(self.ui.text("grievance_registered", lang, id=result["id"],
                                         department=result["department"],
                                         sla=self.ui.sla_text(result["sla_hours"], lang)))
        if result.get("duplicate_of"):
            master = self.c.grievance.status(result["duplicate_of"]) or {}
            turn.replies.append(self.ui.text("grievance_duplicate", lang, id=result["duplicate_of"],
                                             status=str(master.get("status", "-")).replace("_", " ")))
        turn.handler = "grievance_registered"
        turn.entities = {**turn.entities, "grievance_id": result["id"]}
        if result["priority"] == "P1":  # life-safety issues also go to a human immediately
            await self._handoff(session, "p1_grievance", turn, priority="P1", silent=True)
        return True

    # ------------------------------------------------------------ survey
    def _survey_continue(self, session: Session, text: str, turn: TurnResult) -> bool:
        slots, lang = session.slots, session.language
        if slots["stage"] == "score":
            digits = re.findall(r"\d+", text or "")
            score = int(digits[0]) if digits else None
            max_score = 5 if slots.get("score_type") == "csat" else 10
            if score is None or not 0 <= score <= max_score:
                turn.replies.append(self.ui.text("survey_invalid_score", lang))
                return True
            slots.update(score=score, stage="comment")
            turn.replies.append(self.ui.buttons(self.ui.t("survey_ask_comment", lang), lang, ["skip"]))
            return True
        comment = "" if normalize(text) in _SKIP else text
        self.c.analytics.record_survey_response(
            survey_id=slots.get("survey_id", "general_nps"), citizen_ref=session.citizen_ref, score=slots["score"],
            score_type=slots.get("score_type", "nps"), comment=comment, language=lang,
            department=slots.get("department"), ward=slots.get("ward"))
        session.end_workflow()
        turn.replies.append(self.ui.text("survey_thanks", lang))
        turn.handler = "survey_completed"
        return True

    # ---------------------------------------------------------- facility
    async def _facility(self, session: Session, entities: Entities, turn: TurnResult) -> None:
        slots, lang, gis = session.slots, session.language, self.c.gis
        ftype = slots.get("facility_type") or entities.get("facility_type")
        slots["facility_type"] = ftype
        found = []
        if slots.get("lat") is not None:
            found = [(f, d) for f, d in gis.nearest_facilities(slots["lat"], slots["lon"], ftype)]
        elif slots.get("locality") or entities.get("ward"):
            area = gis.find_place_in_text(slots.get("locality") or entities.get("ward"))
            if area:
                found = [(f, None) for f in gis.facilities_in_ward(area.ward, ftype)[:3]]
        else:
            turn.replies.append(self.ui.location_request("facility_ask_location", lang))
            turn.handler = "facility_ask_location"
            return
        session.end_workflow()
        if not found:
            turn.replies.append(self.ui.text("facility_none", lang))
        else:
            items = "\n".join(
                f"• *{f.name}*\n  {f.address}" + (f" ({d / 1000:.1f} km)" if d is not None else "")
                + (f"\n  🕒 {f.timings}" if f.timings else "")
                + f"\n  📍 https://maps.google.com/?q={f.lat},{f.lon}"
                for f, d in found)
            turn.replies.append(self.ui.text("facility_results", lang, items=items))
        turn.handler = "facility_results"

    # ======================================================= open answers
    async def _answer(self, session: Session, text: str, intent: str, turn: TurnResult) -> None:
        lang = session.language
        if intent == "office_info" and (area := self.c.gis.find_place_in_text(text)):
            office = self.c.gis.offices["ward_offices"].get(area.ward_office, {})
            hq = self.c.gis.offices["headquarters"]
            body = (f"🏢 *{area.ward_office}* ({office.get('area', area.ward)})\n"
                    f"{office.get('address') or hq['address']}\n"
                    f"🕒 {office.get('working_hours') or hq['working_hours']}\n🌐 {hq['website']}")
            turn.replies.append(self.ui.raw(body))
            turn.handler = "office_info"
            return

        rag = await self.c.rag.answer(text, lang, session.history_text(4, include_latest=False))
        if rag.found:
            answer = rag.text
            if rag.method == "extractive" and lang != "en":
                answer = await self.c.translator.translate(answer, lang, source_language="en")
            footer = self.ui.t("sources_footer", lang, sources=", ".join(dict.fromkeys(p.title for p in rag.sources)))
            turn.replies.append(OutboundMessage(type="text", text=answer, footer=footer[:60]))
            turn.sources = [{"doc_id": p.doc_id, "title": p.title, "score": p.score} for p in rag.sources]
            turn.grounding_score = rag.grounding_score
            turn.handler = f"rag_{rag.method}"
            return

        if self.c.agent.available:
            ctx = ToolContext(citizen_ref=session.citizen_ref, conversation_id=session.conversation_id,
                              language=lang, transcript=session.history_text(10))
            result = await self.c.agent.run(text, ctx, list(session.history)[:-1])
            if result.text:
                turn.replies.append(self.ui.raw(result.text))
                turn.handler = "agent"
                turn.sources = [{"tool": t} for t in result.tools_used]
                return

        key = "out_of_scope" if intent == "out_of_scope" else "no_answer"
        turn.replies.append(self.ui.buttons(self.ui.t(key, lang), lang, ["human", "menu"]))
        turn.handler = "no_answer"

    # ============================================== safety & escalation
    async def _emergency(self, session: Session, text: str, turn: TurnResult) -> None:
        contacts = self.c.moderation.emergency_contacts
        turn.replies.append(self.ui.text("emergency", session.language, **contacts))
        turn.intent, turn.handler = "emergency", "emergency"
        session.end_workflow()
        await self._handoff(session, "emergency", turn, priority="P1", silent=True)

    async def _handoff(self, session: Session, reason: str, turn: TurnResult, priority: str = "P3",
                       silent: bool = False) -> None:
        ticket = await self.c.handoff.create(conversation_id=session.conversation_id, citizen_ref=session.citizen_ref,
                                             reason=reason, transcript=session.history_text(12),
                                             language=session.language, priority=priority)
        turn.handoff_ticket = ticket
        if not silent:
            turn.replies.append(self.ui.text("handoff_created", session.language, ref=ticket[:8].upper()))
            turn.handler = "handoff"
        session.end_workflow()

    def _post_process(self, session: Session, turn: TurnResult) -> None:
        """Proactive human-handoff offer when the citizen is repeatedly frustrated."""
        if session.negative_streak >= 2 and not session.slots.get("_offered_human") and not turn.handoff_ticket \
                and not session.workflow:
            turn.replies.append(self.ui.buttons(self.ui.t("offer_human", session.language), session.language,
                                                ["human", "menu"]))
            session.slots["_offered_human"] = True
            session.negative_streak = 0

    # ============================================================ helpers
    def _detect_language(self, session: Session, text: str) -> None:
        if session.language_locked or text.startswith(("menu:", "btn:", "lang:")):
            return
        result = detect_language(text, default=session.language)
        if result.confidence >= 0.6 and len(content_tokens(text)) >= 2:
            session.language = result.language

    def _set_language(self, session: Session, lang: str, turn: TurnResult) -> None:
        if lang in ("mr", "en", "hi"):
            session.language, session.language_locked = lang, True
        turn.replies.append(self.ui.text("language_set", session.language))
        turn.replies.extend(self.ui.main_menu(session.language))
        turn.handler, turn.intent = "language_set", "language_change"

    async def _document(self, session: Session, msg: InboundMessage, turn: TurnResult) -> None:
        data = await self.c.media_loader(msg.media)
        doc_type = session.slots.get("expected_document", "generic")
        result = await self.c.vision.extract(data, msg.media.mime_type, doc_type) if data else None
        if result and result.method != "none" and any(result.fields.values()):
            fields = "\n".join(f"• {k.replace('_', ' ').title()}: {v}" for k, v in result.fields.items() if v)
            turn.replies.append(self.ui.text("document_extracted", session.language,
                                             doc_type=result.document_type, fields=fields))
        else:
            turn.replies.append(self.ui.text("media_unavailable", session.language))
        turn.handler, turn.intent = "document", "document_upload"

    # ------------------------------------------------------- audit trail
    def _record_inbound(self, session: Session, msg: InboundMessage, text: str, turn: TurnResult) -> None:
        with db_session() as s:
            s.add(Message(conversation_id=session.conversation_id, direction="inbound", message_type=msg.type,
                          text_redacted=redact_pii(text).text[:4000], language=session.language,
                          entities={k: redact_pii(v).text for k, v in turn.entities.items()},
                          sentiment=turn.sentiment, moderation_flags=turn.moderation_flags))

    def _record_outbound(self, session: Session, turn: TurnResult) -> None:
        if not turn.replies:
            return
        with db_session() as s:
            # Back-fill the classified intent on the latest inbound row for analytics.
            last_in = s.query(Message).filter(Message.conversation_id == session.conversation_id,
                                              Message.direction == "inbound") \
                .order_by(Message.created_at.desc()).first()
            if last_in is not None:
                last_in.intent = turn.intent
                last_in.intent_confidence = turn.intent_confidence
                last_in.handler = turn.handler
            text = "\n---\n".join(r.text for r in turn.replies if r.text)
            s.add(Message(conversation_id=session.conversation_id, direction="outbound",
                          message_type=turn.replies[-1].type, text_redacted=redact_pii(text).text[:4000],
                          language=session.language, intent=turn.intent, handler=turn.handler,
                          sources=turn.sources, grounding_score=turn.grounding_score))
        session.add_turn("assistant", turn.replies[-1].text)

