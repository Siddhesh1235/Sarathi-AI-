"""Tool registry: every capability the AI may invoke, with JSON-schema contracts.

One definition serves three consumers: the in-process LLM agent, the MCP server and the
admin "AI playground". Handlers return JSON-serialisable dicts; they never raise to the
model - errors are returned as ``{"error": ...}`` so the model can recover gracefully.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass

from sarathi.core.logging import get_logger
from sarathi.llm.base import ToolSpec

log = get_logger(__name__)


@dataclass
class ToolContext:
    citizen_ref: str = "mcp-client"
    conversation_id: str | None = None
    language: str = "en"
    transcript: str = ""


Handler = Callable[[ToolContext, dict], Awaitable[dict]]


@dataclass
class Tool:
    spec: ToolSpec
    handler: Handler
    citizen_scoped: bool = False  # acts on/for a specific citizen: only inside an authenticated conversation


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, parameters: dict, citizen_scoped: bool = False):
        def decorator(fn: Handler) -> Handler:
            self._tools[name] = Tool(ToolSpec(name, description, parameters), fn, citizen_scoped)
            return fn

        return decorator

    def specs(self, include_citizen_scoped: bool = True) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values() if include_citizen_scoped or not t.citizen_scoped]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    async def call(self, name: str, ctx: ToolContext, args: dict) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool '{name}'"}
        try:
            return await tool.handler(ctx, args or {})
        except Exception as exc:  # report to the model, never crash the turn
            log.exception("tool %s failed", name)
            return {"error": f"{type(exc).__name__}: tool temporarily unavailable"}


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


def build_tool_registry(c) -> ToolRegistry:
    """``c`` is the service container (see ``sarathi.container``)."""
    reg = ToolRegistry()

    @reg.register("search_knowledge_base",
                  "Search PCMC's approved knowledge base (services, documents required, fees, timelines, "
                  "schemes, RTS/RTI, policies, circulars, FAQs). Use before answering any factual question.",
                  _obj({"query": {"type": "string", "description": "Search query in English or citizen language"},
                        "doc_type": {"type": "string", "enum": ["faq", "service", "policy", "circular", "help",
                                                                "scheme"]}}, ["query"]))
    async def search_kb(ctx: ToolContext, a: dict) -> dict:
        filters = {"doc_type": a["doc_type"]} if a.get("doc_type") else None
        passages = await c.kb.search(a["query"], top_k=4, filters=filters)
        return {"results": [{"title": p.title, "text": p.text, "source_id": p.doc_id, "relevance": p.score}
                            for p in passages if p.score >= 0.1]}

    @reg.register("track_application",
                  "Get the live status of a PCMC application/certificate (birth, death, marriage, trade licence, "
                  "hoarding, hawker, property, RTS services) by application number.",
                  _obj({"application_number": {"type": "string"}}, ["application_number"]))
    async def track_application(ctx, a):
        result = await c.integrations.application_status(a["application_number"].strip().upper())
        return result or {"error": "application not found"}

    @reg.register("get_grievance_status", "Get the status of a registered complaint by its ID (PCMC-GRV-YYYY-NNNNNN).",
                  _obj({"grievance_id": {"type": "string"}}, ["grievance_id"]))
    async def grievance_status(ctx, a):
        return c.grievance.status(a["grievance_id"]) or {"error": "complaint not found"}

    @reg.register("list_my_grievances", "List the current citizen's recent complaints.", _obj({}),
                  citizen_scoped=True)
    async def my_grievances(ctx, a):
        return {"grievances": c.grievance.citizen_grievances(ctx.citizen_ref)}

    @reg.register("register_grievance",
                  "Register a civic complaint for the current citizen. Only call after the citizen has described "
                  "the problem AND confirmed they want to register it.",
                  _obj({"description": {"type": "string"},
                        "locality": {"type": "string", "description": "Area / landmark as told by citizen"},
                        "latitude": {"type": "number"}, "longitude": {"type": "number"}}, ["description"]),
                  citizen_scoped=True)
    async def register_grievance(ctx, a):
        result = await c.grievance.register(citizen_ref=ctx.citizen_ref, description=a["description"],
                                            language=ctx.language, lat=a.get("latitude"), lon=a.get("longitude"),
                                            locality_text=a.get("locality"))
        return {k: result[k] for k in ("id", "category", "department", "priority", "sla_hours", "duplicate_of",
                                       "ward")}

    @reg.register("get_property_tax_dues", "Get outstanding property tax for a Property ID.",
                  _obj({"property_id": {"type": "string"}}, ["property_id"]))
    async def property_dues(ctx, a):
        return await c.integrations.property_dues(a["property_id"].strip().upper()) or {"error": "property not found"}

    @reg.register("get_water_bill", "Get outstanding water bill for a water connection / consumer number.",
                  _obj({"connection_number": {"type": "string"}}, ["connection_number"]))
    async def water_bill(ctx, a):
        dues = await c.integrations.water_dues(a["connection_number"].strip().upper())
        return dues or {"error": "connection not found"}

    @reg.register("create_payment_link",
                  "Create a secure, time-limited payment link for property tax or water bill dues.",
                  _obj({"bill_type": {"type": "string", "enum": ["property_tax", "water_bill"]},
                        "reference": {"type": "string", "description": "Property ID or connection number"}},
                       ["bill_type", "reference"]), citizen_scoped=True)
    async def payment_link(ctx, a):
        lookup = c.integrations.property_dues if a["bill_type"] == "property_tax" else c.integrations.water_dues
        dues = await lookup(a["reference"].strip().upper())
        if not dues:
            return {"error": "record not found"}
        if not dues.get("amount"):
            return {"message": "no outstanding dues"}
        return await c.integrations.create_payment_link(a["bill_type"], a["reference"], dues["amount"])

    @reg.register("get_payment_status", "Get status and receipt of a payment by transaction ID.",
                  _obj({"transaction_id": {"type": "string"}}, ["transaction_id"]))
    async def payment_status(ctx, a):
        return await c.integrations.payment_status(a["transaction_id"].strip()) or {"error": "transaction not found"}

    @reg.register("find_facilities",
                  "Find PCMC facilities (garden, hospital, school, brt, swimming_pool, crematorium, library) near a "
                  "location or in a ward/locality.",
                  _obj({"facility_type": {"type": "string"}, "latitude": {"type": "number"},
                        "longitude": {"type": "number"}, "locality": {"type": "string"}}))
    async def find_facilities(ctx, a):
        ftype = a.get("facility_type")
        if a.get("latitude") is not None and a.get("longitude") is not None:
            found = c.gis.nearest_facilities(a["latitude"], a["longitude"], ftype)
            return {"facilities": [{**asdict(f), "distance_km": round(d / 1000, 2)} for f, d in found]}
        if a.get("locality") and (area := c.gis.find_place_in_text(a["locality"])):
            return {"facilities": [asdict(f) for f in c.gis.facilities_in_ward(area.ward, ftype)]}
        return {"error": "need latitude/longitude or a known locality"}

    @reg.register("get_office_info",
                  "Get ward office / department details (address, working hours, contacts) for a locality, ward "
                  "or department name.",
                  _obj({"locality": {"type": "string"}, "department": {"type": "string"}}))
    async def office_info(ctx, a):
        offices = c.gis.offices
        out: dict = {"headquarters": offices["headquarters"]}
        if a.get("locality") and (area := c.gis.find_place_in_text(a["locality"])):
            out["ward_office"] = {"name": area.ward_office, **offices["ward_offices"].get(area.ward_office, {})}
        if a.get("department"):
            dq = a["department"].lower()
            out["departments"] = {k: v for k, v in offices["departments"].items() if dq in k.lower()}
        out["note"] = "Blank fields are not yet verified by PCMC; do not invent them."
        return out

    @reg.register("request_human_agent", "Escalate the conversation to a human PCMC operator.",
                  _obj({"reason": {"type": "string"}}, ["reason"]), citizen_scoped=True)
    async def human(ctx, a):
        if not ctx.conversation_id:
            return {"error": "no active conversation"}
        ticket = await c.handoff.create(conversation_id=ctx.conversation_id, citizen_ref=ctx.citizen_ref,
                                        reason=a.get("reason", "agent_escalation")[:64],
                                        transcript=ctx.transcript, language=ctx.language)
        return {"ticket": ticket[:8].upper(), "message": "handed over to operator"}

    return reg


def tool_result_text(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)[:6000]
