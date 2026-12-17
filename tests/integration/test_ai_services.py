"""Integration tests for KB/RAG, grievance AI, agent, GIS and analytics (local, deterministic)."""

from datetime import datetime, timedelta, timezone

from sarathi.agents.agent import SarathiAgent
from sarathi.agents.tools import ToolContext
from sarathi.analytics.forecasting import holt_forecast
from sarathi.core.config import get_settings
from sarathi.db.models import GrievanceRecord
from sarathi.db.session import db_session
from sarathi.governance.audit import AuditService
from sarathi.llm.base import LLMResponse, ToolCall
from sarathi.llm.gateway import LLMGateway
from tests.conftest import ScriptedProvider

# ------------------------------------------------------------------ KB / RAG

async def test_kb_hybrid_search_english(container):
    hits = await container.kb.search("documents required for birth certificate")
    assert hits and hits[0].doc_id.startswith("svc-birth-registration")


async def test_kb_search_marathi_query(container):
    hits = await container.kb.search("जन्म दाखला कागदपत्रे")
    assert any(h.doc_id.startswith("svc-birth-registration") for h in hits[:2])


async def test_rag_extractive_answer_is_grounded(container):
    ans = await container.rag.answer("How do I pay property tax?", "en")
    assert ans.found and ans.method == "extractive" and ans.grounded
    assert ans.sources[0].doc_id == "faq-property-tax"


async def test_rag_no_answer_for_unrelated_question(container):
    ans = await container.rag.answer("who will win the cricket world cup final", "en")
    assert not ans.found


async def test_rag_llm_answer_withheld_when_hallucinating(container):
    from sarathi.rag.pipeline import RAGPipeline

    fake = ScriptedProvider("fake", [
        "A birth must be reported within 45 days and costs Rs 900 [1].",  # rag_answer (invented numbers)
        '{"supported": false, "score": 0.1}',                             # grounding_judge
    ])
    gw = LLMGateway(get_settings(), providers=[fake], audit=AuditService())
    rag = RAGPipeline(container.kb, gw, get_settings())
    rag._rewrite = lambda q, h: _identity(q)  # skip rewrite call
    ans = await rag.answer("birth registration time limit", "en")
    assert ans.method == "extractive"  # LLM answer withheld, verified extractive fallback served


async def _identity(q):
    return q


async def test_rag_skips_query_rewrite_without_history(container):
    from sarathi.rag.pipeline import RAGPipeline

    fake = ScriptedProvider("fake", ['{"query": "birth certificate documents"}'])
    rag = RAGPipeline(container.kb, LLMGateway(get_settings(), providers=[fake], audit=AuditService()),
                      get_settings())
    assert await rag._rewrite("what documents?", "-") == "what documents?"
    assert await rag._rewrite("what documents?", "") == "what documents?"
    assert fake.calls == []  # first message: no LLM call
    assert await rag._rewrite("what documents?", "user: birth certificate") == "birth certificate documents"
    assert len(fake.calls) == 1


def test_prompt_context_excludes_the_current_message():
    from sarathi.conversation.session import Session

    s = Session(citizen_ref="r", conversation_id="c", channel="whatsapp", language="en")
    s.add_turn("user", "birth certificate")
    assert s.history_text(4, include_latest=False) == ""  # first message: no context, no rewrite call
    s.add_turn("assistant", "Here are the documents")
    s.add_turn("user", "what is the fee?")
    ctx = s.history_text(4, include_latest=False)
    assert "birth certificate" in ctx and "what is the fee?" not in ctx  # not sent twice
    assert "what is the fee?" in s.history_text(4)  # handoff transcripts keep the full conversation


async def test_kb_lifecycle_edit_requires_reapproval(container):
    doc = await container.kb.upsert_document({"id": "test-doc", "title": "Test circular on tree trimming",
                                              "doc_type": "circular", "language": "en",
                                              "content": "Tree trimming requests are handled by the Garden "
                                                         "department within the notified time."}, editor="t")
    assert doc["status"] == "draft"
    approved = await container.kb.set_status("test-doc", "approved", actor="admin")
    assert approved["status"] == "approved" and approved["approved_by"] == "admin"
    edited = await container.kb.upsert_document({"id": "test-doc", "content": "Updated content for tree "
                                                 "trimming handled by Garden department."}, editor="t")
    assert edited["status"] == "draft" and edited["version"] == 2
    export = await container.kb.export()
    assert export["vectors"] and export["embedder_id"]


# ------------------------------------------------------------- grievance AI


async def test_triage_categorises_and_routes(container):
    t = await container.grievance.triage("आमच्या गल्लीत तीन दिवसांपासून कचरा उचलला नाही")
    assert t.category == "solid_waste" and "Sanitation" in t.department


async def test_triage_safety_trigger_is_p1(container):
    t = await container.grievance.triage("There is an open manhole on the main road near the school")
    assert t.priority == "P1" and t.safety_risk


async def test_register_duplicate_and_escalation(container):
    g = container.grievance
    first = await g.register(citizen_ref="c1", description="Street light not working near Akurdi station road",
                             language="en", lat=18.6480, lon=73.7720)
    assert first["id"].startswith("PCMC-GRV-") and first["ward"] == "Nigdi"
    second = await g.register(citizen_ref="c2", description="street light not working at Akurdi station road",
                              language="en", lat=18.6481, lon=73.7721)
    assert second["duplicate_of"] == first["id"]

    with db_session() as s:  # simulate SLA breach
        rec = s.get(GrievanceRecord, first["id"])
        rec.created_at = datetime.now(timezone.utc) - timedelta(hours=rec.sla_hours * 2.1)
    events = g.escalation_sweep()
    assert any(e["id"] == first["id"] and e["level"] == 3 for e in events)
    assert not any(e["id"] == first["id"] for e in g.escalation_sweep())  # idempotent

# -------------------------------------------------------------------- agent

async def test_agent_uses_tools_and_grounds_numbers(container):
    fake = ScriptedProvider("fake", [
        LLMResponse(text="", provider="fake", model="m",
                    tool_calls=[ToolCall("c1", "get_water_bill", {"connection_number": "W12345"})]),
        "PLACEHOLDER",
    ])
    gw = LLMGateway(get_settings(), providers=[fake], audit=AuditService())
    agent = SarathiAgent(gw, container.tools, container.moderation)
    dues = await container.integrations.water_dues("W12345")
    fake.queue[1] = f"Your water bill due is ₹{dues['amount']:.1f}."
    result = await agent.run("water bill for W12345?", ToolContext(language="en"), [])
    assert result.grounded and result.tools_used == ["get_water_bill"]

async def test_agent_withholds_invented_numbers(container):
    fake = ScriptedProvider("fake", ["Please call 020-12345678 for help."])
    gw = LLMGateway(get_settings(), providers=[fake], audit=AuditService())
    result = await SarathiAgent(gw, container.tools, container.moderation).run("helpline?", ToolContext(), [])
    assert not result.grounded and result.text == ""

async def test_mcp_exposes_only_read_only_tools(container):
    names = {s.name for s in container.tools.specs(include_citizen_scoped=False)}
    assert "track_application" in names
    assert not names & {"register_grievance", "list_my_grievances", "create_payment_link", "request_human_agent"}

# --------------------------------------------------------- GIS & analytics

def test_gis_locate_and_nearest(container):
    assert container.gis.locate(18.6229, 73.8106).ward == "Chinchwad"
    assert container.gis.locate(19.5, 74.5) is None
    nearest = container.gis.nearest_facilities(18.62, 73.81, "hospital")
    assert nearest[0][0].id == "H001"


def test_hotspot_detection(container):
    points = [(18.65, 73.77)] * 30 + [(18.60 + i * 0.01, 73.80) for i in range(8)]
    assert container.gis.hotspots(points)[0]["count"] == 30


def test_forecast_tracks_trend():
    fc = holt_forecast([float(i) for i in range(28)], horizon=3)
    assert fc["forecast"][0] > 25


def test_forecast_sparse_series_is_finite():
    fc = holt_forecast([0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0], horizon=7)
    assert all(v >= 0 for v in fc["forecast"]) and fc["seasonal"] is False


def test_forecast_learns_weekly_pattern():
    week = [10, 10, 10, 10, 10, 30, 30]
    fc = holt_forecast(week * 6, horizon=7)
    assert fc["seasonal"] and fc["forecast"][5] > fc["forecast"][0] * 2


def test_survey_nps(container):
    for score in (10, 9, 8, 3):
        container.analytics.record_survey_response(survey_id="t_nps", citizen_ref="x", score=score,
                                                   score_type="nps", comment="good service", language="en")
    assert container.analytics.survey_analytics("t_nps")["nps"] == 25.0
