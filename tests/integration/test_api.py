"""HTTP API tests: webhook verification/signatures, web chat, RBAC, KB admin, analytics."""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from sarathi.channels.whatsapp import parse_webhook, to_whatsapp_payload, verify_signature
from sarathi.conversation.models import Button, ListRow, OutboundMessage
from sarathi.main import create_app

ADMIN = {"X-API-Key": "admin-key"}
ANALYST = {"X-API-Key": "analyst-key"}


@pytest.fixture(scope="module")
def client(container):
    with TestClient(create_app(container)) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready").json()
    assert ready["status"] == "ready" and ready["llm_enabled"] is False


def test_whatsapp_verification(client):
    ok = client.get("/webhooks/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "change-me-verify-token",
                                                  "hub.challenge": "42"})
    assert ok.status_code == 200 and ok.text == "42"
    bad = client.get("/webhooks/whatsapp", params={"hub.mode": "subscribe", "hub.verify_token": "x",
                                                   "hub.challenge": "42"})
    assert bad.status_code == 403


WEBHOOK = {"entry": [{"changes": [{"value": {
    "contacts": [{"wa_id": "919800000001", "profile": {"name": "Test"}}],
    "messages": [{"from": "919800000001", "id": "wamid.TEST1", "type": "text", "text": {"body": "namaskar"}}]}}]}]}


def test_webhook_deduplicates_retries(client):
    first = client.post("/webhooks/whatsapp", json=WEBHOOK).json()
    retry = client.post("/webhooks/whatsapp", json=WEBHOOK).json()
    assert first["messages"] == 1 and retry["messages"] == 0


def test_signature_verification():
    body = json.dumps(WEBHOOK).encode()
    sig = "sha256=" + hmac.new(b"secret", body, hashlib.sha256).hexdigest()
    assert verify_signature("secret", body, sig)
    assert not verify_signature("secret", body + b" ", sig)
    assert not verify_signature("secret", body, None)


def test_parse_interactive_location_and_media():
    payload = {"entry": [{"changes": [{"value": {"messages": [
        {"from": "1", "id": "a", "type": "interactive",
         "interactive": {"type": "list_reply", "list_reply": {"id": "menu:water_bill", "title": "Water bill"}}},
        {"from": "1", "id": "b", "type": "location", "location": {"latitude": 18.6, "longitude": 73.8}},
        {"from": "1", "id": "c", "type": "audio", "audio": {"id": "MEDIA1", "mime_type": "audio/ogg; codecs=opus"}},
    ]}}]}]}
    msgs = parse_webhook(payload)
    assert msgs[0].interactive_id == "menu:water_bill"
    assert msgs[1].location.latitude == 18.6
    assert msgs[2].type == "audio" and msgs[2].media.media_id == "MEDIA1"


def test_outbound_payload_respects_whatsapp_limits():
    out = OutboundMessage(type="list", text="x", list_button="A very long button label here",
                          rows=[ListRow(f"r{i}", "T" * 40, "D" * 100) for i in range(12)])
    p = to_whatsapp_payload("91", out)["interactive"]
    rows = p["action"]["sections"][0]["rows"]
    assert len(rows) == 10 and len(rows[0]["title"]) <= 24 and len(rows[0]["description"]) <= 72
    assert len(p["action"]["button"]) <= 20
    btn = to_whatsapp_payload("91", OutboundMessage(type="buttons", text="q",
                                                    buttons=[Button(str(i), "B" * 30) for i in range(5)]))
    assert len(btn["interactive"]["action"]["buttons"]) == 3


def test_web_chat(client):
    r = client.post("/api/v1/chat", json={"session_id": "web-session-0001", "text": "what is my water bill"})
    assert r.status_code == 200 and r.json()["intent"] == "water_bill"


def test_rbac(client):
    assert client.get("/api/v1/admin/kb/documents").status_code == 401
    assert client.get("/api/v1/admin/kb/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/api/v1/admin/kb/reindex", headers=ANALYST).status_code == 403
    assert client.get("/api/v1/analytics/grievances", headers=ANALYST).status_code == 200


def test_kb_admin_workflow(client):
    doc = {"id": "api-doc-1", "title": "Garden timings", "doc_type": "faq", "language": "en",
           "content": "PCMC gardens are open in the morning and evening as notified by the Garden department.",
           "keywords": ["उद्यान वेळ", "garden time"]}
    created = client.post("/api/v1/admin/kb/documents", json=doc, headers=ADMIN).json()
    assert created["status"] == "draft"
    approved = client.post("/api/v1/admin/kb/documents/api-doc-1/approve", headers=ADMIN).json()
    assert approved["status"] == "approved"
    hits = client.post("/api/v1/admin/kb/search", json={"query": "garden timings"}, headers=ADMIN).json()
    assert hits[0]["doc_id"] == "api-doc-1"


def test_ai_services(client):
    a = client.post("/api/v1/ai/analyze", json={"text": "रस्त्यावर मोठा खड्डा आहे, फोन 9876543210"},
                    headers=ADMIN).json()
    assert a["language"]["code"] == "mr" and a["intent"]["intent"] == "grievance_register"
    assert "PHONE" in a["pii_found"]
    t = client.post("/api/v1/ai/grievance/triage", json={"description": "drainage overflow on road",
                                                         "latitude": 18.59, "longitude": 73.84}, headers=ADMIN).json()
    assert t["triage"]["category"] == "drainage_sewerage" and t["routing"]["ward"] == "Sangvi"
    tools = client.get("/api/v1/ai/tools", headers=ADMIN).json()
    assert any(x["name"] == "search_knowledge_base" for x in tools)
    assert client.post("/api/v1/ai/tools/register_grievance", json={}, headers=ADMIN).status_code == 403


def test_analytics_and_governance(client):
    for path in ("interactions", "grievances", "grievances/forecast", "grievances/sla-risk",
                 "grievances/hotspots", "surveys", "ai-usage"):
        assert client.get(f"/api/v1/analytics/{path}", headers=ADMIN).status_code == 200, path
    assert client.get("/api/v1/governance/prompts", headers=ADMIN).json()
    assert client.get("/api/v1/governance/handoffs", headers=ADMIN).status_code == 200
