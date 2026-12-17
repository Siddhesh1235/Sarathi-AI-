"""Local WhatsApp simulator routes: real parse -> orchestrator -> Graph API payload path, never in production."""

import pytest
from fastapi.testclient import TestClient

import sarathi.main as main_module
from sarathi.core.config import Settings, WhatsAppSettings
from sarathi.main import create_app


@pytest.fixture(scope="module")
def client(container):
    with TestClient(create_app(container)) as c:
        yield c


def _wa(client, sender, message, mid):
    payload = {"entry": [{"changes": [{"value": {"messages": [{"from": sender, "id": mid, **message}]}}]}]}
    resp = client.post("/dev/whatsapp/webhook", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()["turns"][0]


def test_simulator_page_and_status(client):
    page = client.get("/dev/whatsapp")
    assert page.status_code == 200 and "WhatsApp simulator" in page.text
    status = client.get("/dev/whatsapp/status").json()
    assert status["environment"] == "test" and status["whatsapp_configured"] is False


def test_simulator_returns_graph_api_payloads(client):
    turn = _wa(client, "919811100001", {"type": "text", "text": {"body": "hi"}}, "wamid.SIMT1")
    assert turn["debug"]["intent"] == "greeting"
    assert all(p["messaging_product"] == "whatsapp" and p["to"] == "919811100001" for p in turn["outbound"])
    assert any(p.get("interactive", {}).get("type") == "list" for p in turn["outbound"])

    tap = {"type": "interactive", "interactive": {"type": "list_reply",
                                                  "list_reply": {"id": "menu:property_tax", "title": "Property tax"}}}
    assert _wa(client, "919811100001", tap, "wamid.SIMT2")["debug"]["handler"].startswith("lookup_")


def test_simulator_media_upload(client):
    resp = client.post("/dev/whatsapp/media", data={"from": "919811100002", "caption": "pothole"},
                       files={"file": ("p.png", b"\x89PNG\r\n\x1a\n" + b"0" * 32, "image/png")})
    assert resp.status_code == 200
    assert resp.json()["turns"][0]["debug"]["handler"] == "grievance_media"


def test_simulator_rejects_payload_without_messages(client):
    assert client.post("/dev/whatsapp/webhook", json={"entry": []}).status_code == 422


def test_simulator_not_mounted_in_production(monkeypatch):
    prod = Settings(env="production", citizen_hash_secret="x" * 40, admin_api_keys="prod-key:admin",
                    kb_serve_unapproved=False,
                    whatsapp=WhatsAppSettings(app_secret="test-app-secret",  # noqa: S106 - test value
                                              verify_token="test-verify"))  # noqa: S106 - test value
    monkeypatch.setattr(main_module, "get_settings", lambda: prod)
    app = create_app()
    assert "/webhooks/whatsapp" in app.openapi()["paths"]
    assert not any(p.startswith("/dev/") for p in app.openapi()["paths"])
    raw = TestClient(app)  # no lifespan: these requests must be refused before reaching any handler
    for path in ("/dev/whatsapp", "/dev/whatsapp/status"):
        assert raw.get(path).status_code == 404, path
    assert raw.post("/dev/whatsapp/webhook", json={}).status_code == 404
