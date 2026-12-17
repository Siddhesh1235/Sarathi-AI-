import pytest

from sarathi.core.config import get_settings
from sarathi.core.exceptions import AllProvidersFailedError, LLMProviderError
from sarathi.governance.audit import AuditService
from sarathi.llm.base import ChatMessage, LLMResponse, ToolCall, parse_json_loose
from sarathi.llm.gateway import LLMGateway
from tests.conftest import ScriptedProvider


def _gateway(*providers):
    settings = get_settings().model_copy(update={"llm_max_retries": 1})
    return LLMGateway(settings, providers=list(providers), audit=AuditService())


async def test_failover_to_secondary_provider():
    primary = ScriptedProvider("primary", [LLMProviderError("primary", "HTTP 500", retryable=True)] * 2)
    secondary = ScriptedProvider("secondary", ["hello from secondary"])
    resp = await _gateway(primary, secondary).chat([ChatMessage("user", "hi")], purpose="test")
    assert resp.text == "hello from secondary"
    assert len(primary.calls) == 2  # initial + 1 retry


async def test_non_retryable_error_skips_retries():
    primary = ScriptedProvider("primary", [LLMProviderError("primary", "HTTP 400", retryable=False)])
    secondary = ScriptedProvider("secondary", ["ok"])
    await _gateway(primary, secondary).chat([ChatMessage("user", "hi")], purpose="test")
    assert len(primary.calls) == 1


async def test_all_providers_failed():
    bad = ScriptedProvider("bad", [LLMProviderError("bad", "down", retryable=False)])
    with pytest.raises(AllProvidersFailedError):
        await _gateway(bad).chat([ChatMessage("user", "hi")], purpose="test")


async def test_circuit_breaker_opens_after_repeated_failures():
    bad = ScriptedProvider("bad", [LLMProviderError("bad", "down", retryable=False)] * 3)
    good = ScriptedProvider("good", ["a", "b", "c", "d"])
    gw = _gateway(bad, good)
    for _ in range(4):
        await gw.chat([ChatMessage("user", "hi")], purpose="test")
    assert len(bad.calls) == 3  # 4th call skipped: circuit open


async def test_pii_redacted_before_leaving_pcmc():
    p = ScriptedProvider("p", ["ok"])
    await _gateway(p).chat([ChatMessage("user", "my number is 9876543210")], purpose="test")
    sent = p.calls[0]["messages"][0].content
    assert "9876543210" not in sent and "PHONE" in sent


async def test_llm_calls_are_audited():
    p = ScriptedProvider("audited", ["logged response"])
    await _gateway(p).chat([ChatMessage("user", "audit me")], purpose="audit_test")
    logs = AuditService().recent_llm_calls(limit=10, purpose="audit_test")
    assert logs and logs[0]["provider"] == "audited" and logs[0]["response"] == "logged response"


async def test_run_prompt_uses_registry_and_json_mode():
    p = ScriptedProvider("p", ['```json\n{"intent": "greeting", "confidence": 0.9}\n```'])
    resp = await _gateway(p).run_prompt("intent_classification", intents="- greeting", message="hi", history="-")
    assert p.calls[0]["json_mode"] is True
    assert resp.json() == {"intent": "greeting", "confidence": 0.9}


async def test_run_prompt_applies_per_prompt_output_cap():
    p = ScriptedProvider("p", ['{"intent": "greeting", "confidence": 0.9}', "ok"])
    gw = _gateway(p)
    await gw.run_prompt("intent_classification", intents="- greeting", message="hi", history="-")
    assert p.calls[0]["max_tokens"] == gw.prompts.get("intent_classification").max_tokens == 40
    await gw.run_prompt("intent_classification", intents="-", message="hi", history="-", max_tokens=99)
    assert p.calls[1]["max_tokens"] == 99  # an explicit caller value still wins


def test_every_prompt_has_an_output_cap_except_translation():
    from sarathi.llm.prompts import get_prompt_registry

    uncapped = [p["id"] for p in get_prompt_registry().list() if not p["max_tokens"]]
    assert uncapped == ["translate"]  # translation output length follows the input


def test_parse_json_loose_handles_prose():
    assert parse_json_loose('Sure! {"a": 1} hope that helps') == {"a": 1}
    assert parse_json_loose("not json") == {}


def test_tool_call_response_shape():
    r = LLMResponse(text="", provider="x", model="m", tool_calls=[ToolCall("1", "t", {"a": 1})])
    assert r.tool_calls[0].arguments == {"a": 1}
