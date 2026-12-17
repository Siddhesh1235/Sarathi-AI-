"""Wire-format tests for vendor adapters (no network): message conversion & response parsing."""

from sarathi.llm.base import ChatMessage, ImagePart, ToolCall
from sarathi.llm.providers.anthropic_provider import AnthropicProvider
from sarathi.llm.providers.gemini_provider import GeminiProvider
from sarathi.llm.providers.openai_provider import parse_openai_response, to_openai_messages

CONVO = [
    ChatMessage("system", "sys"),
    ChatMessage("user", "look at this", images=[ImagePart(b"\x89PNG", "image/png")]),
    ChatMessage("assistant", "", tool_calls=[ToolCall("c1", "track_application", {"application_number": "X1"})]),
    ChatMessage("tool", '{"status": "Approved"}', tool_call_id="c1", name="track_application"),
]


def test_openai_message_conversion():
    msgs = to_openai_messages(CONVO)
    assert msgs[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "track_application"
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": '{"status": "Approved"}'}


def test_openai_response_parsing():
    data = {"model": "gpt", "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
                {"id": "c9", "function": {"name": "get_water_bill", "arguments": '{"connection_number": "W1"}'}}]}}]}
    r = parse_openai_response("openai", data)
    assert r.tool_calls[0].arguments == {"connection_number": "W1"} and r.input_tokens == 7


def test_gemini_contents_conversion():
    system, contents = GeminiProvider._contents(CONVO)
    assert system == "sys"
    assert contents[0]["parts"][1]["inlineData"]["mimeType"] == "image/png"
    assert contents[1]["role"] == "model" and "functionCall" in contents[1]["parts"][0]
    assert contents[2]["parts"][0]["functionResponse"]["response"] == {"status": "Approved"}


def test_anthropic_messages_conversion():
    system, msgs = AnthropicProvider._messages(CONVO)
    assert system == "sys"
    assert msgs[0]["content"][0]["type"] == "image"
    assert msgs[1]["content"][0]["type"] == "tool_use"
    assert msgs[2]["content"][0] == {"type": "tool_result", "tool_use_id": "c1", "content": '{"status": "Approved"}'}
