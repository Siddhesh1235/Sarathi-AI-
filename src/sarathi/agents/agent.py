"""Tool-calling agent for open-ended / multi-step citizen requests.

Loop: model -> (tool calls -> tool results)* -> final answer, bounded by ``max_steps``.
Post-conditions enforced before the answer is released:
* output moderation (no unsafe text / prompt leakage)
* numeric grounding: numbers in the answer must come from tool outputs or the citizen's
  own message (prevents invented fees, dates, phone numbers)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sarathi.agents.tools import ToolContext, ToolRegistry, tool_result_text
from sarathi.core.logging import get_logger
from sarathi.governance.moderation import ModerationService
from sarathi.llm.base import ChatMessage
from sarathi.rag.pipeline import LANGUAGE_NAMES

log = get_logger(__name__)
_NUM = re.compile(r"\d[\d,./:-]*\d|\d")


@dataclass
class AgentResult:
    text: str
    tools_used: list[str] = field(default_factory=list)
    grounded: bool = True
    withheld_reason: str | None = None


class SarathiAgent:
    def __init__(self, gateway, tools: ToolRegistry, moderation: ModerationService, max_steps: int = 5):
        self.gateway = gateway
        self.tools = tools
        self.moderation = moderation
        self.max_steps = max_steps

    @property
    def available(self) -> bool:
        return bool(self.gateway and self.gateway.enabled)

    async def run(self, user_text: str, ctx: ToolContext, history: list[tuple[str, str]]) -> AgentResult:
        tpl = self.gateway.prompts.get("sarathi_agent")
        system, _ = tpl.render(language_name=LANGUAGE_NAMES.get(ctx.language, "English"), input="")
        messages = [ChatMessage("system", system)]
        for role, text in history[-6:]:
            messages.append(ChatMessage("user" if role == "user" else "assistant", text))
        messages.append(ChatMessage("user", user_text))

        evidence: list[str] = [user_text]
        used: list[str] = []
        for _ in range(self.max_steps):
            resp = await self.gateway.chat(messages, purpose=tpl.id, prompt_version=tpl.version,
                                           tools=self.tools.specs(), temperature=tpl.temperature,
                                           max_tokens=tpl.max_tokens)
            if not resp.tool_calls:
                return self._finalise(resp.text.strip(), evidence, used)
            messages.append(ChatMessage("assistant", resp.text or "", tool_calls=resp.tool_calls))
            for call in resp.tool_calls:
                used.append(call.name)
                result = await self.tools.call(call.name, ctx, call.arguments)
                payload = tool_result_text(result)
                evidence.append(payload)
                messages.append(ChatMessage("tool", payload, tool_call_id=call.id, name=call.name))
        return AgentResult("", used, grounded=False, withheld_reason="max_steps_exceeded")

    def _finalise(self, text: str, evidence: list[str], used: list[str]) -> AgentResult:
        if not text:
            return AgentResult("", used, grounded=False, withheld_reason="empty")
        mod = self.moderation.moderate_output(text)
        if not mod.allowed:
            return AgentResult("", used, grounded=False, withheld_reason=f"output_moderation:{mod.flags}")
        blob = re.sub(r"[,\s]", "", " ".join(evidence))
        unsupported = [n for n in _NUM.findall(text) if len(n) > 1 and re.sub(r"[,\s]", "", n) not in blob]
        if unsupported:
            log.info("agent answer withheld - unsupported numbers %s", unsupported)
            return AgentResult("", used, grounded=False, withheld_reason=f"unsupported_numbers:{unsupported}")
        return AgentResult(text, used, grounded=True)
