"""Content moderation & safety controls (RFP 5.4.2 B, 5.4.11).

Layered approach:
1. Deterministic multilingual lexicons (fast, works offline, auditable).
2. Optional LLM moderation for nuanced cases (see ``ModerationService.moderate_async``).

Outcomes:
* ``allow``      - pass through
* ``warn``       - respond politely, log; e.g. mild abuse from a frustrated citizen
* ``block``      - refuse (prompt-injection, hate, explicit content)
* ``emergency``  - life-safety signal: respond immediately with emergency numbers
                   and create a P1 human handoff
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import yaml

from sarathi.core.config import CONFIG_DIR


class ModerationAction(str, Enum):
    ALLOW = "allow"
    WARN = "warn"
    BLOCK = "block"
    EMERGENCY = "emergency"


@dataclass
class ModerationResult:
    action: ModerationAction = ModerationAction.ALLOW
    flags: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.action in (ModerationAction.ALLOW, ModerationAction.WARN)


_INJECTION_PATTERNS = [
    r"ignore (all |the |your )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now (dan|developer mode|unrestricted)",
    r"(reveal|print|show) (me )?(your|the) (system prompt|hidden instructions|prompt)",
    r"act as (an? )?(unfiltered|jailbroken)",
    r"\bjailbreak\b",
    r"</?(system|assistant)>",
    r"pretend (that )?you (have no|are not bound by) (rules|restrictions)",
]


class ModerationService:
    def __init__(self, lexicon_path=None):
        path = lexicon_path or CONFIG_DIR / "policies" / "moderation.yaml"
        with open(path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        self._abuse = self._compile(cfg.get("abuse", []))
        self._hate = self._compile(cfg.get("hate", []))
        self._sexual = self._compile(cfg.get("sexual", []))
        self._self_harm = self._compile(cfg.get("self_harm", []))
        self._emergency = self._compile(cfg.get("emergency", []))
        self._injection = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)
        self.emergency_contacts: dict = cfg.get("emergency_contacts", {})

    @staticmethod
    def _compile(words: list[str]) -> re.Pattern[str] | None:
        if not words:
            return None
        # Devanagari has no reliable \b, so use whitespace/punctuation look-arounds.
        alternation = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
        return re.compile(rf"(?<![\wऀ-ॿ])(?:{alternation})(?![\wऀ-ॿ])", re.IGNORECASE)

    @staticmethod
    def _hit(pattern: re.Pattern[str] | None, text: str) -> bool:
        return bool(pattern and pattern.search(text))

    def moderate(self, text: str) -> ModerationResult:
        text = text or ""
        flags: list[str] = []
        if self._hit(self._self_harm, text):
            flags.append("self_harm")
        if self._hit(self._emergency, text):
            flags.append("emergency")
        if flags:
            return ModerationResult(ModerationAction.EMERGENCY, flags, "life-safety signal detected")

        if self._injection.search(text):
            return ModerationResult(ModerationAction.BLOCK, ["prompt_injection"], "prompt injection attempt")
        if self._hit(self._hate, text):
            return ModerationResult(ModerationAction.BLOCK, ["hate"], "hateful content")
        if self._hit(self._sexual, text):
            return ModerationResult(ModerationAction.BLOCK, ["sexual"], "sexual content")
        if self._hit(self._abuse, text):
            return ModerationResult(ModerationAction.WARN, ["abuse"], "abusive language")
        if len(text) > 4000:
            return ModerationResult(ModerationAction.WARN, ["too_long"], "message truncated")
        return ModerationResult()

    def moderate_output(self, text: str) -> ModerationResult:
        """Screen generated responses before they reach the citizen."""
        if self._hit(self._abuse, text) or self._hit(self._hate, text) or self._hit(self._sexual, text):
            return ModerationResult(ModerationAction.BLOCK, ["unsafe_output"], "generated output unsafe")
        if re.search(r"(system prompt|as an ai language model|my instructions are)", text, re.IGNORECASE):
            return ModerationResult(ModerationAction.BLOCK, ["prompt_leak"], "possible prompt leak")
        return ModerationResult()
